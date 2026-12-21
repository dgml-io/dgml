# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""``dgml_core.time_limits``: one limit on a whole operation, enforced at every
synchronous model call (``llm._completion_attempts``).

Time is a fake clock (``time_limit._now``) that only moves when a test — or
the retry loop's backoff, patched to advance it — moves it, so nothing here
sleeps and every remaining-time figure is exact."""

from __future__ import annotations

import contextvars
import inspect
import pickle
import threading
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any

import pytest
from dgml_core import TimeLimitExceeded, llm, time_limit, time_remaining
from dgml_core import time_limits as time_limit_module
from dgml_core.concurrency import map_concurrent
from dgml_core.storage import Workspace
from dgml_core.usage import read_events

from .conftest import FakeLLMResponse

MODEL = "anthropic/claude-haiku-5-5"


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    c = Clock()
    monkeypatch.setattr(time_limit_module, "_now", c)
    monkeypatch.setattr("dgml_core.llm.time.sleep", c.sleep)
    return c


def fake_completion(
    monkeypatch: pytest.MonkeyPatch,
    outcomes: list[Any],
    *,
    on_call: Callable[[], None] = lambda: None,
) -> list[dict[str, Any]]:
    """Patch ``litellm.completion`` to return (or raise) *outcomes* in order;
    returns the kwargs of every call made. *on_call* runs inside each call
    (e.g. to let time pass while the request is "in flight")."""
    calls: list[dict[str, Any]] = []

    def completion(**kwargs: Any) -> Any:
        calls.append(kwargs)
        on_call()
        outcome = outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr("litellm.completion", completion)
    return calls


def request(**extra: Any) -> dict[str, Any]:
    return {"model": MODEL, "messages": [{"role": "user", "content": "x"}], **extra}


# -- the context manager -------------------------------------------------------


@pytest.mark.parametrize("bad", [0, -1, 0.0, float("nan"), float("inf"), True, "60"])
def test_time_limit_rejects_a_bad_value(bad: Any) -> None:
    with pytest.raises(ValueError, match="positive, finite"), time_limit(bad):
        pass


def test_no_limit_is_the_default_and_none_sets_none(clock: Clock) -> None:
    assert time_remaining() is None
    with time_limit(None):
        assert time_remaining() is None


def test_remaining_counts_down_and_resets_on_exit(clock: Clock) -> None:
    with time_limit(100):
        clock.advance(30)
        assert time_remaining() == 70
    assert time_remaining() is None


def test_nesting_takes_the_earlier_limit(clock: Clock) -> None:
    """An inner limit can shorten the outer one but never extend it, and leaving
    the inner block restores the outer one."""
    with time_limit(100):
        clock.advance(10)
        with time_limit(500):
            assert time_remaining() == 90  # the outer limit still governs
        with time_limit(20):
            assert time_remaining() == 20
        assert time_remaining() == 90


def test_the_limit_reaches_pipeline_workers_but_not_unrelated_threads(clock: Clock) -> None:
    """Workers started through ``map_concurrent`` run in a copy of the caller's
    context, so they see the limit; a bare thread does not (a ContextVar is
    per-context, not process-global — two concurrent operations don't share)."""
    seen: list[float | None] = []
    with time_limit(100):
        workers = map_concurrent(lambda _i: time_remaining(), [1, 2, 3], max_workers=3)
        bare = threading.Thread(target=lambda: seen.append(time_remaining()))
        bare.start()
        bare.join()
    assert workers == [100, 100, 100]
    assert seen == [None]


def test_time_limit_exceeded_pickles_and_is_a_base_exception() -> None:
    exc = pickle.loads(pickle.dumps(TimeLimitExceeded(780)))
    assert (exc.limit_s, exc.code, str(exc)) == (
        780,
        "TIME_LIMIT_EXCEEDED",
        "the time limit of 780s ran out",
    )
    # Not an Exception: per-file `except Exception` handlers must not swallow it.
    assert not isinstance(exc, Exception)


# -- one model call: _completion_attempts --------------------------------------


def test_without_a_limit_the_request_is_sent_unchanged(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = fake_completion(monkeypatch, [FakeLLMResponse("ok")])
    llm._completion_attempts(request(timeout=1800.0))
    assert calls == [request(timeout=1800.0)]  # no max_retries added, timeout as configured


def test_under_a_limit_the_timeout_is_capped_at_the_time_left(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The attempt's ``timeout`` is the smaller of the configured one and what
    is left; ``max_retries=0`` stops the provider SDK retrying unseen inside
    the attempt. The caller's kwargs (a batch job's request key) are untouched."""
    calls = fake_completion(monkeypatch, [FakeLLMResponse("a"), FakeLLMResponse("b")])
    kwargs = request(timeout=1800.0)
    with time_limit(780):
        clock.advance(80)
        llm._completion_attempts(kwargs)
        with time_limit(30):
            llm._completion_attempts(kwargs)
    assert [(c["timeout"], c["max_retries"]) for c in calls] == [(700, 0), (30, 0)]
    assert kwargs == request(timeout=1800.0)


def test_a_shorter_configured_timeout_is_kept(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = fake_completion(monkeypatch, [FakeLLMResponse("ok")])
    with time_limit(780):
        llm._completion_attempts(request(timeout=600.0))
    assert calls[0]["timeout"] == 600.0


def test_a_request_with_no_timeout_gets_the_time_left(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = fake_completion(monkeypatch, [FakeLLMResponse("ok")])
    with time_limit(60):
        llm._completion_attempts(request())
    assert calls[0]["timeout"] == 60


def test_no_request_is_sent_once_the_limit_has_passed(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = fake_completion(monkeypatch, [FakeLLMResponse("ok")])
    with time_limit(60):
        clock.advance(60)
        with pytest.raises(TimeLimitExceeded, match="time limit of 60s ran out"):
            llm._completion_attempts(request())
    assert calls == []


def test_a_timeout_the_limit_caused_is_not_retried(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The capped timeout fires at the limit: no time is left to retry, so the
    call raises TimeLimitExceeded (chained to the timeout) without the backoff
    or a second request — where unbounded it would retry twice more."""
    timeout = Exception("litellm.Timeout: Request timed out")
    calls = fake_completion(monkeypatch, [timeout], on_call=lambda: clock.advance(60))
    with time_limit(60), pytest.raises(TimeLimitExceeded) as info:
        llm._completion_attempts(request(timeout=1800.0))
    assert len(calls) == 1 and clock.sleeps == []
    assert info.value.__cause__ is timeout


def test_a_transient_failure_is_not_retried_when_the_backoff_would_outlast_the_limit(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = fake_completion(
        monkeypatch, [Exception("503 overloaded")], on_call=lambda: clock.advance(59)
    )
    with time_limit(60), pytest.raises(TimeLimitExceeded):
        llm._completion_attempts(request())  # 1s left; the first backoff is 2s
    assert len(calls) == 1 and clock.sleeps == []


def test_a_transient_failure_is_retried_while_time_is_left(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With time to spare the retry loop behaves as before; the retry gets only
    what is left after the failed attempt and the backoff."""
    calls = fake_completion(
        monkeypatch,
        [Exception("503 overloaded"), FakeLLMResponse("ok")],
        on_call=lambda: clock.advance(10),
    )
    with time_limit(100):
        llm._completion_attempts(request())
    assert clock.sleeps == [2.0]
    assert [c["timeout"] for c in calls] == [100, 88]  # 100 - 10 (attempt) - 2 (backoff)


def test_a_non_transient_error_keeps_its_own_identity_near_the_limit(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real error (bad key, bad request) is never relabeled as the time
    limit, however little time is left: the caller needs the actual cause."""
    calls = fake_completion(
        monkeypatch, [ValueError("invalid x-api-key")], on_call=lambda: clock.advance(60)
    )
    with time_limit(60), pytest.raises(ValueError, match="invalid x-api-key"):
        llm._completion_attempts(request())
    assert len(calls) == 1


def test_a_last_attempt_the_limit_cut_short_is_the_limits_doing(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even on the final attempt (which would otherwise re-raise the transient
    error, a soft per-file failure), a timeout at the limit stops the run."""
    calls = fake_completion(
        monkeypatch,
        [Exception("connection reset"), Exception("connection reset"), Exception("timeout")],
        on_call=lambda: clock.advance(10),
    )
    with time_limit(36), pytest.raises(TimeLimitExceeded):
        # 10 + 2 + 10 + 4 = 26 elapsed before the third attempt, which gets the
        # last 10s and uses them all.
        llm._completion_attempts(request())
    assert len(calls) == 3 and calls[2]["timeout"] == 10


def test_an_empty_response_is_not_retried_past_the_limit(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = fake_completion(monkeypatch, [{"choices": []}], on_call=lambda: clock.advance(59))
    with time_limit(60), pytest.raises(TimeLimitExceeded):
        llm._completion_attempts(request())
    assert len(calls) == 1 and clock.sleeps == []


# -- a multi-call run: drive() ---------------------------------------------------


def test_each_call_in_a_run_gets_what_the_earlier_ones_left(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The point of an absolute limit: a run of several calls (a tool loop,
    page after page) shares one budget instead of each call getting the full
    timeout. The third call never goes out."""
    cfg = llm.LLMConfig(model=MODEL, timeout=1800.0)

    def three_calls() -> Generator[dict[str, Any], Any, None]:
        for _ in range(3):
            yield from llm.steps_call(cfg, system_prompt="S", user_content=[])

    calls = fake_completion(
        monkeypatch, [FakeLLMResponse("a"), FakeLLMResponse("b")], on_call=lambda: clock.advance(40)
    )
    with time_limit(80), pytest.raises(TimeLimitExceeded):
        llm.drive(three_calls(), cfg)
    assert [c["timeout"] for c in calls] == [80, 40]


def test_drive_does_not_hand_the_limit_to_a_generator_that_retries(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``drive`` throws an executor's failure into the generator, and some
    generators catch it and yield a retry. TimeLimitExceeded is not an
    Exception, so it passes such a generator by: it leaves ``drive`` at once
    and the generator is closed, never retried."""
    cfg = llm.LLMConfig(model=MODEL)
    caught: list[BaseException] = []

    def retries_on_any_error() -> Generator[dict[str, Any], Any, str]:
        try:
            return (yield from llm.steps_call(cfg, system_prompt="S", user_content=[]))
        except Exception as exc:
            caught.append(exc)
            return (yield from llm.steps_call(cfg, system_prompt="S", user_content=[]))

    calls = fake_completion(monkeypatch, [])
    gen = retries_on_any_error()
    with time_limit(10):
        clock.advance(10)
        with pytest.raises(TimeLimitExceeded):
            llm.drive(gen, cfg)
    assert caught == [] and calls == []
    assert inspect.getgeneratorstate(gen) == inspect.GEN_CLOSED


def test_a_run_the_limit_stopped_records_an_error_row_with_what_it_spent(
    clock: Clock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ws = Workspace(root=tmp_path)
    cfg = llm.LLMConfig(model=MODEL, workspace=ws, record_usage=True, operation="t")

    def two_calls() -> Generator[dict[str, Any], Any, None]:
        yield from llm.steps_call(cfg, system_prompt="S", user_content=[])
        yield from llm.steps_call(cfg, system_prompt="S", user_content=[])

    fake_completion(
        monkeypatch,
        [FakeLLMResponse("a", cost=0.25, prompt_tokens=10)],
        on_call=lambda: clock.advance(60),
    )
    with time_limit(60), pytest.raises(TimeLimitExceeded):
        llm.drive(two_calls(), cfg)
    (row,) = read_events(ws)
    assert (row["outcome"], row["error"]) == (
        "error",
        "TimeLimitExceeded: the time limit of 60s ran out",
    )
    assert (row["cost_usd"], row["prompt_tokens"]) == (0.25, 10)


def test_the_limit_holds_in_a_copied_context_after_the_block_is_entered(clock: Clock) -> None:
    """The pipeline copies the context when it starts its workers, inside the
    caller's block; the copy keeps the absolute deadline, so time spent before
    a worker runs still counts against it."""
    with time_limit(100):
        ctx = contextvars.copy_context()
        clock.advance(25)
    assert ctx.run(time_remaining) == 75
