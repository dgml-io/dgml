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

"""The global ``--time-limit`` flag: validation, both flag positions, and one
limit spanning every model call of a command (``dgml_core.time_limit``).

The clock the limit reads (``dgml_core.time_limits._now``) is a value the
test moves, so "after the limit" is exact and nothing sleeps."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from dgml.cli import main
from dgml_core import time_remaining

from .test_cli import _read_stderr, _read_stdout
from .test_cli_batch_extraction import _seed_extraction
from .test_cli_batch_jobs import _values_answer, _ws_args

_FIDS = ["ftlim0000001", "ftlim0000002"]


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Iterator[_Clock]:
    c = _Clock()
    with patch("dgml_core.time_limits._now", c):
        yield c


@pytest.mark.parametrize("spec", ["0", "-5", "abc", "1h30m", "99999d"])
def test_a_bad_time_limit_is_an_invalid_argument(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], spec: str
) -> None:
    assert main(_ws_args(tmp_path / "ws") + ["--time-limit", spec, "status"]) == 1
    error = _read_stderr(capsys)["error"]
    assert error["code"] == "INVALID_ARGUMENT"
    assert error["message"].startswith("--time-limit: ")


@pytest.mark.parametrize(
    ("argv", "seconds"),
    [
        (["--time-limit", "13m", "status"], 780.0),
        (["status", "--time-limit", "90s"], 90.0),
        (["status", "--time-limit", "45"], 45.0),
        (["status"], None),
    ],
)
def test_the_flag_parses_either_side_of_the_command_and_bounds_all_of_it(
    tmp_path: Path, clock: _Clock, argv: list[str], seconds: float | None
) -> None:
    """The limit is set before the workspace is opened and covers the whole
    command; with no flag, nothing is limited."""
    seen: list[float | None] = []

    def dispatch(_args: Any, _fmt: str) -> int:
        seen.append(time_remaining())
        return 0

    with patch("dgml.cli._open_and_dispatch", side_effect=dispatch):
        assert main(_ws_args(tmp_path / "ws") + argv) == 0
    assert seen == [seconds]


def test_a_command_that_runs_out_of_time_fails_with_time_limit_exceeded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], clock: _Clock
) -> None:
    """Two files, one budget: the first file's call uses it all, so the second
    file's call is never sent and the command fails as a whole with
    TIME_LIMIT_EXCEEDED — not a soft per-file error with the run carrying on."""
    ws, ds_id = _seed_extraction(tmp_path, capsys, _FIDS)
    calls: list[dict[str, Any]] = []

    def completion(**kwargs: Any) -> Any:
        calls.append(kwargs)
        clock.now += 60.0
        return _values_answer(kwargs)

    argv = _ws_args(ws) + ["--time-limit", "1m", "extraction", "extract", ds_id, "--all"]
    with patch("litellm.completion", side_effect=completion):
        assert main(argv) == 1
    assert len(calls) == 1
    assert calls[0]["timeout"] == 60.0 and calls[0]["max_retries"] == 0
    error = _read_stderr(capsys)["error"]
    assert error == {"code": "TIME_LIMIT_EXCEEDED", "message": "the time limit of 60s ran out"}


def test_a_command_that_finishes_in_time_is_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], clock: _Clock
) -> None:
    """Under the limit the payload is the usual one; each call's timeout is
    what the earlier calls left."""
    ws, ds_id = _seed_extraction(tmp_path, capsys, _FIDS)
    calls: list[dict[str, Any]] = []

    def completion(**kwargs: Any) -> Any:
        calls.append(kwargs)
        clock.now += 60.0
        return _values_answer(kwargs)

    argv = _ws_args(ws) + ["--time-limit", "10m", "extraction", "extract", ds_id, "--all"]
    with patch("litellm.completion", side_effect=completion):
        assert main(argv) == 0
    payload = _read_stdout(capsys)
    assert payload["summary"] == {"total": 2, "ok": 2, "failed": 0}
    assert sorted(c["timeout"] for c in calls) == [540.0, 600.0]
