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

"""A time limit on a whole operation, enforced at every synchronous model call.

A caller that runs DGML inside a bounded environment — a container function
with a hard limit, a request handler with a deadline — wraps the work in
:func:`time_limit`::

    with dgml_core.time_limit(780):
        dgml_core.extract_file(ws, docset_id, file_id)

Every synchronous model call made inside the block — through any number of
library calls, on any thread the pipeline starts — then gets only the time
that is left. Before each HTTP attempt the remaining time is checked: none left
raises :class:`~dgml_core.errors.TimeLimitExceeded`, otherwise the attempt's
``timeout`` is capped at what is left. A transient failure is retried only if
the time left covers the backoff. So no request is still running, and billing,
after the limit passes: the work stops at the limit rather than being killed
mid-request by whatever enforces it from outside.

The limit is an absolute point on the monotonic clock held in a
:class:`~contextvars.ContextVar`, so

- **nesting takes the earlier limit**: a CLI command that makes several library
  calls wraps them all in one block, and each call gets whatever is left — no
  arithmetic in the caller; an inner ``time_limit`` can shorten a limit but
  never extend it;
- **it reaches worker threads** wherever the pipeline copies the caller's
  context into them (:mod:`dgml_core.concurrency`, phase 3's page pool,
  transcription's document pool) — the same mechanism that carries log
  bindings there.

:class:`~dgml_core.errors.TimeLimitExceeded` is a :class:`BaseException`, like
:class:`~dgml_core.errors.BatchPending`, so the pipeline's per-file and
per-page ``except Exception`` handlers cannot turn it into a soft failure and
let the run carry on.

What it does **not** bound: work that makes no model call (OCR, page
rendering, storage), and a provider batch the run is waiting on (that wait has
its own ``--batch-deadline``). A request the limit cuts off may still be billed
for what the provider processed before the connection closed.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from .errors import TimeLimitExceeded


@dataclass(frozen=True)
class _Limit:
    #: The point on :func:`_now`'s clock when the limit passes.
    deadline: float
    #: The limit as the caller set it, in seconds (for the error message).
    seconds: float


_LIMIT: ContextVar[_Limit | None] = ContextVar("dgml_core_time_limit", default=None)


def _now() -> float:
    """The clock limits are measured on (resolved at call time, so tests can
    patch this function)."""
    return time.monotonic()


@contextmanager
def time_limit(seconds: float | None) -> Iterator[None]:
    """Bound every synchronous model call inside the block to *seconds* from
    now (see the module docstring). ``None`` sets no limit, so a caller can pass
    an optional setting straight through. Inside an enclosing limit the earlier
    of the two applies.

    Raises :class:`ValueError` unless *seconds* is a positive, finite number.
    """
    if seconds is None:
        yield
        return
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, int | float)
        or not math.isfinite(seconds)
        or seconds <= 0
    ):
        raise ValueError(f"a time limit must be a positive, finite number of seconds: {seconds!r}")
    new = _Limit(deadline=_now() + seconds, seconds=float(seconds))
    current = _LIMIT.get()
    token = _LIMIT.set(new if current is None or new.deadline < current.deadline else current)
    try:
        yield
    finally:
        _LIMIT.reset(token)


def time_remaining() -> float | None:
    """Seconds left before the active limit passes (zero or negative once it
    has), or ``None`` when no limit is active."""
    limit = _LIMIT.get()
    return None if limit is None else limit.deadline - _now()


def check_time_limit() -> float | None:
    """Raise :class:`~dgml_core.errors.TimeLimitExceeded` if the active limit
    has passed; otherwise return the seconds left (``None`` with no limit)."""
    limit = _LIMIT.get()
    if limit is None:
        return None
    left = limit.deadline - _now()
    if left <= 0:
        raise TimeLimitExceeded(limit.seconds)
    return left


def active_limit_s() -> float | None:
    """The active limit as its caller set it, in seconds, or ``None``."""
    limit = _LIMIT.get()
    return None if limit is None else limit.seconds
