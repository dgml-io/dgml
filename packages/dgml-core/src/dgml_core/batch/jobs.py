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

"""Batch jobs: submit a wave, exit, and resume later by deterministic replay.

A blocking ``--batch`` run keeps its process alive through every wave, and a
wave can take up to 24 hours. A *job* lets the command stop once its wave is
submitted and be resumed later — by a person, a cron entry or an agent.

**Deterministic replay, not saved generators.** A stage's requests are a pure
function of its inputs and of the responses it has received so far (the
golden-kwargs tests prove it request by request). So a job never persists
in-flight Python state. It persists every *response*, keyed by a digest of
the request that produced it, and a resumed run simply re-runs the whole
command: requests already answered are served from the store, requests
sitting in a provider batch that is still open are polled rather than
resubmitted, and only genuinely new requests go to the provider. Because the
re-run makes the same requests in the same order, it reaches exactly the
state the paused run was in, then goes one step further.

Store keys are ``<digest>-<occurrence>``: the *k*-th time a run makes a given
request is always the same logical request, so two identical requests (two
identical documents, say) each keep their own response.

**The digest** is the SHA-256 of the litellm completion kwargs serialized as
canonical JSON (sorted keys, no whitespace), leaving out what is not part of
the request's meaning: the credential (``api_key``), transport settings
(``timeout``, ``client``, ``logger_fn``, a streamed request's total deadline
:data:`dgml_core.llm.STREAM_DEADLINE_KWARG`) and any credential-bearing header.
The same request therefore digests identically in every process, whatever
the hash seed, and a changed input (a different page, prompt or model)
produces a different digest — so a stale stored response is never replayed
for it, and the request is simply made afresh.

**Billing — every response is billed exactly once.** Usage rows are
per-document aggregates, so a job must end up with the rows a blocking run
writes, not a scatter of partial rows. While a session is active every usage
row is held (:func:`dgml_core.usage.buffered_usage`). A run that ends
*pending* drops its rows and bills nothing; the responses it received stay
unbilled in the store. A run that finishes — or fails like any run — marks
every response it used as billed and writes its rows, in that order: the
billed keys are persisted first, so a row is written only once the keys it
bills are durable (a run fenced before that writes none). A later replay of a
billed response reports zero usage (:data:`dgml_core.usage.BILLED_MARKER`), so
an interrupted run's partial rows are never counted twice. When a job
completes, every stored response no run used (a superseded batch's results, a
request the job stopped asking for, a batch collected only as the run ended)
gets its own row — ``operation`` ``batch_unused``, ``context`` ``{"unused":
true, ...}`` — before retention drops it, so ``usage.jsonl`` shows everything
the job paid for. The usual path —
pending, pending, …, completed — therefore writes each document's row once,
in the final run, equal to the blocking run's row.

**What the job persists** (under ``batches/<job_id>/`` in the workspace):
``job.json`` (the manifest: the command and its argv, status, every provider
batch it submitted with the request keys it carries, the billed keys, and
command-specific state), ``responses/<key>.json`` (one received response
each, with only the hidden fields accounting needs — never a credential),
and ``inputs/<name>`` (files a command rewinds on every resumed run so a
resume sees the inputs the job started from), plus ``lease.json``.

**Ending a run.** A pause leaves provider batches open for the resume. Any
other end except an interrupt *settles* them: a finished batch is collected,
a running or unreachable one is canceled so it stops billing, and a job that
had to cancel ends ``failed`` (resumable). A completed job is trimmed to a
summary manifest; a silent job (the one a plain blocking ``--batch`` run keeps
for crash recovery) and a run that asked the provider for nothing are deleted.

**A collected batch is deleted at the provider only after its record says
so.** A collected record is persisted before the provider-side cleanup, so a
record never stays ``open`` for a batch that no longer exists. A batch the
provider no longer knows anyway (:class:`~dgml_core.batch.types.BatchNotFound`,
an HTTP 404 on poll, results or cancel — deleted elsewhere, or expired from the
provider's retention) is treated as ended (:func:`resolve_gone`): its record
is ``collected`` when every request of it has a stored response, else
``dropped`` (nothing left to clean up), and the requests without one are made
again, as new requests, by the next run that asks for them.

**One runner at a time.** A session holds the job's lease (write-then-verify,
renewed by a heartbeat every :data:`LEASE_HEARTBEAT_S`, expiring after
:data:`LEASE_TTL_S`); another runner gets :class:`~dgml_core.errors.BatchJobBusy`.
The lease file is the single source of truth for who drives the job, and a
runner is *fenced* the moment it finds the file gone or naming someone else —
broken by ``dgml batch unlock`` or taken over after it expired. The heartbeat
notices at its next renewal (and never takes a lost lease back: a renewal is
write-then-verify too, with one blob round-trip of residual race — see
:meth:`BatchJobStore.renew_lease`), and every
provider submission, synchronous model call and manifest write first checks
ownership (:meth:`JobSession.check_lease`). A fenced run stops with
:class:`~dgml_core.errors.BatchJobLeaseLost` (``BATCH_JOB_BUSY``): it submits
nothing more, settles nothing, writes no status and bills nothing (its usage
rows are dropped, as a pause drops them; the responses it stored stay unbilled
for the holder's run to use). A batch it created before noticing is still
recorded — that record is merged into the stored manifest, never lost. So even
after an ``unlock`` of a live run, at most one runner at a time passes the
check that precedes a submission. Every manifest save also merges what is
stored (records by provider batch id, billed keys by union), so even a writer
racing the fence drops nothing.

**A deadline is the job's.** ``--batch-deadline`` on the run that creates a
job (or on the first resume of a job that has none) is stored in the manifest
as an absolute UTC time (``deadline.at``, wall clock) with the duration it
came from (``deadline.seconds``); every later run honors that instant (see
:mod:`dgml_core.batch.deadline`). A resume passing a different duration is
refused (:class:`~dgml_core.errors.BatchJobInvalid`) — the same one, as ``dgml
batch resume`` replays it from the job's argv, is accepted and changes
nothing. A run after the deadline cancels and collects the job's open
batches and finishes synchronously; the synchronous responses are recorded
like any other, so a later replay serves them. A canceled batch that has not
settled within the backend's ``cancel_settle_s`` is kept as a ``settling``
record (:attr:`RecordState.SETTLING`): its requests run synchronously now, and once
it ends a later run, ``dgml batch cancel``, ``delete`` or ``prune`` records
what it billed (``late_billed``) without ever using its results, then cleans
it up; ``dgml batch status`` reports the same read-only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

from dgml_core import layout, llm
from dgml_core.batch.backend import BatchBackend
from dgml_core.batch.chunking import plan_batches
from dgml_core.batch.deadline import BatchDeadline, format_utc, parse_utc
from dgml_core.batch.executor import (
    TIER_MARKER,
    AtDeadline,
    BatchExecutor,
    WaveStats,
    _has_choices,
    _mark_tier,
    cleanup_batch,
    cost_fields,
    uncertain_message,
)
from dgml_core.batch.types import (
    BatchItemError,
    BatchJob,
    BatchNotFound,
    BatchRequest,
    BatchSubmitUncertain,
    ItemErrorKind,
)
from dgml_core.enums import parse_enum
from dgml_core.errors import (
    BatchExecutionFailed,
    BatchJobBusy,
    BatchJobInvalid,
    BatchJobLeaseLost,
    BatchJobNondeterministic,
    BatchJobNotFound,
    BatchPending,
    now_iso,
    short_error_message,
)
from dgml_core.storage import Workspace
from dgml_core.usage import (
    BILLED_MARKER,
    PricingTier,
    UsageEvent,
    UsageOperation,
    UsageOutcome,
    as_pricing_tier,
    buffered_usage,
    extract_cost_and_tokens,
    flush_usage,
)

logger = logging.getLogger(__name__)


class JobStatus(StrEnum):
    """A batch job's status (the manifest's ``status``).

    A job is ``PENDING`` until a run of it ends ``COMPLETED`` or ``FAILED``.
    ``READY`` is never stored: ``dgml batch status`` reports it for a pending
    job when every open provider batch has ended, so a resume will make
    progress without waiting.

    A manifest is read back tolerantly: a status this version doesn't know (a
    newer dgml wrote it) is kept as its plain string, so it round-trips and
    reads as none of the known states, rather than failing the load.
    """

    PENDING = "pending"
    READY = "ready"
    COMPLETED = "completed"
    FAILED = "failed"


class RecordState(StrEnum):
    """A provider-batch record's state in the manifest (``record["state"]``).

    ``OPEN`` is a submitted batch not yet collected, ``COLLECTED`` one whose
    responses are all stored, and ``DROPPED`` one canceled by ``dgml batch
    cancel`` (or gone at the provider) and never collected. ``UNCERTAIN`` is a
    batch create whose outcome is unknown (a timeout or server error after the
    request was sent): the batch may exist and be billing. It is never polled or
    settled — there is no provider id to poll — only reported (``error``). A job
    with one refuses to run again until ``dgml batch cancel`` acknowledges it
    (the record becomes ``DROPPED``), so its requests are never resubmitted
    while the batch may still exist.

    Records stay plain JSON dicts, so they hold the bare value; readers compare
    against members, and a state this version doesn't know matches none.
    """

    OPEN = "open"
    COLLECTED = "collected"
    DROPPED = "dropped"
    UNCERTAIN = "uncertain"
    #: Canceled at the ``--batch-deadline``, its cancel not settled when the
    #: run stopped waiting (see :func:`mark_settling`).
    SETTLING = "settling"


class CleanupState(StrEnum):
    """A dropped record's provider-side cleanup (``record["cleanup"]``).

    A canceled batch cannot be deleted at the provider until the cancel settles
    (an Anthropic batch sits ``canceling`` for a while), so dropping one marks
    its cleanup ``PENDING``; every later ``dgml batch cancel``, ``prune`` and
    run of the job retries it, and it becomes ``DONE`` once the batch is
    deleted (or found gone). ``dgml batch status`` only reports it: it deletes
    nothing.
    """

    PENDING = "pending"
    DONE = "done"


def _job_status(raw: object) -> JobStatus | object:
    """A stored ``status`` as a :class:`JobStatus`, or the raw value as loaded
    when it names none this version knows — an unknown string, or a non-string
    (``null``, a number) — so it round-trips unchanged (see :class:`JobStatus`)."""
    status = parse_enum(JobStatus, raw)
    return raw if status is None else status


def _status_json(status: object) -> object:
    """A manifest status as written: a member's bare value, else the raw value."""
    return status.value if isinstance(status, JobStatus) else status


#: A batch canceled at the batch deadline whose cancel had not settled when
#: the wait (the backend's ``cancel_settle_s``) ended. Its requests ran
#: synchronously, but the provider may still be processing them (OpenAI does,
#: while ``cancelling``), billing them a second time. The record is kept —
#: never polled as open, never collected into the store, so a late result can
#: never replace a response the job already served — until
#: :func:`reconcile_settling` finds the batch ended: it records what the batch
#: billed (``late_billed``: requests and ``cost_usd``), cleans it up at the
#: provider and marks it ``dropped``. A job run, ``dgml batch cancel``,
#: ``delete`` and ``prune`` reconcile; ``dgml batch status`` reports the
#: outcome read-only. ``dgml batch prune`` keeps a job with one.


def mark_dropped(record: dict[str, Any], reason: str) -> None:
    """Mark a canceled provider batch's record ``dropped``, its provider-side
    cleanup owed (:attr:`CleanupState.PENDING`)."""
    record["state"] = RecordState.DROPPED.value
    record["dropped_reason"] = reason
    record["cleanup"] = CleanupState.PENDING.value


def owed_cleanups(manifest: Manifest) -> list[dict[str, Any]]:
    """The dropped records whose provider-side cleanup is still owed."""
    return [
        r
        for r in manifest.provider_batches
        if r.get("state") == RecordState.DROPPED and r.get("cleanup") == CleanupState.PENDING
    ]


def retry_cleanup(
    workspace: Workspace, record: dict[str, Any], *, backend: BatchBackend | None = None
) -> tuple[CleanupState, str | None]:
    """Try a dropped batch's owed cleanup once: poll it and, once its cancel
    has settled (ended/canceled), delete it at the provider. Returns the
    record's cleanup state after the attempt and, when the attempt failed, a
    one-line error: ``(DONE, None)`` (recorded in *record*), ``(PENDING, None)``
    (still canceling: retried later), or ``(PENDING, error)`` (also retried
    later). Never raises."""
    job = BatchJob.from_json(record["job"])
    try:
        backend = backend or record_backend(workspace, record)
        if not backend.poll(job).done:
            return CleanupState.PENDING, None
        cleanup = getattr(backend, "cleanup", None)
        if cleanup is not None:
            cleanup(job)
    except BatchNotFound:
        pass  # already gone at the provider: nothing left to clean
    except Exception as exc:
        return CleanupState.PENDING, f"cleanup failed: {short_error_message(exc)}"
    record["cleanup"] = CleanupState.DONE.value
    return CleanupState.DONE, None


def mark_settling(record: dict[str, Any], waited_s: float, requests: int) -> None:
    """Mark a batch canceled at the deadline whose cancel had not settled
    after *waited_s* :attr:`RecordState.SETTLING`; *requests* of it ran
    synchronously and may be billed twice."""
    record["state"] = RecordState.SETTLING
    record["settling_reason"] = (
        f"batch deadline passed; canceled, cancel not settled after {waited_s:.0f}s"
    )
    record["possibly_double_billed"] = requests


def settling_records(manifest: Manifest) -> list[dict[str, Any]]:
    """The records still waiting for a canceled batch to settle."""
    return [r for r in manifest.provider_batches if r.get("state") == RecordState.SETTLING]


#: Why a record whose batch the provider no longer knows was closed out.
GONE_REASON = "batch no longer exists at the provider (404)"


def key_fingerprint(backend: Any) -> str | None:
    """A short, non-secret fingerprint of the API key *backend* sends (its
    optional ``credential_fingerprint``), or ``None`` when it cannot tell."""
    fingerprint = getattr(backend, "credential_fingerprint", None)
    if fingerprint is None:
        return None
    try:
        value = fingerprint()
    except Exception:
        return None
    return str(value) if value else None


def key_mismatch(record: Mapping[str, Any], backend: Any) -> str | None:
    """Why a 404 for *record*'s batch does not show it is gone, or ``None``.

    A provider answers 404 for a batch another account created, too. So a
    record that knows which key created its batch is closed out as gone
    (:func:`resolve_gone`) only when *backend* sends that same key; under
    another key the batch may still exist and be billing, and the caller
    must neither resubmit its requests nor drop it."""
    recorded = record.get("key_fingerprint")
    if not recorded:
        return None
    current = key_fingerprint(backend)
    if current == recorded:
        return None
    in_use = f"key {current}…" if current else "no key"
    return (
        f"batch {_record_id(record)} was not found with the API key in use ({in_use}), "
        f"but key {recorded}… created it: it may still exist, and be billing, under that "
        "key's account. Run again with the key that created it"
    )


def resolve_gone(store: BatchJobStore, record: dict[str, Any]) -> RecordState:
    """Close out an open *record* whose provider batch is gone
    (:class:`~dgml_core.batch.types.BatchNotFound`: deleted, or never
    existed), which is treated as ended. When every request of it has a stored
    response, it was collected before the batch went away: the record becomes
    :attr:`RecordState.COLLECTED`. Otherwise it is :attr:`RecordState.DROPPED` with
    :data:`GONE_REASON` and no cleanup owed: its requests without a stored
    response are made again, as new requests, by the next run that asks for
    them. Returns the record's new state; the caller persists it."""
    keys = record.get("keys") or {}
    if keys and all(store.has_response(str(k)) for k in keys.values()):
        state = RecordState.COLLECTED
        record["state"] = str(state)
    else:
        state = RecordState.DROPPED
        mark_dropped(record, GONE_REASON)
        record["cleanup"] = CleanupState.DONE.value
    record["gone"] = True
    return state


def _late_billed(
    backend: BatchBackend, job: BatchJob, collected: Iterable[str] = ()
) -> dict[str, Any]:
    """What an ended, canceled batch billed late: every successful result it
    returned (``requests``) and their summed batch-priced cost (``cost_usd``,
    ``None`` when any result had no price). The responses are counted, never
    stored or served. *collected* lists the provider custom ids whose results
    a run already stored (a collection that failed part-way): those are in the
    run's own cost, so they are not counted again."""
    skip = set(collected)
    requests = unpriced = 0
    cost = 0.0
    for custom_id, outcome in backend.results(job):
        if custom_id in skip:
            continue
        if isinstance(outcome, BatchItemError) or not _has_choices(outcome):
            continue
        requests += 1
        hidden = getattr(outcome, "_hidden_params", None)
        price = hidden.get("response_cost") if isinstance(hidden, dict) else None
        if isinstance(price, int | float) and not isinstance(price, bool):
            cost += float(price)
        else:
            unpriced += 1
    return {"requests": requests, "cost_usd": None if unpriced else round(cost, 6)}


def reconcile_settling(
    workspace: Workspace,
    record: dict[str, Any],
    *,
    backend: BatchBackend | None = None,
    preview: bool = False,
) -> tuple[RecordState, str | None]:
    """Try once to close out a :attr:`RecordState.SETTLING` record: poll its batch
    and, once the cancel has settled, record what it billed in
    ``record["late_billed"]`` and mark it ``dropped`` — then, unless *preview*,
    delete it at the provider (``record["cleanup"]`` says how that went; a
    failed delete stays owed like any dropped batch's). Its results are never
    stored: the requests were already served synchronously.

    Returns the record's state after the attempt and, when the attempt
    failed, a one-line error: ``(DROPPED, None)`` once settled (recorded in
    *record*), ``(SETTLING, None)`` (still canceling: retried later), or
    ``(SETTLING, error)`` (also retried later). Never raises. ``dgml batch
    status`` passes ``preview=True``: it only polls (one cheap status call; it
    never downloads results), returns ``(DROPPED, None)`` once the batch has
    ended, and changes nothing, so a later writer records the late cost."""
    job = BatchJob.from_json(record["job"])
    try:
        backend = backend or record_backend(workspace, record)
        if not backend.poll(job).done:
            return RecordState.SETTLING, None
        if preview:
            return RecordState.DROPPED, None
        late = _late_billed(backend, job, record.get("collected") or ())
    except BatchNotFound:
        if mismatch := key_mismatch(record, backend):
            # Not shown gone: under another key the batch may still be
            # running, and billing. It stays settling, retried later.
            return RecordState.SETTLING, mismatch
        # The provider no longer knows the batch: it has ended, and what it
        # billed late can no longer be read. Nothing is left to clean up.
        record["settled_at"] = now_iso()
        mark_dropped(record, f"batch deadline passed; canceled, then {GONE_REASON}")
        record["cleanup"] = CleanupState.DONE
        return RecordState.DROPPED, None
    except Exception as exc:
        return RecordState.SETTLING, f"late collection failed: {short_error_message(exc)}"
    record["late_billed"] = late
    record["settled_at"] = now_iso()
    mark_dropped(record, "batch deadline passed; canceled, settled after its requests ran")
    delete = getattr(backend, "cleanup", None)
    try:
        if delete is not None:
            delete(job)
    except Exception as exc:
        logger.info(
            "batch %s: cleanup after its late settle failed (%s); retried later",
            job.job_id,
            short_error_message(exc),
        )
    else:
        record["cleanup"] = CleanupState.DONE
    if late["requests"]:
        logger.warning(
            "batch deadline: canceled %s batch %s settled late and billed %d result(s) "
            "(%s) for requests that had already run synchronously",
            job.provider,
            job.job_id,
            late["requests"],
            "unpriced" if late["cost_usd"] is None else f"${late['cost_usd']:.6f}",
        )
    return RecordState.DROPPED, None


def late_billed_summary(manifest: Manifest) -> dict[str, Any] | None:
    """The job-level late-billing totals a ``batch.deadline`` block reports:
    ``settling_batches`` (records still waiting to settle), ``late_billed``
    (results canceled batches billed after their requests ran synchronously)
    and ``late_billed_usd`` (their cost; ``None`` when any was unpriced) —
    or ``None`` when the job never had an unsettled cancel."""
    settling = settling_records(manifest)
    late = [r["late_billed"] for r in manifest.provider_batches if r.get("late_billed")]
    if not settling and not late:
        return None
    costs = [entry.get("cost_usd") for entry in late]
    return {
        "settling_batches": len(settling),
        "late_billed": sum(int(entry.get("requests", 0)) for entry in late),
        "late_billed_usd": (
            None if any(c is None for c in costs) else round(sum(float(c) for c in costs), 6)
        ),
    }


#: kwargs that are not part of a request's meaning (credentials, transport).
_NON_SEMANTIC_KWARGS = frozenset(
    {"api_key", "timeout", "client", "logger_fn", llm.STREAM_DEADLINE_KWARG}
)
#: Header names that carry credentials, dropped from any header mapping.
_CREDENTIAL_HEADERS = frozenset({"authorization", "x-api-key", "api-key", "x-goog-api-key"})
#: The only hidden response fields a stored response keeps: the cost the
#: backend priced and which path served it. Everything else (provider
#: headers, request ids) is dropped so nothing sensitive reaches the store.
_KEPT_HIDDEN = ("response_cost", TIER_MARKER)
_STORE_FORMAT = 1


# ---- digest ------------------------------------------------------------------


def _canonical(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _canonical(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_canonical(v) for v in value]
    if isinstance(value, set | frozenset):
        return sorted(_canonical(v) for v in value)
    if isinstance(value, bytes):
        return {"__bytes_sha256__": hashlib.sha256(value).hexdigest()}
    if value is None or isinstance(value, str | int | float | bool):
        return value
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return _canonical(dump())
    raise TypeError(f"cannot digest a {type(value).__name__} in request kwargs")


def request_digest(kwargs: Mapping[str, Any]) -> str:
    """SHA-256 of *kwargs* as canonical JSON, without its non-semantic parts.

    See the module docstring for the rule. Deterministic across processes.
    """
    semantic: dict[str, Any] = {}
    for name, value in kwargs.items():
        if name in _NON_SEMANTIC_KWARGS:
            continue
        if name in ("extra_headers", "headers") and isinstance(value, Mapping):
            value = {h: v for h, v in value.items() if str(h).lower() not in _CREDENTIAL_HEADERS}
        semantic[name] = value
    text = json.dumps(
        _canonical(semantic), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---- response codec ----------------------------------------------------------


def dump_response(response: Any) -> bytes | None:
    """Serialize a litellm ``ModelResponse`` losslessly for the store.

    Returns ``None`` for anything that is not a ``ModelResponse`` (a test
    double, say): such a response is simply not stored, and a replay makes the
    request again — recording is best-effort, never a failure."""
    from litellm import ModelResponse

    if not isinstance(response, ModelResponse):
        return None
    hidden_src = getattr(response, "_hidden_params", None) or {}
    hidden = {k: hidden_src[k] for k in _KEPT_HIDDEN if k in hidden_src}
    try:
        return json.dumps(
            {"format": _STORE_FORMAT, "response": response.model_dump(), "hidden": hidden},
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    except (TypeError, ValueError):
        return None


def load_response(data: bytes) -> Any:
    """The ``ModelResponse`` :func:`dump_response` stored."""
    from litellm import ModelResponse

    doc = json.loads(data)
    response = ModelResponse(**doc["response"])
    response._hidden_params.update(doc.get("hidden") or {})
    return response


# ---- credentials -------------------------------------------------------------
#
# A provider record needs a credential again when `dgml batch status` /
# `cancel` / `delete`, or a run settling its records, talks to the provider
# outside the run that submitted it. The key itself is never stored: a record
# keeps a *reference* — which config section and model the key belongs to and,
# when it came from an environment variable, that variable's NAME — and the
# key is re-resolved through the same loaders the command uses.


def credential_ref(section: str, field_name: str, env: str | None) -> dict[str, str | None]:
    """A non-secret pointer to where a model's API key comes from."""
    return {"section": section, "field": field_name, "env": env}


def resolve_credential(workspace: Workspace, ref: Mapping[str, Any] | None) -> str | None:
    """The API key *ref* points at, or ``None`` (the provider's own default
    environment variable then applies, as it would for the command). Raises
    when the config the key lives in no longer loads."""
    if not ref:
        return None
    env = ref.get("env")
    if env:
        value = os.environ.get(str(env))
        if value:
            return value
    section, field_name = ref.get("section"), ref.get("field")
    # A config that no longer loads raises: swallowing it would fall back to
    # the provider's default key, silently, possibly another account's.
    if section == "grounded":
        from dgml_core.grounded import load_grounded_config

        # Only the keys are read, so a broken [extractors.<name>] does not block them.
        grounded = load_grounded_config(workspace, extractors=False)
        return grounded.schema_api_key if field_name == "schema" else grounded.values_api_key
    if section == "classification":
        from dgml_core.classification import load_classification_config

        return load_classification_config(workspace).api_key
    if section == "generation":
        from dgml_core.generation.config import load_generation_config

        gen = load_generation_config(workspace)
        return gen.label_api_key if field_name == "label" else gen.api_key
    if section == "style":
        from dgml_core.style_config import load_style_config

        style = load_style_config(workspace)
        return style.api_key if style is not None else None
    return None


def record_backend(workspace: Workspace, record: Mapping[str, Any]) -> BatchBackend:
    """A backend able to poll/collect/cancel *record*, with its credential."""
    from dgml_core.batch.registry import resolve_backend

    return resolve_backend(
        str(record["model"]),
        api_key=resolve_credential(workspace, record.get("credential")),
        api_base=record.get("api_base"),
    )


# ---- the store ---------------------------------------------------------------

#: How long a job lease lives without renewal. A running command renews it
#: every :data:`LEASE_HEARTBEAT_S`, so only a dead process lets it lapse.
LEASE_TTL_S = 600.0
LEASE_HEARTBEAT_S = 60.0


def new_job_id() -> str:
    """A fresh, path-safe job id: ``bj_<12 hex>``."""
    return f"bj_{secrets.token_hex(6)}"


@dataclass
class Manifest:
    """``batches/<job_id>/job.json``."""

    job_id: str
    command: str
    argv: list[str]
    created_at: str
    updated_at: str
    #: A :class:`JobStatus`, or — for a stored value this version doesn't know
    #: (a newer dgml's status, or a non-string) — the raw value as loaded.
    status: JobStatus | object = JobStatus.PENDING
    error: str | None = None
    runs: int = 0
    cwd: str | None = None
    provider_batches: list[dict[str, Any]] = field(default_factory=list)
    billed: list[str] = field(default_factory=list)
    inputs: dict[str, bool] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)
    #: executor key → run number → that run's WaveStats (job-wide totals).
    run_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Whether the command records usage rows (the CLI's ``--debug``). Rows
    #: the job writes itself, for responses no run used, follow it.
    record_usage: bool = True
    #: The job's batch deadline, when it has one: ``{"at": ISO UTC,
    #: "seconds": the duration it was set from, "runs": run number → that
    #: run's deadline counters}`` (see the module docstring).
    deadline: dict[str, Any] | None = None

    def to_json(self) -> dict[str, Any]:
        out = {
            "job_id": self.job_id,
            "command": self.command,
            "argv": list(self.argv),
            "cwd": self.cwd,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "status": _status_json(self.status),
            "error": self.error,
            "runs": self.runs,
            "provider_batches": self.provider_batches,
            "billed": sorted(self.billed),
            "inputs": dict(self.inputs),
            "state": self.state,
            "run_stats": self.run_stats,
            "record_usage": self.record_usage,
        }
        if self.deadline is not None:
            out["deadline"] = self.deadline
        return out

    @classmethod
    def from_json(cls, doc: Mapping[str, Any]) -> Manifest:
        return cls(
            job_id=str(doc["job_id"]),
            command=str(doc["command"]),
            argv=[str(a) for a in doc.get("argv", [])],
            cwd=doc.get("cwd"),
            created_at=str(doc["created_at"]),
            updated_at=str(doc.get("updated_at", doc["created_at"])),
            status=_job_status(doc.get("status", JobStatus.PENDING)),
            error=doc.get("error"),
            runs=int(doc.get("runs", 0)),
            provider_batches=list(doc.get("provider_batches", [])),
            billed=list(doc.get("billed", [])),
            inputs=dict(doc.get("inputs", {})),
            state=dict(doc.get("state", {})),
            run_stats=dict(doc.get("run_stats", {})),
            record_usage=bool(doc.get("record_usage", True)),
            deadline=dict(doc["deadline"]) if doc.get("deadline") else None,
        )

    def deadline_at(self) -> float | None:
        """The job's deadline as UTC epoch seconds, or ``None``."""
        if not self.deadline or not self.deadline.get("at"):
            return None
        try:
            return parse_utc(str(self.deadline["at"]))
        except ValueError:
            return None

    def open_records(self) -> list[dict[str, Any]]:
        return [r for r in self.provider_batches if r.get("state") == RecordState.OPEN]

    def requests_in_flight(self) -> int:
        return sum(len(r.get("keys", {})) for r in self.open_records())

    def uncertain_records(self) -> list[dict[str, Any]]:
        """Batch creates whose outcome is unknown and nobody has acknowledged
        yet (``dgml batch cancel`` does): the job must not run again while
        any exist, or it would submit their requests a second time."""
        return [r for r in self.provider_batches if r.get("state") == RecordState.UNCERTAIN]


def uncertain_refusal(job_id: str, records: list[dict[str, Any]]) -> BatchJobInvalid:
    """Why a job with unacknowledged uncertain creates will not run again,
    and how to proceed."""
    requests = sum(len(r.get("keys", {})) for r in records)
    providers = sorted({str(r["job"].get("provider")) for r in records})
    return BatchJobInvalid(
        f"batch job '{job_id}' has {len(records)} batch create(s) of {requests} request(s) "
        f"on {', '.join(providers)} whose outcome is unknown: the provider may have "
        "created those batches and be billing them, and running the job again would "
        "submit the same requests a second time. Check the provider's batch console and "
        f"cancel any such batch there, then run `dgml batch cancel {job_id}` to "
        "acknowledge them; a resume after that submits those requests again"
    )


def _record_id(record: Mapping[str, Any]) -> str:
    return str(record["job"]["job_id"])


def merge_manifests(ours: Manifest, stored: Manifest) -> Manifest:
    """*ours* with anything *stored* has that *ours* lacks.

    A provider record is never dropped: records merge by provider batch id
    (ours wins where both have one). Billed keys are unioned, as are rewound
    inputs and command state (ours wins on a conflicting key)."""
    mine = {_record_id(r) for r in ours.provider_batches}
    ours.provider_batches = ours.provider_batches + [
        r for r in stored.provider_batches if _record_id(r) not in mine
    ]
    ours.billed = sorted(set(ours.billed) | set(stored.billed))
    ours.inputs = {**stored.inputs, **ours.inputs}
    ours.state = {**stored.state, **ours.state}
    ours.runs = max(ours.runs, stored.runs)
    for key, runs in stored.run_stats.items():
        ours.run_stats[key] = {**runs, **ours.run_stats.get(key, {})}
    if stored.deadline is not None:
        if ours.deadline is None:
            ours.deadline = dict(stored.deadline)
        else:
            runs = {**(stored.deadline.get("runs") or {}), **(ours.deadline.get("runs") or {})}
            ours.deadline = {**stored.deadline, **ours.deadline, "runs": runs}
    return ours


class BatchJobStore:
    """A job's persisted state in a workspace."""

    def __init__(self, workspace: Workspace, job_id: str) -> None:
        self.workspace = workspace
        self.job_id = job_id

    # manifest
    def exists(self) -> bool:
        return self.workspace.blobs.blob_exists(layout.batch_job_manifest_key(self.job_id))

    def load(self) -> Manifest:
        key = layout.batch_job_manifest_key(self.job_id)
        if not self.workspace.blobs.blob_exists(key):
            raise BatchJobNotFound(f"no batch job '{self.job_id}' in this workspace")
        return Manifest.from_json(json.loads(self.workspace.blobs.get_blob(key)))

    def save(self, manifest: Manifest, *, merge: bool = True, touch: bool = True) -> None:
        """Write *manifest*, first merging in whatever another writer stored
        (see :func:`merge_manifests`) unless *merge* is off — only a deliberate
        trim (retention) writes a manifest that drops stored content. *touch*
        off keeps ``updated_at``: housekeeping (``prune``'s retries) must not
        make an old job look new to the next prune's age check."""
        if merge and self.exists():
            try:
                merge_manifests(manifest, self.load())
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                pass  # an unreadable stored manifest is simply replaced
        if touch:
            manifest.updated_at = now_iso()
        self.workspace.blobs.put_blob(
            layout.batch_job_manifest_key(self.job_id),
            json.dumps(manifest.to_json(), indent=2, ensure_ascii=False).encode("utf-8"),
        )

    # lease
    def _read_lease(self) -> dict[str, Any] | None:
        key = layout.batch_job_lease_key(self.job_id)
        if not self.workspace.blobs.blob_exists(key):
            return None
        try:
            lease = json.loads(self.workspace.blobs.get_blob(key))
        except (json.JSONDecodeError, FileNotFoundError):
            return None
        return lease if isinstance(lease, dict) else None

    def acquire_lease(self, owner: str, *, ttl_s: float = LEASE_TTL_S) -> None:
        """Take the job's lease for *owner*, or raise :class:`BatchJobBusy`.

        The blob stores offer no create-if-absent, so this is write-then-verify:
        a live lease held by someone else refuses; otherwise the lease is
        written and read back, and losing a simultaneous race also refuses."""
        now = time.time()
        held = self._read_lease()
        if held and held.get("owner") != owner and float(held.get("expires", 0)) > now:
            raise BatchJobBusy(
                f"batch job '{self.job_id}' is in use by another process "
                f"(lease held until {_utc(float(held['expires']))}); retry later, or run "
                f"`dgml batch unlock {self.job_id}` if that process is gone"
            )
        self._write_lease(owner, ttl_s)
        confirmed = self._read_lease()
        if not confirmed or confirmed.get("owner") != owner:
            raise BatchJobBusy(f"batch job '{self.job_id}' was just taken by another process")

    def _write_lease(self, owner: str, ttl_s: float) -> None:
        self.workspace.blobs.put_blob(
            layout.batch_job_lease_key(self.job_id),
            json.dumps({"owner": owner, "expires": time.time() + ttl_s}).encode("utf-8"),
        )

    def renew_lease(self, owner: str, *, ttl_s: float = LEASE_TTL_S) -> bool:
        """Extend *owner*'s lease; whether *owner* still held it.

        A lease that is gone (``dgml batch unlock`` broke it) or held by
        someone else is NOT taken back: the operator or another runner has the
        job now, and *owner* must stop (:meth:`JobSession.check_lease`).

        Write-then-verify, as :meth:`acquire_lease`: the lease is read (no
        write unless it names *owner*), written, and read back — a renewal
        that finds someone else's lease after its write reports the lease
        lost, and leaves that lease alone.

        Residual race (the blob stores have no compare-and-swap): an unlock or
        a takeover landing between the first read and the write is
        overwritten, reviving *owner*'s lease. The window is one blob
        round-trip per heartbeat; the other party then finds the lease not
        theirs at its own next check (an ``acquire_lease`` read-back or
        :meth:`JobSession.check_lease`), so at most one runner still passes
        the check before a submission."""
        if not self.owns_lease(owner):
            return False
        self._write_lease(owner, ttl_s)
        return self.owns_lease(owner)

    def owns_lease(self, owner: str) -> bool:
        """Whether the lease file names *owner* (expired or not: an expired
        lease nobody else took is still this owner's to renew)."""
        held = self._read_lease()
        return held is not None and held.get("owner") == owner

    def release_lease(self, owner: str) -> None:
        held = self._read_lease()
        if held is not None and held.get("owner") == owner:
            self.workspace.blobs.delete_blob(layout.batch_job_lease_key(self.job_id))

    def break_lease(self) -> bool:
        """Remove the lease whoever holds it (``dgml batch unlock``)."""
        existed = self._read_lease() is not None
        self.workspace.blobs.delete_blob(layout.batch_job_lease_key(self.job_id))
        return existed

    def lease_info(self) -> dict[str, Any] | None:
        """The job's lease as a user sees it, read-only: ``None`` when there is
        no lease file, else ``{"held_by", "expires_at", "stale"}`` — ``stale``
        when it has expired (the holder died; ``batch unlock`` or wait)."""
        held = self._read_lease()
        if held is None:
            return None
        expires = float(held.get("expires", 0))
        return {
            "held_by": held.get("owner"),
            "expires_at": _utc(expires),
            "stale": expires <= time.time(),
        }

    def lease_holder(self) -> dict[str, Any] | None:
        held = self._read_lease()
        if held and float(held.get("expires", 0)) > time.time():
            return held
        return None

    # responses
    def has_response(self, key: str) -> bool:
        return self.workspace.blobs.blob_exists(layout.batch_response_key(self.job_id, key))

    def get_response(self, key: str) -> Any | None:
        rkey = layout.batch_response_key(self.job_id, key)
        if not self.workspace.blobs.blob_exists(rkey):
            return None
        return load_response(self.workspace.blobs.get_blob(rkey))

    def response_keys(self) -> list[str]:
        """The key of every stored response, sorted."""
        prefix = layout.batch_responses_prefix(self.job_id)
        return sorted(
            blob[len(prefix) : -len(".json")]
            for blob in self.workspace.blobs.list_blobs(prefix)
            if blob.startswith(prefix) and blob.endswith(".json")
        )

    def put_response(self, key: str, response: Any) -> bool:
        data = dump_response(response)
        if data is None:
            return False
        self.workspace.blobs.put_blob(layout.batch_response_key(self.job_id, key), data)
        return True

    # rewound inputs
    def put_input(self, name: str, data: bytes) -> None:
        self.workspace.blobs.put_blob(layout.batch_input_key(self.job_id, name), data)

    def get_input(self, name: str) -> bytes:
        return self.workspace.blobs.get_blob(layout.batch_input_key(self.job_id, name))

    # retention
    def delete(self) -> None:
        """Remove the whole job directory."""
        self.workspace.blobs.delete_blobs(layout.batch_job_prefix(self.job_id))

    def trim(self, manifest: Manifest) -> None:
        """Keep only a small summary of a completed job: drop its responses
        and rewound inputs, and the per-request bookkeeping in the manifest."""
        self.workspace.blobs.delete_blobs(layout.batch_responses_prefix(self.job_id))
        self.workspace.blobs.delete_blobs(layout.batch_inputs_prefix(self.job_id))
        # A settling record is kept whole: reconciling it later needs its
        # credential, api_base and the batch's custom ids.
        manifest.provider_batches = [
            r
            if r.get("state") == RecordState.SETTLING
            else {
                "job": {k: v for k, v in r["job"].items() if k != "custom_ids"},
                "model": r.get("model"),
                "state": r.get("state"),
                "requests": len(r.get("keys", {})) or r.get("requests", 0),
                "last_status": r.get("last_status"),
                **({"error": r["error"]} if r.get("error") else {}),
                **({"cleanup": r["cleanup"]} if r.get("cleanup") else {}),
                **({"late_billed": r["late_billed"]} if r.get("late_billed") else {}),
            }
            for r in manifest.provider_batches
        ]
        manifest.billed = []
        manifest.inputs = {}
        # Only the step a `docset run` job ended on (`completed`) outlives it.
        manifest.state = {k: v for k, v in manifest.state.items() if k == RUN_STEP_STATE}
        self.save(manifest, merge=False)


def _utc(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def list_jobs(workspace: Workspace) -> list[Manifest]:
    """Every job in *workspace*, newest first."""
    out: list[Manifest] = []
    suffix = f"/{layout.BATCH_JOB_MANIFEST}"
    for key in workspace.blobs.list_blobs(layout.batch_jobs_prefix()):
        if key.endswith(suffix) and key.count("/") == 2:
            try:
                out.append(Manifest.from_json(json.loads(workspace.blobs.get_blob(key))))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
    return sorted(out, key=lambda m: (m.created_at, m.job_id), reverse=True)


# ---- the session -------------------------------------------------------------

_ACTIVE: JobSession | None = None
_ACTIVE_LOCK = threading.Lock()


def active_session() -> JobSession | None:
    """The job session this process is running under, if any."""
    return _ACTIVE


class JobSession:
    """One run of one job. Process-global while active (see :func:`start_session`).

    ``wait`` is the run's mode: ``False`` (``--no-wait``) stops with
    :class:`~dgml_core.errors.BatchPending` as soon as a wave is still open
    after submission and one status check; ``True`` blocks as a plain
    ``--batch`` run does, recording everything so a crashed run can resume.
    ``silent`` marks a job a plain blocking ``--batch`` run created for itself:
    it is deleted outright when the run finishes.
    """

    def __init__(
        self,
        store: BatchJobStore,
        manifest: Manifest,
        *,
        wait: bool,
        silent: bool = False,
        log: Callable[[str], None] = lambda _m: None,
    ) -> None:
        self.store = store
        self.manifest = manifest
        self.wait = wait
        self.silent = silent
        self.log = log
        self.resumed = manifest.runs > 0
        self.owner = f"{os.getpid()}-{secrets.token_hex(4)}"
        self._counts: dict[str, int] = {}
        self._served: set[str] = set()
        self._billed = set(manifest.billed)
        self._lock = threading.RLock()
        self._usage_cm: Any = None
        self._usage_held: list[Any] | None = None
        self._closed = False
        # provider batch id → the backend that submitted or is collecting it
        # this run (so settling a record uses the run's own credentials).
        self._backends: dict[str, BatchBackend] = {}
        self._executors: list[ReplayExecutor] = []
        self._orphan_stats: dict[str, WaveStats] = {}
        #: Set when the nondeterminism guard fired this run (see
        #: ReplayExecutor._supersede): the run must fail with it, its in-flight
        #: batches are kept, and from then on the session refuses every
        #: provider call (:meth:`refuse_if_halted`).
        self.nondeterministic: BatchJobNondeterministic | None = None
        #: One message per batch create this run could not confirm (see
        #: :attr:`RecordState.UNCERTAIN`): the run ends ``failed`` with them.
        self.uncertain: list[str] = []
        #: One message per wave that failed as a whole this run (see
        #: :meth:`note_stage_failure`): the run ends ``failed`` with them.
        self.stage_failures: list[str] = []
        self._heartbeat_stop = threading.Event()
        self._heartbeat: threading.Thread | None = None
        #: Set once this run finds it no longer holds the job's lease (see
        #: :meth:`check_lease`); from then on the run is fenced for good.
        self.lease_lost: BatchJobLeaseLost | None = None
        #: The job's deadline (from its manifest), shared by every executor of
        #: the run; ``None`` when the job has none. Set by :func:`start_session`.
        self.deadline: BatchDeadline | None = None

    @property
    def job_id(self) -> str:
        return self.manifest.job_id

    @property
    def state(self) -> dict[str, Any]:
        """Command-specific state persisted with the manifest (JSON values)."""
        return self.manifest.state

    # -- keys and responses --------------------------------------------------

    def next_key(self, kwargs: Mapping[str, Any]) -> str:
        digest = request_digest(kwargs)
        with self._lock:
            n = self._counts.get(digest, 0) + 1
            self._counts[digest] = n
        return f"{digest}-{n}"

    def load(self, key: str) -> Any | None:
        """The stored response for *key*, marked for accounting, or ``None``."""
        response = self.store.get_response(key)
        if response is None:
            return None
        with self._lock:
            billed = key in self._billed
            self._served.add(key)
        if billed:
            response._hidden_params[BILLED_MARKER] = True
        return response

    def save(self, key: str, response: Any, *, used: bool = True) -> bool:
        """Record a response this run received (best-effort); whether it was
        stored.

        *used* says the run is handing it to a caller, whose usage row will
        count it; a response merely collected for a later run (``used=False``)
        stays unbilled until a run actually uses it."""
        if used:
            with self._lock:
                self._served.add(key)
        try:
            return self.store.put_response(key, response)
        except Exception as exc:  # recording must never fail the run
            self.log(f"[batch-job] could not record a response ({type(exc).__name__}: {exc})")
            return False

    def refuse_if_halted(self) -> None:
        """Raise the nondeterminism guard again if it fired this run, or
        :class:`~dgml_core.errors.BatchJobLeaseLost` if the run no longer
        holds the job's lease (:meth:`check_lease`). Called before every
        provider call the session makes.

        The guard is a :class:`BaseException`, so it normally ends the command
        at once; this is the backstop for any code path still running after it
        fired (another thread's wave, a caller that caught it): once a resume
        was found to drift, nothing more may be sent to — or billed by — the
        provider in this run, batch or synchronous."""
        if self.nondeterministic is not None:
            raise self.nondeterministic
        self.check_lease()

    def _lose_lease(self, how: str) -> BatchJobLeaseLost:
        with self._lock:
            if self.lease_lost is None:
                self.lease_lost = BatchJobLeaseLost(
                    f"batch job '{self.job_id}': this run lost the job's lease ({how}), so "
                    "another process may be driving the job now; this run stopped before "
                    "submitting anything more. Everything it submitted is recorded in the "
                    f"job. Check `dgml batch status {self.job_id}`; resume it with "
                    f"`dgml batch resume {self.job_id}` once no other process holds the lease"
                )
                self.log(f"[batch-job] {self.lease_lost}")
            return self.lease_lost

    def _lease_how(self) -> str:
        try:
            held = self.store._read_lease()
        except Exception:
            held = None
        if held is None:
            return "it was broken, e.g. by `dgml batch unlock`"
        return f"it is now held by {held.get('owner')}"

    def check_lease(self) -> None:
        """Raise :class:`~dgml_core.errors.BatchJobLeaseLost` unless this run
        still holds the job's lease — once lost, always lost (see the module
        docstring). A lease that cannot be read (a store outage) is not proof
        of loss: the check passes, and the next one decides."""
        if self.lease_lost is not None:
            raise self.lease_lost
        try:
            owned = self.store.owns_lease(self.owner)
        except Exception:
            return
        if not owned:
            raise self._lose_lease(self._lease_how())

    def record_sync(self, kwargs: dict[str, Any], call: Callable[[dict[str, Any]], Any]) -> Any:
        """The :data:`dgml_core.llm._SYNC_RECORDER` seam: replay or record one
        synchronous completion (refused once the nondeterminism guard fired)."""
        key = self.next_key(kwargs)
        stored = self.load(key)
        if stored is not None:
            return stored
        self.refuse_if_halted()
        response = call(kwargs)
        self.save(key, response)
        return response

    # -- provider batches ----------------------------------------------------

    def add_record(
        self,
        job: BatchJob,
        *,
        model: str,
        api_base: str | None,
        keys: Mapping[str, str],
        credential: Mapping[str, Any] | None = None,
        backend: BatchBackend | None = None,
        stage: str | None = None,
        stats_key: str | None = None,
    ) -> dict[str, Any]:
        """Record a submitted provider batch — persisted immediately, so a run
        killed right after submitting still resumes onto it."""
        record = {
            "job": job.to_json(),
            "model": model,
            "api_base": api_base,
            "credential": dict(credential) if credential else None,
            # Which key created the batch (never the key itself): a 404 under
            # another key does not mean it is gone (see key_mismatch).
            "key_fingerprint": key_fingerprint(backend) if backend is not None else None,
            "stage": stage,
            "stats_key": stats_key,
            "keys": dict(keys),
            "state": RecordState.OPEN.value,
            "last_status": None,
        }
        with self._lock:
            self.manifest.provider_batches.append(record)
            if backend is not None:
                self._backends[job.job_id] = backend
            self._persist_new_record(record)
        return record

    def _persist_new_record(self, record: dict[str, Any]) -> None:
        """Persist a just-created provider batch. The batch exists, so its
        record is written even when this run has lost its lease (a fenced run
        would otherwise lose track of a billing batch): merged alone into the
        stored manifest, leaving everything else as the lease holder wrote it.
        The run then stops (:class:`~dgml_core.errors.BatchJobLeaseLost`)."""
        try:
            self.persist()
            return
        except BatchJobLeaseLost:
            pass
        stored = self.store.load()
        if _record_id(record) not in {_record_id(r) for r in stored.provider_batches}:
            stored.provider_batches.append(record)
        self.store.save(stored)
        raise self._lose_lease(self._lease_how())

    def add_uncertain_record(
        self,
        *,
        provider: str,
        model: str,
        api_base: str | None,
        keys: Mapping[str, str],
        message: str,
        credential: Mapping[str, Any] | None = None,
        stage: str | None = None,
        stats_key: str | None = None,
    ) -> dict[str, Any]:
        """Record a batch create whose outcome is unknown — persisted
        immediately, so ``dgml batch status`` shows it — and fail the run
        with *message* when it ends. The record carries a placeholder id (the
        provider gave none) and is never polled, settled or canceled."""
        placeholder = BatchJob(
            provider=provider,
            job_id=f"uncertain_{secrets.token_hex(6)}",
            custom_ids=tuple(keys),
        )
        record = {
            "job": placeholder.to_json(),
            "model": model,
            "api_base": api_base,
            "credential": dict(credential) if credential else None,
            "stage": stage,
            "stats_key": stats_key,
            "keys": dict(keys),
            "state": RecordState.UNCERTAIN.value,
            "last_status": None,
            "error": message,
        }
        with self._lock:
            self.manifest.provider_batches.append(record)
            self.uncertain.append(message)
            self.persist()
        return record

    def note_stage_failure(self, exc: Exception) -> None:
        """Record that a wave of this run failed as a whole.

        :func:`~dgml_core.batch.driver.run_stage` turns such a failure into a
        per-unit ``stage_error`` outcome and the commands soft-fail those units,
        so the command itself may still exit 0. Without this mark the job
        would end ``completed`` — trimmed, its received responses gone — when
        the work it failed is exactly what a resume should pick up. The run
        ends ``failed`` instead (resumable, store kept)."""
        message = f"a batch stage failed: {type(exc).__name__}: {exc}"
        with self._lock:
            if str(exc) in self.uncertain or message in self.stage_failures:
                return  # already reported as an uncertain create
            self.stage_failures.append(message)
        self.log(
            f"[batch-job] job {self.job_id}: {message}; the job will end failed — "
            f"continue it with `dgml batch resume {self.job_id}`"
        )

    def attach_backend(self, record: Mapping[str, Any], backend: BatchBackend) -> None:
        with self._lock:
            self._backends[_record_id(record)] = backend

    def open_records(self, provider: str) -> list[dict[str, Any]]:
        with self._lock:
            return [r for r in self.manifest.open_records() if r["job"].get("provider") == provider]

    def register_executor(self, executor: ReplayExecutor) -> str:
        """Key an executor by its creation order and model — the same across
        a job's runs, because each run builds its executors in the same
        order — so its per-run stats can be summed job-wide."""
        with self._lock:
            self._executors.append(executor)
            return f"e{len(self._executors)}:{executor.model}"

    def _stats_for(self, record: Mapping[str, Any]) -> WaveStats:
        """The stats a response collected for *record* counts toward: its
        executor's, when that executor exists in this run, else a stand-in
        recorded under the same key (so job-wide totals still include it)."""
        key = str(record.get("stats_key") or "")
        for executor in self._executors:
            if executor.stats_key == key:
                return executor.stats
        return self._orphan_stats.setdefault(key, WaveStats())

    def prior_run_stats(self, key: str) -> list[dict[str, Any]]:
        current = str(self.manifest.runs)
        runs = self.manifest.run_stats.get(key, {})
        return [stats for run, stats in sorted(runs.items()) if run != current]

    def persist(self) -> None:
        """Write the manifest — only while this run holds the job's lease
        (:class:`~dgml_core.errors.BatchJobLeaseLost` otherwise)."""
        with self._lock:
            self.check_lease()
            for executor in self._executors:
                self.manifest.run_stats.setdefault(executor.stats_key, {})[
                    str(self.manifest.runs)
                ] = executor.stats.run_json()
            for key, orphan in self._orphan_stats.items():
                if key:
                    self.manifest.run_stats.setdefault(key, {})[str(self.manifest.runs)] = (
                        orphan.run_json()
                    )
            self.manifest.billed = sorted(self._billed)
            if self.deadline is not None and self.manifest.deadline is not None:
                runs = self.manifest.deadline.setdefault("runs", {})
                runs[str(self.manifest.runs)] = self.deadline.counters()
            self.store.save(self.manifest)
            self._billed |= set(self.manifest.billed)

    # -- rewound inputs ------------------------------------------------------
    #
    # Neither method persists the manifest: a command records every input it
    # rewinds, then calls :meth:`persist` once.

    def rewind_input(self, name: str, read: Callable[[], bytes | None]) -> bytes | None:
        """The content input *name* had when the job started.

        On the job's first run, *read* gives the current content (``None`` when
        absent) and it is recorded; on every later run the recorded content is
        returned, so the caller can restore it before reading its inputs.
        :meth:`recorded_input` and :meth:`record_input` are its two halves, for
        a caller that reads many inputs in one call."""
        with self._lock:
            if name not in self.manifest.inputs:
                data = read()
                self._record_input(name, data)
                return data
            if not self.manifest.inputs[name]:
                return None
        return self.store.get_input(name)

    def recorded_input(self, name: str) -> bytes | None:
        """The content recorded for input *name*, or ``None`` when none was
        recorded (never recorded, or recorded as absent)."""
        with self._lock:
            if not self.manifest.inputs.get(name):
                return None
        return self.store.get_input(name)

    def record_input(self, name: str, data: bytes | None) -> None:
        """Record input *name* as *data* (``None``: absent), so every later run
        reads it back through :meth:`recorded_input`."""
        with self._lock:
            self._record_input(name, data)

    def _record_input(self, name: str, data: bytes | None) -> None:
        self.manifest.inputs[name] = data is not None
        if data is not None:
            self.store.put_input(name, data)

    def rewind_presence(self, name: str, present_now: bool) -> bool:
        """Whether a file the command can only *add* (never change) existed
        when the job started: recorded on the first run, returned after."""
        slot = f"presence:{name}"
        with self._lock:
            if slot not in self.manifest.inputs:
                self.manifest.inputs[slot] = present_now
                return present_now
            return bool(self.manifest.inputs[slot])

    # -- lifecycle -----------------------------------------------------------

    def _activate(self) -> None:
        self._usage_cm = buffered_usage()
        self._usage_held = self._usage_cm.__enter__()
        llm._SYNC_RECORDER = self.record_sync
        self._heartbeat = threading.Thread(
            target=self._beat, name=f"dgml-batch-lease-{self.job_id}", daemon=True
        )
        self._heartbeat.start()

    def _beat(self) -> None:
        while not self._heartbeat_stop.wait(LEASE_HEARTBEAT_S):
            try:
                owned = self.store.renew_lease(self.owner)
            except Exception:
                continue  # a missed renewal only shortens the lease
            if not owned:
                # Fence the run; its next submission or write raises.
                self._lose_lease(self._lease_how())
                return

    def _settle_open_records(self) -> list[str]:
        """Leave no provider batch open when a run ends (other than by pausing).

        Each open record is polled once and collected if it has ended (its
        responses stored for a later run); otherwise, or when polling fails,
        it is canceled so it stops billing. Returns a message per record that
        had to be canceled or could not be settled — a non-empty list means
        the run did not finish its work, and the job ends ``failed``
        (resumable: a resume resubmits canceled requests).

        A collected record is persisted before its batch is deleted at the
        provider, so a record never stays ``open`` for a batch that no longer
        exists. A batch the provider no longer knows (:class:`BatchNotFound`)
        is closed out by :func:`resolve_gone`; one dropped that way is a
        problem like a canceled one (its requests run again next time)."""
        problems: list[str] = []
        for record in list(self.manifest.open_records()):
            batch_id = _record_id(record)
            job = BatchJob.from_json(record["job"])
            try:
                backend = self._backends.get(batch_id) or record_backend(
                    self.store.workspace, record
                )
            except Exception as exc:
                problems.append(f"{batch_id}: no backend to settle it ({exc})")
                continue
            try:
                status = backend.poll(job)
                if status.done:
                    stored_all = True
                    for provider_cid, outcome in backend.results(job):
                        key = record["keys"].get(provider_cid)
                        if key and not isinstance(outcome, BatchItemError):
                            if _has_choices(outcome):
                                _mark_tier(outcome, PricingTier.BATCH)
                                # Billed, and a resume only replays it (never
                                # counted): count it here, as `batch cancel`
                                # does (:func:`_collect_if_ended`).
                                stats = self._stats_for(record)
                                stats.batch_ok += 1
                                stats.add_cost(outcome, PricingTier.BATCH)
                                stored_all &= self.save(key, outcome, used=False)
                    record["state"] = RecordState.COLLECTED.value
                    if stored_all:
                        # Durable first: the batch is deleted only once the
                        # manifest says it was collected.
                        self.persist()
                        cleanup_batch(backend, job, self.log)
                    continue
                reason = "still running when the run ended"
            except BatchNotFound:
                if mismatch := key_mismatch(record, backend):
                    problems.append(mismatch)  # kept open: it may still be billing
                elif self._gone(record) == RecordState.DROPPED:
                    problems.append(f"{batch_id}: {GONE_REASON}; its requests run again")
                continue
            except Exception as exc:
                reason = f"could not be polled ({type(exc).__name__}: {exc})"
            try:
                backend.cancel(job)
            except BatchNotFound:
                if mismatch := key_mismatch(record, backend):
                    problems.append(mismatch)  # kept open: it may still be billing
                elif self._gone(record) == RecordState.DROPPED:
                    problems.append(f"{batch_id}: {GONE_REASON}; its requests run again")
                continue
            except Exception as exc:
                problems.append(f"{batch_id}: {reason}; cancel failed ({exc})")
                continue
            mark_dropped(record, reason)
            problems.append(f"{batch_id}: {reason}; canceled")
        return problems

    def _unused_rows(self) -> list[tuple[Workspace, UsageEvent]]:
        """:func:`unbilled_rows` for every stored response no run of the job
        ever billed — a superseded batch's results, a request the job stopped
        asking for, a batch collected only as the run ended — each then marked
        billed. The caller persists the billed keys, then writes the rows."""
        with self._lock:
            skip = self._billed | self._served
        rows, keys = unbilled_rows(self.store, self.manifest, skip=skip)
        with self._lock:
            self._billed |= keys
        return rows

    def _gone(self, record: dict[str, Any]) -> RecordState:
        """:func:`resolve_gone` for one of this run's records, logged."""
        with self._lock:
            state = resolve_gone(self.store, record)
        self.log(f"[batch-job] {_record_id(record)}: {GONE_REASON}; recorded as {state}")
        return state

    def _reconcile_settling(self) -> None:
        """One :func:`reconcile_settling` attempt per settling record — with
        the backend this run used for it, or for its model (an earlier run's
        record), when it has one. Never raises."""
        for record in settling_records(self.manifest):
            batch_id = _record_id(record)
            backend = self._backends.get(batch_id) or next(
                (
                    e.backend
                    for e in self._executors
                    if e.model == record.get("model")
                    and e.backend.provider == record["job"].get("provider")
                ),
                None,
            )
            state, error = reconcile_settling(self.store.workspace, record, backend=backend)
            if state == RecordState.DROPPED:
                late = record.get("late_billed") or {}
                self.log(
                    f"[batch-job] {batch_id}: canceled batch settled; "
                    f"{late.get('requests', 0)} late result(s) billed, not used"
                )
            elif error is not None:
                self.log(f"[batch-job] {batch_id}: {error} (retried later)")

    def close(self, exc: BaseException | None, *, ok: bool = True) -> None:
        """End the run. Pending → rows dropped, nothing billed; anything else →
        every response this run used recorded as billed (persisted) and only
        then its rows written, open provider batches settled, then retention
        applied (see the module docstring). A run fenced before the billed keys
        are persisted writes no row."""
        global _ACTIVE
        if self._closed:
            return
        self._closed = True
        released = False
        try:
            if self.lease_lost is None:
                try:
                    self.check_lease()
                except BatchJobLeaseLost:
                    pass
            if self.lease_lost is not None:
                # Fenced: the job belongs to the lease's holder now. Settle
                # nothing (its open batches are the holder's to collect),
                # write no status, bill nothing — the rows are dropped as a
                # pause drops them, and the responses stay unbilled in the
                # store for the holder's run — and leave the holder's lease.
                released = True
                return
            if isinstance(exc, BatchPending):
                self.manifest.status = JobStatus.PENDING
                self.manifest.error = None
                self.persist()
                return
            # Billing is durable before any row is written, and nothing after
            # it can lose it: the billed keys are persisted first (a fenced
            # run's persist refuses, so it writes no row and bills nothing),
            # then the rows they stand for are written — before any settling
            # or cleanup network call, during which the lease could go.
            with self._lock:
                self._billed |= self._served
            self.persist()
            if self._usage_held is not None:
                flush_usage(self._usage_held)
            # An interrupt (Ctrl-C, SystemExit) is the crash case: records stay
            # open so a resume collects them. Every other end settles them.
            interrupted = exc is not None and not isinstance(exc, Exception)
            if self.nondeterministic is not None:
                # Keep the in-flight batches: they are what the guard protected.
                exc = self.nondeterministic
                problems = []
            else:
                problems = [] if interrupted else self._settle_open_records()
            if not interrupted:
                # Deadline cancels that had not settled (this run's or
                # earlier): record what each billed once it has ended.
                self._reconcile_settling()
                # Canceled batches (this run's or earlier) still owed a
                # provider-side cleanup: one attempt each, never a failure.
                for record in owed_cleanups(self.manifest):
                    _, error = retry_cleanup(
                        self.store.workspace, record, backend=self._backends.get(_record_id(record))
                    )
                    if error is not None:
                        self.log(f"[batch-job] {_record_id(record)}: {error} (retried later)")
            problems = [*self.uncertain, *self.stage_failures, *problems]
            if exc is None and ok and not problems:
                self.manifest.status = JobStatus.COMPLETED
                self.manifest.error = None
            else:
                self.manifest.status = JobStatus.FAILED
                reasons = []
                if exc is not None:
                    reasons.append(f"{type(exc).__name__}: {exc}")
                elif not ok:
                    reasons.append("command failed")
                reasons.extend(problems)
                self.manifest.error = "; ".join(reasons)
            nothing_done = (
                not self.manifest.provider_batches and not self._served and not self.stage_failures
            )
            if not self.resumed and nothing_done:
                # Asked the provider for nothing (a pre-flight rejection, an
                # empty docset, an empty directory): leave no job behind. A
                # wave the provider refused outright did ask: the job stays,
                # failed, for the resume the stage failure points to.
                self.store.delete()
                released = True
                return
            if self.manifest.status == JobStatus.COMPLETED:
                # Responses the job paid for that no run ever used: billed
                # now (persisted first, as above), before retention drops them.
                unused = self._unused_rows()
                if unused:
                    self.persist()
                    flush_usage(unused)
                if self.silent and not self.resumed and not settling_records(self.manifest):
                    # A blocking run's crash-recovery job — kept (trimmed)
                    # only while a canceled batch it is the sole record of
                    # has yet to settle, so its late cost can be recorded.
                    self.store.delete()
                    released = True
                    return
                self.persist()
                self.store.trim(self.manifest)
                return
            self.persist()
        except BatchJobLeaseLost:
            # Lost between the check above and a write: the write was refused
            # (see :meth:`persist`); the run ends fenced, not crashed.
            released = True
        finally:
            self._heartbeat_stop.set()
            llm._SYNC_RECORDER = None
            if self._usage_cm is not None:
                self._usage_cm.__exit__(None, None, None)
            if not released:
                try:
                    self.store.release_lease(self.owner)
                except Exception:
                    pass
            with _ACTIVE_LOCK:
                if _ACTIVE is self:
                    _ACTIVE = None

    def deadline_json(self) -> dict[str, Any] | None:
        """The payload's ``batch.deadline`` block (job-wide counters), or
        ``None`` when the job has no deadline. A job that had a cancel not
        settle in time also reports :func:`late_billed_summary`'s fields, and
        while one is still settling, ``job_id``: the job kept to record its
        late cost (``dgml batch cancel`` or ``prune`` closes it out)."""
        if self.deadline is None:
            return None
        out = self.deadline.to_json()
        with self._lock:
            late = late_billed_summary(self.manifest)
        if late is not None:
            out.update(late)
            if late["settling_batches"]:
                out["job_id"] = self.job_id
        return out

    def pending_signal(self) -> BatchPending:
        with self._lock:
            records = self.manifest.open_records()
            return BatchPending(
                self.job_id,
                submitted_batches=len(records),
                requests_in_flight=sum(len(r.get("keys", {})) for r in records),
            )


def start_session(
    workspace: Workspace,
    *,
    command: str,
    argv: list[str],
    job_id: str | None,
    wait: bool,
    cwd: str | None = None,
    record_usage: bool = True,
    log: Callable[[str], None] = lambda _m: None,
    deadline_s: float | None = None,
    clock: Callable[[], float] | None = None,
) -> JobSession:
    """Begin (``job_id=None``) or continue a job and make it this process's
    active session, holding the job's lease. The caller must
    :meth:`JobSession.close` it.

    Continuing a job requires the same command that created it, a job that has
    not completed, no unacknowledged uncertain batch create
    (:func:`uncertain_refusal`; ``dgml batch cancel`` acknowledges them), and
    that no other process holds its lease
    (:class:`~dgml_core.errors.BatchJobBusy`). *cwd* is recorded on a new job
    so ``dgml batch resume`` can replay relative paths from where the command
    was first run (defaults to the current directory). *record_usage* is
    recorded on a new job too: whether the command writes usage rows (the
    CLI's ``--debug``), which the rows the job writes itself follow.

    *deadline_s* (``--batch-deadline``) sets the job's deadline that many
    seconds from now (*clock*, default wall time) on a job that has none; a
    job's stored deadline is honored as is, and continuing it with a
    different *deadline_s* is refused (:class:`BatchJobInvalid`)."""
    global _ACTIVE
    silent = False
    if job_id is None:
        job_id = new_job_id()
        store = BatchJobStore(workspace, job_id)
        now = now_iso()
        manifest = Manifest(
            job_id=job_id,
            command=command,
            argv=list(argv),
            cwd=cwd if cwd is not None else os.getcwd(),
            created_at=now,
            updated_at=now,
            record_usage=record_usage,
        )
        silent = wait
    else:
        store = BatchJobStore(workspace, job_id)
        manifest = store.load()
        if manifest.command != command:
            raise BatchJobInvalid(
                f"batch job '{job_id}' was created by `dgml {manifest.command}`, "
                f"not `dgml {command}`"
            )
        if manifest.status == JobStatus.COMPLETED:
            raise BatchJobInvalid(f"batch job '{job_id}' already completed; nothing to resume")
        if uncertain := manifest.uncertain_records():
            raise uncertain_refusal(job_id, uncertain)
    _check_deadline_change(manifest, deadline_s)
    session = JobSession(store, manifest, wait=wait, silent=silent, log=log)
    with _ACTIVE_LOCK:
        if _ACTIVE is not None:
            raise BatchJobInvalid("a batch job is already running in this process")
        store.acquire_lease(session.owner)
        _ACTIVE = session
    try:
        if manifest.runs > 0:
            session.manifest = manifest = merge_manifests(manifest, store.load())
        manifest.runs += 1
        session.deadline = _session_deadline(manifest, deadline_s, clock)
        if manifest.runs > 1 and session.deadline is not None and session.deadline.expired:
            # A job's deadline never moves, so a resume past it batches nothing:
            # say so up front rather than let the run quietly cost full price.
            log(
                f"[batch-job] job {job_id}: its batch deadline "
                f"{format_utc(session.deadline.at)} has already passed; open batches "
                "are collected and the rest runs synchronously at standard price"
            )
        session.persist()
    except BaseException:
        with _ACTIVE_LOCK:
            _ACTIVE = None
        store.release_lease(session.owner)
        raise
    session._activate()
    return session


def _check_deadline_change(manifest: Manifest, deadline_s: float | None) -> None:
    """Refuse a *deadline_s* that would change the job's stored deadline."""
    if deadline_s is None or manifest.deadline is None:
        return
    stored = manifest.deadline.get("seconds")
    if isinstance(stored, int | float) and float(stored) == float(deadline_s):
        return  # the same flag, replayed from the job's argv: nothing changes
    raise BatchJobInvalid(
        f"batch job '{manifest.job_id}' already has a batch deadline "
        f"({manifest.deadline.get('at')}, set from --batch-deadline {stored}s); "
        f"a resume cannot change it (got {deadline_s:g}s). Resume without "
        "--batch-deadline to keep it"
    )


def _session_deadline(
    manifest: Manifest, deadline_s: float | None, clock: Callable[[], float] | None
) -> BatchDeadline | None:
    """The run's deadline: the job's stored one, or — on the first run that
    passes *deadline_s* — a new one, recorded in *manifest*."""
    if manifest.deadline is None:
        if deadline_s is None:
            return None
        fresh = BatchDeadline.after(deadline_s, clock=clock)
        manifest.deadline = {"at": format_utc(fresh.at), "seconds": float(deadline_s), "runs": {}}
        return fresh
    at = manifest.deadline_at()
    if at is None:
        return None
    current = str(manifest.runs)
    runs = manifest.deadline.get("runs") or {}
    prior = [dict(v) for k, v in sorted(runs.items()) if k != current and isinstance(v, dict)]
    return BatchDeadline(at=at, clock=clock, prior=prior)


def deadline_passed(manifest: Manifest, *, clock: Callable[[], float] | None = None) -> bool:
    """Whether *manifest*'s job has a deadline that has passed."""
    at = manifest.deadline_at()
    return at is not None and BatchDeadline(at=at, clock=clock).expired


# ---- the replaying executor --------------------------------------------------


def _raw_sync(kwargs: dict[str, Any]) -> Any:
    """Synchronous fallback that skips the session's recorder seam: the
    executor has already allocated this request's key and records it itself."""
    return llm._completion_attempts(kwargs)


#: One batch being waited on: the job, provider custom id → this wave's
#: custom id, and its manifest record.
_Wait = tuple[BatchJob, dict[str, str], dict[str, Any]]


class _Pause(Exception):
    """Internal: a ``--no-wait`` wave still has open batches after one check."""


class _JobWaveStats(WaveStats):
    """A :class:`WaveStats` whose ``to_json`` reports the whole job.

    A job's final run replays everything earlier runs received, so its own
    counters say little about what the job cost. Provider work — batches,
    their ids, requests served by a batch, synchronous fallbacks,
    resubmissions, failures — is summed over every run of the job. ``waves``,
    ``requests`` and ``replayed`` stay this run's: the final run walks the
    whole pipeline, so its waves and requests are the job's. When earlier runs
    exist the block also carries ``runs`` and ``this_run`` (this run alone);
    a single-run job's block is exactly a plain :class:`WaveStats` block."""

    _SUMMED = ("batches", "batch_ok", "sync_fallbacks", "resubmitted", "failed")

    def __init__(self, prior: list[dict[str, Any]]) -> None:
        super().__init__()
        self._prior = prior

    def run_json(self) -> dict[str, Any]:
        return super().to_json()

    def to_json(self) -> dict[str, Any]:
        this_run = super().to_json()
        if not self._prior:
            return this_run
        out = dict(this_run)
        for name in self._SUMMED:
            out[name] = this_run[name] + sum(int(p.get(name, 0)) for p in self._prior)
        runs = [*self._prior, self.run_json()]
        unpriced = sum(int(p.get("unpriced", 0)) for p in runs) + sum(
            1 for p in runs if p.get("cost_usd") is None and not p.get("unpriced")
        )
        out.update(
            cost_fields(
                sum(float(p.get("cost_usd") or 0) for p in runs),
                sum(float(p.get("standard_cost_usd") or 0) for p in runs),
                unpriced,
            )
        )
        ids: list[str] = []
        for p in [*self._prior, this_run]:
            ids.extend(i for i in p.get("batch_ids", []) if i not in ids)
        out["batch_ids"] = ids
        bisections = self.bisections + sum(int(p.get("bisections", 0)) for p in self._prior)
        if bisections:
            out["bisections"] = bisections
        out["runs"] = len(self._prior) + 1
        out["this_run"] = this_run
        return out


class ReplayExecutor(BatchExecutor):
    """:class:`BatchExecutor` bound to a :class:`JobSession`.

    Same ``run_wave`` contract. Per request: a stored response is returned (no
    provider call, counted in ``stats.replayed``); a request sitting in a
    provider batch a previous run submitted is collected from that batch
    rather than resubmitted; anything else is submitted as usual and the batch
    recorded in the manifest the moment it is accepted. In a ``--no-wait``
    session, a wave still open after one status check raises
    :class:`~dgml_core.errors.BatchPending` — after running synchronously (and
    storing) any request a batch already reported as failed, so the resume does
    not pay an extra round trip for it.
    """

    def __init__(
        self,
        backend: BatchBackend,
        *,
        session: JobSession,
        model: str,
        api_base: str | None,
        credential: Mapping[str, Any] | None = None,
        poll_interval_s: float = 30.0,
        max_poll_s: float | None = None,
        min_wave_size: int = 1,
        max_item_retries: int = 1,
        sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = lambda _m: None,
        deadline: BatchDeadline | None = None,
    ) -> None:
        super().__init__(
            backend,
            sync_execute=_raw_sync,
            poll_interval_s=poll_interval_s,
            max_poll_s=max_poll_s,
            min_wave_size=min_wave_size,
            max_item_retries=max_item_retries,
            sleep=sleep,
            log=log,
            deadline=session.deadline if deadline is None else deadline,
        )
        self.session = session
        self.model = model
        self.api_base = api_base
        self.credential = dict(credential) if credential else None
        self._keys: dict[str, str] = {}
        self._wave_matched = 0
        #: Provider batch ids this executor submitted in this run.
        self._fresh_ids: set[str] = set()
        self.stats_key = session.register_executor(self)
        self.stats: _JobWaveStats = _JobWaveStats(session.prior_run_stats(self.stats_key))

    def run_wave(self, steps: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
        # Once the guard fired, no executor of this session sends anything.
        self.session.refuse_if_halted()
        keys = {cid: self.session.next_key(kwargs) for cid, kwargs in steps.items()}
        out: dict[str, Any] = {}
        need: dict[str, dict[str, Any]] = {}
        for custom_id, kwargs in steps.items():
            stored = self.session.load(keys[custom_id])
            if stored is None:
                need[custom_id] = kwargs
            else:
                out[custom_id] = stored
        self.stats.replayed += len(out)
        self._wave_matched = len(out)
        if not need:
            self.stats.waves += 1
            self.stats.requests += len(steps)
            return out
        self._keys = {cid: keys[cid] for cid in need}
        try:
            served = super().run_wave(need)
        except Exception as exc:
            # A caller may soft-fail this per unit; the job must still end failed.
            self.session.note_stage_failure(exc)
            raise
        self.stats.requests += len(out)
        for custom_id, response in served.items():
            # Batch-served responses were stored as they were collected; only
            # the synchronous fallbacks still need recording.
            if isinstance(response, BaseException):
                continue
            hidden = getattr(response, "_hidden_params", None) or {}
            if hidden.get(TIER_MARKER) != PricingTier.BATCH:
                self.session.save(self._keys[custom_id], response)
        out.update(served)
        return {cid: out[cid] for cid in steps}

    def _submit_and_collect(
        self, pending: Mapping[str, dict[str, Any]]
    ) -> tuple[dict[str, Any], dict[str, BatchItemError]]:
        served: dict[str, Any] = {}
        failed: dict[str, BatchItemError] = {}
        wanted = {self._keys[cid]: cid for cid in pending}

        # Provider batches an earlier run submitted that carry these requests.
        waits: list[tuple[BatchJob, dict[str, str], dict[str, Any]]] = []
        covered: set[str] = set()
        for record in self.session.open_records(self.backend.provider):
            idmap = {pcid: wanted[key] for pcid, key in record["keys"].items() if key in wanted}
            if idmap:
                covered.update(idmap.values())
                waits.append((BatchJob.from_json(record["job"]), idmap, record))
                self.session.attach_backend(record, self.backend)
        if waits:
            self._log(
                f"[batch-job] {len(covered)} request(s) already submitted in "
                f"{len(waits)} batch(es); collecting instead of resubmitting"
            )

        new = {cid: kw for cid, kw in pending.items() if cid not in covered}
        if new:
            self._supersede(new, waits, covered)
        if new and self._deadline_passed():
            # Nothing new is submitted after the deadline: these run synchronously.
            failed.update({cid: self._deadline_error(cid, "not submitted") for cid in new})
            new = {}
        refused: list[tuple[list[BatchRequest], Exception]] = []
        fresh: list[_Wait] = []
        if new:
            encodable = self._encodable(new, failed)
            accept = self._recorder(fresh)
            plan = plan_batches(encodable, self.backend) if encodable else []
            for index, batch in enumerate(plan):
                try:
                    self._submit_bisecting(batch, accept, refused)
                except BatchSubmitUncertain as exc:
                    self._release_unsubmitted(plan[index + 1 :])
                    raise self._uncertain_in_job(batch, exc, fresh) from exc
                except BaseException:  # throttled, or a fenced run: nothing more is sent
                    self._release_unsubmitted(plan[index + 1 :])
                    raise
        waits.extend(fresh)
        self._raise_if_nothing_accepted(bool(waits), refused)
        self._fail_refused(refused, failed)
        if waits:
            try:
                self._wait_records(waits, pending, served, failed)
            except _Pause:
                self._settle_failed_before_pause(pending, failed)
                raise self.session.pending_signal() from None
        # ``batch_ok`` was counted as each batch was collected (``_count_served``).
        return served, failed

    def _has_open_batches(self, pending: Mapping[str, dict[str, Any]]) -> bool:
        # An open batch carrying these requests, or one of this stage at their
        # positions: :meth:`_submit_and_collect` must see it, to collect it or
        # to refuse a drifted wave (:meth:`_supersede`), even after the deadline.
        wanted = {self._keys[cid] for cid in pending if cid in self._keys}
        for record in self.session.open_records(self.backend.provider):
            if wanted.intersection(record["keys"].values()):
                return True
            same_stage = record.get("stage") == self.stage and record.get("model") == self.model
            if same_stage and set(pending) & set(record["keys"]):
                return True
        return False

    def _submit_bisecting(
        self,
        batch: list[BatchRequest],
        accept: Callable[[BatchJob, list[BatchRequest]], None],
        refused: list[tuple[list[BatchRequest], Exception]],
    ) -> None:
        # Fence every provider submission (bisected halves too): a run that
        # lost the job's lease submits nothing more.
        self.session.refuse_if_halted()
        super()._submit_bisecting(batch, accept, refused)

    def _sync_call(self, kwargs: dict[str, Any]) -> Any:
        self.session.refuse_if_halted()  # a synchronous call is billed too
        return super()._sync_call(kwargs)

    def _cleanup(self, job: BatchJob) -> None:
        """Delete a collected batch at the provider — only once the manifest
        durably says it was collected (:meth:`JobSession.persist`, which
        refuses a fenced run). Deleting first would leave the stored record
        ``open`` for a batch that no longer exists if the write never came."""
        self.session.persist()
        super()._cleanup(job)

    def _count_served(self, served: dict[str, Any], custom_id: str, response: Any) -> None:
        """Serve *custom_id* from a batch and count it in ``batch_ok`` at once,
        not when the wave returns: the manifest write that records the batch
        collected (and its cost, :meth:`WaveStats.add_cost`) comes first, and a
        run killed after it must still leave its ``batch_ok`` in the job's
        totals, or the requests that batch served are counted nowhere."""
        if custom_id not in served:
            self.stats.batch_ok += 1
        served[custom_id] = response

    def _collect_gone(
        self,
        idmap: dict[str, str],
        record: dict[str, Any],
        served: dict[str, Any],
        failed: dict[str, BatchItemError],
    ) -> None:
        """A batch being waited on is gone at the provider
        (:class:`BatchNotFound`): close its record out (:func:`resolve_gone`),
        serve every request of it that has a stored response, and hand the
        rest back as retryable failures, so they are submitted again as new
        requests. Under an API key other than the one that created the batch
        a 404 proves nothing (:func:`key_mismatch`): the run stops instead,
        with the record still open, so nothing is submitted twice."""
        if mismatch := key_mismatch(record, self.backend):
            self.session.persist()
            raise BatchExecutionFailed(mismatch)
        self.session._gone(record)
        keys: dict[str, str] = record["keys"]
        for provider_cid, current in idmap.items():
            stored = self.session.load(keys[provider_cid])
            if stored is not None:
                failed.pop(current, None)
                self._count_served(served, current, stored)
            else:
                failed[current] = BatchItemError(
                    current, ItemErrorKind.ERRORED, f"its {GONE_REASON}", retryable=True
                )

    def _recorder(self, sink: list[_Wait]) -> Callable[[BatchJob, list[BatchRequest]], None]:
        """The ``accept`` callback of :meth:`_submit_bisecting` in job mode:
        record each accepted batch in the manifest the moment it exists (so a
        run killed right after still resumes onto it) and queue it in *sink*."""

        def accept(job: BatchJob, batch: list[BatchRequest]) -> None:
            self._fresh_ids.add(job.job_id)
            record = self.session.add_record(
                job,
                model=self.model,
                api_base=self.api_base,
                keys={r.custom_id: self._keys[r.custom_id] for r in batch},
                credential=self.credential,
                backend=self.backend,
                stage=self.stage,
                stats_key=self.stats_key,
            )
            sink.append((job, {r.custom_id: r.custom_id for r in batch}, record))

        return accept

    def _uncertain_in_job(
        self, batch: list[BatchRequest], cause: BaseException, fresh: list[_Wait]
    ) -> BatchExecutionFailed:
        """Job-mode twin of :meth:`BatchExecutor._uncertain_failure`: record
        the uncertain create in the manifest, cancel the batches this round
        submitted — *fresh*, those this run submitted; a batch an earlier run
        submitted is left to the session's settling, which collects it if it
        has ended — and fail the wave."""
        message = uncertain_message(self.backend.provider, len(batch), cause)
        self._log(f"{self._tag} batch create outcome unknown: {type(cause).__name__}: {cause}")
        self.session.add_uncertain_record(
            provider=self.backend.provider,
            model=self.model,
            api_base=self.api_base,
            keys={r.custom_id: self._keys[r.custom_id] for r in batch},
            message=message,
            credential=self.credential,
            stage=self.stage,
            stats_key=self.stats_key,
        )
        for job, _idmap, record in fresh:
            if record.get("state") != RecordState.OPEN:
                continue
            try:
                self.backend.cancel(job)
            except Exception:
                continue  # left open: the session settles it at close
            mark_dropped(record, "another batch of its wave had an uncertain create")
        self.session.persist()
        error = BatchExecutionFailed(message)
        error.__cause__ = cause
        return error

    def _supersede(
        self,
        new: Mapping[str, dict[str, Any]],
        waits: list[tuple[BatchJob, dict[str, str], dict[str, Any]]],
        covered: set[str],
    ) -> None:
        """Handle open provider batches of this stage at the positions *new*
        is about to be submitted for — requests that no longer match them.

        If nothing in this wave matched a stored or in-flight response, the
        inputs did not change: they drifted (an input rebuilt differently on
        every run). Submitting would pay for the same wave again, so raise
        :class:`BatchJobNondeterministic` instead, before anything is sent.
        Otherwise the mismatching positions are genuine changes: their stale
        batches are canceled (best-effort, recorded) so nothing the job no
        longer needs stays open."""
        in_use = {id(record) for _job, _idmap, record in waits}
        stale: list[tuple[dict[str, Any], set[str]]] = []
        for record in self.session.open_records(self.backend.provider):
            if id(record) in in_use:
                continue
            if record.get("stage") != self.stage or record.get("model") != self.model:
                continue
            overlap = set(new) & set(record["keys"])
            if overlap:
                stale.append((record, overlap))
        if not stale:
            return
        if self._wave_matched == 0 and not covered:
            units = sorted({cid for _r, overlap in stale for cid in overlap})
            self.session.nondeterministic = BatchJobNondeterministic(
                f"batch job '{self.session.job_id}', stage {self.stage or '(unnamed)'}: "
                f"{len(units)} request(s) at positions still in flight in "
                f"{len(stale)} open provider batch(es) no longer match anything the job "
                f"stored or submitted ({', '.join(units[:5])}"
                f"{', …' if len(units) > 5 else ''}). Their inputs were rebuilt "
                "differently, so resuming would pay for the same wave again; nothing "
                "was submitted. If an input really changed, run `dgml batch cancel "
                f"{self.session.job_id}` and resume."
            )
            raise self.session.nondeterministic
        for record, overlap in stale:
            job = BatchJob.from_json(record["job"])
            try:
                self.backend.cancel(job)
            except Exception as exc:
                self._log(
                    f"{self._tag} could not cancel superseded batch {job.job_id} "
                    f"({type(exc).__name__}: {exc}); the run's end will retry"
                )
                continue
            mark_dropped(record, f"superseded: {len(overlap)} request(s) changed")
            self._log(f"{self._tag} canceled superseded batch {job.job_id}")
        self.session.persist()

    def _settle_failed_before_pause(
        self, pending: Mapping[str, dict[str, Any]], failed: Mapping[str, BatchItemError]
    ) -> None:
        """Before pausing, run every request a batch already reported as
        failed synchronously and store its response — the fallback a blocking
        run applies — so the resume replays it instead of resubmitting it."""
        for custom_id, error in failed.items():
            self._log(
                f"{self._tag} {custom_id}: {error.kind} ({error.message}); "
                "executing synchronously before pausing"
            )
            response = self._fallback(pending[custom_id])
            if not isinstance(response, BaseException):
                self.session.save(self._keys[custom_id], response, used=False)

    def _wait_records(
        self,
        waits: list[_Wait],
        pending: Mapping[str, dict[str, Any]],
        served: dict[str, Any],
        failed: dict[str, BatchItemError],
    ) -> None:
        """Poll every open batch; collect each as it ends. In a ``--no-wait``
        session, stop (``_Pause``) after one round if any is still open.

        A collected batch whose every item was rejected at batch level is
        bisected (the requests of it this wave still wants), each accepted
        half recorded like any submission and polled with the rest. A
        collected batch whose responses are all stored is cleaned up
        provider-side (best-effort).

        A poll or results failure does NOT cancel the provider batch here: the
        record stays open, and the session settles it when the run ends
        (collecting it if it has finished, else canceling it)."""
        deadline = time.monotonic() + self.max_poll_s
        open_waits = list(waits)
        while open_waits:
            still_open: list[_Wait] = []
            bisected: list[_Wait] = []
            for job, idmap, record in open_waits:
                try:
                    status = self.backend.poll(job)
                except BatchNotFound:
                    self._collect_gone(idmap, record, served, failed)
                    continue
                except Exception as exc:
                    self.session.persist()
                    raise BatchExecutionFailed(
                        f"polling batch {job.job_id} failed: {type(exc).__name__}: {exc}"
                    ) from exc
                record["last_status"] = {
                    "state": status.state.value,
                    "succeeded": status.succeeded,
                    "errored": status.errored,
                    "expired": status.expired,
                    "canceled": status.canceled,
                    "processing": status.processing,
                }
                if not status.done:
                    still_open.append((job, idmap, record))
                    continue
                try:
                    rejected_whole, stored_all = self._collect_record(
                        job, idmap, record, served, failed
                    )
                except BatchNotFound:
                    self._collect_gone(idmap, record, served, failed)
                    continue
                except Exception as exc:
                    self.session.persist()
                    raise BatchExecutionFailed(
                        f"collecting results of batch {job.job_id} failed: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                if stored_all:
                    self._cleanup(job)
                if rejected_whole and len(idmap) > 1 and self._deadline_passed():
                    self._unsplit_at_deadline(idmap.values(), failed)
                    rejected_whole = False
                if rejected_whole and len(idmap) > 1:
                    ids = list(idmap.values())
                    why = failed[ids[0]].message
                    for cid in ids:
                        del failed[cid]
                    requests = [BatchRequest(cid, pending[cid]) for cid in ids]
                    refused: list[tuple[list[BatchRequest], Exception]] = []
                    try:
                        self._bisect(requests, why, self._recorder(bisected), refused)
                    except BatchSubmitUncertain as exc:
                        this_run = [
                            w for w in [*open_waits, *bisected] if w[0].job_id in self._fresh_ids
                        ]
                        raise self._uncertain_in_job(requests, exc, this_run) from exc
                    self._fail_refused(refused, failed)
            open_waits = still_open + bisected
            self.session.persist()
            if not open_waits:
                return
            if self._deadline_passed():
                at_deadline = [
                    AtDeadline(job, list(idmap.values()), (idmap, record))
                    for job, idmap, record in open_waits
                ]
                try:
                    self._cancel_and_collect(at_deadline, pending, served, failed)
                finally:
                    self.session.persist()
                return
            if not self.session.wait:
                raise _Pause
            if time.monotonic() >= deadline:
                for job, _idmap, record in open_waits:
                    try:
                        self.backend.cancel(job)
                    except Exception:
                        continue  # left open: the session settles it at close
                    mark_dropped(record, "polling deadline passed")
                self.session.persist()
                ids_text = ", ".join(job.job_id for job, _i, _r in open_waits)
                raise BatchExecutionFailed(
                    f"batch {ids_text} not finished after {self.max_poll_s:.0f}s; canceled"
                )
            self._sleep(self._poll_pause())

    # The deadline hooks of :meth:`BatchExecutor._cancel_and_collect`: what
    # is collected is stored, so a later replay serves it and nothing paid for
    # is lost; a batch whose outcome stays unknown is kept ``settling`` (never
    # left open) and reconciled later (:func:`reconcile_settling`).

    def _cancel_settle_budget(self) -> float:
        # ``--no-wait`` stops after one status check: it never waits out a
        # cancel. What has not settled at that check is kept settling at once.
        return self.cancel_settle_s if self.session.wait else 0.0

    def _deadline_collect(
        self,
        item: AtDeadline,
        pending: Mapping[str, dict[str, Any]],
        served: dict[str, Any],
        failed: dict[str, BatchItemError],
    ) -> bool:
        idmap, record = item.extra
        _rejected, stored_all = self._collect_record(item.job, idmap, record, served, failed)
        return stored_all

    def _deadline_gone(
        self, item: AtDeadline, served: dict[str, Any], failed: dict[str, BatchItemError]
    ) -> None:
        # Closed out as in the polling path: stored responses are served, and
        # under another API key the 404 proves nothing (the run stops).
        idmap, record = item.extra
        self._collect_gone(idmap, record, served, failed)

    def _deadline_unsettled(
        self, item: AtDeadline, requests: int, *, why: str | None, reason: str | None
    ) -> None:
        _idmap, record = item.extra
        keys: dict[str, str] = record.get("keys") or {}
        # What it did serve is stored and in a run's cost: never counted again
        # in its late_billed.
        has = self.session.store.has_response
        if stored := sorted(cid for cid, key in keys.items() if has(key)):
            record["collected"] = stored
        self._keep_settling(item.job, record, requests, reason, why=why)

    def _keep_settling(
        self,
        job: BatchJob,
        record: dict[str, Any],
        requests: int,
        reason: str | None,
        *,
        why: str | None = None,
    ) -> None:
        """Mark *record* :attr:`RecordState.SETTLING` (its late cost reconciled once
        the batch ends; *reason*, when given, replaces the default
        ``settling_reason``) and count and warn its *requests* as possibly
        billed twice (:meth:`BatchExecutor._unsettled`)."""
        mark_settling(record, self._cancel_settle_budget(), requests)
        if reason is not None:
            record["settling_reason"] = reason
        self._unsettled(
            job,
            requests,
            f"batch job {self.session.job_id} keeps it as settling and records its "
            "late cost once it ends; its late results are never used",
            why=why,
        )

    def _collect_record(
        self,
        job: BatchJob,
        idmap: dict[str, str],
        record: dict[str, Any],
        served: dict[str, Any],
        failed: dict[str, BatchItemError],
    ) -> tuple[bool, bool]:
        """Collect one ended batch. Returns ``(rejected_whole, stored_all)``:
        whether every item of it came back ``batch_rejected``, and whether
        every response it served was stored (only then may the provider's
        copy be cleaned up)."""
        seen: set[str] = set()
        rejected = 0
        stored_all = True
        keys: dict[str, str] = record["keys"]
        for provider_cid, outcome in self.backend.results(job):
            if provider_cid in seen or provider_cid not in keys:
                continue
            seen.add(provider_cid)
            current = idmap.get(provider_cid)
            if isinstance(outcome, BatchItemError) and outcome.kind == ItemErrorKind.BATCH_REJECTED:
                rejected += 1
            if isinstance(outcome, BatchItemError) or not _has_choices(outcome):
                if current is not None:
                    failed[current] = (
                        outcome
                        if isinstance(outcome, BatchItemError)
                        else BatchItemError(
                            current, ItemErrorKind.ERRORED, "batch result carries no choices"
                        )
                    )
                continue
            _mark_tier(outcome, PricingTier.BATCH)
            self.stats.add_cost(outcome, PricingTier.BATCH)
            # Every served response is recorded, even one this run no longer
            # asks for (a later run will), so no paid result is ever lost.
            stored_all &= self.session.save(keys[provider_cid], outcome, used=current is not None)
            if current is not None:
                self._count_served(served, current, outcome)
        for provider_cid, current in idmap.items():
            if provider_cid not in seen:
                failed[current] = BatchItemError(
                    current, ItemErrorKind.ERRORED, "no result returned for this request"
                )
        record["state"] = RecordState.COLLECTED.value
        return bool(keys) and rejected == len(keys), stored_all


# ---- job management (``dgml batch status|list|cancel|delete|prune|unlock``) ---
#
# Each function returns the JSON-ready payload its ``dgml batch`` subcommand
# prints; the CLI only parses arguments and emits. Keys and their order are
# part of the CLI's JSON contract.


#: Job state key holding the step a ``docset run`` job is on (written by the
#: CLI's ``docset run``; reported by :func:`job_summary` as ``step``).
RUN_STEP_STATE = "run.step"


def job_summary(manifest: Manifest) -> dict[str, Any]:
    """One job as ``dgml batch list`` (and every other ``batch`` payload)
    reports it: the stored status, never a derived one."""
    summary: dict[str, Any] = {
        "job_id": manifest.job_id,
        "command": manifest.command,
        "status": _status_json(manifest.status),
        "created_at": manifest.created_at,
        "updated_at": manifest.updated_at,
        "runs": manifest.runs,
        "requests_in_flight": manifest.requests_in_flight(),
        "error": manifest.error,
    }
    if RUN_STEP_STATE in manifest.state:  # a `docset run` job: which step it is on
        summary["step"] = manifest.state[RUN_STEP_STATE]
    return summary


def list_job_summaries(workspace: Workspace) -> list[dict[str, Any]]:
    """:func:`job_summary` of every job in *workspace*, newest first."""
    return [job_summary(m) for m in list_jobs(workspace)]


def _batch_entry(record: Mapping[str, Any]) -> tuple[BatchJob, dict[str, Any]]:
    """A provider-batch record as a ``batches`` array reports it."""
    job = BatchJob.from_json(record["job"])
    entry: dict[str, Any] = {
        "batch_id": job.job_id,
        "provider": job.provider,
        "requests": len(record.get("keys", {})) or record.get("requests", 0),
        "state": record.get("state"),
        "last_status": record.get("last_status"),
    }
    if record.get("error"):  # an uncertain create: the batch may exist
        entry["error"] = record["error"]
    if record.get("cleanup"):  # a dropped batch's provider-side cleanup
        entry["cleanup"] = record["cleanup"]
    if record.get("late_billed"):  # a deadline cancel that settled late
        entry["late_billed"] = record["late_billed"]
    return job, entry


def _poll_entries(workspace: Workspace, manifest: Manifest) -> list[dict[str, Any]]:
    """Every provider batch of *manifest*, each open one polled once (read-only:
    nothing is stored). An open batch's entry carries ``done``, or ``error``
    when it could not be polled."""
    batches: list[dict[str, Any]] = []
    for record in manifest.provider_batches:
        job, entry = _batch_entry(record)
        if record.get("state") == RecordState.OPEN:
            backend: BatchBackend | None = None
            try:
                backend = record_backend(workspace, record)
                status = backend.poll(job)
                entry["last_status"] = {
                    "state": status.state.value,
                    "succeeded": status.succeeded,
                    "errored": status.errored,
                    "expired": status.expired,
                    "canceled": status.canceled,
                    "processing": status.processing,
                }
                entry["done"] = status.done
            except BatchNotFound:
                if mismatch := key_mismatch(record, backend):
                    entry["error"] = mismatch
                else:
                    # Gone at the provider: ended. The next run, `cancel` or
                    # `delete --force` records it (see resolve_gone).
                    entry["done"] = True
                    entry["gone"] = True
            except Exception as exc:  # reported, never hidden
                entry["error"] = short_error_message(exc)
        batches.append(entry)
    return batches


def job_status(workspace: Workspace, job_id: str) -> dict[str, Any]:
    """``dgml batch status``: read-only. Takes no lease and writes nothing, so
    it works right after a crash (a dead process's lease still in place) and
    while another process is running the job, without disturbing either.

    Each open provider batch is polled once; the result is reported but not
    stored (the next run of the job records what it finds). Nothing is
    canceled or deleted at the provider either: a dropped batch's owed
    cleanup is reported (``cleanup: "pending"``) and left to ``cancel``,
    ``prune`` or the job's next run. The job's
    ``status`` is derived here: ``ready`` when it is pending and every open
    batch has ended. A job with a batch deadline also reports ``deadline``:
    ``{"at", "expired"}``. Raises :class:`BatchJobNotFound`."""
    store = BatchJobStore(workspace, job_id)
    manifest = store.load()
    batches = _poll_entries(workspace, manifest)
    preview = _status_settling(workspace, manifest, batches)
    summary = job_summary(manifest)
    if manifest.status in (JobStatus.PENDING, JobStatus.READY):
        open_entries = [b for b in batches if b["state"] == RecordState.OPEN]
        summary["status"] = (
            JobStatus.READY.value
            if all(b.get("done") for b in open_entries)
            else JobStatus.PENDING.value
        )
    if (deadline := deadline_summary(manifest)) is not None:
        # A job with a deadline: when it is and whether it has passed (a
        # resume after it cancels, collects and finishes synchronously).
        if (late := late_billed_summary(preview)) is not None:
            deadline.update(late)  # an unsettled deadline cancel: what it billed late
        summary["deadline"] = deadline
    return {**summary, "lease": store.lease_info(), "batches": batches}


def _status_settling(
    workspace: Workspace, manifest: Manifest, batches: list[dict[str, Any]]
) -> Manifest:
    """``dgml batch status``'s read-only look at settling records: each is
    polled (never its results: status stays a cheap poll) and its entry says
    whether it has ended (``done``). Its late cost is reported once the job's
    next run, ``cancel``, ``delete`` or ``prune`` has recorded it. Nothing is
    written or deleted. Returns the manifest the deadline summary is built
    from (a copy, never stored)."""
    by_id = {entry["batch_id"]: entry for entry in batches}
    records: list[dict[str, Any]] = []
    for record in manifest.provider_batches:
        if record.get("state") != RecordState.SETTLING:
            records.append(record)
            continue
        copy = dict(record)
        state, error = reconcile_settling(workspace, copy, preview=True)
        entry = by_id.get(_record_id(record))
        if entry is not None:
            entry["done"] = state == RecordState.DROPPED
            if error is not None:
                entry["error"] = error
        records.append(copy)
    return Manifest.from_json({**manifest.to_json(), "provider_batches": records})


def deadline_summary(
    manifest: Manifest, *, clock: Callable[[], float] | None = None
) -> dict[str, Any] | None:
    """*manifest*'s job deadline as reported to users — ``{"at": ISO UTC,
    "expired": bool}`` (``batch status`` and a paused ``--no-wait`` run's
    ``batch_job`` block) — or ``None`` for a job without a deadline."""
    if manifest.deadline is None:
        return None
    return {
        "at": manifest.deadline.get("at"),
        "expired": deadline_passed(manifest, clock=clock),
    }


def pending_job_payload(
    job_id: str,
    *,
    command: str | None,
    submitted_batches: int,
    requests_in_flight: int,
    deadline: dict[str, Any] | None = None,
    step: str | None = None,
) -> dict[str, Any]:
    """The ``batch_job`` block a paused ``--no-wait`` run reports — built here
    once for both places that print it: a run that raised
    :class:`~dgml_core.errors.BatchPending` and a ``dgml batch resume`` that
    :func:`resume_would_wait` short-circuits. Keys and their order are part of
    the CLI's JSON contract. *deadline* (:func:`deadline_summary`), when the
    job has one, is appended as ``deadline``, then *step* — the step a
    ``docset run`` job is paused in (:data:`RUN_STEP_STATE`) — as ``step``; a
    job with neither reports exactly the keys above."""
    out: dict[str, Any] = {
        "job_id": job_id,
        "status": JobStatus.PENDING.value,
        "command": command,
        "submitted_batches": submitted_batches,
        "requests_in_flight": requests_in_flight,
        "resume": f"dgml batch resume {job_id}",
    }
    if deadline is not None:
        out["deadline"] = deadline
    if step is not None:
        out["step"] = step
    return out


def resume_would_wait(workspace: Workspace, job_id: str) -> dict[str, Any] | None:
    """Whether ``dgml batch resume`` can skip re-running the job's command.

    A ``--no-wait`` job whose open provider batches are all still running
    would re-run its whole command only to find its wave still open and pause
    again. This polls those batches (read-only, as :func:`job_status` does)
    and, when the job has open batches and NONE has ended, returns the
    ``batch_job`` block a pausing run reports (``job_id``, ``status``,
    ``command``, ``submitted_batches``, ``requests_in_flight``, ``resume``,
    plus ``deadline`` ``{"at", "expired"}`` when the job has one).

    ``None`` — resume by re-running the command, as always — whenever that
    run could do anything else: the job is not pending, its batch deadline
    has passed (the run cancels, collects and finishes), has no open batch,
    has an open batch that ended or could not be polled, has an
    unacknowledged uncertain create (the run refuses it), is leased by
    another process (the run is refused as busy), or is a blocking job (no
    ``--no-wait``: its run waits on the batches rather than pausing). Raises
    :class:`BatchJobNotFound`."""
    store = BatchJobStore(workspace, job_id)
    manifest = store.load()
    if (
        manifest.status not in (JobStatus.PENDING, JobStatus.READY)
        or "--no-wait" not in manifest.argv
    ):
        return None
    if deadline_passed(manifest):
        return None  # the run cancels, collects and finishes synchronously
    records = manifest.open_records()
    if not records or manifest.uncertain_records() or store.lease_holder() is not None:
        return None
    for entry in _poll_entries(workspace, manifest):
        if entry["state"] == RecordState.OPEN and ("error" in entry or entry.get("done")):
            return None
    return pending_job_payload(
        manifest.job_id,
        command=manifest.command,
        submitted_batches=len(records),
        requests_in_flight=manifest.requests_in_flight(),
        deadline=deadline_summary(manifest),
        step=manifest.state.get(RUN_STEP_STATE),
    )


def unlock_job(workspace: Workspace, job_id: str) -> dict[str, Any]:
    """``dgml batch unlock``: break the job's lease, whoever holds it."""
    store = BatchJobStore(workspace, job_id)
    manifest = store.load()  # BATCH_JOB_NOT_FOUND
    return {"job_id": manifest.job_id, "unlocked": store.break_lease()}


def _collect_if_ended(
    workspace: Workspace,
    store: BatchJobStore,
    manifest: Manifest,
    record: dict[str, Any],
    job: BatchJob,
) -> bool:
    """After a refused cancel: poll the open *record*'s batch once and, when it
    has ended, store every response it served (batch tier, for a resume to
    replay), mark it collected and delete it at the provider — as a run's
    end-of-run settle does. What it served counts in the job's totals (folded
    into *manifest*'s last run's ``run_stats`` under the record's stats key),
    as it would had a run collected it: a resume only replays those
    responses, and a replay is never counted. False, changing nothing, when
    it is still running or cannot be polled or read."""
    try:
        backend = record_backend(workspace, record)
        if not backend.poll(job).done:
            return False
        outcomes = list(backend.results(job))
    except Exception:
        return False
    stored_all = True
    keys: dict[str, str] = record.get("keys") or {}
    stats = WaveStats()
    for provider_cid, outcome in outcomes:
        key = keys.get(provider_cid)
        if key and not isinstance(outcome, BatchItemError) and _has_choices(outcome):
            _mark_tier(outcome, PricingTier.BATCH)
            stats.batch_ok += 1
            stats.add_cost(outcome, PricingTier.BATCH)
            stored_all &= store.put_response(key, outcome)
    _add_to_last_run(manifest, str(record.get("stats_key") or ""), stats)
    record["state"] = RecordState.COLLECTED.value
    record.pop("error", None)
    if stored_all:
        cleanup_batch(backend, job, logger.info)
    return True


def _add_to_last_run(manifest: Manifest, key: str, stats: WaveStats) -> None:
    """Fold *stats* (what ``batch cancel`` collected) into the job's last
    run's stats under *key* — the run that submitted the batch has ended, and
    a separate entry would read as one more run."""
    runs = manifest.run_stats.setdefault(key, {})
    last = runs.setdefault(str(manifest.runs), WaveStats().run_json())
    last["batch_ok"] = int(last.get("batch_ok", 0)) + stats.batch_ok
    unpriced = int(last.get("unpriced", 0)) + stats.unpriced
    last["unpriced"] = unpriced
    last.update(
        cost_fields(
            float(last.get("cost_usd") or 0) + stats.cost_usd,
            float(last.get("standard_cost_usd") or 0) + stats.standard_cost_usd,
            unpriced,
        )
    )


def _drop_batches(
    workspace: Workspace, manifest: Manifest, verb: str
) -> tuple[list[dict[str, Any]], int]:
    """Cancel every open provider batch of *manifest* and acknowledge every
    uncertain create, in place (the caller saves); every settling record gets
    one :func:`reconcile_settling` attempt. Every dropped batch whose
    provider-side cleanup is owed — just canceled, or canceled earlier — gets
    one cleanup attempt (:func:`retry_cleanup`); its entry's ``cleanup`` says
    how it went. Returns the ``batches`` entries and how many open batches
    could not be canceled."""
    batches: list[dict[str, Any]] = []
    failures = 0
    store = BatchJobStore(workspace, manifest.job_id)
    for record in manifest.provider_batches:
        job, entry = _batch_entry(record)
        if record.get("state") == RecordState.UNCERTAIN:
            # No provider id to cancel: the user has checked the console (the
            # resume refusal told them to); acknowledging it lets a resume
            # submit those requests again.
            record["state"] = RecordState.DROPPED.value
            record["dropped_reason"] = f"uncertain create acknowledged with `dgml batch {verb}`"
            entry["state"] = RecordState.DROPPED.value
            entry["acknowledged"] = True
        if record.get("state") == RecordState.OPEN:
            backend: BatchBackend | None = None
            try:
                backend = record_backend(workspace, record)
                backend.cancel(job)
                mark_dropped(record, f"`dgml batch {verb}`")
                entry["state"] = RecordState.DROPPED.value
            except BatchNotFound:
                if mismatch := key_mismatch(record, backend):
                    # Not shown gone: it may still be running, and billing.
                    failures += 1
                    entry["error"] = mismatch
                else:
                    # Nothing left to cancel: the batch is gone (treated as ended).
                    entry["state"] = str(resolve_gone(store, record))
                    entry["gone"] = True
            except Exception as exc:
                if _collect_if_ended(workspace, store, manifest, record, job):
                    # It ended before the cancel reached it (a provider then
                    # refuses the cancel): nothing is billing, so collect it.
                    entry["state"] = RecordState.COLLECTED.value
                else:
                    # Reported, never hidden: the batch stays open (it may
                    # still be running and billing).
                    failures += 1
                    entry["error"] = short_error_message(exc)
        if record.get("state") == RecordState.SETTLING:
            # Already canceled at the deadline: record its late cost once it
            # has ended (and clean it up); still canceling, it stays settling.
            settled, settle_error = reconcile_settling(workspace, record)
            if settled == RecordState.DROPPED:
                _job, entry = _batch_entry(record)
            elif settle_error is not None:
                entry["error"] = settle_error
        if (
            record.get("state") == RecordState.DROPPED
            and record.get("cleanup") == CleanupState.PENDING
        ):
            state, error = retry_cleanup(workspace, record)
            # The entry's ``cleanup``: the state's bare value, or the error.
            entry["cleanup"] = str(state) if error is None else error
        batches.append(entry)
    return batches, failures


def unbilled_rows(
    store: BatchJobStore, manifest: Manifest, *, skip: set[str] | None = None
) -> tuple[list[tuple[Workspace, UsageEvent]], set[str]]:
    """One usage row per response *store* holds that *manifest* has not billed
    (nor *skip* names), and the keys they stand for. They were paid for, so
    ``usage.jsonl`` must show them, but no command's row counts them: they are
    ``operation`` :attr:`UsageOperation.BATCH_UNUSED`, ``context`` ``{"unused":
    true, "batch_job": <job id>}``, at the tier that served them (``batch``
    unless a synchronous fallback). No rows for a job whose command records
    no usage; the keys are returned regardless, so the caller can mark them
    billed either way."""
    done = set(manifest.billed) | (skip or set())
    models = {
        str(key): str(record.get("model") or "")
        for record in manifest.provider_batches
        for key in (record.get("keys") or {}).values()
    }
    rows: list[tuple[Workspace, UsageEvent]] = []
    keys: set[str] = set()
    for key in store.response_keys():
        if key in done:
            continue
        try:
            response = store.get_response(key)
        except Exception:
            continue  # unreadable: nothing to count
        if response is None:
            continue
        keys.add(key)
        if not manifest.record_usage:
            continue
        totals = extract_cost_and_tokens(response)
        hidden = getattr(response, "_hidden_params", None) or {}
        rows.append(
            (
                store.workspace,
                UsageEvent(
                    at=now_iso(),
                    operation=UsageOperation.BATCH_UNUSED,
                    model=models.get(key) or str(getattr(response, "model", "") or ""),
                    cost_usd=totals["cost_usd"],
                    prompt_tokens=totals["prompt_tokens"],
                    completion_tokens=totals["completion_tokens"],
                    total_tokens=totals["total_tokens"],
                    duration_s=0.0,
                    outcome=UsageOutcome.OK,
                    context={"unused": True, "batch_job": manifest.job_id},
                    cache_read_tokens=totals["cache_read_tokens"],
                    cache_creation_tokens=totals["cache_creation_tokens"],
                    tier=as_pricing_tier(hidden.get(TIER_MARKER), PricingTier.BATCH),
                ),
            )
        )
    return rows, keys


def _bill_unbilled(store: BatchJobStore, manifest: Manifest) -> None:
    """Write the rows of :func:`unbilled_rows` for a job no run will finish
    (canceled, or about to be deleted): the responses earlier runs collected
    were paid for, and a paused run wrote no row for them. The billed keys
    are saved before the rows are written, as a run's close does, so a
    resume never counts them again."""
    rows, keys = unbilled_rows(store, manifest)
    if not keys:
        return
    manifest.billed = sorted(set(manifest.billed) | keys)
    store.save(manifest)
    flush_usage(rows)


def _with_lease(
    workspace: Workspace, job_id: str, verb: str, body: Callable[[BatchJobStore], dict[str, Any]]
) -> dict[str, Any]:
    """Run *body* holding the job's lease, so no resume of the same job runs
    concurrently (:class:`BatchJobBusy`)."""
    store = BatchJobStore(workspace, job_id)
    store.load()  # BATCH_JOB_NOT_FOUND, before any lease is written
    owner = f"{os.getpid()}-{verb}"
    store.acquire_lease(owner)
    try:
        return body(store)
    finally:
        if store.exists():
            store.release_lease(owner)


def cancel_job(workspace: Workspace, job_id: str) -> dict[str, Any]:
    """``dgml batch cancel``: cancel the job's open provider batches (and
    acknowledge any uncertain create). A job left with no open batch that had
    not completed ends ``failed`` — resumable: a resume resubmits the canceled
    requests. ``canceled`` is false when any batch could not be canceled."""

    def body(store: BatchJobStore) -> dict[str, Any]:
        manifest = store.load()
        batches, failures = _drop_batches(workspace, manifest, "cancel")
        if manifest.status != JobStatus.COMPLETED and not manifest.open_records():
            manifest.status = JobStatus.FAILED
            manifest.error = "canceled with `dgml batch cancel`"
        store.save(manifest)
        # No run may finish this job: bill what its runs collected (a batch
        # `_drop_batches` collected just now included).
        _bill_unbilled(store, manifest)
        payload = {**job_summary(manifest), "batches": batches}
        payload["canceled"] = failures == 0
        return payload

    return _with_lease(workspace, job_id, "cancel", body)


def delete_job(workspace: Workspace, job_id: str, *, force: bool = False) -> dict[str, Any]:
    """``dgml batch delete``: remove the job and everything it stored.

    A job with open provider batches is refused (:class:`BatchJobInvalid`)
    unless *force*, which cancels them first; if any cannot be canceled,
    nothing is deleted (:class:`BatchExecutionFailed`). So is a job with a
    batch canceled at the deadline that has not settled yet (``settling``):
    it gets one attempt to record its late cost, and if it is still settling
    the job is kept unless *force* — deleting it would lose that cost."""

    def body(store: BatchJobStore) -> dict[str, Any]:
        manifest = store.load()
        open_now = manifest.open_records()
        if open_now and not force:
            raise BatchJobInvalid(
                f"batch job '{manifest.job_id}' has {len(open_now)} open provider "
                "batch(es); pass --force to cancel them and delete it"
            )
        batches, failures = _drop_batches(workspace, manifest, "delete")
        if failures:
            store.save(manifest)
            raise BatchExecutionFailed(
                f"could not cancel {failures} open provider batch(es) of job "
                f"'{manifest.job_id}'; nothing was deleted"
            )
        if (settling := settling_records(manifest)) and not force:
            store.save(manifest)
            raise BatchJobInvalid(
                f"batch job '{manifest.job_id}' has {len(settling)} canceled provider "
                "batch(es) still settling, whose late cost is not recorded yet; retry "
                "later, or pass --force to delete it without that cost"
            )
        _bill_unbilled(store, manifest)
        store.delete()
        return {"job_id": manifest.job_id, "deleted": True, "batches": batches}

    return _with_lease(workspace, job_id, "delete", body)


class PruneOutcome(StrEnum):
    """What :func:`prune_jobs` did with one job: ``DELETED``; ``KEPT`` (not
    prunable, or its lease is held elsewhere); ``CLEANUP_PENDING`` (kept: a
    canceled batch's provider-side cleanup is still owed); or ``SETTLING``
    (kept: a batch canceled at the deadline has not settled, so its late cost
    is not recorded yet). Internal to the
    prune loop — the payload lists job ids, never these values."""

    KEPT = "kept"
    CLEANUP_PENDING = "cleanup_pending"
    SETTLING = "settling"
    DELETED = "deleted"


def prune_jobs(workspace: Workspace, *, older_than_days: float = 0.0) -> dict[str, Any]:
    """``dgml batch prune``: delete finished jobs last updated more than
    *older_than_days* ago — completed, or failed with no open provider batch
    and no unacknowledged uncertain create. A pending job, one with an open
    batch, or one in use is never touched: each job is examined, and
    deleted, holding its lease (as ``cancel`` and ``delete`` do), so a job
    whose lease another process holds is kept and no resume can start on a
    job while prune works on it.

    A finished job whose canceled batches are still owed a provider-side
    cleanup (:attr:`CleanupState.PENDING`) gets one attempt per batch first; if
    any is still owed (the cancel has not settled, or the delete failed), the
    job is kept — it is the only record of that batch — its progress saved,
    and its id listed in ``cleanup_pending`` (``dgml batch delete`` removes it
    regardless). A job with a :attr:`RecordState.SETTLING` record (a deadline
    cancel that had not settled) gets one :func:`reconcile_settling` attempt
    per record first, and is kept — listed in ``settling`` — while any has not
    ended. Returns ``{"deleted", "kept"}``, plus ``cleanup_pending`` and
    ``settling`` when any job was kept for those reasons."""
    cutoff = datetime.now(UTC) - timedelta(days=max(0.0, older_than_days))
    deleted: list[str] = []
    kept: list[str] = []
    cleanup_pending: list[str] = []
    settling: list[str] = []

    def prunable(manifest: Manifest) -> bool:
        try:
            updated = datetime.fromisoformat(manifest.updated_at.replace("Z", "+00:00"))
        except ValueError:
            updated = cutoff
        # An unacknowledged uncertain create is kept: the job is the only
        # record that a batch may exist and be billing.
        finished = manifest.status == JobStatus.COMPLETED or (
            manifest.status == JobStatus.FAILED
            and not manifest.open_records()
            and not manifest.uncertain_records()
        )
        return finished and updated <= cutoff

    def body(store: BatchJobStore) -> dict[str, Any]:
        # Decided again on the manifest as stored now, under the lease: the
        # listing may be stale (a resume may have run since).
        manifest = store.load()
        if not prunable(manifest):
            return {"outcome": PruneOutcome.KEPT}
        if waiting := settling_records(manifest):
            # A deadline cancel not yet settled: the job is the only record
            # of what it may still bill. Reconciled once it ends.
            settled = [reconcile_settling(workspace, record)[0] for record in waiting]
            if any(state != RecordState.DROPPED for state in settled):
                store.save(manifest, touch=False)
                return {"outcome": PruneOutcome.SETTLING}
        if owed := owed_cleanups(manifest):
            states = [retry_cleanup(workspace, record)[0] for record in owed]
            if any(state != CleanupState.DONE for state in states):
                store.save(manifest, touch=False)
                return {"outcome": PruneOutcome.CLEANUP_PENDING}
        _bill_unbilled(store, manifest)
        store.delete()
        return {"outcome": PruneOutcome.DELETED}

    for listed in list_jobs(workspace):
        job_id = listed.job_id
        if not prunable(listed):
            kept.append(job_id)
            continue
        try:
            # The job's lease, as `cancel` and `delete` take it: a resume that
            # holds it keeps the job, and none can start while prune works.
            outcome = _with_lease(workspace, job_id, "prune", body)["outcome"]
        except BatchJobBusy:
            outcome = PruneOutcome.KEPT
        except BatchJobNotFound:
            continue  # deleted by someone else meanwhile
        if outcome == PruneOutcome.DELETED:
            deleted.append(job_id)
            continue
        kept.append(job_id)
        if outcome == PruneOutcome.SETTLING:
            settling.append(job_id)
        elif outcome == PruneOutcome.CLEANUP_PENDING:
            cleanup_pending.append(job_id)
    out: dict[str, Any] = {"deleted": deleted, "kept": kept}
    if cleanup_pending:
        out["cleanup_pending"] = cleanup_pending
    if settling:
        out["settling"] = settling
    return out
