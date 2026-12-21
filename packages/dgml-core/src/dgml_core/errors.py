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

"""Custom exceptions and persistent error records.

Every class carries a stable ``code``, and every code has a row in
``docs/cli-reference.md``; ``tests/test_error_codes.py`` pins both directions,
so add the row in the same change as the class.

Two kinds of code here are never raised — worth knowing before deleting one as
dead:

- *Soft-failure carriers* (:class:`GenerationFailed`,
  :class:`LabelModelUnreachable`) name a per-item failure that lands in a
  results payload. Callers read ``TheClass.code``.
- *CLI-layer codes* have no class at all. ``INTERNAL_ERROR`` is permanently one
  (it exists for exceptions that are *not* a :class:`DgmlError`).
  ``NO_FILES`` is a domain precondition that becomes a class when its
  operation moves out of ``cli.py`` (as ``EMPTY_DOCSET`` became
  :class:`EmptyDocSet` when ``docset generate`` did).

Three batch-job signals, :class:`BatchPending`,
:class:`BatchJobNondeterministic` and :class:`BatchJobLeaseLost`, derive from
``BaseException`` rather than :class:`DgmlError`, so per-item ``except
Exception`` handlers cannot swallow them; they still carry a ``code``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from . import layout

if TYPE_CHECKING:
    from .storage import Workspace


class DgmlError(Exception):
    """Base class for all DGML errors. Carries a stable ``code`` for the CLI.

    ``usage`` and ``stats`` are set when the error ends a value extraction
    (:func:`dgml_core.grounded.extract_values`, and so ``extract_file`` /
    ``add_file_and_extract``) after it may have spent money: they carry what
    the run got done — the same shapes ``ExtractionResult.usage`` / ``.stats``
    have on success — so a caller that persists no telemetry can still account
    for a failed run. Both are ``None`` for every other error, and when they
    could not be built. Errors that are not a ``DgmlError`` (a bug, a raw
    storage exception) never carry them.
    """

    code: str = "DGML_ERROR"
    usage: dict[str, Any] | None = None
    stats: dict[str, Any] | None = None

    def __reduce__(self) -> tuple[Any, ...]:
        # ``Exception.__reduce__`` rebuilds via ``cls(*args)`` — the message
        # alone — so a subclass with required keyword arguments would come back
        # from a pickle or ``copy.deepcopy`` as a ``TypeError``. Rebuild without
        # ``__init__`` and restore the instance state instead; nothing per class.
        return (_blank, (type(self),), {"args": self.args, **vars(self)})


def _blank(cls: type[DgmlError]) -> DgmlError:
    return cls.__new__(cls)


class WorkspaceNotInitialized(DgmlError):
    """A workspace was addressed but has no config, so it cannot be opened.

    ``workspace`` is the one that could not be opened — required, so a handler
    never has to re-resolve it from whatever was addressed."""

    code = "WORKSPACE_NOT_INITIALIZED"

    def __init__(self, message: str, *, workspace: Workspace) -> None:
        super().__init__(message)
        self.workspace = workspace


class NotFoundError(DgmlError):
    code = "NOT_FOUND"


class DocSetNotFound(NotFoundError):
    code = "DOCSET_NOT_FOUND"


class FileNotFound(NotFoundError):
    code = "FILE_NOT_FOUND"


class ConflictErrorKind(StrEnum):
    """What a :class:`ConflictError` collided with (its ``kind``).

    ``HASH`` / ``PATH`` are the :class:`dgml_core.files.ConflictKind` matches
    :meth:`~dgml_core.files.FileStore.add` refuses under ``on_conflict=error``;
    ``ID`` is a caller-chosen File or DocSet id already held; ``WORKSPACE`` is a workspace
    id or path already taken. Wider than ``ConflictKind``, which names only the
    matches an ``AddFileResult`` can report.
    """

    HASH = "hash"
    PATH = "path"
    ID = "id"
    WORKSPACE = "workspace"


class ConflictError(DgmlError):
    code = "CONFLICT"

    def __init__(self, message: str, *, kind: ConflictErrorKind, existing_id: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.existing_id = existing_id


class UnsupportedFileType(DgmlError):
    code = "UNSUPPORTED_FILE_TYPE"


class InvalidPDF(DgmlError):
    code = "INVALID_PDF"


class MissingExtra(DgmlError):
    """An optional dependency group (a ``dgml[<extra>]``) is not installed.

    ``extra`` is the name in ``pip install dgml[<extra>]``; ``distribution`` is
    the package whose import failed, where known. Fields rather than prose so a
    caller can offer the install without re-parsing the message.

    Not :class:`EngineNotAvailable`, which is the configured PDF engine failing
    to run — ghostscript, its default, is a system binary and no extra at all.
    """

    code = "MISSING_EXTRA"

    def __init__(self, message: str, *, extra: str, distribution: str | None = None) -> None:
        super().__init__(message)
        self.extra = extra
        self.distribution = distribution


class EngineNotAvailable(DgmlError):
    """The configured PDF engine cannot run — its binary or Python package is
    not installed. Raised for either capability (rendering or slicing), since
    both come from one engine. Subclassed by :class:`GhostscriptNotFound`;
    catch this base to handle "engine missing" uniformly across providers."""

    code = "ENGINE_NOT_AVAILABLE"


class GhostscriptNotFound(EngineNotAvailable):
    code = "GHOSTSCRIPT_NOT_FOUND"


class PageRenderFailed(DgmlError):
    code = "PAGE_RENDER_FAILED"


class PdfSliceFailed(DgmlError):
    code = "PDF_SLICE_FAILED"


class TextExtractionFailed(DgmlError):
    code = "TEXT_EXTRACTION_FAILED"


class InvalidArgument(DgmlError):
    code = "INVALID_ARGUMENT"


class CorruptMetadata(DgmlError):
    code = "CORRUPT_METADATA"


class ModelsConfigInvalid(DgmlError):
    """The ``[models]`` block is malformed.

    A non-string value, a non-table section, or an unknown ``family``."""

    code = "MODELS_CONFIG_INVALID"


class LegacyConfigPresent(DgmlError):
    """A pre-migration ``config.json`` is the only config present; the format is
    now TOML. Surfaced so the user runs ``dgml init`` to migrate."""

    code = "LEGACY_CONFIG_PRESENT"


class StorageConfigInvalid(DgmlError):
    """Malformed ``storage`` section (bad shape or provider option fields)."""

    code = "STORAGE_CONFIG_INVALID"


class StorageProviderUnresolvable(DgmlError):
    """A ``storage.provider`` dotted path is malformed, not importable, or does
    not resolve to a :class:`~dgml_core.storage_service.StorageService` subclass."""

    code = "STORAGE_PROVIDER_UNRESOLVABLE"


class WorkspacesConfigInvalid(DgmlError):
    """The ``[workspaces]`` table — the machine's store of workspaces — is malformed,
    or a provider was handed an option it does not accept."""

    code = "WORKSPACES_CONFIG_INVALID"


class WorkspaceNotFound(NotFoundError):
    """``--workspace <id>`` named something the machine's store of workspaces does not
    hold and that is not an existing directory either.

    Deliberately an error rather than a fallthrough to path resolution: with both
    places looked in and neither answering, the likeliest explanation is a typo in an
    id, and resolving to a path would silently turn that typo into a new directory in
    the working directory."""

    code = "WORKSPACE_NOT_FOUND"


class WorkspacesUnavailable(DgmlError):
    """The machine's store of workspaces could not be reached.

    Its own code because it is the ordinary operational failure of a networked store —
    the server is down, the host is wrong, the VPN is off — and every command needs that
    store to find a workspace. Left as an ``INTERNAL_ERROR`` it arrives as a wall of
    driver text with nothing actionable in it."""

    code = "WORKSPACES_UNAVAILABLE"


class WorkspacesWriteConflict(DgmlError):
    """Another writer changed this workspace's ``config.toml`` since it was read.

    Not a :class:`ConflictError` — that carries ``kind``/``existing_id`` for a
    duplicate *file or docset*, which does not apply. A workspace's config is written
    read-modify-write over the whole file text, so a lost update would discard the
    other writer's ``[storage]`` table and comments, not merely the field being
    written; a backend that can detect this raises rather than silently winning."""

    code = "WORKSPACES_WRITE_CONFLICT"


class StorageBackendMismatch(DgmlError):
    """The ``[storage]`` config a workspace resolves differs from the
    ``storage_fingerprint`` sealed in its ``config.toml`` — its data is on the
    previously sealed backend. Moving a workspace's store is a migration, not a config
    edit; ``dgml workspace reseal`` accepts an intentional change."""

    code = "STORAGE_BACKEND_MISMATCH"


class WorkspaceMigrationFailed(DgmlError):
    """A pending workspace-schema migration could not be applied.

    Migrations run automatically on open, so this is nearly always a
    permissions problem (a read-only mount). Failing loudly is deliberate:
    an un-migrated workspace reads as structurally valid but incomplete —
    e.g. pre-``assignment.json`` DocSet assignments would silently list as
    empty — and a wrong answer is worse than a refusal."""

    code = "WORKSPACE_MIGRATION_FAILED"


class PdfConfigInvalid(DgmlError):
    code = "PDF_CONFIG_INVALID"


class OcrConfigInvalid(DgmlError):
    code = "OCR_CONFIG_INVALID"


class OcrConfigMissing(DgmlError):
    code = "OCR_CONFIG_MISSING"


class TextExtractionConfigInvalid(DgmlError):
    code = "TEXT_EXTRACTION_CONFIG_INVALID"


class StyleConfigInvalid(DgmlError):
    code = "STYLE_CONFIG_INVALID"


class ConversionConfigInvalid(DgmlError):
    code = "CONVERSION_CONFIG_INVALID"


class ConversionFailed(DgmlError):
    code = "CONVERSION_FAILED"


# The ``operation`` a converter's failure is recorded under at ``file add``.
CONVERT_TO_PDF_OPERATION = "convert_to_pdf"


class AuthError(DgmlError):
    code = "AUTH_ERROR"


class ModelNotSupported(DgmlError):
    """An LLM model id litellm doesn't recognize — usually a misspelling, a
    wrong/absent provider prefix, or a model this litellm version doesn't know.
    Checked up front so a bad id surfaces clearly instead of as a confusing
    downstream parameter error at call time."""

    code = "MODEL_NOT_SUPPORTED"


class EmptyModelResponse(DgmlError):
    """A litellm.completion call returned successfully but carried no choices
    (zero candidates / zero completion tokens). Observed intermittently with
    Gemini and normally transient — the caller retries first and only raises
    this once an empty response persists across every attempt, so it surfaces
    clearly instead of as a downstream ``choices[0]`` IndexError."""

    code = "EMPTY_MODEL_RESPONSE"


class OcrFailed(DgmlError):
    code = "OCR_FAILED"


class BatchUnavailable(DgmlError):
    """Batch mode was requested for a model it cannot serve.

    Raised at resolve time — before any request is sent — when the model's
    provider (as litellm resolves it) has no registered batch backend, or the
    backend's optional dependency is not installed. The message names the
    model and the provider; for an unregistered provider it lists the
    providers that do have a backend, and for a missing dependency it quotes
    the install hint the backend registered, when it registered one. Batch
    mode never falls back to a full-price synchronous run.
    """

    code = "BATCH_UNAVAILABLE"


class BatchExecutionFailed(DgmlError):
    """A submitted batch could not be brought to completion.

    Raised by the batch executor when a batch is still not finished after the
    executor's polling deadline (it is cancelled first so no further spend
    accrues), when the provider accepted none of a wave's batches, or when a
    batch create's outcome is unknown or was refused at the account's rate
    limit or quota. A per-request failure inside an otherwise delivered batch
    is NOT this error: those are retried or executed synchronously.
    """

    code = "BATCH_EXECUTION_FAILED"


class BatchJobNotFound(DgmlError):
    """No batch job with the given id exists in this workspace (``--job`` or a
    ``dgml batch`` subcommand named one that was never created here)."""

    code = "BATCH_JOB_NOT_FOUND"


class BatchJobInvalid(DgmlError):
    """A batch job cannot be used the way it was asked to be: resuming a job
    that already completed, continuing it with a different command than the one
    that created it, running it again while it has an unacknowledged
    ``uncertain`` batch create (the batch may exist; ``dgml batch cancel``
    acknowledges it), or ``--job``/``--no-wait`` without batch mode."""

    code = "BATCH_JOB_INVALID"


class BatchJobBusy(DgmlError):
    """Another process holds this batch job's lease (it is resuming, polling or
    canceling the job right now). Retry once it finishes, or after the lease
    expires; ``dgml batch unlock <job_id>`` breaks a lease left by a process
    that died."""

    code = "BATCH_JOB_BUSY"


class BatchJobLeaseLost(BaseException):
    """This run lost its batch job's lease while running: the lease was broken
    (``dgml batch unlock``) or taken by another process. So that only one
    runner drives a job at a time, a run that finds its lease gone stops at
    once — before its next provider submission, synchronous model call or
    manifest write — and leaves the job to the lease's holder. Nothing it
    already submitted is lost: every batch it created is recorded in the job.

    Same ``code`` as :class:`BatchJobBusy` (the job is in use by another
    process). A :class:`BaseException`, like :class:`BatchJobNondeterministic`,
    so the pipeline's per-item ``except Exception`` catch-alls cannot turn it
    into a soft failure and let the run carry on."""

    code = "BATCH_JOB_BUSY"


class BatchJobNondeterministic(BaseException):
    """A resumed batch job would pay again for work it already has in flight.

    Raised, before anything is submitted, when a resume's requests for a stage
    match nothing the job stored or has in flight while the job still has an
    open provider batch at those very positions — the signature of an input
    that is rebuilt differently on every run, which would otherwise submit
    (and bill) the same wave once per resume. The message names the stage and
    the units. If an input really did change on purpose, cancel the job's open
    batches (``dgml batch cancel <job_id>``) and resume.

    Not a :class:`DgmlError` (nor an :class:`Exception`), for the same reason
    as :class:`BatchPending`: the pipeline's per-document catch-alls turn any
    ``Exception`` into a soft per-file error and the command would carry on.
    The guard travels past them to the CLI, which reports it as the run's one
    outcome (an error envelope, exit 1). Once it fires, the job session also
    refuses every further provider call
    (:meth:`dgml_core.batch.jobs.JobSession.refuse_if_halted`)."""

    code = "BATCH_JOB_NONDETERMINISTIC"


class BatchPending(BaseException):
    """A ``--no-wait`` batch run submitted its work and stopped to wait.

    Not a :class:`DgmlError` or even an :class:`Exception`: the pipeline has
    many per-document "a failure must never lose the output" catch-alls that
    turn any ``Exception`` into a soft per-file error. A paused job is not a
    failure, so it travels past them like ``KeyboardInterrupt`` does, up to the
    CLI, which reports the job id as a success payload.
    """

    code = "BATCH_PENDING"

    def __init__(self, job_id: str, *, submitted_batches: int, requests_in_flight: int) -> None:
        super().__init__(f"batch job {job_id} is waiting on the provider")
        self.job_id = job_id
        self.submitted_batches = submitted_batches
        self.requests_in_flight = requests_in_flight


class TimeLimitExceeded(BaseException):
    """The operation's time limit (:func:`dgml_core.time_limit`, the CLI's
    ``--time-limit``) ran out: no time was left for the next model call, or for
    retrying one that failed. Raised before the request is sent, or after an
    attempt the limit cut short, so nothing is left running when it propagates.

    A :class:`BaseException`, like :class:`BatchPending`, so the pipeline's
    per-file ``except Exception`` catch-alls cannot turn it into a soft
    per-file error and let the run carry on past its limit. ``limit_s`` is the
    limit as it was set."""

    code = "TIME_LIMIT_EXCEEDED"

    def __init__(self, limit_s: float) -> None:
        super().__init__(f"the time limit of {limit_s:g}s ran out")
        self.limit_s = limit_s

    def __reduce__(self) -> tuple[Any, ...]:
        # The default rebuilds from ``args`` (the message), not ``limit_s``.
        return (type(self), (self.limit_s,))


class ClassificationConfigMissing(DgmlError):
    code = "CLASSIFICATION_CONFIG_MISSING"


class ClassificationConfigInvalid(DgmlError):
    code = "CLASSIFICATION_CONFIG_INVALID"


class ClassificationFailed(DgmlError):
    code = "CLASSIFICATION_FAILED"


class NoExistingDocSets(DgmlError):
    """Assign-only classification was asked for in a workspace with no DocSets.

    A precondition, not a runtime failure: ``--auto-classify existing`` must
    place the file in an existing DocSet, so with none to choose from there is
    no outcome it could produce. Raised rather than silently degrading to
    "unassigned", which is what the mode exists to avoid.
    """

    code = "NO_EXISTING_DOCSETS"


class ClusteringConfigInvalid(DgmlError):
    code = "CLUSTERING_CONFIG_INVALID"


class IncrementalWithoutClusters(DgmlError):
    """``dgml cluster --mode incremental`` with no existing DocSets to grow."""

    code = "INCREMENTAL_WITHOUT_CLUSTERS"


class AttestationInvalid(DgmlError):
    code = "ATTESTATION_INVALID"


class SchemaNotFound(NotFoundError):
    code = "SCHEMA_NOT_FOUND"


class GuidanceNotFound(NotFoundError):
    """The docset has no extraction guidance (``extraction-guidance.md``)."""

    code = "GUIDANCE_NOT_FOUND"


class DgmlNotFound(NotFoundError):
    """The file is assigned to the docset, but its ``<stem>.dgml.xml`` has not
    been written yet (neither ``docset generate`` nor ``extraction extract`` ran)."""

    code = "DGML_NOT_FOUND"


class ValuesNotFound(NotFoundError):
    """The pair has no extracted values (no ``dg:extraction`` element in its
    ``<stem>.dgml.xml``) — ``extraction extract`` has not run for it."""

    code = "VALUES_NOT_FOUND"


class SchemaInvalid(DgmlError):
    code = "SCHEMA_INVALID"


class GroundedConfigMissing(DgmlError):
    code = "GROUNDED_CONFIG_MISSING"


class GroundedConfigInvalid(DgmlError):
    code = "GROUNDED_CONFIG_INVALID"


class EmptyDocSet(DgmlError):
    """Generation was pointed at a DocSet that exists but has no files assigned."""

    code = "EMPTY_DOCSET"


class GenerationConfigMissing(DgmlError):
    code = "GENERATION_CONFIG_MISSING"


class GenerationConfigInvalid(DgmlError):
    code = "GENERATION_CONFIG_INVALID"


class SchemaGenerationFailed(DgmlError):
    code = "SCHEMA_GENERATION_FAILED"


class GenerationFailed(DgmlError):
    # Never raised — a file that produced no output is a per-item `failed` entry
    # in `docset generate`'s results, not an abort of the whole batch. Exists so
    # that payload draws its `code` from this registry, exactly as
    # `LabelModelUnreachable` below does for `label_error`.
    code = "GENERATION_FAILED"


class ValuesExtractionFailed(DgmlError):
    """Value extraction could not finish. Out of
    :func:`dgml_core.grounded.extract_values` it carries the run's partial
    ``usage`` / ``stats`` (see :class:`DgmlError`)."""

    code = "VALUES_EXTRACTION_FAILED"


class ExtractorConfigInvalid(DgmlError):
    """An ``[extractors.<name>]`` config table is malformed, has a bad name, or
    names a class that cannot be imported, is not a
    :class:`~dgml_core.extractor.ValueExtractor`, or rejects its options. A
    malformed table is raised at config load, for every table; a class or
    option problem when a docset bound to the extractor is extracted (the class
    is imported then, not at load). Never falls back."""

    code = "EXTRACTOR_CONFIG_INVALID"


class ExtractorNotConfigured(DgmlError):
    """A docset names a custom extractor that no ``[extractors.<name>]`` table
    defines. Raised before the file is read; never falls back."""

    code = "EXTRACTOR_NOT_CONFIGURED"


class ExtractorFailed(ValuesExtractionFailed):
    """A custom extractor raised (or its construction did). A subclass of
    :class:`ValuesExtractionFailed`, so every caller that handles that class
    handles this one; with ``fallback = true`` (the default) dgml's own pipeline
    runs instead and this is only logged."""

    code = "EXTRACTOR_FAILED"


class ExtractorOutputInvalid(ValuesExtractionFailed):
    """A custom extractor returned a tree that fails
    :func:`dgml_core.extractor.validate_extractor_output`. The message lists up
    to ten problems, each with its path. Falls back like
    :class:`ExtractorFailed`."""

    code = "EXTRACTOR_OUTPUT_INVALID"


class GroundingFailed(DgmlError):
    code = "GROUNDING_FAILED"


class LinkPlanFailed(DgmlError):
    """The semantic-link model answered, but the answer could not be used —
    undecodable even item-wise, or a reviewer reply carrying no verdict for any
    candidate. Raised rather than returned as an empty plan: the caller
    content-addresses what it gets back, so a transport-level accident returned
    as "this document has no links" would be cached under the document's key and
    never retried."""

    code = "LINK_PLAN_FAILED"


class LabelModelUnreachable(DgmlError):
    # Never raised — labeling must never propagate, or it would discard a good
    # transcription. Exists so the per-file `label_error` payload surfaced by
    # `docset generate` draws its `code` from this registry (mirroring how
    # `grounding_error` reads `code` off a raised DgmlError).
    code = "LABEL_MODEL_UNREACHABLE"


class ChainConfigError(DgmlError):
    code = "CHAIN_CONFIG"


class ChainRpcFailed(DgmlError):
    code = "CHAIN_RPC"


class ChainTxReverted(DgmlError):
    code = "CHAIN_TX_REVERTED"


class WalletKeyMissing(DgmlError):
    code = "WALLET_KEY_MISSING"


class RecordNotFound(NotFoundError):
    code = "RECORD_NOT_FOUND"


class RegistryNotFound(NotFoundError):
    code = "REGISTRY_NOT_FOUND"


@dataclass
class RecordedError:
    """A persistent record of a fatal failure for a file or docset.

    ``permanent=True`` errors are skipped by ``dgml check`` until cleared
    with ``--retry-errors``. Use this for failures re-running cannot fix
    (corrupt PDF, missing system dependency, etc.).
    """

    operation: str
    message: str
    occurred_at: str
    permanent: bool = True

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> RecordedError:
        return cls(
            operation=data["operation"],
            message=data["message"],
            occurred_at=data["occurred_at"],
            permanent=bool(data.get("permanent", True)),
        )


def now_iso() -> str:
    """Current UTC time as an ISO-8601 string with second resolution."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def short_error_message(exc: BaseException, *, limit: int = 300) -> str:
    """Compact, single-line ``Type: message`` summary of an exception.

    For machine-readable JSON payloads, where the full text — which for
    LLM-provider errors can be a wall of nested JSON — would bloat the
    output. Whitespace (including newlines) is collapsed to single spaces
    and the result is capped at ``limit`` characters. The untruncated
    detail still reaches stderr under ``--verbose``.
    """
    detail = " ".join(str(exc).split())
    label = type(exc).__name__
    summary = f"{label}: {detail}" if detail else label
    if len(summary) > limit:
        return summary[: limit - 3] + "..."
    return summary


def load_recorded_errors(workspace: Workspace, file_id: str) -> list[RecordedError]:
    try:
        doc = workspace.docs.get_doc(layout.Collection.ERRORS, file_id)
    except CorruptMetadata:
        # Graceful: a corrupt errors.json should not block the consistency
        # check that reads it. Treat as "no errors recorded" — the caller
        # will (re)record any new failures it detects.
        return []
    if doc is None:
        return []
    return [RecordedError.from_json(item) for item in doc.get("errors", [])]


def append_recorded_error(workspace: Workspace, file_id: str, err: RecordedError) -> None:
    existing = load_recorded_errors(workspace, file_id)
    existing.append(err)
    workspace.docs.put_doc(
        layout.Collection.ERRORS, file_id, {"errors": [e.to_json() for e in existing]}
    )


def clear_recorded_errors(
    workspace: Workspace, file_id: str, operations: Iterable[str] | None = None
) -> int:
    """Delete recorded errors. If ``operations`` is given, only those are
    removed. Returns the number of errors removed."""
    existing = load_recorded_errors(workspace, file_id)
    if not existing:
        return 0
    if operations is None:
        workspace.docs.delete_doc(layout.Collection.ERRORS, file_id)
        return len(existing)
    ops = set(operations)
    keep = [e for e in existing if e.operation not in ops]
    if not keep:
        workspace.docs.delete_doc(layout.Collection.ERRORS, file_id)
    else:
        workspace.docs.put_doc(
            layout.Collection.ERRORS, file_id, {"errors": [e.to_json() for e in keep]}
        )
    return len(existing) - len(keep)
