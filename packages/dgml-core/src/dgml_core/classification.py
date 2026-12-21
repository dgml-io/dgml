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

"""LLM-based auto-classification of newly added Files into DocSets.

When ``dgml file add --auto-classify`` is used, this module:

1. Loads the ``classification`` section of ``<workspace>/config.toml``.
2. Gathers a small number of rendered page images from the new file plus
   the id/name/description of each existing DocSet.
3. Calls the configured vision LLM via :mod:`litellm` with
   ``tool_choice="required"``. What it may choose depends on the
   :class:`ClassifyMode`: by default (``existing-or-new``) it picks between
   assign-to-existing and propose-a-new-one; in ``existing`` mode it picks
   between assign-to-existing and declining (no existing DocSet fits); in
   ``existing-forced`` mode it may only assign, to the closest DocSet.

The CLI treats every failure path here as a *soft fail*: the file record
is kept, ``classification.error`` is populated in the response payload,
and exit code stays 0. We surface failures by raising the exception types
below; the CLI layer is responsible for converting them to soft-fail
payload fields.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from .config import load_merged_config
from .docsets import DocSetStore
from .errors import (
    AuthError,
    ClassificationConfigInvalid,
    ClassificationConfigMissing,
    ClassificationFailed,
    NoExistingDocSets,
)
from .llm import (
    CallResult,
    LLMConfig,
    LLMSteps,
    describe_call_failure,
    drive,
    steps_with_tools,
)
from .models import DocSet
from .models_config import ConfigSection, Tier, resolve_tiered_model
from .storage import Workspace
from .usage import UsageOperation
from .utils import gather_file_pages, image_to_data_url

if TYPE_CHECKING:
    # Type-only: the batch package imports litellm, which upstream keeps off
    # the deterministic import path; it is imported lazily where it is used.
    from .batch import BatchExecutor

logger = logging.getLogger(__name__)

DEFAULT_MAX_PAGES = 3
DEFAULT_NAMING_ATTEMPTS = 1

_TOOL_ASSIGN = "assign_to_existing_docset"
_TOOL_CREATE = "create_new_docset"
_TOOL_NO_MATCH = "no_matching_docset"


class ClassifyMode(StrEnum):
    """Which DocSets auto-classification is allowed to route a file into.

    ``EXISTING_OR_NEW`` is the historical (and default) behavior: assign to an
    existing DocSet when one fits, otherwise create one.

    ``EXISTING`` restricts the LLM to DocSets that already exist. It never
    creates a DocSet: it assigns the file to an existing one when that DocSet
    fits, and otherwise declines (decision ``"none"``), leaving the file
    unassigned for the caller to handle. That makes it usable as a fallback
    router — a host that classifies with its own logic first can ask DGML
    "does this belong in one of my DocSets?" and get "no" for an off-type
    document instead of a confident wrong answer. With no DocSets to choose
    from it raises :class:`~dgml_core.errors.NoExistingDocSets`.

    ``EXISTING_FORCED`` is what ``EXISTING`` meant before it could decline:
    the LLM must pick the closest existing DocSet even when the fit is poor,
    so every file lands somewhere and an off-type document gets a confident
    wrong answer. Use it only when the caller already knows every file belongs
    in one of the workspace's DocSets. With a single DocSet the answer is
    already determined and the LLM is not called; with none it raises
    :class:`~dgml_core.errors.NoExistingDocSets`.
    """

    EXISTING = "existing"
    EXISTING_FORCED = "existing-forced"
    EXISTING_OR_NEW = "existing-or-new"


class DecisionKind(StrEnum):
    """What a :class:`ClassificationDecision` resolved to.

    ``EXISTING`` assigns the file to a DocSet that already exists. ``NEW``
    proposes a DocSet to create for it, and is reachable only under
    :attr:`ClassifyMode.EXISTING_OR_NEW`. ``NONE`` declines because no existing
    DocSet fits, and is reachable only under :attr:`ClassifyMode.EXISTING`.

    A ``StrEnum``, so a member is the literal ``decision`` value that
    auto-classification's JSON output carries.
    """

    EXISTING = "existing"
    NEW = "new"
    NONE = "none"


_NEW_DOCSET_INSTRUCTION_BULLETS = "\n".join(
    [
        "  - a short, document-type-specific name (2-5 words; prefer the "
        'document\'s own type, e.g. "Property Tax Bill" or "PILOT '
        'Agreement", not a topical bucket like "Property Tax Records"),',
        "  - a one-sentence description of what kind of document this is, and",
        "  - a list of 3-7 concrete questions answerable from the first "
        "pages of this kind of document. These define the DocSet for "
        "future classification — prefer specific, type-discriminating "
        "questions over generic ones.",
    ]
)


@dataclass(frozen=True)
class ClassificationConfig:
    """Parsed ``classification`` section of the workspace config.

    By construction this object is well-formed: :func:`load_classification_config`
    validates each field before returning.

    API key resolution: literal ``api_key`` > env-name lookup via
    ``api_key_env`` > litellm's per-provider default env var
    (``GEMINI_API_KEY`` for ``gemini/...``, etc.). Setting both
    ``api_key`` and ``api_key_env`` is a config error.

    ``naming_attempts`` is the default ``attempts`` for
    :func:`propose_new_docset_for_files` — how many independent proposals to
    request before returning the modal one. It costs tokens linearly, so it
    stays at 1 unless the workspace opts in.
    """

    model: str
    max_pages: int = DEFAULT_MAX_PAGES
    api_key: str | None = field(default=None, repr=False)
    api_key_env: str | None = None
    api_base: str | None = None
    naming_attempts: int = DEFAULT_NAMING_ATTEMPTS


@dataclass(frozen=True)
class ClassificationDecision:
    """The LLM's decision: assign to an existing DocSet, create a new one, or
    (only under :class:`ClassifyMode.EXISTING`) decline because none fits.

    For ``"existing"`` only ``existing_docset_id`` is populated; for ``"new"``
    only (``new_name``, ``new_description``, ``new_key_questions``); for
    ``"none"`` neither, though ``reason`` carries the LLM's one-line
    explanation of why nothing fit. Validated at construction by
    :func:`classify_file`. ``"new"`` is reachable only under
    :class:`ClassifyMode.EXISTING_OR_NEW` and ``"none"`` only under
    :class:`ClassifyMode.EXISTING`.

    ``confidence`` is populated only by the multi-attempt path — see
    :func:`propose_new_docset_for_files` with ``attempts >= 2``. It is the share
    of independent attempts that landed on the *returned* name, in ``(0, 1]``:
    an ordinal robustness signal about the naming, not a calibrated probability,
    and unrelated to how confident the clusterer was about the grouping.
    """

    decision: DecisionKind
    existing_docset_id: str | None = None
    new_name: str | None = None
    new_description: str | None = None
    new_key_questions: tuple[str, ...] = ()
    confidence: float | None = None
    reason: str | None = None


def load_classification_config(workspace: Workspace) -> ClassificationConfig:
    """Resolve the classification model (``classification.model`` override →
    ``[models].light`` tier) and its credentials from the merged config.

    Raises :class:`ClassificationConfigMissing` when neither the override nor a
    tier names a model; :class:`ClassificationConfigInvalid` when the section is
    malformed.
    """
    merged = load_merged_config(workspace)
    rm = resolve_tiered_model(
        merged,
        section_name=ConfigSection.CLASSIFICATION,
        tier=Tier.LIGHT,
        invalid=ClassificationConfigInvalid,
        missing=ClassificationConfigMissing,
    )

    section = merged.get(ConfigSection.CLASSIFICATION)
    sec: dict[str, Any] = section if isinstance(section, dict) else {}
    max_pages_raw = sec.get("max_pages", DEFAULT_MAX_PAGES)
    if not isinstance(max_pages_raw, int) or isinstance(max_pages_raw, bool) or max_pages_raw < 1:
        raise ClassificationConfigInvalid(
            "'classification.max_pages' must be a positive integer if set"
        )

    attempts_raw = sec.get("naming_attempts", DEFAULT_NAMING_ATTEMPTS)
    if not isinstance(attempts_raw, int) or isinstance(attempts_raw, bool) or attempts_raw < 1:
        raise ClassificationConfigInvalid(
            "'classification.naming_attempts' must be a positive integer if set"
        )

    return ClassificationConfig(
        model=rm.model,
        max_pages=max_pages_raw,
        api_key=rm.api_key,
        api_key_env=rm.api_key_env,
        api_base=rm.api_base,
        naming_attempts=attempts_raw,
    )


def classify_file(
    workspace: Workspace,
    file_id: str,
    *,
    config: ClassificationConfig,
    docsets: list[DocSet] | None = None,
    mode: ClassifyMode = ClassifyMode.EXISTING_OR_NEW,
    record_usage: bool = False,
) -> ClassificationDecision:
    """Ask the configured vision LLM to classify ``file_id`` into a DocSet.

    The tools on offer, and so the possible decisions, depend on ``mode``:

    - :attr:`ClassifyMode.EXISTING_OR_NEW` (default): assign the file to an
      existing DocSet (``"existing"``) or propose a new one (``"new"``).
    - :attr:`ClassifyMode.EXISTING`: assign the file to an existing DocSet
      that fits (``"existing"``) or decline (``"none"``) — the file stays
      unassigned. Fit is judged by document type, from each DocSet's
      description (or its name, when it has none); key questions only break
      ties between DocSets that both fit. Because declining is a possible
      answer, the LLM is called even when only one DocSet exists.
    - :attr:`ClassifyMode.EXISTING_FORCED`: assign the file to the closest
      existing DocSet (always ``"existing"``). With exactly one DocSet that is
      the only possible answer, so the LLM is not called at all.

    ``docsets`` is the list of existing DocSets to classify against. When
    omitted it is read fresh from the workspace. Bulk callers (e.g.
    ``dgml file add <dir> --auto-classify``) pass an explicit list they
    maintain across the run — reading the store once and appending each
    newly-created DocSet — so per-file disk scans are avoided while
    DocSets created earlier in the run stay visible to later files.

    Raises :class:`ClassificationFailed` for any non-auth failure
    (missing images, malformed LLM response, network error).
    Raises :class:`AuthError` when ``config.api_key_env`` names an env var
    that isn't set.
    Raises :class:`NoExistingDocSets` when ``mode`` only routes into existing
    DocSets and the workspace has none — there is no decision to make, and the
    assign tool would have no valid id to enumerate.
    """
    if docsets is None:
        docsets = DocSetStore(workspace).list_all()
    if mode != ClassifyMode.EXISTING_OR_NEW:
        if not docsets:
            raise NoExistingDocSets(
                "no DocSets to assign to; create one first, or allow "
                "classification to propose a new DocSet"
            )
        if mode == ClassifyMode.EXISTING_FORCED and len(docsets) == 1:
            # Only one possible answer, so there is nothing to decide.
            decision = ClassificationDecision(
                decision=DecisionKind.EXISTING, existing_docset_id=docsets[0].id
            )
            _log_decision(file_id, decision, docsets, mode=mode, by="the only docset, no LLM call")
            return decision
    response = _vision_tool_call(
        workspace,
        [file_id],
        config=config,
        prompt=_build_prompt(docsets, mode=mode),
        tools=_build_tools(docsets, mode=mode),
        record_usage=record_usage,
    )
    decision = _parse_response(response, docsets, mode=mode)
    _log_decision(file_id, decision, docsets, mode=mode, by=config.model)
    return decision


def _log_decision(
    file_id: str,
    decision: ClassificationDecision,
    docsets: list[DocSet],
    *,
    mode: ClassifyMode,
    by: str,
) -> None:
    """One INFO line for what :func:`classify_file` decided, and why when the
    model said.

    Runs after the decision is made, so it must not raise; nothing here can.
    It only reads string fields and builds f-strings, and the optional ones
    (``reason``, the docset's name) are checked for ``None`` before use. The
    rest is lazy ``%s`` arguments, which ``logging`` formats itself."""
    reason = f": {decision.reason}" if decision.reason else ""
    if decision.decision == DecisionKind.EXISTING:
        name = next((d.name for d in docsets if d.id == decision.existing_docset_id), None)
        target = f"docset {decision.existing_docset_id}" + (f" ({name!r})" if name else "")
        logger.info(
            "file %s: classified into %s [mode %s, by %s]%s", file_id, target, mode, by, reason
        )
    elif decision.decision == DecisionKind.NEW:
        logger.info(
            "file %s: classification proposes a new docset %r [mode %s, by %s]%s",
            file_id,
            decision.new_name,
            mode,
            by,
            reason,
        )
    else:
        logger.info(
            "file %s: no existing docset fits [mode %s, by %s]%s", file_id, mode, by, reason
        )


def propose_new_docset_for_files(
    workspace: Workspace,
    file_ids: list[str],
    *,
    config: ClassificationConfig,
    record_usage: bool = False,
    attempts: int | None = None,
) -> ClassificationDecision:
    """Ask the configured vision LLM to propose a new DocSet (name,
    description, and key questions) that ``file_ids`` should anchor.

    Unlike :func:`classify_file`, the caller has already decided a new
    DocSet is warranted — only the ``create_new_docset`` tool is offered,
    so the LLM doesn't have to choose between assign-vs-create. Pages
    from every file in ``file_ids`` are sent (up to ``config.max_pages``
    per file), so the LLM can name a DocSet anchored on the cluster as a
    whole rather than a single example. The caller is responsible for
    capping ``file_ids`` if cost/context is a concern.

    ``attempts`` buys a robustness signal at a linear cost in tokens. When
    omitted it falls back to ``config.naming_attempts``, so a workspace can turn
    the signal on for every cluster without any caller passing it; an explicit
    argument still wins. At ``1`` a single call is made and the decision carries
    no ``confidence``. With ``attempts >= 2`` the proposal is requested that many
    times independently, and the **modal** proposal is returned — the one the
    plurality of attempts agreed on, not whichever came back first — carrying a
    ``confidence`` equal to that plurality's share. A name three attempts out of
    three settled on is one you can create without a human looking; a 2-1 split
    is a coin toss worth surfacing.

    Same failure contract as :func:`classify_file`: raises
    :class:`ClassificationFailed` for missing SDK / no page images on
    any of the files / malformed response / provider error, and
    :class:`AuthError` when ``config.api_key_env`` is set but the env
    var isn't. With ``attempts >= 2`` an individual attempt is allowed to fail:
    agreement is computed over the attempts that succeeded, and the error is
    re-raised only if *every* attempt failed. Otherwise asking for more opinions
    would multiply the exposure to one transient provider hiccup, making the
    robustness feature less robust than not using it.
    """
    if attempts is None:
        attempts = config.naming_attempts
    if attempts < 1:
        raise ValueError(f"attempts must be at least 1, got {attempts}")

    decisions: list[ClassificationDecision] = []
    first_error: Exception | None = None
    for _ in range(attempts):
        try:
            response = _vision_tool_call(
                workspace,
                file_ids,
                config=config,
                prompt=_build_prompt_new_only(),
                tools=[_create_new_docset_tool()],
                record_usage=record_usage,
            )
            name, args = _extract_single_tool_call(response)
            decisions.append(_parse_new_docset_args(name, args))
        except (ClassificationFailed, AuthError) as exc:
            if attempts == 1:
                raise
            first_error = first_error or exc

    if not decisions:
        assert first_error is not None  # attempts >= 1, so we either got one or failed
        raise first_error
    if attempts == 1:
        return decisions[0]
    return _modal_decision(decisions)


def _modal_decision(decisions: list[ClassificationDecision]) -> ClassificationDecision:
    """The proposal the plurality of ``decisions`` agreed on, plus its share.

    Names are compared case- and whitespace-insensitively, so "PILOT Agreement"
    and "pilot   agreement" count as agreement. Ties go to the earliest attempt.
    The share is over the attempts that produced a name — which, since
    :func:`_parse_new_docset_args` rejects a proposal without one, is every
    attempt that did not fail outright.
    """
    counts: dict[str, int] = {}
    for decision in decisions:
        counts[_normalize_name(decision.new_name)] = (
            counts.get(_normalize_name(decision.new_name), 0) + 1
        )
    winner = max(counts, key=lambda key: counts[key])
    # The *returned* decision has to be one from the winning group, or the
    # reported confidence would describe a name we didn't return.
    modal = next(d for d in decisions if _normalize_name(d.new_name) == winner)
    return replace(modal, confidence=counts[winner] / len(decisions))


def _normalize_name(name: str | None) -> str:
    """A name reduced to what matters for agreement: lowercase, single-spaced."""
    return " ".join((name or "").lower().split())


def classify_steps(
    workspace: Workspace,
    file_ids: list[str],
    *,
    config: ClassificationConfig,
    prompt: str,
    tools: list[dict[str, Any]],
    record_usage: bool = False,
) -> tuple[LLMConfig, LLMSteps[CallResult]]:
    """Prepare the classification request without sending it.

    Gathers the rendered page images of every file in ``file_ids`` (up to
    ``config.max_pages`` per file), builds the vision prompt, and returns the
    :class:`LLMConfig` the request bills against together with a pure step
    generator (see :data:`dgml_core.llm.LLMSteps`) that yields the single
    ``tool_choice="required"`` request and returns its :class:`CallResult`.
    Nothing here touches the network: :func:`_vision_tool_call` drives the
    generator synchronously, and a batch driver can collect many of these and
    submit them as one wave.

    The page-image precondition is checked *here*, before any request exists,
    so every driver sees the same :class:`ClassificationFailed` for a file
    with no renderable pages. Credential resolution (``AuthError`` on an unset
    ``api_key_env``) happens here too.
    """
    page_bytes: list[bytes] = []
    for fid in file_ids:
        page_bytes.extend(gather_file_pages(workspace, fid, config.max_pages))
    if not page_bytes:
        raise ClassificationFailed(
            f"no page images found for files {file_ids!r}; "
            "auto-classification requires successfully rendered pages"
        )

    api_key = _resolve_api_key(config)
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for img in page_bytes:
        content.append({"type": "image_url", "image_url": {"url": image_to_data_url(img)}})

    # The driver records one usage row (gated on ``record_usage``) from the
    # context carried on the config; no wrapper needed for this single call.
    llm_config = LLMConfig(
        model=config.model,
        api_key=api_key,
        api_base=config.api_base,
        max_tokens=None,
        workspace=workspace,
        record_usage=record_usage,
        operation=UsageOperation.CLASSIFY,
        context={"file_ids": file_ids},
    )
    steps = steps_with_tools(
        llm_config,
        messages=[{"role": "user", "content": content}],
        tools=tools,
        tool_choice="required",
    )
    return llm_config, steps


def classify_files_batch(
    workspace: Workspace,
    file_ids: list[str],
    *,
    config: ClassificationConfig,
    docsets: list[DocSet],
    executor: BatchExecutor,
    mode: ClassifyMode = ClassifyMode.EXISTING,
    record_usage: bool = False,
) -> dict[str, ClassificationDecision | Exception]:
    """:func:`classify_file` in one of the existing-only modes
    (:attr:`ClassifyMode.EXISTING` or :attr:`ClassifyMode.EXISTING_FORCED`)
    for many files at once, the classification requests submitted as one batch
    wave.

    Only the existing-only modes share one wave, because only there is each
    file's request independent of the others: the prompt and tool list are
    built from *docsets*, and in those modes no file can add to the list. In
    :attr:`ClassifyMode.EXISTING_OR_NEW` a file classified earlier in the run
    can create a DocSet that later files must see, so its requests are
    inherently sequential: :func:`classify_file_batch` sends them one file per
    wave, in order; passing that mode here is a :class:`ValueError`.

    Returns ``{file_id: ClassificationDecision | Exception}`` in *file_ids*
    order. Each entry is what :func:`classify_file` would have returned or
    raised for that file — the same exception type and message — and one file's
    failure never affects another. A batch-machinery failure
    (:class:`~dgml_core.errors.BatchExecutionFailed`) is the entry of every file
    not yet classified when it happened; files already classified keep theirs.
    Under :attr:`ClassifyMode.EXISTING_FORCED` with exactly one DocSet there is
    nothing to decide and no request is made, as in :func:`classify_file`.
    """
    from .batch import Unit, run_stage

    if mode == ClassifyMode.EXISTING_OR_NEW:
        raise ValueError(
            "classify_files_batch classifies independent files; existing-or-new is "
            "sequential (use classify_file_batch per file, in order)"
        )
    if not docsets:
        raise NoExistingDocSets(
            "no DocSets to assign to; create one first, or allow "
            "classification to propose a new DocSet"
        )
    if len(file_ids) != len(set(file_ids)):
        dupes = sorted({f for f in file_ids if file_ids.count(f) > 1})
        raise ValueError(f"file_ids must be unique; duplicated: {dupes}")
    if mode == ClassifyMode.EXISTING_FORCED and len(docsets) == 1:
        only = ClassificationDecision(
            decision=DecisionKind.EXISTING, existing_docset_id=docsets[0].id
        )
        return {fid: only for fid in file_ids}

    prompt = _build_prompt(docsets, mode=mode)
    tools = _build_tools(docsets, mode=mode)
    results: dict[str, ClassificationDecision | Exception] = {}
    units: list[Unit] = []
    configs: dict[str, LLMConfig] = {}  # each file's, for its failure's context
    for fid in file_ids:
        try:
            llm_config, steps = classify_steps(
                workspace,
                [fid],
                config=config,
                prompt=prompt,
                tools=tools,
                record_usage=record_usage,
            )
        except Exception as exc:  # no pages, unset key env: before any request
            results[fid] = exc
            continue
        configs[fid] = llm_config
        units.append(Unit(fid, llm_config, steps))

    outcomes = run_stage(units, executor, stage="classification") if units else {}

    for fid, outcome in outcomes.items():
        if outcome.error is not None and outcome.stage_error:
            # The batch machinery failed before this file's request was served.
            results[fid] = _as_exception(outcome.error)
            continue
        if outcome.error is not None:
            # Same wrapping _vision_tool_call applies to a failed request.
            err = outcome.error
            wrapped = ClassificationFailed(
                f"LLM call failed: {describe_call_failure(err, configs[fid])}"
            )
            wrapped.__cause__ = err
            results[fid] = wrapped
            continue
        try:
            results[fid] = _parse_response(outcome.result.response, docsets, mode=mode)
        except Exception as exc:
            results[fid] = exc
    return {fid: results[fid] for fid in file_ids}


def classify_file_batch(
    workspace: Workspace,
    file_id: str,
    *,
    config: ClassificationConfig,
    docsets: list[DocSet],
    executor: BatchExecutor,
    mode: ClassifyMode = ClassifyMode.EXISTING_OR_NEW,
    record_usage: bool = False,
) -> ClassificationDecision:
    """:func:`classify_file` with its one request sent through *executor*'s
    batch API (one wave, one round trip).

    The batch twin for the default mode (:attr:`ClassifyMode.EXISTING_OR_NEW`),
    where a file's request depends on every DocSet created for the files before
    it — so a directory classifies one file per wave, in order, each against
    the DocSet list the previous files left (see
    :func:`dgml_core.auto_classification.classify_bulk_batch`). Same request,
    same decision, same errors and messages as :func:`classify_file`; the usage
    row is the synchronous one tagged with the tier that served it. A failure
    of the batch stage itself raises its error. In the existing-only modes the
    no-DocSets and single-DocSet rules of :func:`classify_file` apply.
    """
    from .batch import Unit, run_stage

    if mode != ClassifyMode.EXISTING_OR_NEW:
        if not docsets:
            raise NoExistingDocSets(
                "no DocSets to assign to; create one first, or allow "
                "classification to propose a new DocSet"
            )
        if mode == ClassifyMode.EXISTING_FORCED and len(docsets) == 1:
            return ClassificationDecision(
                decision=DecisionKind.EXISTING, existing_docset_id=docsets[0].id
            )
    llm_config, steps = classify_steps(
        workspace,
        [file_id],
        config=config,
        prompt=_build_prompt(docsets, mode=mode),
        tools=_build_tools(docsets, mode=mode),
        record_usage=record_usage,
    )
    outcome = run_stage([Unit(file_id, llm_config, steps)], executor, stage="classification")[
        file_id
    ]
    if outcome.error is not None:
        if outcome.stage_error:
            raise _as_exception(outcome.error)
        # Same wrapping _vision_tool_call applies to a failed request.
        err = outcome.error
        raise ClassificationFailed(
            f"LLM call failed: {describe_call_failure(err, llm_config)}"
        ) from err
    return _parse_response(outcome.result.response, docsets, mode=mode)


def _as_exception(error: BaseException) -> Exception:
    """A unit outcome's error as an entry (``run_stage`` captures only
    ``Exception`` per unit; interrupts propagate)."""
    assert isinstance(error, Exception)
    return error


def classification_batch_request(model: str) -> dict[str, Any]:
    """A representative classification request for ``assert_batchable``: tools
    and no ``reasoning_effort``, the shape :func:`classify_steps` sends. Whether
    an OpenAI model can batch depends on that shape, not on the model alone."""
    return {"model": model, "tools": [_create_new_docset_tool()]}


def classification_batch_executor(
    config: ClassificationConfig,
    *,
    poll_interval_s: float = 30.0,
    max_poll_s: float | None = None,
    min_wave_size: int = 1,
    log: Callable[[str], None] = lambda _m: None,
) -> BatchExecutor:
    """:func:`dgml_core.batch.make_executor` for the classification model, with
    its credentials resolved the way :func:`classify_file` resolves them.

    Raises :class:`AuthError` for an unset ``api_key_env`` (the same error and
    message the synchronous classification raises) and
    :class:`~dgml_core.errors.BatchUnavailable` when the provider has no batch
    backend. Imports the batch package lazily."""
    from .batch import make_executor
    from .batch.jobs import credential_ref

    return make_executor(
        config.model,
        api_key=_resolve_api_key(config),
        api_base=config.api_base,
        credential=credential_ref("classification", "model", config.api_key_env),
        poll_interval_s=poll_interval_s,
        max_poll_s=max_poll_s,
        min_wave_size=min_wave_size,
        log=log,
    )


def _vision_tool_call(
    workspace: Workspace,
    file_ids: list[str],
    *,
    config: ClassificationConfig,
    prompt: str,
    tools: list[dict[str, Any]],
    record_usage: bool = False,
) -> Any:
    """Call the configured vision LLM with ``prompt`` + the rendered page
    images of every file in ``file_ids`` (up to ``config.max_pages`` per
    file), forcing it to invoke exactly one of ``tools``. Returns the raw
    litellm response so callers can run their own tool-call parsing.

    Shared between :func:`classify_file` (always a single file) and
    :func:`propose_new_docset_for_files` (a cluster of files). The request
    itself is prepared by :func:`classify_steps`; this is its sync driver.
    """
    llm_config, steps = classify_steps(
        workspace, file_ids, config=config, prompt=prompt, tools=tools, record_usage=record_usage
    )
    try:
        result = drive(steps, llm_config)
    except Exception as exc:
        # litellm normalizes provider errors but we never want a raw
        # provider exception bubbling past — wrap unconditionally with
        # the type name and the call's tracing context so the CLI's soft-fail
        # message stays informative.
        raise ClassificationFailed(
            f"LLM call failed: {describe_call_failure(exc, llm_config)}"
        ) from exc
    return result.response


def _resolve_api_key(config: ClassificationConfig) -> str | None:
    """Resolve the API key.

    Precedence: literal ``config.api_key`` > env-name lookup via
    ``config.api_key_env`` > ``None`` (litellm falls back to its own
    per-provider env var). Mutual exclusion of the two config fields
    is enforced upstream in :func:`load_classification_config`.
    """
    if config.api_key:
        return config.api_key
    if not config.api_key_env:
        return None
    key = os.environ.get(config.api_key_env)
    if not key:
        raise AuthError(
            f"environment variable ${config.api_key_env} is not set "
            "(referenced by classification.api_key_env in the config)"
        )
    return key


def _build_prompt_new_only() -> str:
    """Prompt for :func:`propose_new_docset_for_files`. The caller has already
    decided a new DocSet is needed; the LLM is just being asked to name and
    describe it."""
    return "\n".join(
        [
            "You are proposing a DocSet — a named grouping of semantically "
            "similar documents in a DGML workspace — anchored on a newly "
            "ingested document.",
            "",
            "The rendered first pages of the new file are attached as images.",
            "",
            f"Call `{_TOOL_CREATE}` with:",
            _NEW_DOCSET_INSTRUCTION_BULLETS,
        ]
    )


_EXISTING_FIT_CRITERION = (
    "Judge fit by document type: compare the new file with each existing "
    "DocSet's description, or with its name alone when it has no description "
    "— a name is enough to go on. Key questions, where a DocSet lists them, "
    "are a tie-breaker: if more than one DocSet fits, prefer the one whose key "
    "questions the new file's first pages answer. A DocSet with no key "
    "questions can still be a match on its description or name."
)

_TOPIC_VS_TYPE_EXAMPLE = (
    "A property tax bill and a tax abatement (PILOT) agreement both concern "
    "property taxes, but they answer different questions (tax owed vs. "
    "abatement terms)"
)


def _build_prompt(
    docsets: list[DocSet], *, mode: ClassifyMode = ClassifyMode.EXISTING_OR_NEW
) -> str:
    lines = [
        "You are classifying a newly ingested document into a DocSet.",
        "",
        "A DocSet groups documents of the **same document type** — documents "
        "that could plausibly share a single extraction schema.",
    ]
    # Each mode gets its own fit rubric. The "if, and only if" key-question
    # gate only suits the default mode: the existing-only modes judge fit by
    # description or name (a DocSet may have no key questions to compare), and
    # existing-forced must not be told to refuse a choice it is required to make.
    if mode == ClassifyMode.EXISTING_OR_NEW:
        lines[-1] += (
            " Two documents belong in the same DocSet if, and only if, the same "
            'set of structured questions ("what is X?", "when did Y happen?") '
            "could be answered from each of them."
        )
        lines.extend(
            [
                "",
                "Topical similarity is NOT enough. " + _TOPIC_VS_TYPE_EXAMPLE + " so "
                "they belong in **different** DocSets. Use the document type, not "
                "the topic.",
            ]
        )
    elif mode == ClassifyMode.EXISTING:
        lines.extend(
            [
                "",
                _EXISTING_FIT_CRITERION,
                "",
                "Topical similarity is NOT enough. " + _TOPIC_VS_TYPE_EXAMPLE + " so "
                "they are **different** document types. Use the document type, not "
                "the topic.",
            ]
        )
    else:
        lines.extend(
            [
                "",
                _EXISTING_FIT_CRITERION,
                "",
                "Treat fit as a matter of degree, not a pass/fail gate: you will be "
                "asked to choose the closest DocSet from a fixed list, so judge by "
                "document type rather than by topic. " + _TOPIC_VS_TYPE_EXAMPLE + ", "
                "so a DocSet of one is a poor home for the other — prefer a DocSet "
                "whose own document type is nearest the new file's.",
            ]
        )
    lines.extend(
        [
            "",
            "The rendered first pages of the new file are attached as images.",
            "",
        ]
    )
    if docsets:
        lines.append("Existing DocSets:")
        for ds in docsets:
            lines.append(f"- id={ds.id}")
            lines.append(f"  name: {ds.name}")
            if ds.description:
                lines.append(f"  description: {ds.description}")
            if ds.key_questions:
                lines.append("  key questions this DocSet's documents answer:")
                for q in ds.key_questions:
                    lines.append(f"    - {q}")
    else:
        lines.append("There are no existing DocSets in this workspace yet.")
    lines.append("")
    if mode == ClassifyMode.EXISTING_OR_NEW:
        lines.append(
            f"Call `{_TOOL_ASSIGN}` only if the new file's first pages plausibly "
            "answer the same key questions as one of the existing DocSets above "
            "(i.e. a single extraction schema would work for both). Otherwise "
            f"call `{_TOOL_CREATE}` with:"
        )
        lines.append(_NEW_DOCSET_INSTRUCTION_BULLETS)
    elif mode == ClassifyMode.EXISTING:
        lines.append(
            f"Call `{_TOOL_ASSIGN}` if one of the existing DocSets above is "
            "the new file's document type. Otherwise call "
            f"`{_TOOL_NO_MATCH}` with a one-sentence reason — do not pick "
            "the closest DocSet just because one has to be chosen; leaving "
            "the file unassigned is the correct answer for a document of a "
            "different type."
        )
    else:
        lines.append(
            f"Call `{_TOOL_ASSIGN}` with the existing DocSet closest to the "
            "new file's document type. You must choose one: there is no "
            "option to create a DocSet and no option to decline, so if none "
            "matches exactly, pick whichever is closest rather than refusing."
        )
    lines.extend(["", "Call exactly one tool."])
    return "\n".join(lines)


def _build_tools(
    docsets: list[DocSet], *, mode: ClassifyMode = ClassifyMode.EXISTING_OR_NEW
) -> list[dict[str, Any]]:
    docset_id_schema: dict[str, Any] = {
        "type": "string",
        "description": "The id of the existing DocSet to assign the new file to.",
    }
    if docsets:
        docset_id_schema["enum"] = [ds.id for ds in docsets]

    if mode == ClassifyMode.EXISTING_FORCED:
        assign_description = (
            "Assign the new file to the existing DocSet closest to its document "
            "type. This is the only available action, so a choice is required "
            "even when no DocSet is a perfect fit."
        )
    else:
        assign_description = "Assign the new file to the existing DocSet of its document type."

    assign_tool = {
        "type": "function",
        "function": {
            "name": _TOOL_ASSIGN,
            "description": assign_description,
            "parameters": {
                "type": "object",
                "properties": {"docset_id": docset_id_schema},
                "required": ["docset_id"],
                "additionalProperties": False,
            },
        },
    }
    if mode == ClassifyMode.EXISTING_OR_NEW:
        return [assign_tool, _create_new_docset_tool()]
    if mode == ClassifyMode.EXISTING:
        return [assign_tool, _no_matching_docset_tool()]
    # The *sole* tool, which is what forces a choice under tool_choice="required".
    return [assign_tool]


def _no_matching_docset_tool() -> dict[str, Any]:
    """Litellm tool schema for declining to assign: no existing DocSet fits.

    Offered by :func:`classify_file` in place of the create tool under
    :class:`ClassifyMode.EXISTING`, so ``tool_choice="required"`` still leaves
    the LLM a way out other than a wrong assignment. The required ``reason`` is
    surfaced on the decision as the caller's audit trail.
    """
    return {
        "type": "function",
        "function": {
            "name": _TOOL_NO_MATCH,
            "description": (
                "Leave the new file unassigned because none of the existing "
                "DocSets is its document type."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": (
                            "One sentence: what kind of document the new file "
                            "is, and why none of the existing DocSets fits it."
                        ),
                    },
                },
                "required": ["reason"],
                "additionalProperties": False,
            },
        },
    }


def _create_new_docset_tool() -> dict[str, Any]:
    """Litellm tool schema for proposing a new DocSet (name + description).

    Used by :func:`classify_file` as one of two tool options, and by
    :func:`propose_new_docset_for_files` as the only tool option.
    """
    return {
        "type": "function",
        "function": {
            "name": _TOOL_CREATE,
            "description": (
                "Create a new DocSet for this file when no existing DocSet fits. "
                "The new DocSet should describe a single document type — "
                "documents that could share one extraction schema."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": (
                            "Short document-type name (2-5 words). Prefer the "
                            "document's own type (e.g. 'Property Tax Bill', "
                            "'PILOT Agreement') over topical buckets "
                            "(e.g. 'Property Tax Records')."
                        ),
                    },
                    "description": {
                        "type": "string",
                        "description": (
                            "One sentence describing what kind of document this DocSet groups."
                        ),
                    },
                    "key_questions": {
                        "type": "array",
                        "minItems": 3,
                        "maxItems": 7,
                        "items": {"type": "string"},
                        "description": (
                            "3-7 concrete, type-discriminating questions "
                            "answerable from the first pages of this kind "
                            "of document. These will be shown to future "
                            "classifications to decide whether new files "
                            "belong in this DocSet, so prefer specific "
                            "questions over generic ones."
                        ),
                    },
                },
                "required": ["name", "description", "key_questions"],
                "additionalProperties": False,
            },
        },
    }


def _parse_response(
    response: Any,
    docsets: list[DocSet],
    *,
    mode: ClassifyMode = ClassifyMode.EXISTING_OR_NEW,
) -> ClassificationDecision:
    """Parse the LLM's tool call into a :class:`ClassificationDecision`.

    A call to a tool that wasn't offered in ``mode`` is rejected rather than
    honored: ``create_new_docset`` outside the default mode would create the
    DocSet the caller explicitly ruled out, and ``no_matching_docset`` outside
    :class:`ClassifyMode.EXISTING` would drop a file the caller asked to have
    placed.

    A decline must carry a non-empty ``reason``, like every other tool's
    required argument: a model that declines without saying why is treated as
    a malformed response, not as a confident ``"none"`` with no audit trail.
    """
    name, args = _extract_single_tool_call(response)

    if name == _TOOL_ASSIGN:
        docset_id = args.get("docset_id")
        if not isinstance(docset_id, str) or not docset_id.strip():
            raise ClassificationFailed(f"{_TOOL_ASSIGN} call missing a non-empty 'docset_id'")
        valid_ids = {ds.id for ds in docsets}
        if valid_ids and docset_id not in valid_ids:
            raise ClassificationFailed(
                f"{_TOOL_ASSIGN} returned unknown docset_id {docset_id!r}; "
                f"valid ids: {sorted(valid_ids)}"
            )
        return ClassificationDecision(decision=DecisionKind.EXISTING, existing_docset_id=docset_id)

    if name == _TOOL_CREATE:
        if mode != ClassifyMode.EXISTING_OR_NEW:
            raise ClassificationFailed(
                f"LLM called {_TOOL_CREATE}, which is not offered in '{mode}' mode"
            )
        return _parse_new_docset_args(name, args)

    if name == _TOOL_NO_MATCH:
        if mode != ClassifyMode.EXISTING:
            raise ClassificationFailed(
                f"LLM called {_TOOL_NO_MATCH}, which is only offered in "
                f"'{ClassifyMode.EXISTING}' mode"
            )
        reason = args.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ClassificationFailed(f"{_TOOL_NO_MATCH} call missing a non-empty 'reason'")
        return ClassificationDecision(decision=DecisionKind.NONE, reason=reason.strip())

    raise ClassificationFailed(f"LLM returned unexpected tool name: {name!r}")


def _extract_single_tool_call(response: Any) -> tuple[str | None, dict[str, Any]]:
    """Pull the single ``(tool_name, arguments)`` pair out of a litellm
    response made with ``tool_choice="required"``.

    litellm returns OpenAI-compatible objects regardless of provider, so the
    attribute path ``response.choices[0].message.tool_calls[0].function`` is
    stable across Claude / GPT-4o / Gemini.

    Raises :class:`ClassificationFailed` if the response is malformed or
    has no tool calls.
    """
    try:
        choices = response.choices
        message = choices[0].message
        tool_calls = message.tool_calls
    except (AttributeError, IndexError, TypeError) as exc:
        raise ClassificationFailed(
            f"LLM response missing tool_calls: {type(exc).__name__}: {exc}"
        ) from exc

    if not tool_calls:
        raise ClassificationFailed("LLM response contained no tool calls")

    call = tool_calls[0]
    name = getattr(getattr(call, "function", None), "name", None)
    raw_args = getattr(getattr(call, "function", None), "arguments", None)
    args: Any
    try:
        if isinstance(raw_args, str):
            # Some providers send an argument-less call's arguments as "".
            args = json.loads(raw_args) if raw_args.strip() else {}
        else:
            args = dict(raw_args or {})
    except (TypeError, ValueError) as exc:  # JSONDecodeError is a ValueError
        raise ClassificationFailed(f"LLM tool-call arguments not valid JSON: {exc}") from exc
    if not isinstance(args, dict):
        # Valid JSON that isn't an object ("null", "[]", '"x"') has no
        # arguments to read; fail it here rather than on a later .get().
        raise ClassificationFailed(
            f"LLM tool-call arguments must be a JSON object, got {type(args).__name__}"
        )
    return name, args


def _parse_new_docset_args(name: str | None, args: dict[str, Any]) -> ClassificationDecision:
    """Validate a ``create_new_docset`` tool call and return a
    ``ClassificationDecision`` with ``decision="new"`` populated.
    Reused by :func:`_parse_response` (after dispatching on tool name) and
    :func:`propose_new_docset_for_files` (where ``create_new_docset`` is the
    only valid tool, so we also reject any other tool name here).
    """
    if name == _TOOL_CREATE:
        new_name = args.get("name")
        new_description = args.get("description")
        raw_questions = args.get("key_questions")
        if not isinstance(new_name, str) or not new_name.strip():
            raise ClassificationFailed(f"{_TOOL_CREATE} call missing a non-empty 'name'")
        if not isinstance(new_description, str):
            raise ClassificationFailed(f"{_TOOL_CREATE} call missing a string 'description'")
        if not isinstance(raw_questions, list) or not raw_questions:
            raise ClassificationFailed(
                f"{_TOOL_CREATE} call missing a non-empty 'key_questions' array"
            )
        cleaned_questions: list[str] = []
        for q in raw_questions:
            if not isinstance(q, str):
                raise ClassificationFailed(
                    f"{_TOOL_CREATE} 'key_questions' must be strings; got {type(q).__name__}"
                )
            stripped = q.strip()
            if stripped:
                cleaned_questions.append(stripped)
        if not cleaned_questions:
            raise ClassificationFailed(
                f"{_TOOL_CREATE} 'key_questions' contained no non-empty entries"
            )
        return ClassificationDecision(
            decision=DecisionKind.NEW,
            new_name=new_name.strip(),
            new_description=new_description.strip(),
            new_key_questions=tuple(cleaned_questions),
        )
    raise ClassificationFailed(f"LLM returned unexpected tool name: {name!r}")
