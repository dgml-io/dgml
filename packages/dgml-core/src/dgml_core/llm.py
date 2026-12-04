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

"""Shared LiteLLM dispatch.

Every LLM call in DGML — DGML generation, classification, schema
generation, and grounded value extraction — flows through this module's
:class:`LLMConfig` and the :func:`call` / :func:`call_with_tools`
wrappers. Routing every site through one wrapper keeps two things
consistent:

- **Provider-aware kwarg shaping.** Anthropic's API rejects extended
  thinking (``reasoning_effort``) together with a forced ``tool_choice``.
  The wrapper drops ``reasoning_effort`` for Anthropic-routed models
  when ``tool_choice`` is forced; callers state what they want and the
  wrapper omits fields the provider would reject.
- **Provider-aware message shaping.** Prompt-cache markers
  (``cache_control``) are Anthropic-only, and continuing a length-truncated
  reply by prefilling an assistant turn works on Anthropic ONLY. OpenAI treats
  a trailing assistant message as a finished turn and starts a fresh reply;
  Gemini refuses the request outright (``400``, "Requests ending with a model
  turn are not supported"). Anthropic itself disallows prefill when extended
  thinking is enabled. :func:`call_continued` asks explicitly for a
  continuation in those cases (see :func:`supports_assistant_prefill`), so a
  caller gets one coherent output on every provider.
- **Usage telemetry.** The call functions record usage themselves: when a
  config carries a ``workspace`` and ``record_usage`` is set, each call appends
  one :class:`UsageEvent` to ``usage.jsonl`` (labelled by ``config.operation`` /
  ``config.context``), on both success and failure. Callers don't wire this up
  per call. :func:`record_usage_for` is an optional scope that aggregates the
  calls inside it into a single row for multi-call operations. Recording is
  independent of debug artifacts: the CLI turns it on under ``--debug``, a
  library caller sets ``record_usage=True`` directly.
- **One request protocol, two drivers.** Each wrapper is defined once as a
  pure ``steps_*`` generator (yields the completion kwargs for a request,
  receives the response, decides whether another request follows) and the
  ``call*`` function is its synchronous driver via :func:`drive`, which owns
  the usage accounting. An executor that defers requests — a provider batch
  endpoint — runs the same generators, so request shaping and continuation
  logic exist in exactly one place.

Lives at the package root (:mod:`dgml_core.llm`) so generation and the
non-generation call sites share one implementation.
"""

from __future__ import annotations

import base64
import io
import itertools
import logging
import re
import sys
import threading
import time
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, TypeVar, cast

import httpx
import litellm
from litellm.exceptions import (
    APIConnectionError,
    InternalServerError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)

from .errors import (
    EmptyModelResponse,
    ModelNotSupported,
    TimeLimitExceeded,
    now_iso,
    short_error_message,
)
from .generation.config import ThinkingMode
from .prompts import PromptKey
from .prompts import get as prompt
from .storage import Workspace
from .time_limits import active_limit_s, check_time_limit, time_remaining
from .usage import (
    PricingTier,
    UsageEvent,
    UsageOperation,
    UsageOutcome,
    _as_cost,
    add_partial,
    as_pricing_tier,
    extract_cost_and_tokens,
    record_usage,
    scope_events,
    with_tier,
)

logger = logging.getLogger(__name__)

# The CLI contract is "stdout = a single JSON object" (see :mod:`dgml.cli`).
# LiteLLM, by default, prints a "Give Feedback / Get Help" banner to *stdout*
# whenever it maps an exception — including transient errors we catch and
# retry — which prepends non-JSON lines to the payload and breaks ``| jq``
# consumers. Silence that banner globally; :func:`_quiet_stdout` is the
# belt-and-suspenders guard for anything else a dependency writes to stdout.
litellm.suppress_debug_info = True

# Providers disagree about which sampling knobs they accept: OpenAI's reasoning
# families (gpt-5, o-series) reject any explicit ``temperature`` but 1, and
# Anthropic rejects it as deprecated on newer models. Callers here state the
# decoding they want (extraction asks for 0.0 so the source-text → schema-slot
# mapping is deterministic) rather than tracking per-provider support.
#
# `drop_params` handles most mismatches, but NOT reliably: it only drops a
# parameter for models it has metadata for, and passes it through for one it does
# not recognise. A new model release therefore fails closed at the provider —
# gpt-5.5 lost 42 of 114 calls that way. So the two known-categorical rules are
# enforced explicitly in `_build_completion_kwargs` and drop_params is the
# backstop, not the mechanism.
litellm.drop_params = True

PDF_NATIVE_MODEL_PATTERNS = [
    r"claude",
    r"gemini",
    r"gpt-4",
    r"gpt-5",
    r"o1",
    r"o3",
    r"o4",
]

ANTHROPIC_MODEL_PATTERNS = [r"claude", r"anthropic"]
GEMINI_MODEL_PATTERNS = [r"gemini", r"vertex_ai", r"google"]

# Anthropic models that refuse a prefilled assistant turn, despite prefill being
# an Anthropic feature. Measured, not assumed: claude-sonnet-5 answers
#
#   400 "This model does not support assistant message prefill.
#        The conversation must end with a user message."
#
# on the transcription path, which sets no `reasoning_effort` — so this is not
# the documented thinking/prefill incompatibility, it is the model. It cost
# 17-25% of documents in every claude-sonnet-5 transcriber draw, and because F1
# is computed over the survivors the arm then scored *highest* of the sweep.
# claude-haiku-5-5 refuses it the same way (litellm's metadata agrees:
# `supports_assistant_prefill: False`). Older Claude models such as
# claude-sonnet-4-6 still prefill, so this stays a narrow list rather than a
# blanket rule.
ANTHROPIC_NO_PREFILL_PATTERNS = [r"claude-sonnet-5", r"claude-haiku-5"]

# Accepted values for `LLMConfig.thinking`, Anthropic's extended-thinking switch.
#
#   "disabled"      — no thinking tokens.
#   "adaptive"      — the model decides per request (Claude 4.6+/5 only).
#   "between_tools" — thinking only between tool calls, i.e. off for a plain
#                     text reply. This is how Claude Sonnet 5.5 turns thinking
#                     off: it rejects `{"type": "disabled"}` with a 400 ("To turn
#                     thinking off..."), and accepts "between_tools" at effort
#                     high or below, with no other field beside `type`.
#
# OMITTING the field is not the same as "disabled": Claude 4.6+/5 models think
# adaptively when a request carries no `thinking`, so a caller that never sets it
# gets reasoning tokens (and their cost) silently. That is why the generation
# pipeline states the mode explicitly instead of relying on the default.
#
# `{"type": "enabled", "budget_tokens": N}` is deliberately not offered here:
# claude-sonnet-5 rejects `budget_tokens`. A caller that needs it can pass the
# whole dict through `LLMConfig.extra`.
ANTHROPIC_THINKING_MODES = tuple(ThinkingMode)

# OpenAI families that accept ONLY the default temperature (1). Prefix-matched
# so future point releases are covered automatically; see
# is_openai_reasoning_model().
OPENAI_REASONING_MODEL_PATTERNS = [
    r"gpt-5",
    r"^o[1-9]\b",
    r"^o[1-9]-",
    r"/o[1-9]\b",
    r"/o[1-9]-",
]

# Matches the model ids litellm routes to OpenAI's own API: the ``openai/``
# prefix, plus the bare families litellm accepts without one (``gpt-5.4``,
# ``o4-mini``, …). Deliberately NOT matched: ``azure/``-prefixed deployments of
# the same models — Azure OpenAI is a different endpoint with its own quirks,
# and nothing here has been validated against it.
OPENAI_MODEL_PATTERNS = [
    r"^openai/",
    r"^gpt-",
    r"^o[1-9]\b",
    r"^o[1-9]-",
]

#: The request key a streamed call's total deadline travels under, in seconds
#: (set by :func:`_build_completion_kwargs` from ``LLMConfig.timeout``). It is
#: not a litellm parameter, and litellm forwards unknown keys into the provider
#: request body, so whatever sends a request pops it first:
#: :func:`_completion_with_retry` (which then enforces it, the one enforcement
#: point for the sync driver, the batch drivers' synchronous fallbacks and any
#: executor that delegates to it) and the batch request capture. A custom
#: executor that calls litellm itself pops it with :func:`pop_stream_deadline`.
STREAM_DEADLINE_KWARG = "dgml_stream_deadline_s"


def pop_stream_deadline(kwargs: dict[str, Any]) -> float | None:
    """Remove :data:`STREAM_DEADLINE_KWARG` from *kwargs* and return it, or
    ``None`` when absent or not a positive number of seconds."""
    value = kwargs.pop(STREAM_DEADLINE_KWARG, None)
    if isinstance(value, int | float) and not isinstance(value, bool) and value > 0:
        return float(value)
    return None


def is_model_reachability_error(exc: BaseException) -> bool:
    """True when *exc* means the model could not be reached or used at all.

    Auth failure, bad model id, connection error — a config problem worth
    surfacing — as opposed to a call that *succeeded* but returned unusable or
    empty content (a soft outcome we don't flag). LiteLLM's documented contract
    is that every provider-side failure it raises (authentication, bad-request,
    not-found, connection, rate limit, timeout) is an OpenAI-SDK exception, all
    of which derive from ``openai.APIError``. (Note ``litellm.exceptions.APIError``
    is litellm's *own* subclass and is NOT a base of the concrete errors, so it
    can't be used here.) A ``ValueError`` / ``JSONDecodeError`` from parsing a
    *successful* response is not an ``openai.APIError``, so a garbage-but-returned
    payload stays soft.
    """
    import openai  # transitive via litellm; its exception classes ARE litellm's

    return isinstance(exc, openai.APIError)


def is_request_rejection(exc: BaseException) -> bool:
    """True when the provider refused the request as invalid (HTTP 400/422)
    for a reason that could lie in an optional request parameter.

    Such a refusal comes back before any generation, so resending the request
    with a parameter removed costs one fast round trip. Excluded are the
    rejections no parameter change fixes and that callers handle on their own:
    an input over the context window and a content-policy block (both of which
    litellm also raises as 400s). Timeouts, auth, rate limits and 5xx are not
    rejections of the request's shape and are never matched.
    """
    from litellm.exceptions import (
        BadRequestError,
        ContentPolicyViolationError,
        ContextWindowExceededError,
        UnprocessableEntityError,
    )

    if isinstance(exc, (ContextWindowExceededError, ContentPolicyViolationError)):
        return False
    return isinstance(exc, (BadRequestError, UnprocessableEntityError))


# How providers word "this request body is too big". litellm does not keep the
# HTTP 413: it maps Anthropic's to a BadRequestError (status 400) and Gemini's
# to a ContextWindowExceededError, so the provider's own text is what survives.
_REQUEST_TOO_LARGE_MARKERS = (
    "request_too_large",  # Anthropic's error type for a body over its limit
    "request entity too large",  # the HTTP 413 reason phrase (OpenAI, proxies)
    "payload size exceeds",  # Gemini / Vertex: "Request payload size exceeds the limit"
)


def is_request_too_large(exc: BaseException) -> bool:
    """True when the provider refused a request because the body was too big.

    A caller can answer this by sending less (fewer PDF pages, say), which a
    retry of the same request never fixes. Checks *exc* and every exception it
    was raised from, so a provider error wrapped in one of ours still counts.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if getattr(current, "status_code", None) == 413:
            return True
        text = str(current).lower()
        if any(marker in text for marker in _REQUEST_TOO_LARGE_MARKERS):
            return True
        current = current.__cause__ or current.__context__
    return False


def is_anthropic_model(model: str) -> bool:
    """True when the model is routed to Anthropic.

    Anthropic models need ``cache_control`` markers for prompt caching
    (other providers do this implicitly) and reject ``reasoning_effort``
    when ``tool_choice`` forces a function call. Both rules key off this
    check.
    """
    m = model.lower()
    return any(re.search(p, m) for p in ANTHROPIC_MODEL_PATTERNS)


def is_openai_model(model: str) -> bool:
    """True when the model is routed to OpenAI's own API.

    OpenAI differs from the other two providers in ways the wrapper has to
    absorb rather than push onto callers: it will not extend a prefilled
    assistant turn (see :func:`supports_assistant_prefill`), and it rejects
    ``cache_control`` markers, which is why every marker in this module is
    gated on :func:`is_anthropic_model` instead of "not OpenAI".

    ``max_tokens`` → ``max_completion_tokens`` is left to litellm's own OpenAI
    transformations. The ``temperature`` restriction is NOT — see
    :func:`is_openai_reasoning_model`, which the kwarg builder consults directly
    because ``drop_params`` was observed passing the parameter through for an
    unrecognised model and losing the call.
    """
    m = model.lower()
    return any(re.search(p, m) for p in OPENAI_MODEL_PATTERNS)


def is_gemini_model(model: str) -> bool:
    """True for Google Gemini / Vertex AI models."""
    m = model.lower()
    return any(re.search(p, m) for p in GEMINI_MODEL_PATTERNS)


def is_openai_reasoning_model(model: str) -> bool:
    """True for OpenAI families that accept only the default ``temperature``.

    The gpt-5 line and the o-series reject an explicit temperature with a 400
    rather than ignoring it. Matched by family prefix rather than by an
    enumerated list of versions: a new ``gpt-5.x`` inherits the constraint, and
    an allow-list would silently stop covering it the day it ships — which is
    exactly how gpt-5.5 slipped through and lost 42 calls.
    """
    m = model.lower()
    return any(re.search(p, m) for p in OPENAI_REASONING_MODEL_PATTERNS)


def supports_assistant_prefill(model: str) -> bool:
    """Can this provider *continue* a trailing assistant message?

    Anthropic resumes generation from the exact end of a prefilled assistant
    turn, which is what makes the cheap continuation in :func:`call_continued`
    work: replay the partial reply as an assistant turn and concatenate what
    comes back.

    OpenAI does not. A trailing assistant message is read as a *completed*
    turn, so the model answers afresh — it re-emits the reply from the top, and
    concatenating that onto the partial yields duplicated, unparseable output.

    **Gemini does not either, and refuses outright.** The API rejects any
    request whose final message is a model turn::

        400 INVALID_ARGUMENT
        "Requests ending with a model turn are not supported."

    This was previously assumed to work, and the cost of the assumption was
    total rather than partial: every Gemini transcription that hit the
    truncation path failed, and the affected runs produced DGML containing
    structural chunks and *no semantic tags at all* — 3 distinct tag names
    across an entire workspace, against ~1500 for a working model. Tag-blind
    recall stayed near 74%, so the text was being read and simply never
    labelled, which made the failure look like poor model quality rather than a
    broken call.

    For both providers :func:`call_continued` falls back to showing the partial
    as an assistant turn followed by an explicit continuation instruction in a
    final *user* turn, which satisfies Gemini's constraint and stops OpenAI
    restarting the reply.

    **Some Anthropic models refuse it too**, which is why this is not simply
    "is it Anthropic". ``claude-sonnet-5`` and ``claude-haiku-5-5`` return the same shape of 400 as
    Gemini on a path that sets no ``reasoning_effort``, so it is the model and
    not the thinking/prefill incompatibility — see
    ``ANTHROPIC_NO_PREFILL_PATTERNS``.

    Defaults to ``True`` for anything unrecognized (a custom ``api_base``,
    a self-hosted or proxied model): most OpenAI-compatible servers pass a
    trailing assistant turn straight into the prompt, where prefill is the
    natural behaviour.
    """
    m = model.lower()
    if any(re.search(p, m) for p in ANTHROPIC_NO_PREFILL_PATTERNS):
        return False
    return not (is_openai_model(model) or is_gemini_model(model))


def supports_native_pdf(model: str) -> bool:
    """Heuristic for which models accept base64 PDF documents through LiteLLM.

    LiteLLM exposes `supports_pdf_input` in recent releases; fall back to a
    regex check on the model name if it is unavailable.
    """
    try:
        return bool(litellm.supports_pdf_input(model=model))
    except Exception:
        pass
    model_lower = model.lower()
    return any(re.search(p, model_lower) for p in PDF_NATIVE_MODEL_PATTERNS)


def supports_vision(model: str) -> bool:
    try:
        return bool(litellm.supports_vision(model=model))
    except Exception:
        return False


@dataclass
class LLMConfig:
    """Configuration for a single LiteLLM dispatch.

    Most fields map directly to a ``litellm.completion`` kwarg; ``None``
    means "don't pass this field" so the provider's default applies.
    The Anthropic ``reasoning_effort`` rule is enforced in
    :func:`_build_completion_kwargs`, not here, so callers state intent
    and the wrapper drops conflicting kwargs.

    ``max_tokens`` vs ``max_completion_tokens``: ``max_tokens`` is the
    older OpenAI alias and the generation pipeline still uses it;
    ``max_completion_tokens`` is the newer field grounded extraction
    paths prefer (it's what GPT-5 / o-series accept). Set whichever the
    target provider expects.

    ``stream`` is opt-in per call: ``False`` (the default) sends one
    unstreamed request whose ``timeout`` is the request timeout, exactly as
    before streaming existed. ``True`` sends ``stream=True`` and rebuilds one
    response from the chunks (see :func:`_completion_with_retry`). While
    streaming, ``stream_read_timeout`` is the request's timeout and bounds the
    gap between chunks, and ``timeout`` becomes the total deadline for the
    whole call, every retry and its backoff included; it travels with the
    request under :data:`STREAM_DEADLINE_KWARG`. The deadline is checked
    between chunks and before each retry, so a call can overrun it by at most
    one ``stream_read_timeout`` while a read is blocked. ``stream_read_timeout``
    of ``None`` (the default) is ``timeout`` itself: a reasoning model that
    sends nothing until it has finished thinking (OpenAI's chat completions,
    Gemini without thought streaming) can be silent for as long as an
    unstreamed request could run, and a shorter gap would fail calls that
    succeed unstreamed. Set it lower only for a model known to stream its
    reasoning or send keep-alives. ``extra["timeout"]``, when set, is
    the request's timeout in both modes (``extra`` has always had the last
    word on the request).
    """

    model: str
    api_key: str | None = None
    api_base: str | None = None
    # ``None`` means "don't send temperature" so the provider's own default
    # applies. Schema generation deliberately relies on that — see the note
    # in :mod:`dgml.grounded` about wanting some creativity in field-name
    # choice. Callers that want deterministic decoding pass ``0.0``.
    temperature: float | None = None
    max_tokens: int | None = 16000
    max_completion_tokens: int | None = None
    timeout: float | None = None
    stream: bool = False
    stream_read_timeout: float | None = None
    reasoning_effort: str | None = None
    # Anthropic extended thinking. ``None`` means "don't send the field" and
    # therefore leaves the model's own default in force — which for Claude
    # 4.6+/5 is adaptive thinking, not off. Ignored for non-Anthropic models,
    # and skipped when ``reasoning_effort`` already expresses the same intent
    # (see :func:`_build_completion_kwargs`).
    thinking: ThinkingMode | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    # ---- Usage telemetry -------------------------------------------------
    # Recording context carried on the config so the call functions log
    # ``usage.jsonl`` rows themselves rather than each caller wrapping the call.
    # ``workspace`` is where the row is written; recording is GATED on
    # ``record_usage`` (off → no rows, for every operation). It is deliberately
    # not tied to debug artifacts: a production host can account for cost
    # without writing debug files. ``operation`` and ``context`` label the
    # row. Leave ``workspace`` None (the default) for library callers that
    # don't want telemetry.
    workspace: Workspace | None = None
    record_usage: bool = False
    #: A :class:`~dgml_core.usage.UsageOperation` for every call dgml makes; a
    #: library caller may label its own calls with any string. ``None`` records
    #: :attr:`~dgml_core.usage.UsageOperation.LLM_CALL`.
    operation: UsageOperation | str | None = None
    context: dict[str, Any] | None = None
    # Pricing tier recorded on the usage row. The batch executor sets
    # ``PricingTier.BATCH`` on the configs it drives; every synchronous call
    # records standard.
    tier: PricingTier = PricingTier.STANDARD
    # Internal: set by an active :func:`record_usage_for` scope. While set,
    # the call functions fold their usage into it (one aggregated row for the
    # whole scope) instead of each writing its own row. Never set by callers.
    _usage_sink: dict[str, Any] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        # Fail here rather than let the provider 400 on an unknown mode: the
        # value usually arrives from config, and the config file is where the
        # typo is.
        if self.thinking is not None:
            try:
                self.thinking = ThinkingMode(self.thinking)
            except ValueError:
                raise ValueError(
                    f"thinking must be one of {[m.value for m in ThinkingMode]} or None "
                    f"(got {self.thinking!r})"
                ) from None


@dataclass
class CallResult:
    """Outcome of a single :func:`litellm.completion` call.

    Wraps the raw response (so callers can read whatever they need off
    it), the extracted message + tool calls, and cost/token metrics
    parsed via :func:`extract_cost_and_tokens`. Multi-call sites fold
    ``usage`` into a running totals dict via :func:`add_partial`;
    single-call sites pass ``usage`` straight through to a
    :class:`UsageEvent`.
    """

    response: Any
    message: Any
    content: str | None
    tool_calls: list[Any]
    finish_reason: str | None
    usage: dict[str, Any]
    duration_s: float


#: Name sent with an inline PDF: OpenAI's Responses API rejects inline file
#: data without one, and litellm's Chat→Responses bridge adds no default.
#: A constant, not the file's own name: values come from the pages.
_PDF_FILENAME = "document.pdf"


def _pdf_content_block(pdf_bytes: bytes) -> dict[str, Any]:
    """Unified LiteLLM content block for an inline base64 PDF.

    litellm normalizes it per provider: Anthropic gets a ``document`` block,
    Gemini ``inline_data``, OpenAI a ``file`` or Responses ``input_file``.
    """
    b64 = base64.b64encode(pdf_bytes).decode("ascii")
    return {
        "type": "file",
        "file": {
            "file_data": f"data:application/pdf;base64,{b64}",
            "filename": _PDF_FILENAME,
        },
    }


def _image_content_block(image_bytes: bytes) -> dict[str, Any]:
    # A page image is a JPEG or a PNG, whichever encoding was smaller.
    mime = "image/jpeg" if image_bytes.startswith(b"\xff\xd8\xff") else "image/png"
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64,{b64}"},
    }


def build_user_content(
    *,
    instruction_text: str,
    pdf_bytes: bytes | None = None,
    images: list[bytes] | None = None,
) -> list[dict[str, Any]]:
    """Build the content array for the user message: text + document attachments."""
    content: list[dict[str, Any]] = [{"type": "text", "text": instruction_text}]
    if pdf_bytes is not None:
        content.append(_pdf_content_block(pdf_bytes))
    if images:
        for img in images:
            content.append(_image_content_block(img))
    return content


def _build_system_message(
    system_prompt: str | tuple[str, str],
    *,
    cache: bool,
    is_anthropic: bool,
) -> dict[str, Any]:
    """Build the system message, applying `cache_control` for Anthropic models.

    `system_prompt` may be a plain string (current behaviour) or a
    `(static_prefix, dynamic_suffix)` tuple. When `cache=True` and the model
    is Anthropic, the static prefix is marked with `cache_control: ephemeral`
    so subsequent calls within the cache TTL (default 5 min) replay it at
    ~10% token cost. For non-Anthropic providers caching happens implicitly;
    we just concatenate.
    """
    if isinstance(system_prompt, tuple):
        static_prefix, dynamic_suffix = system_prompt
    else:
        static_prefix, dynamic_suffix = system_prompt, ""

    if not cache or not is_anthropic:
        joined = static_prefix if not dynamic_suffix else f"{static_prefix}\n{dynamic_suffix}"
        return {"role": "system", "content": joined}

    blocks: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": static_prefix,
            "cache_control": {"type": "ephemeral"},
        }
    ]
    if dynamic_suffix:
        blocks.append({"type": "text", "text": dynamic_suffix})
    return {"role": "system", "content": blocks}


def _mark_document_cacheable(
    user_content: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Tag PDF/image blocks with `cache_control: ephemeral` for Anthropic.

    Returns a shallow-copied list with shallow-copied content blocks so we
    don't mutate the caller's input. Only the last document-like block is
    tagged — Anthropic allows at most 4 cache breakpoints per request, and
    a marker at the end of the doc covers everything before it.
    """
    out: list[dict[str, Any]] = [dict(b) for b in user_content]
    last_doc_idx: int | None = None
    for i, blk in enumerate(out):
        if blk.get("type") in {"file", "image_url"}:
            last_doc_idx = i
    if last_doc_idx is not None:
        out[last_doc_idx] = {**out[last_doc_idx], "cache_control": {"type": "ephemeral"}}
    return out


def _mark_last_block_cacheable(
    user_content: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Tag the LAST content block with `cache_control: ephemeral` for Anthropic.

    Used for multi-turn refinement, where the shared prefix is the first user
    turn's text (the document listing), not an attached PDF. Returns a shallow
    copy so the caller's list is untouched.
    """
    if not user_content:
        return user_content
    out: list[dict[str, Any]] = [dict(b) for b in user_content]
    out[-1] = {**out[-1], "cache_control": {"type": "ephemeral"}}
    return out


def _mark_system_message_cacheable(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return a shallow copy of *messages* with the system message tagged
    ``cache_control: {"type": "ephemeral"}`` for Anthropic (tool-call path).

    Mirrors :func:`_build_system_message` for :func:`call_with_tools`, whose
    callers pass a fully-built ``messages`` list rather than the
    ``system_prompt`` + ``user_content`` split the text path uses. Only the
    first ``role == "system"`` message is tagged (the extraction call sites have
    exactly one, always first): a string ``content`` is wrapped into a single
    cacheable text block; a list ``content`` gets the marker on its last block.

    The system prompt is the block callers are most likely to share across
    requests, but a marker is not a guarantee: the provider caches nothing if
    the prefix ahead of the breakpoint — tools, then system — is shorter than
    its minimum cacheable length, and nothing is read back unless a later
    request repeats that prefix exactly.

    Per-request-volatile user content (per-file PDF, per-page image, per-page
    OCR words) is deliberately left untouched — a caller that also has a
    *stable* user block (e.g. the docset schema text in phase-1 extraction) tags
    it itself before calling. A shallow copy is returned so the caller's list,
    reused across a tool loop, is never mutated.
    """
    out: list[dict[str, Any]] = [dict(m) for m in messages]
    for i, msg in enumerate(out):
        if msg.get("role") != "system":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            out[i] = {
                **msg,
                "content": [
                    {
                        "type": "text",
                        "text": content,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            }
        elif isinstance(content, list) and content:
            blocks = [dict(b) for b in content]
            blocks[-1] = {**blocks[-1], "cache_control": {"type": "ephemeral"}}
            out[i] = {**msg, "content": blocks}
        break
    return out


def call_with_refinement(
    config: LLMConfig,
    *,
    system_prompt: str | tuple[str, str],
    user_content: list[dict[str, Any]],
    refine_instruction: list[dict[str, Any]],
    cache: bool = False,
) -> tuple[str, str]:
    """Grounded two-request refinement; returns ``(draft, refined)``.

    Request 1 is ``(system, user_content)`` → a draft. Request 2 replays
    ``(system, user_content, assistant=draft, refine_instruction)`` → the
    refined answer. Because the model revises its OWN draft while the original
    ``user_content`` is still in view, the second turn is grounded self-critique
    rather than an independent re-draw — it raises recall (fills gaps the draft
    missed) and converges run-to-run variance.

    With ``cache=True`` on Anthropic, the system prefix and the last block of
    ``user_content`` are marked cacheable, so request 2 replays the shared
    prefix at ~10% token cost (within the 5-min TTL).

    Sync driver over :func:`steps_with_refinement`.
    """
    return drive(
        steps_with_refinement(
            config,
            system_prompt=system_prompt,
            user_content=user_content,
            refine_instruction=refine_instruction,
            cache=cache,
        ),
        config,
    )


def _is_tool_choice_forced(tool_choice: Any) -> bool:
    """Does ``tool_choice`` *require* the model to call a function?

    Anthropic's "thinking + forced tool" incompatibility triggers on
    forced choice only. ``"required"`` and a ``{"type": "function", ...}``
    object both force a call; ``"auto"`` / ``"none"`` / ``None`` do not.
    """
    if tool_choice is None:
        return False
    if isinstance(tool_choice, str):
        return tool_choice not in ("auto", "none")
    if isinstance(tool_choice, dict):
        return tool_choice.get("type") == "function"
    return False


def _require_supported_model(model: str, api_base: str | None) -> None:
    """Fail fast when litellm doesn't recognize *model*.

    An unrecognized id (a misspelling, a missing/wrong provider prefix, or a
    model this litellm version doesn't know) otherwise surfaces indirectly at
    call time — e.g. litellm blames a parameter it can't validate for the
    unknown model. Checking up front raises a clear :class:`ModelNotSupported`
    naming the model instead.

    Skipped when ``api_base`` is set: a custom endpoint (proxy / self-hosted,
    e.g. Ollama or vLLM) legitimately serves models litellm has no metadata for,
    so we trust the caller — mirroring the generation pre-flight, which likewise
    skips its key check when ``api_base`` is set.
    """
    if api_base:
        return
    try:
        litellm.get_model_info(model)
    except Exception as exc:
        raise ModelNotSupported(
            f"model '{model}' is not a recognized model id — check the spelling and "
            "provider prefix (e.g. 'gemini/gemini-3.1-pro-preview'); it may be unavailable in "
            f"this litellm version ({short_error_message(exc)})"
        ) from exc


def model_max_output_tokens(model: str, api_base: str | None = None) -> int | None:
    """The model's documented output-token ceiling, or ``None`` when unknown.

    Read from litellm's model metadata so callers can ask for a model's real
    ceiling instead of hardcoding one number across a fleet whose limits
    differ (current Claude and Gemini Pro allow 128K; some smaller models cap at 64K).
    ``None`` for a custom ``api_base`` (self-hosted/proxy — no metadata) or an
    id litellm doesn't know, in which case callers keep their own default.
    """
    if api_base:
        return None
    try:
        info = litellm.get_model_info(model)
    except Exception:
        return None
    if not isinstance(info, dict):
        return None
    raw = info.get("max_output_tokens") or info.get("max_tokens")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or raw <= 0:
        return None
    return int(raw)


def _clamp_output_tokens(requested: int, model: str, api_base: str | None) -> int:
    """Lower *requested* to the model's ceiling when we know it.

    Only ever lowers: asking a model for more output tokens than it supports
    is a provider 400, and the caller's intent ("give me as much room as this
    model allows") is served by the ceiling.
    """
    ceiling = model_max_output_tokens(model, api_base)
    return min(requested, ceiling) if ceiling is not None else requested


def _build_completion_kwargs(
    config: LLMConfig,
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the kwargs dict for ``litellm.completion``.

    Provider-aware shaping rule: when the model is Anthropic-routed AND
    ``tool_choice`` forces a function call, drop ``reasoning_effort`` —
    Anthropic's API rejects the combination with
    ``invalid_request_error: Thinking may not be enabled when tool_choice
    forces tool use``. All other providers and non-forced choices keep
    ``reasoning_effort`` if the config set one. ``temperature`` is never
    sent to Anthropic-routed models — newer Claude models reject it as
    deprecated, and older ones only accept 1 with thinking enabled.

    ``thinking`` follows the same shape: sent only to Anthropic-routed
    models, and only when ``reasoning_effort`` did not already claim the
    field.

    A streamed request (``LLMConfig.stream``) also carries its total deadline
    under :data:`STREAM_DEADLINE_KWARG`, and its ``timeout`` is the read
    timeout between chunks; ``extra["timeout"]`` wins over either timeout.

    Streaming requests automatically ask for usage on OpenAI's native endpoint
    and on Azure OpenAI (both report it in the final chunk when asked; a
    deployment that rejects the option is retried without it). A custom
    ``api_base`` / ``base_url`` endpoint must opt in through
    ``extra["stream_options"]`` because some compatible endpoints accept but
    ignore that option, which lets LiteLLM substitute estimated usage; one that
    reports none is logged once (see :func:`_consume_stream`).
    """
    _require_supported_model(config.model, config.api_base)
    kwargs: dict[str, Any] = {
        "model": config.model,
        "messages": messages,
    }
    extra = dict(config.extra)
    explicit_stream_options = "stream_options" in extra
    stream = bool(extra.pop("stream", config.stream))
    explicit_timeout = "timeout" in extra
    # Anthropic: never send temperature. Newer Claude models reject it
    # outright ("`temperature` is deprecated for this model") and older ones
    # reject anything but 1 when thinking is enabled — together the provider
    # default is the only always-safe value.
    # OpenAI's reasoning families accept only the default temperature (1) and
    # reject an explicit value outright:
    #
    #   400 "Unsupported value: 'temperature' does not support 0.0 with this
    #        model. Only the default (1) value is supported."
    #
    # `litellm.drop_params` is supposed to absorb this, and does for the models
    # it has metadata for — but it silently passes the parameter through for one
    # it does not recognise, and the request fails. That is what happened with
    # gpt-5.5: 42 of 114 transcription calls died on it and the cell produced
    # zero scoreable documents, which read as "the model cannot transcribe".
    #
    # Extraction asks for 0.0 to make the source-text → schema-slot mapping
    # deterministic. Where the provider forbids that, sampling at the default is
    # strictly better than not calling at all, so drop the parameter rather than
    # the request. Anthropic is excluded for a different reason: newer Claude
    # models reject temperature as deprecated.
    if (
        config.temperature is not None
        and not is_anthropic_model(config.model)
        and not is_openai_reasoning_model(config.model)
    ):
        kwargs["temperature"] = config.temperature
    # Both caps are clamped to the model's documented ceiling — a request for
    # more output than the model allows is a provider 400, and callers ask for
    # the largest useful value rather than tracking per-model limits.
    if config.max_tokens is not None:
        kwargs["max_tokens"] = _clamp_output_tokens(
            config.max_tokens, config.model, config.api_base
        )
    if config.max_completion_tokens is not None:
        kwargs["max_completion_tokens"] = _clamp_output_tokens(
            config.max_completion_tokens, config.model, config.api_base
        )
    if config.api_key:
        kwargs["api_key"] = config.api_key
    if config.api_base:
        kwargs["api_base"] = config.api_base
    if tools is not None:
        kwargs["tools"] = tools
    if tool_choice is not None:
        kwargs["tool_choice"] = tool_choice

    if config.reasoning_effort is not None:
        forced = _is_tool_choice_forced(tool_choice)
        if not (forced and is_anthropic_model(config.model)):
            kwargs["reasoning_effort"] = config.reasoning_effort

    # Extended thinking, Anthropic only — the field is Anthropic-shaped, and
    # every other provider spells reasoning differently. Skipped when
    # `reasoning_effort` survived the rule above, because litellm translates
    # that into the same `thinking` field for Anthropic and sending both makes
    # the request self-contradictory; the caller's explicit effort wins.
    if (
        config.thinking is not None
        and is_anthropic_model(config.model)
        and "reasoning_effort" not in kwargs
    ):
        kwargs["thinking"] = {"type": config.thinking}

    kwargs.update(extra)
    # ``extra`` is public API and has always had the last word on the request
    # (it used to be applied after ``config.timeout``), so a timeout it sets is
    # kept as it is in both modes and the config's timeout fills in only when
    # it set none.
    if stream:
        kwargs["stream"] = True
        read_timeout = (
            config.stream_read_timeout if config.stream_read_timeout is not None else config.timeout
        )
        if not explicit_timeout and read_timeout is not None:
            kwargs["timeout"] = read_timeout
        if config.timeout is not None:
            kwargs[STREAM_DEADLINE_KWARG] = config.timeout
        effective_model = str(kwargs.get("model") or "")
        custom_endpoint = bool(kwargs.get("api_base") or kwargs.get("base_url"))
        if (
            not explicit_stream_options
            and (is_openai_model(effective_model) or effective_model.lower().startswith("azure/"))
            and not custom_endpoint
        ):
            kwargs["stream_options"] = {"include_usage": True}
        elif not explicit_stream_options:
            kwargs.pop("stream_options", None)
    else:
        kwargs.pop("stream", None)
        kwargs.pop("stream_options", None)
        if not explicit_timeout and config.timeout is not None:
            kwargs["timeout"] = config.timeout

    return kwargs


# Prefix on every captured-stdout record. Doubles as the echo breaker: a line
# already carrying it came from this sink (a pathological handler writing to
# the live ``sys.stdout``), so it is dropped instead of re-logged — on any
# thread, however many handler/queue hops it took to come back.
_CAPTURE_MARKER = "stdout captured during an LLM call:"


class _StdoutToLog(io.TextIOBase):
    """File-like sink turning a dependency's stray stdout into WARNING records.

    ``write`` buffers until a newline so one log record is one printed line,
    however the writes were chunked; the guard that created it empties the
    buffer via :meth:`drain` on exit. ``flush`` is deliberately the inherited
    no-op — flushing means "push to the OS" and there is no OS buffer here, so
    a dependency's mid-line ``flush()`` must not split its line into two
    records.

    Each thread inside :func:`_quiet_stdout` gets its own sink, so partial
    lines from different threads never splice together. Buffer updates still
    take a lock because a handler may write back into the sink. It is a
    *leaf* lock — records are emitted only after it is released — and lines
    carrying :data:`_CAPTURE_MARKER` are dropped, so a handler that itself
    writes to the live ``sys.stdout`` can neither deadlock against the sink
    nor echo through it unboundedly."""

    # TextIOBase declares no codec; a dependency probing ``sys.stdout.encoding``
    # before printing non-ASCII expects a real name (the old target, a stream,
    # had one). ``fileno()`` stays unsupported on purpose: handing out a real fd
    # would let writes bypass the sink.
    encoding = "utf-8"

    def __init__(self) -> None:
        super().__init__()
        self._buf = ""
        self._lock = threading.Lock()

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        lines: list[str] = []
        with self._lock:
            self._buf += s
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                if line.strip() and _CAPTURE_MARKER not in line:
                    lines.append(line)
        for line in lines:
            logger.warning("%s %s", _CAPTURE_MARKER, line)
        return len(s)

    def drain(self) -> None:
        """Emit any trailing partial line; the owning guard calls this on exit."""
        with self._lock:
            tail, self._buf = self._buf, ""
        if tail.strip() and _CAPTURE_MARKER not in tail:
            logger.warning("%s %s", _CAPTURE_MARKER, tail)


class _ThreadAwareStdout:
    """A ``sys.stdout`` stand-in that routes writes per thread.

    Writes from a thread inside :func:`_quiet_stdout` go to that thread's
    :class:`_StdoutToLog` sink; every other thread's writes go to the stream
    this proxy wraps. Everything else (``fileno``, ``encoding``, ``isatty`` …)
    delegates to whichever of the two the calling thread would write to, so a
    guarded thread cannot reach the real fd."""

    def __init__(self, target: Any) -> None:
        self._target = target

    def _stream(self) -> Any:
        sink = getattr(_QUIET, "sink", None)
        return sink if sink is not None else self._target

    def write(self, s: str) -> int:
        return cast(int, self._stream().write(s))

    def writelines(self, lines: Any) -> None:
        self._stream().writelines(lines)

    def flush(self) -> None:
        self._stream().flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream(), name)


# State for _quiet_stdout. ``sys.stdout`` is process-global but LLM calls run
# in thread pools, so overlapping guards share ONE proxy, refcounted: the first
# guard in installs it over the real stdout, the last one out restores it. A
# per-call ``redirect_stdout`` breaks under non-LIFO exits (B re-installs A's
# dead sink) and, like any process-wide sink, also captures the main thread's
# CLI JSON while a worker is mid-call. Per-thread depth and sink live in
# ``_QUIET``.
_QUIET = threading.local()
_QUIET_LOCK = threading.Lock()
_QUIET_USERS = 0
_QUIET_PROXY: _ThreadAwareStdout | None = None


@contextmanager
def _quiet_stdout() -> Iterator[None]:
    """Capture whatever *this thread* writes to stdout and re-log it at WARNING.

    Guards the JSON-on-stdout CLI contract against dependencies (LiteLLM in
    particular) that ``print`` directly to stdout — raw prints bypass
    ``logging`` entirely, so a stream-level swap is the only interception.
    ``suppress_debug_info`` silences the known LiteLLM banner at the source;
    by the time text lands here it is unclassified dependency output, hence
    WARNING: visible by default in the CLI, and routed — or silenced — by a
    library caller like any other ``dgml_core`` record. dgml's own output is
    unaffected — ``_emit`` writes the JSON payload after the completion call
    returns, outside this block, and other threads' writes are never captured.

    A single thread-aware proxy is installed while any thread is inside the
    block, and only the entering thread's writes are diverted. It is removed
    when the last one leaves, unless something else replaced ``sys.stdout``
    meanwhile, in which case that replacement is left alone.
    """
    global _QUIET_USERS, _QUIET_PROXY
    with _QUIET_LOCK:
        if _QUIET_USERS == 0:
            _QUIET_PROXY = _ThreadAwareStdout(sys.stdout)
            sys.stdout = cast(Any, _QUIET_PROXY)
        _QUIET_USERS += 1
    depth = getattr(_QUIET, "depth", 0)
    if depth == 0:
        _QUIET.sink = _StdoutToLog()
    _QUIET.depth = depth + 1
    try:
        yield
    finally:
        _QUIET.depth -= 1
        own_sink: _StdoutToLog | None = None
        if _QUIET.depth == 0:
            own_sink, _QUIET.sink = _QUIET.sink, None
        with _QUIET_LOCK:
            _QUIET_USERS -= 1
            if _QUIET_USERS == 0:
                if sys.stdout is _QUIET_PROXY and _QUIET_PROXY is not None:
                    sys.stdout = _QUIET_PROXY._target
                _QUIET_PROXY = None
        if own_sink is not None:
            own_sink.drain()


class _StreamConsumptionError(Exception):
    """Internal carrier for a stream error and honest progress metadata."""

    def __init__(self, error: Exception, chunks_received: int, elapsed_s: float) -> None:
        super().__init__(str(error))
        self.error = error
        self.chunks_received = chunks_received
        self.elapsed_s = elapsed_s


class StreamTruncated(ConnectionError):
    """A stream ended without the provider ever sending a finish reason: the
    connection closed cleanly partway through the response. Transient (a
    :class:`ConnectionError`), so the call is retried like a dropped one.

    LiteLLM's stream wrapper fills in ``finish_reason="stop"`` (or
    ``"tool_calls"``) on its last chunk whenever the provider stream ends, so
    the rebuilt response alone cannot tell a finished stream from a cut one;
    the wrapper's record of what the provider actually sent can."""


class StreamDeadlineExceeded(TimeoutError):
    """A streamed call's total deadline expired: between received chunks, or
    with no time left for another attempt. Never retried."""


@dataclass(frozen=True)
class _StreamDeadline:
    """One streamed call's total deadline: *seconds* counted from *started*, a
    :func:`time.monotonic` reading taken once, before the call's first
    attempt, so retries and their backoff spend the same budget."""

    seconds: float
    started: float

    def spent(self, *, after_s: float = 0.0) -> bool:
        """Whether the budget is gone now, or will be *after_s* from now."""
        return time.monotonic() + after_s - self.started >= self.seconds

    def exceeded(self, detail: str) -> StreamDeadlineExceeded:
        return StreamDeadlineExceeded(f"stream exceeded the {self.seconds:.0f} s deadline {detail}")


def _is_stream(response: Any) -> bool:
    """True when a ``stream=True`` call actually returned a stream to consume.

    A layer that ignores ``stream`` (a test double, a proxy) hands back a
    complete response instead; that response is used as it is rather than
    iterated. A complete :class:`litellm.ModelResponse` is iterable (pydantic
    yields its fields), so it is excluded by type, not by protocol.
    """
    if isinstance(response, litellm.ModelResponse):
        return False
    return hasattr(response, "__iter__") and not isinstance(response, dict | str | bytes)


#: Models already warned about reporting no usage on a streamed response: one
#: warning per model per process, not one per call.
_WARNED_NO_STREAM_USAGE: set[str] = set()


def _chunk_is_final(chunk: Any) -> bool:
    """True when *chunk* carries a finish reason or usage: the end of a stream
    the provider has already generated (and billed), never cut off for a
    deadline that passed while it arrived."""
    usage = chunk.get("usage") if isinstance(chunk, dict) else getattr(chunk, "usage", None)
    if _positive_usage(usage) is not None:
        return True
    choices = chunk.get("choices", []) if isinstance(chunk, dict) else getattr(chunk, "choices", [])
    return any(_choice_finish_reason(choice) for choice in choices or [])


def _provider_finished(stream: Any) -> bool:
    """Whether the provider itself reported the end of *stream*.

    Read from LiteLLM's ``CustomStreamWrapper.received_finish_reason``, not
    from the chunks, whose final finish reason the wrapper fabricates when the
    provider stream simply ends. Checked only for the providers whose stream
    parsing LiteLLM tracks it for (:data:`_FINISH_TRACKED_PROVIDERS`, verified
    against each provider's wire format); any other stream, and an iterator
    that is not a LiteLLM wrapper (a test double, a proxy), is trusted as
    before. Gemini is not among them: LiteLLM reports the same state for a
    finished and a cut Gemini stream, so a cut one is not detected."""
    provider = getattr(stream, "custom_llm_provider", None)
    if provider not in _FINISH_TRACKED_PROVIDERS or not hasattr(stream, "received_finish_reason"):
        return True
    return bool(stream.received_finish_reason)


#: LiteLLM providers whose stream wrapper sets ``received_finish_reason`` only
#: from the provider's own finish event (OpenAI's ``finish_reason``,
#: Anthropic's ``message_delta.stop_reason``).
_FINISH_TRACKED_PROVIDERS = frozenset({"openai", "azure", "anthropic"})


def _close_provider_stream(stream: Any) -> None:
    """Close the provider iterator under a LiteLLM wrapper, if it has one."""
    provider_stream = getattr(stream, "completion_stream", None)
    close = getattr(provider_stream, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _positive_usage(value: Any) -> Any | None:
    """Return usage only when it reports a positive total token count."""
    total = (
        value.get("total_tokens")
        if isinstance(value, dict)
        else getattr(value, "total_tokens", None)
    )
    if isinstance(total, int | float) and not isinstance(total, bool) and total > 0:
        return value
    return None


def _usage_object(value: Any) -> Any:
    """Convert mapping usage into LiteLLM's attribute-readable shape."""
    if not isinstance(value, dict):
        return value
    from litellm.types.utils import Usage

    known_fields = (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
        "prompt_tokens_details",
    )
    return Usage(**{field: value[field] for field in known_fields if field in value})


def _normalize_tool_call_indices(chunks: list[Any]) -> None:
    """Give each provider-indexed tool call a stable builder index."""
    open_calls: dict[tuple[Any, Any], tuple[int, str | None, str | None]] = {}
    next_index: dict[Any, int] = {}
    for chunk in chunks:
        choices = (
            chunk.get("choices", []) if isinstance(chunk, dict) else getattr(chunk, "choices", [])
        )
        for choice in choices or []:
            choice_index = (
                choice.get("index") if isinstance(choice, dict) else getattr(choice, "index", None)
            )
            delta = (
                choice.get("delta") if isinstance(choice, dict) else getattr(choice, "delta", None)
            )
            if delta is None:
                continue
            tool_calls = (
                delta.get("tool_calls")
                if isinstance(delta, dict)
                else getattr(delta, "tool_calls", None)
            )
            for tool_call in tool_calls or []:
                provider_index = (
                    tool_call.get("index")
                    if isinstance(tool_call, dict)
                    else getattr(tool_call, "index", None)
                )
                call_id = (
                    tool_call.get("id")
                    if isinstance(tool_call, dict)
                    else getattr(tool_call, "id", None)
                )
                function = (
                    tool_call.get("function")
                    if isinstance(tool_call, dict)
                    else getattr(tool_call, "function", None)
                )
                name = (
                    function.get("name")
                    if isinstance(function, dict)
                    else getattr(function, "name", None)
                )
                name = name or None
                key = (choice_index, provider_index)
                current = open_calls.get(key)
                opens_new = current is None
                if current is not None and call_id:
                    if current[1] is None:
                        current = (current[0], call_id, current[2] or name)
                        open_calls[key] = current
                    elif call_id != current[1]:
                        opens_new = True
                if opens_new:
                    builder_index = next_index.get(choice_index, 0)
                    current = (builder_index, call_id or None, name)
                    open_calls[key] = current
                    next_index[choice_index] = builder_index + 1
                elif current is not None and name and current[2] is None:
                    current = (current[0], current[1], name)
                    open_calls[key] = current
                elif current is not None and name and not call_id:
                    # A name fragment extends the name so far; a provider that
                    # repeats the whole name in every delta (or sends the name
                    # so far, growing) must not have it appended to itself.
                    so_far = current[2] or ""
                    combined_name = name if name.startswith(so_far) else f"{so_far}{name}"
                    current = (current[0], current[1], combined_name)
                    open_calls[key] = current
                    if isinstance(function, dict):
                        function["name"] = combined_name
                    elif function is not None:
                        function.name = combined_name
                assert current is not None
                if isinstance(tool_call, dict):
                    tool_call["index"] = current[0]
                else:
                    tool_call.index = current[0]


def _consume_stream(
    stream: Any,
    *,
    model: str,
    deadline: _StreamDeadline | None = None,
    started: float | None = None,
) -> Any | None:
    """Consume and rebuild a LiteLLM stream without estimating request usage.

    Tool-call indices are normalized conservatively by provider index. Usage is
    accepted only from positive provider usage on LiteLLM's raw stream chunks,
    or from yielded chunks when the iterator has no raw chunk list. The call's
    *deadline* is checked as each chunk arrives, so a run can exceed it by at
    most one configured stream read timeout; a stream that ends normally is
    returned complete, even when its end arrives just past the deadline (its
    tokens are billed, and its usage is recorded). *started* is this attempt's
    start, for the abort log. Events LiteLLM skips internally, such as
    provider ping events, cannot be checked here. A chunk that carries a finish
    reason or usage is never aborted for the deadline. A stream the provider
    never finished (it ended with no finish reason of its own) raises
    :class:`StreamTruncated`, which is retried. Under a
    :func:`~dgml_core.time_limits.time_limit`, the limit is checked as each
    chunk arrives too. If iteration aborts, no
    usage is recorded for that attempt. The wrapper itself is not closed
    because it has only async close; its synchronous provider iterator is
    closed directly when available.
    """
    chunks: list[Any] = []
    if started is None:
        started = time.monotonic()
    try:
        for chunk in stream:
            chunks.append(chunk)
            if _chunk_is_final(chunk):
                continue
            if deadline is not None and deadline.spent():
                raise deadline.exceeded(f"after {len(chunks)} chunks")
            left = time_remaining()
            if left is not None and left <= 0:
                # The operation's time limit passed mid-stream: stop paying for
                # tokens nobody will wait for. A BaseException, raised outside
                # the ``except Exception`` below, so the provider stream is
                # closed here first.
                _close_provider_stream(stream)
                limit_s = active_limit_s()
                assert limit_s is not None
                raise TimeLimitExceeded(limit_s)
        if chunks and not _provider_finished(stream):
            raise StreamTruncated(
                f"stream ended after {len(chunks)} chunks without a finish reason from the provider"
            )
    except Exception as exc:
        _close_provider_stream(stream)
        stream = None
        raise _StreamConsumptionError(exc, len(chunks), time.monotonic() - started) from exc
    if not chunks:
        return None

    _normalize_tool_call_indices(chunks)

    usage = None
    raw_chunks = getattr(stream, "chunks", None) if stream is not None else None
    if raw_chunks is None:
        for chunk in chunks:
            chunk_usage = (
                chunk.get("usage") if isinstance(chunk, dict) else getattr(chunk, "usage", None)
            )
            positive = _positive_usage(chunk_usage)
            if positive is not None:
                usage = positive
    else:
        raw_chunks = list(raw_chunks)
        if not raw_chunks:
            return None
        if any(
            _positive_usage(
                chunk.get("usage") if isinstance(chunk, dict) else getattr(chunk, "usage", None)
            )
            is not None
            for chunk in raw_chunks
        ):
            usage_response = litellm.stream_chunk_builder(raw_chunks)
            if usage_response is not None:
                usage = _positive_usage(getattr(usage_response, "usage", None))

    refusals: dict[Any, list[str]] = {}
    for chunk in chunks:
        chunk_choices = (
            chunk.get("choices", []) if isinstance(chunk, dict) else getattr(chunk, "choices", [])
        )
        for choice in chunk_choices or []:
            choice_index = (
                choice.get("index") if isinstance(choice, dict) else getattr(choice, "index", None)
            )
            delta = (
                choice.get("delta") if isinstance(choice, dict) else getattr(choice, "delta", None)
            )
            refusal = (
                delta.get("refusal") if isinstance(delta, dict) else getattr(delta, "refusal", None)
            )
            if isinstance(refusal, str) and refusal:
                refusals.setdefault(choice_index, []).append(refusal)

    rebuilt = litellm.stream_chunk_builder(chunks)
    if rebuilt is None:
        return None
    choices = getattr(rebuilt, "choices", None)
    if not choices:
        return None
    for choice in choices:
        choice_index = (
            choice.get("index") if isinstance(choice, dict) else getattr(choice, "index", None)
        )
        if choice_index not in refusals:
            continue
        message = (
            choice.get("message") if isinstance(choice, dict) else getattr(choice, "message", None)
        )
        if isinstance(message, dict):
            message["refusal"] = "".join(refusals[choice_index])
        elif message is not None:
            message.refusal = "".join(refusals[choice_index])
    if not any(_choice_finish_reason(choice) for choice in choices) and not any(
        _choice_has_payload(choice) for choice in choices
    ):
        return None
    cast(Any, rebuilt).usage = _usage_object(usage) if usage is not None else None

    cost: float | None = None
    if usage is None:
        if model not in _WARNED_NO_STREAM_USAGE:
            _WARNED_NO_STREAM_USAGE.add(model)
            logger.warning(
                "streamed responses from model %r report no usage, so their tokens and cost "
                "are not recorded; if the endpoint supports it, set "
                'extra["stream_options"] = {"include_usage": True}',
                model,
            )
    else:
        try:
            cost = _as_cost(litellm.completion_cost(completion_response=rebuilt, model=model))
        except Exception as exc:
            logger.warning(
                "could not calculate streamed response cost for model %r (%s)",
                model,
                type(exc).__name__,
            )
    if cost is not None:
        hidden = getattr(rebuilt, "_hidden_params", None)
        if not isinstance(hidden, dict):
            hidden = {}
            rebuilt._hidden_params = hidden
        hidden["response_cost"] = cost
    return rebuilt


#: Transport failures: the request or its stream never completed. Retried
#: whatever their message says.
_TRANSIENT_TYPES: tuple[type[BaseException], ...] = (
    TimeoutError,
    ConnectionError,
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
    Timeout,
    APIConnectionError,
    RateLimitError,
    ServiceUnavailableError,
    InternalServerError,
)

#: HTTP statuses that say "not now" rather than "never": a request timeout, a
#: rate limit, a server or gateway fault, and Anthropic's 529 "overloaded".
_TRANSIENT_STATUSES = frozenset({408, 429, 500, 502, 503, 504, 529})

# The message fallback, for an exception that is neither a transport type nor
# carries an HTTP status (a provider SDK's bare ``Exception``, a wrapper's
# ``RuntimeError``). The words match anywhere in the lowercased message. The
# numbers (the three statuses and Windows' WSAECONNRESET) match only as whole
# words, so a token count such as "215290 tokens" is not a 529.
_TRANSIENT_WORDS = (
    "connection",
    "reset",
    "timeout",
    "internalservererror",
    "overloaded",
    "rate limit",
    "rate_limit",
    "ratelimit",
    "too many requests",
)
_TRANSIENT_CODES = re.compile(r"\b(?:529|503|429|10054)\b")


def _http_status(exc: BaseException) -> int | None:
    """The HTTP status *exc* carries: ``status_code`` on litellm's and the
    provider SDKs' errors, ``response.status_code`` on httpx's
    :class:`httpx.HTTPStatusError`. ``None`` when it carries none.

    A provider exception's property can raise anything (httpx raises
    ``RuntimeError`` for a response with no request), and this runs inside the
    retry loop's ``except``, so a failed read counts as no status."""
    try:
        status = getattr(exc, "status_code", None)
        if status is None and isinstance(exc, httpx.HTTPStatusError):
            status = exc.response.status_code
    except Exception:
        return None
    if isinstance(status, int) and not isinstance(status, bool):
        return status
    return None


def _is_transient(exc: BaseException) -> bool:
    """True for a retryable transport or provider failure, including a wrapped one.

    Judged by type first: *exc* and its ``__cause__``/``__context__`` chain are
    read outward from *exc*, and the first exception that is a transport type
    (:data:`_TRANSIENT_TYPES`, retried) or carries an HTTP status (retried only
    for :data:`_TRANSIENT_STATUSES`) decides. So a typed error is never
    re-judged by the words in its message: Anthropic's 400 "prompt is too
    long: 215290 tokens > 200000 maximum" is a ``BadRequestError`` with status
    400 and is not retried, although its text contains "529". Only when no
    exception in the chain is typed does the message fallback
    (:data:`_TRANSIENT_WORDS`, :data:`_TRANSIENT_CODES`) apply. A
    :class:`StreamDeadlineExceeded` anywhere in the chain is never transient:
    the call's budget is spent.
    """
    chain: list[BaseException] = []
    seen: set[int] = set()
    pending: list[BaseException] = [exc]
    while pending:
        current = pending.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        chain.append(current)
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
    if any(isinstance(current, StreamDeadlineExceeded) for current in chain):
        return False
    for current in chain:
        if isinstance(current, _TRANSIENT_TYPES):
            return True
        status = _http_status(current)
        if status is not None:
            return status in _TRANSIENT_STATUSES
    for current in chain:
        message = str(current).lower()
        if any(word in message for word in _TRANSIENT_WORDS):
            return True
        if _TRANSIENT_CODES.search(message):
            return True
    return False


def _log_stream_abort(
    kwargs: dict[str, Any], attempt: int, error: _StreamConsumptionError, *, retrying: bool
) -> None:
    logger.warning(
        "stream aborted for model %r on attempt %d after %d chunks and %.2fs "
        "(%s); no usage recorded; %s",
        kwargs.get("model"),
        attempt + 1,
        error.chunks_received,
        error.elapsed_s,
        type(error.error).__name__,
        "retrying" if retrying else "aborting",
    )


def _choice_has_payload(choice: Any) -> bool:
    """True when a rebuilt choice contains text, reasoning, a tool call, or refusal."""
    message = (
        choice.get("message") if isinstance(choice, dict) else getattr(choice, "message", None)
    )
    if message is None:
        return False

    def field(name: str) -> Any:
        return message.get(name) if isinstance(message, dict) else getattr(message, name, None)

    return bool(
        field("content") or field("tool_calls") or field("reasoning_content") or field("refusal")
    )


def _choice_finish_reason(choice: Any) -> Any:
    """Return a choice's finish reason for mapping and object response shapes."""
    return (
        choice.get("finish_reason")
        if isinstance(choice, dict)
        else getattr(choice, "finish_reason", None)
    )


# Set on an exception :func:`_completion_with_retry` raises: how many calls it
# made before giving up. Read back by :func:`provider_error_context`.
_ATTEMPTS_ATTR = "dgml_attempts"

# Response headers providers put their request id in, most specific first:
# OpenAI, Anthropic, Azure API Management.
_REQUEST_ID_HEADERS = ("x-request-id", "request-id", "apim-request-id")


def _set_attempts(exc: BaseException, attempts: int) -> None:
    # Best effort: an exception class can refuse a new attribute (a __setattr__
    # override), and failing here would replace the provider's error. The count
    # then just goes unreported.
    try:
        setattr(exc, _ATTEMPTS_ATTR, attempts)
    except Exception:
        pass


def _redacted_api_base(api_base: str) -> str:
    """``scheme://host[:port]`` of *api_base*. The rest is dropped because it
    can carry credentials: userinfo, a key in the query string, or a token in
    the path of some gateways."""
    from urllib.parse import urlsplit

    # urlsplit raises ValueError on a malformed IPv6 host ("http://[::1"), and
    # .port on a port that is not a number in range ("https://h:abc").
    try:
        parts = urlsplit(api_base)
        port = parts.port
    except ValueError:
        return "<unparseable api_base>"
    if not parts.hostname:
        return "<unparseable api_base>"
    return f"{parts.scheme}://{parts.hostname}" + (f":{port}" if port else "")


def _provider_request_id(exc: BaseException) -> str | None:
    request_id = getattr(exc, "request_id", None)
    if isinstance(request_id, str) and request_id:
        return request_id
    # LiteLLM keeps the provider's real headers on ``litellm_response_headers``
    # (set after it maps the error); its ``exc.response`` is often a stand-in it
    # builds with no headers, as on Anthropic and Gemini errors. A provider SDK's
    # own error carries them on its response. Anything else has no id to read.
    for headers in (
        getattr(exc, "litellm_response_headers", None),
        getattr(getattr(exc, "response", None), "headers", None),
    ):
        if not isinstance(headers, Mapping):
            continue
        for name in _REQUEST_ID_HEADERS:
            value = headers.get(name)
            if isinstance(value, str) and value:
                return value
    return None


class _Unreported:
    """Type of :data:`_UNREPORTED`."""


#: ``api_key`` default of :func:`provider_error_context`: the caller does not
#: know the key, so its state is left out (distinct from ``None``, no key).
_UNREPORTED = _Unreported()


def _api_key_state(api_key: str | None) -> str:
    """Whether a key was passed — never any part of the key itself. An empty
    key is not sent (see :func:`_build_completion_kwargs`), so it and ``None``
    both leave LiteLLM to find one in the provider's environment variable
    (``OPENAI_API_KEY`` and the like), which may not be the key intended — and
    both read the same, since the request kwargs cannot tell them apart."""
    return "api key passed" if api_key else "api key not passed"


def provider_error_context(
    exc: BaseException,
    *,
    model: str | None = None,
    api_base: str | None = None,
    api_key: str | None | _Unreported = _UNREPORTED,
) -> str:
    """Identifiers for tracing a failed model call, safe to log.

    ``model 'm' at https://host, api key passed, HTTP 500, request id req_…,
    3 attempts`` — each part only when known, ``""`` when none is. The request
    id is what a provider's support needs to look a failure up. ``api_base`` is
    cut to scheme and host (see :func:`_redacted_api_base`); ``api_key`` is
    reported only as passed or not passed (see :func:`_api_key_state`).
    Deliberately absent: the exception's message (callers already carry it) and
    LiteLLM's ``litellm_debug_info``, which embeds the request's messages, i.e.
    document content. The HTTP status is LiteLLM's mapped one (its
    ``InternalServerError`` always says 500).
    """
    # It runs inside ``except`` blocks (the retry log, the phase-1/phase-3
    # failure message), where an error of its own would abort the retries or
    # replace the provider's error. So every value read off *exc* is
    # type-checked before use rather than assumed, and *api_base* is parsed
    # only when it is a string.
    parts: list[str] = []
    if model:
        at = f" at {_redacted_api_base(api_base)}" if isinstance(api_base, str) and api_base else ""
        parts.append(f"model {model!r}{at}")
    if not isinstance(api_key, _Unreported):
        parts.append(_api_key_state(api_key))
    # getattr's default absorbs only AttributeError, and a provider exception's
    # property can raise anything (httpx's RuntimeError for a missing request,
    # say). Keep what was read before it rather than lose the whole context.
    try:
        status = getattr(exc, "status_code", None)
        if isinstance(status, int):
            parts.append(f"HTTP {status}")
        request_id = _provider_request_id(exc)
        if request_id:
            parts.append(f"request id {request_id}")
        attempts = getattr(exc, _ATTEMPTS_ATTR, None)
        if isinstance(attempts, int) and attempts > 1:
            parts.append(f"{attempts} attempts")
    except Exception:
        pass
    return ", ".join(parts)


def describe_call_failure(exc: BaseException, config: LLMConfig) -> str:
    """``"<Type>: <message> (<context>)"`` for a model call made with *config*
    that raised *exc*: the text every "… call failed" error carries. The context
    is :func:`provider_error_context`, since a provider's own message is often
    no more than "Internal Server Error". Like it, safe inside ``except``."""
    context = provider_error_context(
        exc, model=config.model, api_base=config.api_base, api_key=config.api_key
    )
    return f"{type(exc).__name__}: {exc}" + (f" ({context})" if context else "")


#: Optional seam over every synchronous completion: ``recorder(kwargs, call)``
#: returns the response, where ``call(kwargs)`` performs the real request. Set
#: only while a batch job session is active (:mod:`dgml_core.batch.jobs`), which
#: uses it to record synchronous responses and replay them on a resumed run;
#: ``None`` — the default — leaves every call exactly as it was.
_SYNC_RECORDER: Callable[[dict[str, Any], Callable[[dict[str, Any]], Any]], Any] | None = None


def _completion_with_retry(kwargs: dict[str, Any], *, max_retries: int = 3) -> Any:
    """Call litellm.completion with exponential-backoff retries for transient
    failures — both raised errors and *empty* responses.

    Streamed calls are consumed and rebuilt before the same response checks
    run. A streamed request's total deadline is read from the request itself
    (:data:`STREAM_DEADLINE_KWARG`, popped before litellm sees the kwargs), so
    every path that runs a request through here enforces it: the sync driver,
    a batch stage's synchronous fallbacks, a job's raw fallback
    (:func:`_completion_attempts`) and any executor that delegates here. The
    budget starts once, before the first attempt; a retry whose backoff would
    end past it is not made, and :class:`StreamDeadlineExceeded` is raised
    from the error that would have been retried.

    A successful call can still come back with an empty ``choices`` list (zero
    candidates, zero completion tokens): observed intermittently with Gemini via
    litellm, and transient — an immediate retry clears it. Left unhandled it
    surfaces downstream as ``response.choices[0]`` → ``IndexError`` and aborts
    the whole request (e.g. a document's extraction). So an empty response is
    retried like any other transient failure, and only raises
    :class:`EmptyModelResponse` once it persists across every attempt.
    """
    recorder = _SYNC_RECORDER
    if recorder is not None:
        return recorder(kwargs, lambda kw: _completion_attempts(kw, max_retries=max_retries))
    return _completion_attempts(kwargs, max_retries=max_retries)


def _completion_attempts(kwargs: dict[str, Any], *, max_retries: int = 3) -> Any:
    """The retry loop behind :func:`_completion_with_retry`, without the
    recorder seam (a batch job's own synchronous fallback calls this directly,
    having already accounted for the request). The one place a streamed
    request's total deadline is enforced.

    Under a :func:`~dgml_core.time_limits.time_limit`, each attempt is sent only
    with time left and its ``timeout`` capped at that time (for a streamed
    request, the read timeout between chunks; the limit is also checked as
    each chunk arrives), and a failure is retried only when the time left
    covers the backoff; otherwise :class:`~dgml_core.errors.TimeLimitExceeded`
    is raised (chained to the failure, if any). The cap is applied to a copy,
    so the caller's *kwargs*, and so a batch job's request key, are
    unchanged."""
    import litellm

    kwargs = dict(kwargs)
    deadline_s = pop_stream_deadline(kwargs)
    # One budget for the whole call, started before the first attempt: a
    # deadline restarted per attempt would let three retries each run to it.
    deadline = (
        _StreamDeadline(seconds=deadline_s, started=time.monotonic())
        if deadline_s is not None and kwargs.get("stream")
        else None
    )
    delay = 2.0
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        retried_without_stream_options = False
        retry_attempt = False
        # A stream's error, re-raised after its ``except`` block so the
        # provider error keeps its own cause chain (raised inside the block,
        # its ``__context__`` would become the internal wrapper).
        final_stream_exc: Exception | None = None
        while True:
            started = time.monotonic()
            left = check_time_limit()
            try:
                with _quiet_stdout():
                    response = litellm.completion(**_within_time_limit(kwargs, left))
                    if kwargs.get("stream") and _is_stream(response):
                        response = _consume_stream(
                            response,
                            model=str(kwargs.get("model") or ""),
                            deadline=deadline,
                            started=started,
                        )
                break
            except Exception as exc:
                stream_error = exc if isinstance(exc, _StreamConsumptionError) else None
                retry_exc = stream_error.error if stream_error is not None else exc
                _set_attempts(retry_exc, attempt + 1)
                if stream_error is not None:
                    response = None
                transient = _is_transient(retry_exc)
                if (
                    not transient
                    and "stream_options" in str(retry_exc).lower()
                    and "stream_options" in kwargs
                    and not retried_without_stream_options
                    and not (deadline is not None and deadline.spent())
                ):
                    kwargs.pop("stream_options")
                    retried_without_stream_options = True
                    logger.warning(
                        "model %r rejected stream_options; retrying the same attempt without it",
                        kwargs.get("model"),
                    )
                    continue
                if transient:
                    # A transient failure once the time limit has run out is
                    # the limit's doing: TimeLimitExceeded, so the run stops
                    # rather than soft-failing.
                    _raise_if_no_time_to_retry(
                        retry_exc, 0.0 if attempt == max_retries - 1 else delay
                    )
                retrying = transient and attempt < max_retries - 1
                if retrying and deadline is not None and deadline.spent(after_s=delay):
                    # The retry would start at or past the call's deadline, so
                    # it is not made: the budget covers the whole call, not
                    # each attempt.
                    chunks_received = (
                        stream_error.chunks_received if stream_error is not None else 0
                    )
                    if stream_error is not None:
                        _log_stream_abort(kwargs, attempt, stream_error, retrying=False)
                    else:
                        logger.warning(
                            "stream aborted for model %r on attempt %d after 0 chunks and %.2fs "
                            "(%s); no usage recorded; aborting",
                            kwargs.get("model"),
                            attempt + 1,
                            time.monotonic() - started,
                            type(retry_exc).__name__,
                        )
                    deadline_error = deadline.exceeded(
                        f"after {chunks_received} chunks; no time left to retry"
                    )
                    _set_attempts(deadline_error, attempt + 1)
                    raise deadline_error from retry_exc
                if stream_error is not None:
                    _log_stream_abort(kwargs, attempt, stream_error, retrying=retrying)
                if not retrying:
                    if stream_error is not None:
                        final_stream_exc = retry_exc
                        break
                    raise
                last_exc = retry_exc.with_traceback(None)
                stream_error = None
                # A retry that then succeeds leaves no trace in the result, so say
                # it here; INFO, since nothing is degraded yet. Identifiers only:
                # never the exception's debug info, which carries the prompt.
                logger.info(
                    "model call failed (%s, %s); retry %d of %d in %.0fs",
                    type(retry_exc).__name__,
                    provider_error_context(
                        retry_exc,
                        model=kwargs.get("model"),
                        api_base=kwargs.get("api_base"),
                        api_key=kwargs.get("api_key"),
                    ),
                    attempt + 1,
                    max_retries - 1,
                    delay,
                )
                time.sleep(delay)
                delay *= 2
                retry_attempt = True
                break
        if final_stream_exc is not None:
            raise final_stream_exc
        if retry_attempt:
            continue
        # A successful call can still carry an empty choices list (transient
        # provider glitch); retry it rather than let choices[0] IndexError.
        choices = getattr(response, "choices", None)
        if choices is None and isinstance(response, dict):
            choices = response.get("choices")
        if choices:
            return response
        if attempt == max_retries - 1:
            raise EmptyModelResponse(
                f"model returned no choices after {max_retries} attempts "
                f"(model={kwargs.get('model')!r})"
            )
        _raise_if_no_time_to_retry(None, delay)
        if deadline is not None and deadline.spent(after_s=delay):
            logger.warning(
                "model returned no choices (model %r) on attempt %d with no time left "
                "before the stream deadline; aborting",
                kwargs.get("model"),
                attempt + 1,
            )
            raise deadline.exceeded("with no choices returned; no time left to retry")
        # Logged like a raised error's retry: one that then succeeds leaves no
        # trace in the result, yet costs a paid call and the backoff.
        logger.info(
            "model returned no choices (model %r); retry %d of %d in %.0fs",
            kwargs.get("model"),
            attempt + 1,
            max_retries - 1,
            delay,
        )
        time.sleep(delay)
        delay *= 2
    raise last_exc  # type: ignore[misc]


def _within_time_limit(kwargs: dict[str, Any], left: float | None) -> dict[str, Any]:
    """*kwargs* for one attempt with *left* seconds of the time limit remaining
    (``None``: no limit, *kwargs* unchanged). The ``timeout`` is capped at
    *left*, and ``max_retries=0`` keeps the provider SDK from retrying inside
    the attempt — OpenAI's client otherwise retries a timed-out request twice,
    each with the full ``timeout``, unseen by this loop and its time check."""
    if left is None:
        return kwargs
    timeout = kwargs.get("timeout")
    capped = left if timeout is None else min(float(timeout), left)
    return {**kwargs, "timeout": capped, "max_retries": 0}


def _raise_if_no_time_to_retry(exc: BaseException | None, delay: float) -> None:
    """Raise :class:`~dgml_core.errors.TimeLimitExceeded`, chained to *exc*,
    when a time limit is active and what is left of it does not cover a retry
    after *delay* seconds of backoff — the limit cut the attempt short, or the
    retry would start too late to do anything but time out."""
    left = time_remaining()
    if left is not None and left <= delay:
        limit_s = active_limit_s()
        assert limit_s is not None  # a limit is active: time_remaining() said so
        raise TimeLimitExceeded(limit_s) from exc


def _usage_enabled(config: LLMConfig) -> bool:
    """Usage recording happens only when ``record_usage`` is set and a
    workspace to write to is set on the config."""
    return config.record_usage and config.workspace is not None


@contextmanager
def _record_call(config: LLMConfig) -> Iterator[dict[str, Any]]:
    """Per-call auto-recording used *inside* the entry functions.

    Yields a totals dict the entry function accumulates each completion's
    usage into (via :func:`add_partial`). On exit:

    - If an aggregation scope is active (``config._usage_sink`` set by
      :func:`record_usage_for`), fold the totals into it and write nothing —
      the scope emits one combined row.
    - Otherwise, append one :class:`UsageEvent` (gated on ``record_usage`` +
      workspace). A single call therefore yields a single row — or one row
      per tier when its responses were served by more than one (see
      :func:`dgml_core.usage.scope_events`).

    Exceptions propagate after the totals are recorded, so a failed call
    still leaves a row (or contributes its partial usage to the scope).
    ``BaseException`` is classified, not just ``Exception``, so an interrupted
    call (``KeyboardInterrupt``, ``SystemExit``) never leaves an ``ok`` row.
    The write itself can never break the caller (see :func:`record_usage`).
    """
    totals = empty_usage_totals()
    started = time.monotonic()
    error_msg: str | None = None
    outcome = UsageOutcome.OK
    try:
        yield totals
    except (Exception, TimeLimitExceeded) as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        outcome = UsageOutcome.ERROR
        raise
    finally:
        if config._usage_sink is not None:
            add_partial(config._usage_sink, totals)
        elif config.record_usage and config.workspace is not None:
            event = UsageEvent(
                at=now_iso(),
                operation=config.operation or UsageOperation.LLM_CALL,
                model=config.model,
                cost_usd=totals["cost_usd"],
                prompt_tokens=totals["prompt_tokens"],
                completion_tokens=totals["completion_tokens"],
                total_tokens=totals["total_tokens"],
                cache_read_tokens=totals["cache_read_tokens"],
                cache_creation_tokens=totals["cache_creation_tokens"],
                duration_s=round(time.monotonic() - started, 3),
                outcome=outcome,
                context=config.context or {},
                error=error_msg,
                tier=config.tier,
            )
            # One row, or one per tier when the responses span tiers.
            for part in scope_events(event, totals):
                record_usage(config.workspace, part)


# ---------------------------------------------------------------------------
# Step forms: the request/response protocol behind every wrapper
# ---------------------------------------------------------------------------
#
# Each wrapper below exists in two shapes. The ``steps_*`` generator is the
# protocol: it yields the completion kwargs for one request (exactly the dict
# :func:`_build_completion_kwargs` produces), receives the litellm response the
# caller obtained for it, and either yields the next request or returns the
# wrapper's result. The ``call*`` function is the sync driver: it hands each
# yielded step to :func:`_completion_with_retry` and sends the response back.
#
# The split lets a different executor — one that submits a whole wave of
# requests to a provider's batch endpoint and delivers the responses later —
# run the very same request-shaping and continuation logic without a second
# copy of it. Everything a step contains is decided inside the generator, so
# the wire request is identical whichever driver runs it.
#
# The generators are PURE: they build requests and parse responses, nothing
# else. Usage accounting belongs to the driver — ``drive`` opens the
# ``_record_call`` scope, folds each response's usage in before handing it to
# the generator, and closes the generator when it stops driving it. A sync
# call therefore still yields exactly one usage row with the same fields, and
# any other driver gets the same row by following the same three rules.

T = TypeVar("T")

#: One request: the kwargs dict for ``litellm.completion`` as built by
#: :func:`_build_completion_kwargs`.
LLMStep = dict[str, Any]


class FanOut:
    """Fork independent child step generators and join on their results.

    Yielded by an :data:`LLMSteps` generator in place of a request (structured
    concurrency: the children cannot outlive the yield). The yield evaluates to
    ``[result_0, result_1, ...]`` — each child's return value, in *child*
    order, whatever order they finished in. The contract every driver honours:

    - **The children must be independent**: no child's requests may depend on
      another child's responses or side effects. The parent applies any
      order-sensitive side effects itself, after the join, in child order —
      that is what keeps the outcome identical whichever driver runs it.
    - **Sync** (:func:`drive`): the children run one after another, to
      completion, in child order — so the request sequence and every request
      byte are exactly those of ``yield from child_0; yield from child_1; ...``,
      failures included: the first child that fails stops the run there, and
      the children after it are closed without making a request.
    - **Batch** (:func:`dgml_core.batch.run_stage`): the children's pending
      requests are extra in-flight requests of the same unit, sharing each wave
      with every other unit's; the parent resumes once every child has
      returned. Within one child, requests stay strictly ordered.
    - **Failures, per child as for a unit**: a request a driver could not serve
      is thrown into *that child* at its pending ``yield``; only an exception
      escaping the child fails it. In batch every child runs to the end even
      when an earlier one failed (their requests share waves, so they are
      already in flight); in sync the first failure stops the run (above).
      Either way the first failed child's exception, in child order, is
      thrown into the parent at the ``FanOut`` yield instead of sending the
      results. An interrupt (a non-``Exception``
      ``BaseException``) closes every child and propagates.
    - **Usage folds in child order**: each child's per-wrapper subtotals are
      folded, after the parent's preceding ones, in child order — exactly the
      sequence the sync driver produces — so sums associate bit for bit across
      drivers (see :class:`_UsageFold`).
    - **Determinism**: children are primed in child order and a batch driver
      assigns request ids in that order, so a job's replay (keyed by request
      occurrence) meets the same requests in the same order on every run.

    Children may yield ``FanOut`` themselves (nesting). An empty ``FanOut``
    joins at once with ``[]`` and makes no request.
    """

    __slots__ = ("children",)

    def __init__(self, children: Iterable[Generator[Any, Any, Any]]) -> None:
        self.children: tuple[Generator[Any, Any, Any], ...] = tuple(children)

    def __repr__(self) -> str:
        return f"FanOut({len(self.children)} children)"


#: A wrapper's request/response protocol. Contract:
#:
#: - The generator is **pure**: it yields :data:`LLMStep` values, receives the
#:   litellm ``ModelResponse`` obtained for each one (what
#:   :func:`_completion_with_retry` returns), validates it with
#:   :func:`_require_choices`, parses it, and returns the wrapper's result. It
#:   performs no usage accounting and no I/O.
#: - The **driver owns accounting**: it runs the generator inside one
#:   :func:`_record_call` scope and folds every response's usage in *before*
#:   sending the response in, through a :class:`_UsageFold` so the sums
#:   associate per wrapper call exactly as the inline wrappers' did (see
#:   :func:`drive`).
#: - The driver **must close** the generator when it stops driving it for any
#:   reason (``steps.close()``), so an abandoned request never leaves a
#:   suspended generator behind.
#: - A driver **delivers request failures with** ``throw()``: when a request
#:   cannot be served, the driver throws the ``Exception`` into the generator
#:   at the pending ``yield``. Generators that want retry semantics catch
#:   around ``yield from llm.steps_*(...)`` exactly as sync code catches
#:   around ``llm.call(...)`` — and may yield a new step (retry), return, or
#:   re-raise. Only an exception escaping ``throw()`` fails the run. A
#:   ``BaseException`` that is not an ``Exception`` (an interrupt) is never
#:   thrown in; it propagates straight out of the driver.
LLMSteps = Generator[LLMStep, Any, T]

#: An :data:`LLMSteps` generator that may also yield a :class:`FanOut` of
#: child generators (each an ``LLMSteps`` or ``LLMFlow`` itself) in place of a
#: request: the driver runs the children and sends their return values back as
#: a list in child order (see :class:`FanOut` for the join contract). Every
#: driver — :func:`drive` and :func:`dgml_core.batch.run_stage` — accepts
#: either; the ``steps_*`` primitives are plain ``LLMSteps``. Kept a separate
#: alias so code that hand-drives a primitive still sees only requests.
LLMFlow = Generator[LLMStep | FanOut, Any, T]


def _require_choices(response: Any) -> None:
    """Reject a response with no ``choices`` (missing or empty).

    Mirrors the guard in :func:`_completion_with_retry`, which retries such
    responses from the default executor. A custom executor — or a batch result
    that arrived empty — reaches the generators without that retry, so the
    generators check every response themselves and fail with a clear
    :class:`EmptyModelResponse` instead of an ``IndexError`` on ``choices[0]``.
    """
    choices = getattr(response, "choices", None)
    if choices is None and isinstance(response, dict):
        choices = response.get("choices")
    if not choices:
        raise EmptyModelResponse("model response carries no choices")


# ---------------------------------------------------------------------------
# Wrapper-ordered usage folding
# ---------------------------------------------------------------------------
#
# Before the step split, every wrapper call (``call``, ``call_continued``, ...)
# opened its own ``_record_call`` scope: its responses summed into that call's
# subtotal, and on exit the subtotal folded into the enclosing
# ``record_usage_for`` sink — or became the row. A driver that summed a whole
# multi-wrapper generator into one scope total first and folded *that* into the
# sink would compute ``sink + (w1 + w2)`` where the inline code computed
# ``(sink + w1) + w2``: the same number except in the last float digit. Rows
# are compared bit for bit (and against rows recorded before the split), so
# every driver folds through :class:`_UsageFold`, which reproduces the inline
# association exactly. The primitives tag each step they yield with the id of
# their invocation (:class:`_WrapperStep`) so a driver can see where one
# wrapper call ends and the next begins without any change to the request.

_wrapper_ids = itertools.count(1)


def _next_wrapper_id() -> int:
    """A fresh id for one ``steps_*`` primitive invocation."""
    return next(_wrapper_ids)


class _WrapperStep(dict[str, Any]):
    """An :data:`LLMStep` carrying the id of the primitive invocation that
    built it (``wrapper_id``).

    It *is* the completion-kwargs dict — equal to, unpacked and serialized
    exactly as the plain dict — so the tag never reaches the wire; drivers
    read it off the step object they were handed.
    """

    wrapper_id: int


def _wrapper_step(wrapper_id: int, kwargs: dict[str, Any]) -> LLMStep:
    step = _WrapperStep(kwargs)
    step.wrapper_id = wrapper_id
    return step


def _fold_target(config: LLMConfig, totals: dict[str, Any]) -> dict[str, Any]:
    """Where a finished wrapper subtotal goes: the enclosing
    :func:`record_usage_for` sink when one is open (as the inline wrappers'
    ``_record_call`` exit did), else the driving scope's own row totals."""
    return config._usage_sink if config._usage_sink is not None else totals


class _UsageFold:
    """Sum responses into per-wrapper-call subtotals and hand each finished
    subtotal to *fold*, in the order the inline wrappers folded them.

    :meth:`add` takes each response's usage together with the step it
    answered; a step from a different primitive invocation than the previous
    one (or an untagged step, which counts as its own call) closes the
    running subtotal first. :meth:`flush` closes the last one; drivers call
    it before their accounting scope exits.
    """

    def __init__(self, fold: Callable[[dict[str, Any]], None]) -> None:
        self._fold = fold
        self._wrapper: int | None = None
        self._sub: dict[str, Any] | None = None

    def add(self, step: Any, usage: dict[str, Any]) -> None:
        wrapper = getattr(step, "wrapper_id", None)
        if self._sub is not None and (wrapper is None or wrapper != self._wrapper):
            self.flush()
        if self._sub is None:
            self._sub = empty_usage_totals()
            self._wrapper = wrapper
        add_partial(self._sub, usage)

    def flush(self) -> None:
        if self._sub is not None:
            sub, self._sub, self._wrapper = self._sub, None, None
            self._fold(sub)

    def emit(self, sub: dict[str, Any]) -> None:
        """Hand an already-finished subtotal on, after the running one: how a
        batch driver folds a :class:`FanOut` child's subtotals into its
        parent's at the join, in the sequence the sync driver produces."""
        self.flush()
        self._fold(sub)


def drive(
    steps: LLMFlow[T],
    config: LLMConfig,
    execute: Callable[[LLMStep], Any] | None = None,
) -> T:
    """Run a ``steps_*`` generator to completion and return its result.

    The sync driver, and the reference for any other: it owns the usage
    accounting the generators deliberately do not do. One :func:`_record_call`
    scope on *config* wraps the whole run; each response's usage is folded in
    *before* the response is sent into the generator — summed per wrapper call
    and each call's subtotal folded into the enclosing :func:`record_usage_for`
    sink (else the scope's row) in order, the inline wrappers' exact float
    association (see :class:`_UsageFold`) — so a failure
    while parsing still leaves the row carrying what was spent; an
    ``Exception`` from ``execute`` is thrown into the generator at its pending
    ``yield`` (see :data:`LLMSteps`) — a generator that catches it and yields
    again keeps the run going, one that does not re-raises it out of the
    scope, which records the error row exactly as the inline wrappers did;
    and the generator is closed on every exit. A failed request contributes
    no usage (there was no response). A :class:`FanOut` runs its children
    here one after another, in child order, under the same scope and fold.

    ``execute`` turns one step into a response; it defaults to
    :func:`_completion_with_retry` (resolved at call time, so a test that
    patches the module attribute still intercepts every request).
    """
    run = execute if execute is not None else _completion_with_retry
    with _record_call(config) as totals:
        fold = _UsageFold(lambda sub: add_partial(_fold_target(config, totals), sub))
        try:
            return cast(T, _drive_steps(steps, config, run, fold))
        finally:
            # Before the scope exits, so its row (or its fold into an
            # enclosing sink) sees the last wrapper's subtotal.
            fold.flush()


def _drive_steps(
    steps: LLMFlow[Any],
    config: LLMConfig,
    run: Callable[[LLMStep], Any],
    fold: _UsageFold,
) -> Any:
    """:func:`drive`'s loop over one generator (a whole run, or one
    :class:`FanOut` child): every response folded into *fold* before it is
    sent in, every request failure thrown in, the generator closed on exit.

    A ``FanOut`` runs its children here, one after another in child order,
    through the same *fold* — so the request sequence and the usage folding
    are exactly those of ``yield from`` over each child in turn."""
    try:
        try:
            step = next(steps)
        except StopIteration as done:
            return done.value
        while True:
            if isinstance(step, FanOut):
                results, failure = _drive_fanout(step, config, run, fold)
                try:
                    step = steps.send(results) if failure is None else steps.throw(failure)
                except StopIteration as done:
                    return done.value
                continue
            try:
                response = run(step)
            except Exception as exc:
                # Deliver the failure at the pending yield. An uncaught
                # exception re-raises out of throw() and leaves the scope
                # as the error row; a caught one may yield a retry step.
                try:
                    step = steps.throw(exc)
                except StopIteration as done:
                    return done.value
                continue
            fold.add(step, with_tier(extract_cost_and_tokens(response), response, config.tier))
            try:
                step = steps.send(response)
            except StopIteration as done:
                return done.value
    finally:
        steps.close()


def _drive_fanout(
    fan: FanOut,
    config: LLMConfig,
    run: Callable[[LLMStep], Any],
    fold: _UsageFold,
) -> tuple[list[Any], Exception | None]:
    """Run the children of *fan* one after another, in child order (the sync
    side of the :class:`FanOut` contract), as ``yield from`` would: the first
    child whose ``Exception`` escapes stops the run, and the children after it
    are closed without making a request. Returns the results in child order
    and that ``Exception`` (or ``None``); an interrupt closes the children not
    yet run and propagates."""
    results: list[Any] = []
    unrun = list(fan.children)
    try:
        while unrun:
            child = unrun.pop(0)
            try:
                results.append(_drive_steps(child, config, run, fold))
            except Exception as exc:
                return results, exc
    finally:
        for child in unrun:  # after a failure or an interrupt
            child.close()
    return results, None


def steps_call(
    config: LLMConfig,
    *,
    system_prompt: str | tuple[str, str],
    user_content: list[dict[str, Any]],
    cache: bool = False,
) -> LLMSteps[str]:
    """Step form of :func:`call`: one request, returns the assistant text."""
    is_anthropic = is_anthropic_model(config.model)
    sys_msg = _build_system_message(system_prompt, cache=cache, is_anthropic=is_anthropic)
    user_blocks = (
        _mark_document_cacheable(user_content) if (cache and is_anthropic) else user_content
    )
    messages: list[dict[str, Any]] = [
        sys_msg,
        {"role": "user", "content": user_blocks},
    ]
    response = yield _wrapper_step(
        _next_wrapper_id(), _build_completion_kwargs(config, messages=messages)
    )
    _require_choices(response)
    content = response["choices"][0]["message"]["content"]
    if content is None:
        # Casting None to str used to push the failure downstream, where it
        # surfaced as an unparseable payload with no hint of the cause.
        raise EmptyModelResponse(
            f"model returned no message content (model={config.model!r}{_no_text_detail(response)})"
        )
    return cast(str, content)


def steps_continued(
    config: LLMConfig,
    *,
    system_prompt: str | tuple[str, str],
    user_content: list[dict[str, Any]],
    cache: bool = False,
    max_rounds: int = 4,
) -> LLMSteps[str]:
    """Step form of :func:`call_continued`: one request per round, a further
    round only while the reply is length-truncated; returns the stitched text."""
    is_anthropic = is_anthropic_model(config.model)
    sys_msg = _build_system_message(system_prompt, cache=cache, is_anthropic=is_anthropic)
    user_blocks = (
        _mark_document_cacheable(user_content) if (cache and is_anthropic) else user_content
    )
    base: list[dict[str, Any]] = [sys_msg, {"role": "user", "content": user_blocks}]
    # Extended thinking and assistant prefill are mutually exclusive on
    # Anthropic: with reasoning enabled the API rejects a prefilled turn
    # ("This model does not support assistant message prefill"). That is the
    # other half of the truncation-path breakage — it cost ~13% of calls on one
    # model — so gate on the request shape, not just the provider.
    prefill = (
        supports_assistant_prefill(config.model)
        and config.reasoning_effort is None
        # `thinking="disabled"` is what makes prefill usable again on these
        # models, so only an ENABLED mode has to suppress it.
        and config.thinking != "adaptive"
    )
    acc = ""
    # Held for the failure path below, so a caller that set max_rounds=0 gets
    # the same error as one whose rounds all came back textless.
    response: Any = None
    wrapper_id = _next_wrapper_id()
    for _ in range(max_rounds):
        # On continuation rounds the accumulated text becomes an assistant
        # prefill; the provider resumes from its exact end (a length cut lands
        # mid-token, so there is no trailing whitespace to trip Anthropic).
        # Where prefill isn't honoured (OpenAI) the partial is still shown as
        # the assistant turn, but a final user turn has to ask for the
        # continuation explicitly — otherwise the model restarts the reply.
        messages = list(base)
        if acc:
            messages.append({"role": "assistant", "content": acc})
            if not prefill:
                messages.append(
                    {
                        "role": "user",
                        "content": prompt(PromptKey.CONTINUE_TRUNCATED),
                    }
                )
        response = yield _wrapper_step(
            wrapper_id, _build_completion_kwargs(config, messages=messages)
        )
        _require_choices(response)
        choice = response.choices[0]
        acc += cast(str, choice.message.content or "")
        if getattr(choice, "finish_reason", None) != "length":
            break
    if not acc:
        # Every round returned reasoning, or nothing at all. Returning "" here
        # sent an empty transcription window downstream, where it read as a
        # document the model could not transcribe rather than a call that never
        # produced text.
        raise EmptyModelResponse(
            f"model returned no message content (model={config.model!r}{_no_text_detail(response)})"
        )
    return acc


def steps_with_refinement(
    config: LLMConfig,
    *,
    system_prompt: str | tuple[str, str],
    user_content: list[dict[str, Any]],
    refine_instruction: list[dict[str, Any]],
    cache: bool = False,
) -> LLMSteps[tuple[str, str]]:
    """Step form of :func:`call_with_refinement`: the draft request, then the
    grounded refine request; returns ``(draft, refined)``."""
    is_anthropic = is_anthropic_model(config.model)
    sys_msg = _build_system_message(system_prompt, cache=cache, is_anthropic=is_anthropic)
    user_blocks = (
        _mark_last_block_cacheable(user_content) if (cache and is_anthropic) else user_content
    )
    user_msg = {"role": "user", "content": user_blocks}

    # Both requests fold into one aggregated row (the driver's). The default
    # executor retries an empty/transient response; _require_choices covers
    # any other executor so choices[0] never IndexErrors.
    wrapper_id = _next_wrapper_id()
    draft_resp = yield _wrapper_step(
        wrapper_id, _build_completion_kwargs(config, messages=[sys_msg, user_msg])
    )
    _require_choices(draft_resp)
    draft = cast(str, draft_resp["choices"][0]["message"]["content"])

    refine_msgs: list[dict[str, Any]] = [
        sys_msg,
        user_msg,
        {"role": "assistant", "content": draft},
        {"role": "user", "content": refine_instruction},
    ]
    refined_resp = yield _wrapper_step(
        wrapper_id, _build_completion_kwargs(config, messages=refine_msgs)
    )
    _require_choices(refined_resp)
    refined = cast(str, refined_resp["choices"][0]["message"]["content"])
    return draft, refined


def steps_with_tools(
    config: LLMConfig,
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    tool_choice: str | dict[str, Any] | None = None,
    cache: bool = False,
) -> LLMSteps[CallResult]:
    """Step form of :func:`call_with_tools`: one request, returns the
    :class:`CallResult`.

    ``duration_s`` is measured from just before the request is yielded to just
    after the generator resumes with the response. Under the sync driver that
    is the call's wall time; under a deferred (batch) driver it also includes
    the time the request waited in the queue, which is acceptable and expected.
    """
    if cache and is_anthropic_model(config.model):
        messages = _mark_system_message_cacheable(messages)
    kwargs = _build_completion_kwargs(
        config,
        messages=messages,
        tools=tools,
        tool_choice=tool_choice,
    )
    started = time.monotonic()
    response = yield _wrapper_step(_next_wrapper_id(), kwargs)
    duration_s = round(time.monotonic() - started, 3)
    _require_choices(response)
    usage = extract_cost_and_tokens(response)

    message = response.choices[0].message
    tool_calls = list(getattr(message, "tool_calls", None) or [])
    content = getattr(message, "content", None)
    finish_reason = getattr(response.choices[0], "finish_reason", None)

    return CallResult(
        response=response,
        message=message,
        content=content,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        usage=usage,
        duration_s=duration_s,
    )


def _no_text_detail(response: Any) -> str:
    """Why a reply carries no assistant text, as a short parenthetical.

    Two causes need different fixes and the bare message told them apart in
    neither: ``finish_reason="length"`` means the output budget ran out before
    any text was emitted (raise ``max_tokens``, or ask for less), while a reply
    whose only content is reasoning means the model spent the budget thinking
    (disable thinking, or raise the budget). Extended thinking makes the second
    case reachable on any Claude 4.6+/5 model that is left on its default.
    """
    reason: Any = None
    reasoning_only = False
    try:
        choice = response.choices[0]
        reason = getattr(choice, "finish_reason", None)
        reasoning_only = bool(getattr(choice.message, "reasoning_content", None))
    except (AttributeError, IndexError, KeyError, TypeError):
        pass
    parts = [
        f"finish_reason={reason!r}" if reason else "",
        "reasoning only" if reasoning_only else "",
    ]
    detail = ", ".join(x for x in parts if x)
    return f", {detail}" if detail else ""


def call(
    config: LLMConfig,
    *,
    system_prompt: str | tuple[str, str],
    user_content: list[dict[str, Any]],
    cache: bool = False,
) -> str:
    """Invoke the configured model and return the assistant text.

    `cache=True` enables provider prompt caching. For Anthropic models it
    adds `cache_control: {"type": "ephemeral"}` markers on the static system
    prefix and the last attached document. For other providers caching is
    implicit (Gemini/OpenAI cache stable prefixes automatically) so the flag
    is a no-op there.

    Sync driver over :func:`steps_call`.
    """
    return drive(
        steps_call(config, system_prompt=system_prompt, user_content=user_content, cache=cache),
        config,
    )


def call_continued(
    config: LLMConfig,
    *,
    system_prompt: str | tuple[str, str],
    user_content: list[dict[str, Any]],
    cache: bool = False,
    max_rounds: int = 4,
) -> str:
    """Like :func:`call`, but transparently continue a length-truncated reply.

    When the model stops with ``finish_reason == "length"`` (Anthropic
    ``max_tokens``), the partial reply is fed back as an assistant turn so the
    provider resumes generation from its exact end (prefill continuation), and
    the chunks are concatenated into one coherent output. Loops until the reply
    finishes for another reason or ``max_rounds`` is reached. An untruncated
    reply costs exactly one call, identical to :func:`call`.

    Sync driver over :func:`steps_continued`.
    """
    return drive(
        steps_continued(
            config,
            system_prompt=system_prompt,
            user_content=user_content,
            cache=cache,
            max_rounds=max_rounds,
        ),
        config,
    )


def call_with_tools(
    config: LLMConfig,
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    tool_choice: str | dict[str, Any] | None = None,
    cache: bool = False,
) -> CallResult:
    """Invoke the configured model with tool definitions; return the full
    message plus parsed usage.

    Unlike :func:`call`, this exposes the assistant message object so
    callers can inspect ``tool_calls`` and ``finish_reason``. Provider-
    aware kwarg shaping is applied here, so callers don't have to know
    that Anthropic rejects ``reasoning_effort`` with a forced
    ``tool_choice``.

    ``tool_choice`` defaults to ``None``, meaning the kwarg is omitted
    on the wire — every major provider treats absent ``tool_choice`` as
    ``"auto"`` (model decides whether to call a tool), so callers that
    want auto behaviour can leave the argument unset. Pass
    ``"required"`` or a ``{"type": "function", ...}`` dict to force a
    tool call; the Anthropic ``reasoning_effort`` drop is keyed off
    that forced choice.

    ``cache=True`` enables provider prompt caching. For Anthropic-routed
    models it tags the system message with ``cache_control: {"type":
    "ephemeral"}`` (via :func:`_mark_system_message_cacheable`), so the
    tools + system prefix — identical across every call in a docset —
    replays at ~10% token cost within the 5-minute TTL. Callers that also
    carry a *stable* user-content block (e.g. the docset schema text that is
    byte-identical across every file) tag that block themselves before
    calling; per-request-volatile blocks (per-file PDF, per-page image/OCR
    words) are never tagged. litellm forwards ``cache_control`` on system and
    message content blocks for Anthropic even on tool-carrying requests, so
    caching composes with ``tools``. Caching changes only billing and
    latency — the request the model sees, and hence its output, are
    unaffected. For non-Anthropic providers caching is implicit and the flag
    is a no-op.

    Sync driver over :func:`steps_with_tools`.
    """
    return drive(
        steps_with_tools(
            config, messages=messages, tools=tools, tool_choice=tool_choice, cache=cache
        ),
        config,
    )


def empty_usage_totals() -> dict[str, Any]:
    """A fresh totals dict shaped like :func:`extract_cost_and_tokens`'s
    output. Callers running multi-call loops accumulate per-call usage
    into one of these via :func:`dgml.usage.add_partial`.
    """
    return {
        "cost_usd": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "cache_read_tokens": 0,
        "cache_creation_tokens": 0,
    }


#: Key a batch driver sets on an open :func:`record_usage_for` sink to mark the
#: scope's row with its tier (the scope config's own ``tier`` otherwise).
SINK_TIER_KEY = "_tier"


@contextmanager
def record_usage_for(config: LLMConfig) -> Iterator[None]:
    """Aggregate every LLM call made with *config* inside this block into ONE
    ``usage.jsonl`` row, instead of one row per call.

    Recording context (``workspace``, ``operation``, ``context``) is read off
    the config, and the whole scope is gated on ``config.record_usage`` — with
    recording off (or no workspace) this is a transparent no-op. Use it only
    for a genuinely multi-call operation (e.g. a per-page extraction loop);
    single-call sites need no wrapper — the call records its own row.

    While the scope is open, the entry functions fold their per-call usage into
    a shared accumulator rather than each writing a row; on exit — success or
    exception — one combined :class:`UsageEvent` is appended. Its ``tier`` is
    the one that served the scope's responses (each response's tier marker,
    else the driving config's tier); a scope with no responses falls back to
    the scope config's tier, or batch when a batch driver marked the sink via
    ``totals[SINK_TIER_KEY]``. A scope whose responses span tiers appends one
    row per tier instead (:func:`dgml_core.usage.scope_events`). Nesting is safe:
    an inner scope defers to the outer one. The write can never break the
    caller (see :func:`record_usage`); exceptions propagate after the row.
    """
    # Disabled, or already inside an outer scope → pass through untouched.
    if not _usage_enabled(config) or config._usage_sink is not None:
        yield
        return

    totals = empty_usage_totals()
    started = time.monotonic()
    error_msg: str | None = None
    outcome = UsageOutcome.OK
    config._usage_sink = totals
    try:
        yield
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        outcome = UsageOutcome.ERROR
        raise
    finally:
        config._usage_sink = None
        workspace = config.workspace
        if workspace is not None:
            event = UsageEvent(
                at=now_iso(),
                operation=config.operation or UsageOperation.LLM_CALL,
                model=config.model,
                cost_usd=totals["cost_usd"],
                prompt_tokens=totals["prompt_tokens"],
                completion_tokens=totals["completion_tokens"],
                total_tokens=totals["total_tokens"],
                cache_read_tokens=totals["cache_read_tokens"],
                cache_creation_tokens=totals["cache_creation_tokens"],
                duration_s=round(time.monotonic() - started, 3),
                outcome=outcome,
                context=config.context or {},
                error=error_msg,
                tier=as_pricing_tier(totals.get(SINK_TIER_KEY), config.tier),
            )
            # One row, or one per tier when the responses span tiers.
            for part in scope_events(event, totals):
                record_usage(workspace, part)


__all__ = [
    "ANTHROPIC_MODEL_PATTERNS",
    "OPENAI_MODEL_PATTERNS",
    "PDF_NATIVE_MODEL_PATTERNS",
    "SINK_TIER_KEY",
    "CallResult",
    "FanOut",
    "LLMConfig",
    "LLMFlow",
    "LLMStep",
    "LLMSteps",
    "add_partial",
    "build_user_content",
    "call",
    "call_continued",
    "call_with_refinement",
    "call_with_tools",
    "drive",
    "empty_usage_totals",
    "is_anthropic_model",
    "is_gemini_model",
    "is_openai_model",
    "is_openai_reasoning_model",
    "record_usage_for",
    "steps_call",
    "steps_continued",
    "steps_with_refinement",
    "steps_with_tools",
    "supports_assistant_prefill",
    "supports_native_pdf",
    "supports_vision",
]
