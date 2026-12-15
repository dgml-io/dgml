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

from __future__ import annotations

import contextvars
import json
import logging
import re
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest
from dgml_core import layout, llm
from dgml_core.docsets import DocSetStore
from dgml_core.errors import (
    AuthError,
    ConversionFailed,
    FileNotFound,
    GroundedConfigInvalid,
    GroundedConfigMissing,
    RecordedError,
    SchemaGenerationFailed,
    SchemaNotFound,
    ValuesExtractionFailed,
    append_recorded_error,
)
from dgml_core.extraction_schema import EXTRACTED_VALUE, parse_rnc
from dgml_core.extraction_xml import dgml_xml_to_values
from dgml_core.files import FileStore
from dgml_core.grounded import (
    _MAX_NO_TOOL_CALL_RETRIES,
    _SCHEMA_TREE_MAX_DEPTH,
    DEFAULT_MAX_TOOL_ITERS,
    GroundedConfig,
    _describe_run,
    _drop_bboxes_from_schema,
    _empty_totals,
    _field_node_schema,
    _pdf_bytes,
    _phase1_attempt_steps,
    _phase1_llm_config,
    _repair_submit_values_args,
    _submit_schema_tool,
    _to_page_pixels,
    extract_values,
    generate_schema,
    get_page_words,
    load_grounded_config,
)
from dgml_core.models import FileRecord
from dgml_core.storage import Workspace

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DEFAULT_SCHEMA_MODEL = "anthropic/claude-opus-4-7"
DEFAULT_VALUES_MODEL = "gemini/gemini-3.1-pro-preview"

# Extraction schemas are RNC at rest. A lowercase `title` tag keeps the
# engine's JSON-Schema property key "title" (matching the mocked LLM output).
_TITLE_RNC = """\
namespace dg = "http://dgml.io/ns/dg#"
namespace docset = "http://www.dgml.io/ws/Test"

start =
  element dg:chunk {
    (text | title)*
  }

title =
  element docset:title {
    text
  }
"""


def _write_grounded_config(workspace: Workspace, section: dict[str, object]) -> None:
    from .conftest import write_config

    write_config(workspace, {"grounded": section})


def _seed_file(
    workspace: Workspace,
    file_id: str,
    *,
    pdf_bytes: bytes = b"%PDF-1.4 fake\n",
    page_count: int = 1,
    filename: str = "doc.pdf",
) -> None:
    """Create a minimal file record + a placeholder source PDF in the store.

    The PDF doesn't need to be valid for these tests — `extract_values` /
    `generate_schema` read the bytes and hand them to a mocked litellm, which
    never inspects them.
    """
    record = FileRecord(
        id=file_id,
        original_path=f"/fake/{filename}",
        original_filename=filename,
        sha256="0" * 64,
        added_at="2026-01-01T00:00:00Z",
        page_count=page_count,
        text_mode="digital",
    )
    workspace.docs.put_doc("files", file_id, record.to_json())
    workspace.blobs.put_blob(layout.file_source_key(file_id, filename), pdf_bytes)


def _seed_page_text(
    workspace: Workspace,
    file_id: str,
    page: int,
    *,
    width: int = 1000,
    height: int = 1000,
    words: list[dict[str, Any]] | None = None,
) -> None:
    """Drop a ``page_text/page_N.json`` so :func:`get_page_words` has data."""
    if words is None:
        # Two trivial words. Boxes are integer image pixels [left, top,
        # right, bottom] throughout, so assertions read straight off them.
        words = [
            {"t": "Hello", "l": [100, 210, 182, 242]},
            {"t": "world", "l": [190, 210, 290, 242]},
        ]
    payload = {
        "file_id": file_id,
        "page": page,
        "width": width,
        "height": height,
        "words": words,
    }
    workspace.blobs.put_blob(layout.file_page_text_key(file_id, page), json.dumps(payload).encode())


def _seed_page_image(workspace: Workspace, file_id: str, page: int) -> None:
    """Drop a minimal PNG so phase-3 ``image_path.exists()`` passes.
    Bytes never reach a real decoder — litellm is mocked in these tests."""
    workspace.blobs.put_blob(layout.file_page_image_key(file_id, page), b"\x89PNG\r\n\x1a\n")


def _png_header(width: int, height: int) -> bytes:
    """The PNG signature plus an IHDR chunk: enough for the size to be read."""
    ihdr = width.to_bytes(4, "big") + height.to_bytes(4, "big") + b"\x08\x02\x00\x00\x00"
    return b"\x89PNG\r\n\x1a\n" + (13).to_bytes(4, "big") + b"IHDR" + ihdr + b"\x00" * 4


@pytest.fixture(autouse=True)
def _deterministic_stream_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    """Price streams locally because the sandbox cannot download LiteLLM's table."""

    def completion_cost(*, completion_response: Any, **_kwargs: Any) -> float:
        usage = getattr(completion_response, "usage", None)
        if usage is None:
            raise ValueError("usage is required")
        return float(usage.prompt_tokens * 1e-6 + usage.completion_tokens * 2e-6)

    monkeypatch.setattr("litellm.completion_cost", completion_cost)


class _StreamableResponse(SimpleNamespace):
    """Completion-shaped test response that also yields real LiteLLM chunks."""

    def _stream_chunk(self, *, include_usage: bool) -> Any:
        from litellm.types.utils import (
            ChatCompletionDeltaToolCall,
            Delta,
            Function,
            ModelResponseStream,
            StreamingChoices,
            Usage,
        )

        choice = self.choices[0]
        message = choice.message
        tool_calls = [
            ChatCompletionDeltaToolCall(
                index=index,
                id=call.id,
                type="function",
                function=Function(
                    name=call.function.name,
                    arguments=call.function.arguments,
                ),
            )
            for index, call in enumerate(message.tool_calls or [])
        ]
        chunk = ModelResponseStream(
            id="test-stream",
            model="gpt-4o",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        content=message.content,
                        tool_calls=tool_calls or None,
                        reasoning_content=getattr(message, "reasoning_content", None),
                    ),
                    finish_reason=getattr(choice, "finish_reason", None),
                )
            ],
        )
        usage = getattr(self, "usage", None)
        if include_usage and usage is not None:
            cast(Any, chunk).usage = Usage(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
                cache_read_input_tokens=getattr(usage, "cache_read_input_tokens", None),
                cache_creation_input_tokens=getattr(usage, "cache_creation_input_tokens", None),
            )
        return chunk

    @property
    def chunks(self) -> list[Any]:
        """Raw provider chunks, including usage as LiteLLM retains it."""
        return [self._stream_chunk(include_usage=True)]

    def __iter__(self) -> Any:
        yield self._stream_chunk(include_usage=False)


def _tool_call_response(
    name: str,
    arguments: dict[str, Any],
    *,
    call_id: str = "call_1",
    cost_usd: float | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    cache_read_tokens: int | None = None,
    cache_creation_tokens: int | None = None,
) -> _StreamableResponse:
    """A litellm-shaped completion response with one tool call.

    ``cost_usd`` is the unstreamed shape (litellm's ``response_cost`` hidden
    param on a complete response); a test that answers at
    ``_completion_with_retry`` reads it, a streamed one prices usage from the
    chunks and ignores it. Token fields are optional. When set they get plumbed through
    the same attributes :func:`dgml_core.usage.extract_cost_and_tokens` reads
    in production, so tests can lock telemetry math. Cache counters use the
    litellm source names (``cache_read_input_tokens`` /
    ``cache_creation_input_tokens``)."""
    call = SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
    )
    msg = SimpleNamespace(content=None, tool_calls=[call])
    response = _StreamableResponse(choices=[SimpleNamespace(message=msg)])
    if cost_usd is not None:
        response._hidden_params = {"response_cost": cost_usd}
    has_cache = cache_read_tokens is not None or cache_creation_tokens is not None
    if prompt_tokens is not None or completion_tokens is not None or has_cache:
        total = (prompt_tokens or 0) + (completion_tokens or 0)
        response.usage = SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total,
        )
        if cache_read_tokens is not None:
            response.usage.cache_read_input_tokens = cache_read_tokens
        if cache_creation_tokens is not None:
            response.usage.cache_creation_input_tokens = cache_creation_tokens
    return response


def _truncated_response() -> _StreamableResponse:
    """A turn that stopped with finish_reason='length' mid-tool-call."""
    call = SimpleNamespace(
        id="trunc",
        function=SimpleNamespace(name="submit_values", arguments='{"values": {"Bi'),
    )
    return _StreamableResponse(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=None, tool_calls=[call]), finish_reason="length"
            )
        ]
    )


def _no_tool_call_response(
    content: str | None = "I have no tools.",
    finish_reason: str | None = None,
    *,
    reasoning_content: str | None = None,
) -> _StreamableResponse:
    msg = SimpleNamespace(content=content, tool_calls=[], reasoning_content=reasoning_content)
    return _StreamableResponse(choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)])


# ---------------------------------------------------------------------------
# load_grounded_config
# ---------------------------------------------------------------------------


def test_load_config_missing_when_no_config_file(workspace: Workspace) -> None:
    with pytest.raises(GroundedConfigMissing):
        load_grounded_config(workspace)


def test_load_config_missing_when_no_grounded_section(workspace: Workspace) -> None:
    # No [grounded] section and no [models] tiers → nothing resolves the models.
    workspace.config_path.write_text("[ocr]\n", encoding="utf-8")
    with pytest.raises(GroundedConfigMissing):
        load_grounded_config(workspace)


def test_load_config_invalid_when_malformed_toml(workspace: Workspace) -> None:
    from dgml_core.errors import CorruptMetadata

    workspace.config_path.write_text("this is = not = valid toml", encoding="utf-8")
    with pytest.raises(CorruptMetadata):
        load_grounded_config(workspace)


def test_load_config_invalid_when_grounded_not_object(workspace: Workspace) -> None:
    from dgml_core.errors import CorruptMetadata

    workspace.config_path.write_text('grounded = "azure"\n', encoding="utf-8")
    with pytest.raises(CorruptMetadata):
        load_grounded_config(workspace)


def test_load_config_missing_model_without_tier(workspace: Workspace) -> None:
    # One model set on the section, the other neither overridden nor tiered.
    _write_grounded_config(workspace, {"values_model": DEFAULT_VALUES_MODEL})
    with pytest.raises(GroundedConfigMissing):
        load_grounded_config(workspace)

    _write_grounded_config(workspace, {"schema_model": DEFAULT_SCHEMA_MODEL})
    with pytest.raises(GroundedConfigMissing):
        load_grounded_config(workspace)


def test_load_config_models_from_tiers(workspace: Workspace) -> None:
    # No [grounded] section: schema ← expert tier, values ← advanced tier.
    from .conftest import write_config

    write_config(
        workspace,
        {
            "models": {
                "advanced": "gemini/gemini-3.1-pro-preview",
                "expert": "anthropic/claude-opus-4-8",
            }
        },
    )
    config = load_grounded_config(workspace)
    assert config.schema_model == "anthropic/claude-opus-4-8"
    assert config.values_model == "gemini/gemini-3.1-pro-preview"


def test_load_config_section_overrides_tier(workspace: Workspace) -> None:
    from .conftest import write_config

    write_config(
        workspace,
        {
            "models": {
                "advanced": "gemini/gemini-3.1-pro-preview",
                "expert": "anthropic/claude-opus-4-8",
            },
            "grounded": {"values_model": "openai/gpt-5"},
        },
    )
    config = load_grounded_config(workspace)
    assert config.schema_model == "anthropic/claude-opus-4-8"  # tier
    assert config.values_model == "openai/gpt-5"  # override wins


def test_load_config_call_override_resolves_like_section(workspace: Workspace) -> None:
    # A per-call override is a layer above [grounded]: it wins over the section and
    # the tier, and brings no credentials of its own — the section's key and
    # endpoint were written beside `openai/gpt-5` and must not follow another model.
    from .conftest import write_config

    write_config(
        workspace,
        {
            "models": {
                "advanced": "gemini/gemini-3.1-pro-preview",
                "expert": "anthropic/claude-opus-4-8",
            },
            "grounded": {
                "values_model": "openai/gpt-5",
                "values_api_key_env": "MY_KEY",
                "values_api_base": "https://proxy.example",
            },
        },
    )
    config = load_grounded_config(
        workspace, values_model="anthropic/claude-sonnet-5", schema_model="openai/gpt-5.4"
    )
    assert config.values_model == "anthropic/claude-sonnet-5"
    assert (config.values_api_key, config.values_api_key_env) == (None, None)
    assert config.values_api_base is None
    assert config.schema_model == "openai/gpt-5.4"
    assert (config.schema_api_key, config.schema_api_key_env, config.schema_api_base) == (
        None,
        None,
        None,
    )

    # An empty override is a config error, not a silent fallback.
    with pytest.raises(GroundedConfigInvalid):
        load_grounded_config(workspace, values_model="")


def test_load_config_rejects_non_positive_max_iters(workspace: Workspace) -> None:
    _write_grounded_config(
        workspace,
        {
            "schema_model": DEFAULT_SCHEMA_MODEL,
            "values_model": DEFAULT_VALUES_MODEL,
            "max_tool_iters": 0,
        },
    )
    with pytest.raises(GroundedConfigInvalid):
        load_grounded_config(workspace)


def test_load_config_defaults(workspace: Workspace) -> None:
    _write_grounded_config(
        workspace,
        {"schema_model": DEFAULT_SCHEMA_MODEL, "values_model": DEFAULT_VALUES_MODEL},
    )
    config = load_grounded_config(workspace)
    assert config.schema_model == DEFAULT_SCHEMA_MODEL
    assert config.values_model == DEFAULT_VALUES_MODEL
    assert config.schema_api_key_env is None
    assert config.values_api_key_env is None
    assert config.max_tool_iters == DEFAULT_MAX_TOOL_ITERS
    # Unset, the values reasoning effort is the module's measured default.
    assert config.values_reasoning_effort == "medium"
    assert config.locations_reasoning_effort == "high"
    assert config.call_timeout_seconds == 1800
    assert config.keep_unboxed_values is False


def test_load_config_override_drops_tier_credentials(workspace: Workspace) -> None:
    # Tier credentials belong to the tier's model: an override to another model
    # takes nothing from the tier — not its key, not its api_base. The provider key
    # on [models] serves an override of its own provider, as it serves a tier.
    from .conftest import write_config

    write_config(
        workspace,
        {
            "models": {
                "anthropic_api_key": "sk-ant",
                "advanced": "azure/gpt-4o",
                "advanced_api_key": "azure-secret",
                "advanced_api_base": "https://acme.openai.azure.com",
                "expert": "azure/gpt-4o",
                "expert_api_key_env": "AZURE_KEY",
                "expert_api_base": "https://acme.openai.azure.com",
            }
        },
    )
    config = load_grounded_config(
        workspace, values_model="anthropic/claude-sonnet-5", schema_model="openai/gpt-5.4"
    )
    assert (config.values_api_key, config.values_api_key_env) == ("sk-ant", None)
    assert config.values_api_base is None
    # No openai_api_key, and the tier's Azure key is not the override's.
    assert (config.schema_api_key, config.schema_api_key_env, config.schema_api_base) == (
        None,
        None,
        None,
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("low", "low"),
        ("high", "high"),
        ("none", "none"),  # litellm's own value: sent, asks the provider for no thinking
        ("default", None),  # send no reasoning effort at all
    ],
)
def test_load_config_reads_values_reasoning_effort(
    workspace: Workspace, raw: str, expected: str | None
) -> None:
    _write_grounded_config(
        workspace,
        {
            "schema_model": DEFAULT_SCHEMA_MODEL,
            "values_model": DEFAULT_VALUES_MODEL,
            "values_reasoning_effort": raw,
        },
    )
    assert load_grounded_config(workspace).values_reasoning_effort == expected


@pytest.mark.parametrize("raw", ["turbo", "", "Low", 3, True])
def test_load_config_rejects_unknown_values_reasoning_effort(
    workspace: Workspace, raw: object
) -> None:
    _write_grounded_config(
        workspace,
        {
            "schema_model": DEFAULT_SCHEMA_MODEL,
            "values_model": DEFAULT_VALUES_MODEL,
            "values_reasoning_effort": raw,
        },
    )
    with pytest.raises(GroundedConfigInvalid, match="values_reasoning_effort"):
        load_grounded_config(workspace)


def test_load_config_rejects_empty_api_key_env(workspace: Workspace) -> None:
    _write_grounded_config(
        workspace,
        {
            "schema_model": DEFAULT_SCHEMA_MODEL,
            "values_model": DEFAULT_VALUES_MODEL,
            "schema_api_key_env": "",
        },
    )
    with pytest.raises(GroundedConfigInvalid):
        load_grounded_config(workspace)


# ---------------------------------------------------------------------------
# get_page_words (no LLM)
# ---------------------------------------------------------------------------


def test_get_page_words_returns_pixel_coords(workspace: Workspace) -> None:
    _seed_file(workspace, "f1aaaaaaaaaa")
    _seed_page_text(
        workspace,
        "f1aaaaaaaaaa",
        page=1,
        width=2000,
        height=4000,
        words=[{"t": "Hi", "l": [500, 1000, 700, 1200]}],
    )
    out = get_page_words(workspace, "f1aaaaaaaaaa", page=1)
    assert out["page"] == 1
    assert out["total_words"] == 1
    word = out["words"][0]
    assert word["idx"] == 0
    assert word["text"] == "Hi"
    # Boxes pass through as integer image pixels [left, top, right, bottom].
    assert word["location"] == {
        "page_number": 1,
        "bounding_box": [500, 1000, 700, 1200],
    }


def test_get_page_words_slice(workspace: Workspace) -> None:
    _seed_file(workspace, "f1aaaaaaaaaa")
    _seed_page_text(
        workspace,
        "f1aaaaaaaaaa",
        page=1,
        words=[
            {"t": "a", "l": [0, 0, 10, 10]},
            {"t": "b", "l": [10, 0, 20, 10]},
            {"t": "c", "l": [20, 0, 30, 10]},
            {"t": "d", "l": [30, 0, 40, 10]},
        ],
    )
    out = get_page_words(workspace, "f1aaaaaaaaaa", page=1, start_idx=1, end_idx=3)
    # total_words reflects the file, not the slice — needed for the LLM
    # to know whether to ask for more.
    assert out["total_words"] == 4
    assert [w["text"] for w in out["words"]] == ["b", "c"]
    assert [w["idx"] for w in out["words"]] == [1, 2]


def test_get_page_words_missing_page_raises(workspace: Workspace) -> None:
    _seed_file(workspace, "f1aaaaaaaaaa")
    from dgml_core.errors import FileNotFound

    with pytest.raises(FileNotFound):
        get_page_words(workspace, "f1aaaaaaaaaa", page=99)


def test_get_page_words_rejects_zero_page(workspace: Workspace) -> None:
    _seed_file(workspace, "f1aaaaaaaaaa")
    with pytest.raises(ValueError):
        get_page_words(workspace, "f1aaaaaaaaaa", page=0)


# ---------------------------------------------------------------------------
# generate_schema
# ---------------------------------------------------------------------------


# A minimal valid typed field tree the model might submit, and a richer one that
# exercises datatypes / collections. generate_schema now renders these to RNC.
_MIN_FIELDS = [{"name": "title", "kind": "field", "datatype": "text"}]
_TYPED_FIELDS = [
    {"name": "due_date", "kind": "field", "datatype": "date"},
    {
        "name": "line_items",
        "kind": "collection",
        "item": {
            "name": "line_item",
            "kind": "container",
            "fields": [
                {"name": "description", "kind": "field", "datatype": "text"},
                {"name": "amount", "kind": "field", "datatype": "decimal"},
            ],
        },
    },
]


def test_generate_schema_returns_typed_rnc(workspace: Workspace) -> None:
    _seed_file(workspace, "f1aaaaaaaaaa")
    response = _tool_call_response("submit_schema", {"fields": _TYPED_FIELDS})
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch("litellm.completion", return_value=response) as mock_completion:
        rnc = generate_schema(workspace, ["f1aaaaaaaaaa"], config=config, docset_name="Invoice")
    # The field tree is rendered straight to at-rest RNC — datatypes preserved,
    # no grounded_field JSON Schema in between.
    assert isinstance(rnc, str)
    assert 'namespace docset = "http://dgml.io/' in rnc
    assert "element docset:DueDate {\n    xsd:date" in rnc
    assert "element docset:Amount {\n    xsd:decimal" in rnc
    assert "LineItem*" in rnc  # collection expanded to a repeated item
    # It round-trips through the parser (i.e. it is valid RNC).
    from dgml_core.extraction_schema import parse_rnc

    assert [t.name for t in parse_rnc(rnc).roots] == ["DueDate", "LineItems"]
    # tool_choice forced to submit_schema, the PDF was passed inline.
    _, kwargs = mock_completion.call_args
    assert kwargs["model"] == DEFAULT_SCHEMA_MODEL
    assert kwargs["tool_choice"]["function"]["name"] == "submit_schema"
    user_content = kwargs["messages"][1]["content"]
    assert any(c.get("type") == "file" for c in user_content)


def test_generate_schema_no_tool_call_errors(workspace: Workspace) -> None:
    _seed_file(workspace, "f1aaaaaaaaaa")
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch("litellm.completion", return_value=_no_tool_call_response()):
        with pytest.raises(SchemaGenerationFailed):
            generate_schema(workspace, ["f1aaaaaaaaaa"], config=config, docset_name="D")


def test_generate_schema_wrong_tool_errors(workspace: Workspace) -> None:
    _seed_file(workspace, "f1aaaaaaaaaa")
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    response = _tool_call_response("not_the_right_tool", {"fields": []})
    with patch("litellm.completion", return_value=response):
        with pytest.raises(SchemaGenerationFailed):
            generate_schema(workspace, ["f1aaaaaaaaaa"], config=config, docset_name="D")


def test_generate_schema_non_list_fields_errors(workspace: Workspace) -> None:
    _seed_file(workspace, "f1aaaaaaaaaa")
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    response = _tool_call_response("submit_schema", {"fields": "not a list"})
    with patch("litellm.completion", return_value=response):
        with pytest.raises(SchemaGenerationFailed):
            generate_schema(workspace, ["f1aaaaaaaaaa"], config=config, docset_name="D")


def test_generate_schema_invalid_field_tree_errors(workspace: Workspace) -> None:
    """A malformed field tree (bad datatype) surfaces as SchemaGenerationFailed,
    not a raw SchemaInvalid leaking out of the render step."""
    _seed_file(workspace, "f1aaaaaaaaaa")
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    bad = [{"name": "x", "kind": "field", "datatype": "not-a-type"}]
    response = _tool_call_response("submit_schema", {"fields": bad})
    with patch("litellm.completion", return_value=response):
        with pytest.raises(SchemaGenerationFailed):
            generate_schema(workspace, ["f1aaaaaaaaaa"], config=config, docset_name="D")


def test_submit_schema_tool_declares_the_node_shape() -> None:
    """The field-tree item must be a *populated* object schema.

    A bare ``{"type": "object"}`` is a closed, empty object: providers that
    constrain-decode tool arguments (Gemini) then return ``{"fields": [{}, …]}``
    and generation dies in the parser with "missing a non-empty 'name'". Assert
    the declared keys are exactly the ones ``_field_node_to_tag`` reads, so the
    two can't drift.
    """
    item = _submit_schema_tool()["function"]["parameters"]["properties"]["fields"]["items"]
    # Assert it is the wired-up builder, so the node schema can't be improved
    # while the tool quietly keeps handing out something else.
    assert item == _field_node_schema(_SCHEMA_TREE_MAX_DEPTH)
    assert set(item["properties"]) == {
        "name",
        "kind",
        "datatype",
        "description",
        "example",
        "prompt",
        "fields",
        "item",
    }
    assert item["required"] == ["name", "kind"]
    assert item["properties"]["kind"]["enum"] == ["field", "container", "collection"]
    assert "text" in item["properties"]["datatype"]["enum"]


def test_field_node_schema_bottoms_out_at_leaves() -> None:
    """At the deepest level there is no ``fields``/``item`` slot left, so a
    container could only be childless — narrow ``kind`` to a leaf instead."""
    floor = _field_node_schema(0)
    assert floor["properties"]["kind"]["enum"] == ["field"]
    assert "fields" not in floor["properties"] and "item" not in floor["properties"]

    nested = _field_node_schema(1)
    assert nested["properties"]["fields"]["items"] == floor
    # Nesting is inlined, not $ref'd — provider adapters resolve $ref inconsistently.
    assert "$ref" not in json.dumps(nested)


def test_declared_datatype_enum_can_express_every_accepted_datatype() -> None:
    """``datatype`` is an enum, so a constrained decoder can only emit what it
    lists. ``_normalize_datatype`` also accepts ``"string"``, ``""`` and
    ``xsd:``-prefixed spellings — assert each of those normalizes to a value the
    enum *can* express, i.e. the narrowing costs redundant spellings, not types.
    """
    from dgml_core.extraction_schema import FIELD_DATATYPES, _normalize_datatype

    enum = _field_node_schema(0)["properties"]["datatype"]["enum"]
    aliases = ["", "string", "text", *(f"xsd:{d}" for d in sorted(FIELD_DATATYPES))]
    for alias in aliases:
        normalized = _normalize_datatype(alias, tag_name="X")
        # None is the untyped default, whose canonical enum spelling is "text".
        assert ("text" if normalized is None else normalized) in enum, alias


def test_declared_schema_accepts_a_collection_inside_a_collection() -> None:
    """A collection's ``item`` is a wrapper the parser flattens, so it must not
    cost a depth level: otherwise the prompt's recommended style (describe a
    collection via an explicit ``item``) bottoms out early and a nested
    collection comes back childless — which the parser renders as an empty
    element instead of failing.
    """
    node = _submit_schema_tool()["function"]["parameters"]["properties"]["fields"]["items"]
    # Walk the declared schema along `collection.item -> fields[] -> collection.item
    # -> fields[]` — the shape of an invoice whose line items each carry charges.
    # Every hop has to exist, or a constrained decoder cannot emit that tree.
    inner_item = node["properties"]["item"]
    inner_child = inner_item["properties"]["fields"]["items"]
    nested_item = inner_child["properties"]["item"]
    assert nested_item["properties"]["fields"]["items"]["properties"]["name"]

    # `item` inside `item` is what bounds the recursion — it must not be declared.
    assert "item" not in inner_item["properties"]


def test_submit_schema_tool_stays_within_geminis_decoder_budget() -> None:
    """Gemini rejects an over-large constrained-decoding schema with "too many
    states for serving". Measured against Gemini Pro: the current schema
    (~13 KB) is served, one more level of depth (~27 KB) is not. Guard the size
    here so raising the depth fails in CI rather than in front of a user."""
    assert len(json.dumps(_submit_schema_tool())) < 20_000


def test_generate_schema_provider_exception_wrapped(workspace: Workspace) -> None:
    _seed_file(workspace, "f1aaaaaaaaaa")
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch("litellm.completion", side_effect=RuntimeError("network down")):
        with pytest.raises(SchemaGenerationFailed) as exc:
            generate_schema(workspace, ["f1aaaaaaaaaa"], config=config, docset_name="D")
    assert "network down" in str(exc.value)


def test_generate_schema_api_key_resolved(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_file(workspace, "f1aaaaaaaaaa")
    config = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL,
        values_model=DEFAULT_VALUES_MODEL,
        schema_api_key_env="MY_ANTHROPIC_KEY",
    )
    monkeypatch.setenv("MY_ANTHROPIC_KEY", "sk-test")
    response = _tool_call_response("submit_schema", {"fields": _MIN_FIELDS})
    with patch("litellm.completion", return_value=response) as mock_completion:
        generate_schema(workspace, ["f1aaaaaaaaaa"], config=config, docset_name="D")
    _, kwargs = mock_completion.call_args
    assert kwargs["api_key"] == "sk-test"


def test_generate_schema_omits_reasoning_for_anthropic(workspace: Workspace) -> None:
    """Anthropic rejects extended-thinking + forced tool_choice. The schema
    generator forces tool_choice → must NOT send `reasoning_effort` for
    Anthropic-routed models. Other providers still get it.
    """
    _seed_file(workspace, "f1aaaaaaaaaa")
    response = _tool_call_response("submit_schema", {"fields": _MIN_FIELDS})

    # Anthropic — reasoning_effort must be stripped.
    anthropic_cfg = GroundedConfig(
        schema_model="anthropic/claude-opus-4-7",
        values_model=DEFAULT_VALUES_MODEL,
    )
    with patch("litellm.completion", return_value=response) as m:
        generate_schema(workspace, ["f1aaaaaaaaaa"], config=anthropic_cfg, docset_name="D")
    assert "reasoning_effort" not in m.call_args.kwargs
    # Schema generation does not stream: one request, its 30-minute timeout.
    assert "stream" not in m.call_args.kwargs
    assert m.call_args.kwargs["timeout"] == 1800

    # Gemini — kept.
    gemini_cfg = GroundedConfig(
        schema_model="gemini/gemini-3.1-pro-preview",
        values_model=DEFAULT_VALUES_MODEL,
    )
    with patch("litellm.completion", return_value=response) as m:
        generate_schema(workspace, ["f1aaaaaaaaaa"], config=gemini_cfg, docset_name="D")
    assert m.call_args.kwargs["reasoning_effort"] == "high"


def test_extract_values_drops_temperature_for_anthropic(
    workspace: Workspace,
) -> None:
    """Anthropic-routed models never get ``temperature``: newer Claude
    models reject it as deprecated, and older ones only accept 1 with
    thinking enabled (which phase 1's auto tool_choice keeps on). Gemini
    keeps both knobs."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    phase1_values = {"title": {"text": "Hello world", "locations": [{"page_number": 1}]}}
    response = _tool_call_response("submit_values", {"values": phase1_values})

    anthropic_cfg = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL, values_model="anthropic/claude-sonnet-5"
    )
    with patch("litellm.completion", return_value=response) as m:
        extract_values(workspace, ds_id, fid, config=anthropic_cfg)
    phase1_kwargs = m.call_args_list[0].kwargs
    assert phase1_kwargs["reasoning_effort"] == "medium"
    assert "temperature" not in phase1_kwargs
    assert phase1_kwargs["stream"] is True

    gemini_cfg = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL, values_model="gemini/gemini-3.1-pro-preview"
    )
    with patch("litellm.completion", return_value=response) as m:
        extract_values(workspace, ds_id, fid, config=gemini_cfg)
    phase1_kwargs = m.call_args_list[0].kwargs
    assert phase1_kwargs["reasoning_effort"] == "medium"
    assert phase1_kwargs["temperature"] == 0.0
    assert phase1_kwargs["stream"] is True


def test_lower_values_budget_does_not_reach_location_grounding(workspace: Workspace) -> None:
    """Value extraction runs at a lower reasoning budget than the rest of the
    pipeline; location grounding on a page with OCR words must keep the module
    default (only the no-words grid path is lowered, by its own constant).

    Location grounding forces ``tool_choice``, so Anthropic drops the setting
    either way — but other providers keep it. A Gemini values model makes the
    value observable on both calls, so this pins the boundary instead of
    trusting it. Needs text phase 2 cannot match, which is what sends
    grounding to the LLM at all."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)  # only contains "Hello", "world"
    _seed_page_image(workspace, fid, 1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    phase1_values = {"title": {"text": "Goodnight", "locations": [{"page_number": 1}]}}
    phase3_args = {"locations": [{"id": "a", "bounding_boxes": [[100, 56, 200, 76]]}]}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)

    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1"),
            _tool_call_response("submit_locations", phase3_args, call_id="p3"),
        ],
    ) as m:
        extract_values(workspace, ds_id, fid, config=config)

    assert m.call_count == 2
    assert m.call_args_list[0].kwargs["reasoning_effort"] == "medium"
    assert m.call_args_list[1].kwargs["reasoning_effort"] == "high"


def _extract_with_grounding_call(workspace: Workspace, config: GroundedConfig) -> list[Any]:
    """One extraction whose text phase 2 cannot match, so both LLM calls run:
    value extraction (phase 1) and location grounding (phase 3). Returns the
    two ``litellm.completion`` calls."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)  # only contains "Hello", "world"
    _seed_page_image(workspace, fid, 1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    phase1_values = {"title": {"text": "Goodnight", "locations": [{"page_number": 1}]}}
    phase3_args = {"locations": [{"id": "a", "bounding_boxes": [[100, 56, 200, 76]]}]}
    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1"),
            _tool_call_response("submit_locations", phase3_args, call_id="p3"),
        ],
    ) as m:
        extract_values(workspace, ds_id, fid, config=config)
    assert m.call_count == 2
    return list(m.call_args_list)


def test_configured_values_effort_reaches_value_extraction_only(workspace: Workspace) -> None:
    """``values_reasoning_effort`` sets the budget of the value-extraction call
    and nothing else: location grounding keeps the module default. A Gemini
    values model makes both calls observable (Anthropic drops the setting on
    the forced grounding call either way)."""
    config = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL,
        values_model=DEFAULT_VALUES_MODEL,
        values_reasoning_effort="low",
    )
    phase1, phase3 = _extract_with_grounding_call(workspace, config)
    assert phase1.kwargs["reasoning_effort"] == "low"
    assert phase3.kwargs["reasoning_effort"] == "high"
    assert phase1.kwargs["stream"] is True
    assert phase3.kwargs["stream"] is True
    # Both opt in: the request's timeout is the read timeout between chunks
    # (by default the call timeout itself, so a model that reasons silently is
    # not cut off), and the 30-minute total deadline was popped before litellm
    # saw it.
    for call in (phase1, phase3):
        assert call.kwargs["timeout"] == 1800
        assert llm.STREAM_DEADLINE_KWARG not in call.kwargs


def test_values_effort_default_sends_no_reasoning_effort(workspace: Workspace) -> None:
    """``None`` (the config's ``"default"``) leaves the value-extraction budget
    to the provider: the field is absent from that request, and still present
    on location grounding, which this setting does not govern."""
    config = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL,
        values_model=DEFAULT_VALUES_MODEL,
        values_reasoning_effort=None,
    )
    phase1, phase3 = _extract_with_grounding_call(workspace, config)
    assert "reasoning_effort" not in phase1.kwargs
    assert phase3.kwargs["reasoning_effort"] == "high"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("low", "low"), ("none", "none"), ("default", None)],
)
def test_load_config_reads_locations_reasoning_effort(
    workspace: Workspace, raw: str, expected: str | None
) -> None:
    _write_grounded_config(
        workspace,
        {
            "schema_model": DEFAULT_SCHEMA_MODEL,
            "values_model": DEFAULT_VALUES_MODEL,
            "locations_reasoning_effort": raw,
        },
    )
    assert load_grounded_config(workspace).locations_reasoning_effort == expected


def test_load_config_reads_call_timeout_seconds(workspace: Workspace) -> None:
    _write_grounded_config(
        workspace,
        {
            "schema_model": DEFAULT_SCHEMA_MODEL,
            "values_model": DEFAULT_VALUES_MODEL,
            "call_timeout_seconds": 600,
        },
    )
    assert load_grounded_config(workspace).call_timeout_seconds == 600.0


@pytest.mark.parametrize("raw", [0, -1, 0.0, True, "600"])
def test_load_config_rejects_a_bad_call_timeout_seconds(workspace: Workspace, raw: Any) -> None:
    _write_grounded_config(
        workspace,
        {
            "schema_model": DEFAULT_SCHEMA_MODEL,
            "values_model": DEFAULT_VALUES_MODEL,
            "call_timeout_seconds": raw,
        },
    )
    with pytest.raises(GroundedConfigInvalid, match="call_timeout_seconds"):
        load_grounded_config(workspace)


def test_load_config_reads_keep_unboxed_values(workspace: Workspace) -> None:
    _write_grounded_config(
        workspace,
        {
            "schema_model": DEFAULT_SCHEMA_MODEL,
            "values_model": DEFAULT_VALUES_MODEL,
            "keep_unboxed_values": True,
        },
    )
    assert load_grounded_config(workspace).keep_unboxed_values is True


def test_load_config_rejects_a_non_bool_keep_unboxed_values(workspace: Workspace) -> None:
    _write_grounded_config(
        workspace,
        {
            "schema_model": DEFAULT_SCHEMA_MODEL,
            "values_model": DEFAULT_VALUES_MODEL,
            "keep_unboxed_values": "yes",
        },
    )
    with pytest.raises(GroundedConfigInvalid, match="keep_unboxed_values"):
        load_grounded_config(workspace)


def test_load_config_rejects_unknown_locations_reasoning_effort(workspace: Workspace) -> None:
    _write_grounded_config(
        workspace,
        {
            "schema_model": DEFAULT_SCHEMA_MODEL,
            "values_model": DEFAULT_VALUES_MODEL,
            "locations_reasoning_effort": "turbo",
        },
    )
    with pytest.raises(GroundedConfigInvalid, match="locations_reasoning_effort"):
        load_grounded_config(workspace)


def test_configured_locations_effort_reaches_location_grounding_only(
    workspace: Workspace,
) -> None:
    """``locations_reasoning_effort`` sets the budget of the location-grounding
    call and nothing else: value extraction keeps its own setting. A Gemini
    values model makes both calls observable."""
    config = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL,
        values_model=DEFAULT_VALUES_MODEL,
        locations_reasoning_effort="low",
    )
    phase1, phase3 = _extract_with_grounding_call(workspace, config)
    assert phase1.kwargs["reasoning_effort"] == "medium"
    assert phase3.kwargs["reasoning_effort"] == "low"


def test_locations_effort_default_sends_no_reasoning_effort(workspace: Workspace) -> None:
    """``None`` (the config's ``"default"``) leaves the grounding budget to the
    provider: the field is absent from that request and still present on value
    extraction."""
    config = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL,
        values_model=DEFAULT_VALUES_MODEL,
        locations_reasoning_effort=None,
    )
    phase1, phase3 = _extract_with_grounding_call(workspace, config)
    assert phase1.kwargs["reasoning_effort"] == "medium"
    assert "reasoning_effort" not in phase3.kwargs


def test_call_timeout_defaults_on_both_extraction_calls(workspace: Workspace) -> None:
    """Unset, ``call_timeout_seconds`` leaves value extraction and location
    grounding on the module default."""
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    phase1, phase3 = _extract_with_grounding_call(workspace, config)
    assert (phase1.kwargs["timeout"], phase3.kwargs["timeout"]) == (1800, 1800)


def test_configured_call_timeout_reaches_both_extraction_calls(workspace: Workspace) -> None:
    """``call_timeout_seconds`` is the timeout of value extraction (phase 1)
    and of location grounding (phase 3)."""
    config = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL,
        values_model=DEFAULT_VALUES_MODEL,
        call_timeout_seconds=600.0,
    )
    phase1, phase3 = _extract_with_grounding_call(workspace, config)
    assert (phase1.kwargs["timeout"], phase3.kwargs["timeout"]) == (600.0, 600.0)


def _seed_grounding_extraction(workspace: Workspace) -> tuple[str, str]:
    """The setup of :func:`_extract_with_grounding_call`: a file whose value
    phase 2 cannot match, so phase 1 and phase 3 both call the model."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    _seed_page_image(workspace, fid, 1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    return ds_id, fid


def _grounding_replies() -> list[Any]:
    phase1_values = {"title": {"text": "Goodnight", "locations": [{"page_number": 1}]}}
    phase3_args = {"locations": [{"id": "a", "bounding_boxes": [[100, 56, 200, 76]]}]}
    return [
        _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1"),
        _tool_call_response("submit_locations", phase3_args, call_id="p3"),
    ]


def test_a_time_limit_spans_both_extraction_calls(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under ``time_limit``, phase 3 gets what phase 1 left, not a fresh
    ``call_timeout_seconds`` — and phase 3 runs on the page pool's worker
    threads, so the cap there shows the limit reached them."""
    from dgml_core import time_limit, time_limits

    now = [0.0]
    monkeypatch.setattr(time_limits, "_now", lambda: now[0])
    replies = _grounding_replies()

    def completion(**_kwargs: Any) -> Any:
        now[0] += 300.0  # each call takes five minutes
        return replies.pop(0)

    ds_id, fid = _seed_grounding_extraction(workspace)
    config = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL,
        values_model=DEFAULT_VALUES_MODEL,
        call_timeout_seconds=600.0,
    )
    with patch("litellm.completion", side_effect=completion) as m, time_limit(780):
        extract_values(workspace, ds_id, fid, config=config)
    assert [c.kwargs["timeout"] for c in m.call_args_list] == [600.0, 480.0]
    from dgml_core.extraction import get_extracted_values

    assert get_extracted_values(workspace, ds_id, fid)["title"]["text"] == "Goodnight"


def test_a_time_limit_that_runs_out_stops_the_extraction(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Phase 1 uses up the limit: phase 3 is never sent, and the extraction
    raises TimeLimitExceeded rather than soft-failing the page and writing a
    partial result as if the run had finished."""
    from dgml_core import TimeLimitExceeded, time_limit, time_limits

    now = [0.0]
    monkeypatch.setattr(time_limits, "_now", lambda: now[0])
    replies = _grounding_replies()

    def completion(**_kwargs: Any) -> Any:
        now[0] += 800.0
        return replies.pop(0)

    ds_id, fid = _seed_grounding_extraction(workspace)
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with (
        patch("litellm.completion", side_effect=completion) as m,
        time_limit(780),
        pytest.raises(TimeLimitExceeded),
    ):
        extract_values(workspace, ds_id, fid, config=config)
    assert m.call_count == 1
    from dgml_core.errors import DgmlNotFound
    from dgml_core.extraction import get_extracted_values

    with pytest.raises(DgmlNotFound):  # nothing written for the pair
        get_extracted_values(workspace, ds_id, fid)


@pytest.mark.parametrize("locations_effort", ["low", None])
def test_locations_effort_does_not_reach_the_grid_path(
    workspace: Workspace, locations_effort: str | None
) -> None:
    """A page on the no-words grid path keeps its own measured budget whatever
    ``locations_reasoning_effort`` says, "default" (None) included."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1, width=2550, height=3300, words=[])
    workspace.blobs.put_blob(layout.file_page_image_key(fid, 1), _png_header(2550, 3300))
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    phase1_values = {"title": {"text": "Goodnight", "locations": [{"page_number": 1}]}}
    phase3_args = {"locations": [{"id": "a", "bounding_boxes": [[100, 50, 200, 60]]}]}
    config = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL,
        values_model=DEFAULT_VALUES_MODEL,
        locations_reasoning_effort=locations_effort,
    )
    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1"),
            _tool_call_response("submit_locations", phase3_args, call_id="p3"),
        ],
    ) as m:
        extract_values(workspace, ds_id, fid, config=config)
    assert m.call_args_list[1].kwargs["reasoning_effort"] == "medium"


def test_configured_values_effort_reaches_anthropic_value_extraction(
    workspace: Workspace,
) -> None:
    """Value extraction leaves an Anthropic values model on ``tool_choice``
    auto (other providers get ``"required"``), so it receives the configured
    effort too (the wrapper only drops it on a forced tool call)."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    phase1_values = {"title": {"text": "Hello world", "locations": [{"page_number": 1}]}}
    response = _tool_call_response("submit_values", {"values": phase1_values})
    config = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL,
        values_model="anthropic/claude-sonnet-5",
        values_reasoning_effort="low",
    )
    with patch("litellm.completion", return_value=response) as m:
        extract_values(workspace, ds_id, fid, config=config)
    assert m.call_args_list[0].kwargs["reasoning_effort"] == "low"


def test_generate_schema_rejects_empty_file_list(workspace: Workspace) -> None:
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch("litellm.completion") as mock_completion:
        with pytest.raises(SchemaGenerationFailed):
            generate_schema(workspace, [], config=config, docset_name="D")
    mock_completion.assert_not_called()


def test_generate_schema_sends_all_files(workspace: Workspace) -> None:
    """All attached PDFs land in the user-message content blocks."""
    _seed_file(workspace, "f1aaaaaaaaaa", pdf_bytes=b"%PDF-1.4 one\n")
    _seed_file(workspace, "f2aaaaaaaaaa", pdf_bytes=b"%PDF-1.4 two\n")
    _seed_file(workspace, "f3aaaaaaaaaa", pdf_bytes=b"%PDF-1.4 three\n")
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    response = _tool_call_response("submit_schema", {"fields": _MIN_FIELDS})
    with patch("litellm.completion", return_value=response) as mock_completion:
        generate_schema(
            workspace,
            ["f1aaaaaaaaaa", "f2aaaaaaaaaa", "f3aaaaaaaaaa"],
            config=config,
            docset_name="D",
        )
    _, kwargs = mock_completion.call_args
    user_content = kwargs["messages"][1]["content"]
    file_blocks = [c for c in user_content if c.get("type") == "file"]
    assert len(file_blocks) == 3
    # Prompt mentions the file count.
    text_blocks = [c for c in user_content if c.get("type") == "text"]
    assert any("3 attached PDFs" in c["text"] for c in text_blocks)


def test_generate_schema_literal_api_key_used_directly(workspace: Workspace) -> None:
    """A literal `schema_api_key` in config is sent verbatim to litellm,
    without going through os.environ."""
    _seed_file(workspace, "f1aaaaaaaaaa")
    config = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL,
        values_model=DEFAULT_VALUES_MODEL,
        schema_api_key="sk-direct-literal",
    )
    response = _tool_call_response("submit_schema", {"fields": _MIN_FIELDS})
    with patch("litellm.completion", return_value=response) as mock_completion:
        generate_schema(workspace, ["f1aaaaaaaaaa"], config=config, docset_name="D")
    _, kwargs = mock_completion.call_args
    assert kwargs["api_key"] == "sk-direct-literal"


def test_load_config_rejects_both_literal_and_env_for_same_side(
    workspace: Workspace,
) -> None:
    _write_grounded_config(
        workspace,
        {
            "schema_model": DEFAULT_SCHEMA_MODEL,
            "values_model": DEFAULT_VALUES_MODEL,
            "schema_api_key": "sk-direct",
            "schema_api_key_env": "ANTHROPIC_API_KEY",
        },
    )
    with pytest.raises(GroundedConfigInvalid):
        load_grounded_config(workspace)


def test_load_config_accepts_literal_keys(workspace: Workspace) -> None:
    _write_grounded_config(
        workspace,
        {
            "schema_model": DEFAULT_SCHEMA_MODEL,
            "values_model": DEFAULT_VALUES_MODEL,
            "schema_api_key": "sk-ant-direct",
            "values_api_key": "g-direct",
        },
    )
    cfg = load_grounded_config(workspace)
    assert cfg.schema_api_key == "sk-ant-direct"
    assert cfg.values_api_key == "g-direct"
    assert cfg.schema_api_key_env is None
    assert cfg.values_api_key_env is None


def test_generate_schema_api_key_env_unset_raises_auth_error(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_file(workspace, "f1aaaaaaaaaa")
    monkeypatch.delenv("MY_ANTHROPIC_KEY", raising=False)
    config = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL,
        values_model=DEFAULT_VALUES_MODEL,
        schema_api_key_env="MY_ANTHROPIC_KEY",
    )
    with pytest.raises(AuthError):
        generate_schema(workspace, ["f1aaaaaaaaaa"], config=config, docset_name="D")


# ---------------------------------------------------------------------------
# extract_values
# ---------------------------------------------------------------------------


def _seed_docset_with_schema(workspace: Workspace, file_id: str) -> tuple[str, str]:
    store = DocSetStore(workspace)
    ds = store.create(name="Test")
    store.set_schema(ds.id, _TITLE_RNC)
    store.add_file(ds.id, file_id)
    return ds.id, _TITLE_RNC


def test_extract_values_direct_submit(workspace: Workspace) -> None:
    """Phase 1 LLM submits text+page; phase 2 matcher finds the text in
    the seeded OCR words and fills in a bbox in code. No phase-3 call."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)  # "Hello", "world"
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    phase1_values = {"title": {"text": "Hello world", "locations": [{"page_number": 1}]}}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {"values": phase1_values}),
    ) as mock_completion:
        result = extract_values(workspace, ds_id, fid, config=config)

    # Only phase 1 calls the LLM — phase 2 was code, phase 3 had nothing to do.
    assert mock_completion.call_count == 1
    # Boxes are integer image pixels [left, top, right, bottom]: the span
    # "Hello world" unions the two seeded words (l=100..182, 190..290;
    # top=210, bottom=242) → left=100, top=210, right=290, bottom=242.
    title = result.values["title"]
    assert title["text"] == "Hello world"
    assert title["locations"] == [{"page_number": 1, "bounding_box": [100, 210, 290, 242]}]
    # Persisted as a dg:extraction element in the file's core <stem>.dgml.xml
    # (no separate file). With no prior document tree, mode is "extraction".
    assert result.mode == "extraction"
    assert result.xml_key == layout.dgml_xml_key(ds_id, fid, "doc")
    xml = workspace.blobs.get_blob(result.xml_key).decode("utf-8")
    assert "<dg:extraction>" in xml
    vocab = parse_rnc(DocSetStore(workspace).get_schema(ds_id))
    assert dgml_xml_to_values(xml, vocab=vocab) == result.values


def test_extract_values_unassigned_during_llm_phase_writes_nothing(workspace: Workspace) -> None:
    """A `docset remove-file` that lands while the LLM phases run must not be
    undone by the final writes: neither the XML blob nor the stats doc
    (`write_stats=True`, as under `--debug`) comes back under the pair."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    phase1_values = {"title": {"text": "Hello world", "locations": [{"page_number": 1}]}}
    response = _tool_call_response("submit_values", {"values": phase1_values})

    def unassign_then_answer(*args: Any, **kwargs: Any) -> SimpleNamespace:
        DocSetStore(workspace).remove_file(ds_id, fid)
        return response

    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch("litellm.completion", side_effect=unassign_then_answer):
        with pytest.raises(FileNotFound, match="no longer assigned"):
            extract_values(workspace, ds_id, fid, config=config, write_stats=True)

    assert not workspace.blobs.blob_exists(layout.dgml_xml_key(ds_id, fid, "doc"))
    assert (
        workspace.docs.get_doc(layout.Collection.EXTRACTION_STATS, layout.pair_id(ds_id, fid))
        is None
    )


def test_extract_values_full_extraction_embeds_in_existing_tree(workspace: Workspace) -> None:
    """When the file's core <stem>.dgml.xml already exists (generate ran),
    extraction embeds a dg:extraction sibling and preserves the tree."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    # Simulate a prior `docset generate`: a core file with a document tree.
    workspace.blobs.put_blob(
        layout.dgml_xml_key(ds_id, fid, "doc"),
        b'<?xml version="1.0" encoding="utf-8"?>\n'
        b'<dg:chunk xmlns:dg="http://dgml.io/ns/dg#">\n'
        b"  <dg:chunk>the generated document tree</dg:chunk>\n"
        b"</dg:chunk>\n",
    )

    phase1_values = {"title": {"text": "Hello world", "locations": [{"page_number": 1}]}}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {"values": phase1_values}),
    ):
        result = extract_values(workspace, ds_id, fid, config=config)

    assert result.mode == "full-extraction"
    assert result.xml_key == layout.dgml_xml_key(ds_id, fid, "doc")
    xml = workspace.blobs.get_blob(layout.dgml_xml_key(ds_id, fid, "doc")).decode("utf-8")
    assert "the generated document tree" in xml  # tree preserved
    assert xml.count("<dg:extraction>") == 1  # extraction added once


def test_extract_values_phase3_resolves_unmatched_via_llm(workspace: Workspace) -> None:
    """When phase 2 can't find the text in OCR, phase 3 sends the
    page + the unmatched id list to the LLM and patches the returned
    bbox into the values tree."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)  # only contains "Hello", "world"
    _seed_page_image(workspace, fid, 1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    # Phase 1: text NOT in OCR words → phase 2 leaves it unmatched.
    phase1_values = {"title": {"text": "Goodnight", "locations": [{"page_number": 1}]}}
    # Phase 3: the model returns a pixel bbox [left, top, right, bottom]
    # keyed by the id the matcher assigned.
    phase3_args = {"locations": [{"id": "a", "bounding_boxes": [[100, 56, 200, 76]]}]}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1"),
            _tool_call_response("submit_locations", phase3_args, call_id="p3"),
        ],
    ) as mock_completion:
        result = extract_values(workspace, ds_id, fid, config=config)

    assert mock_completion.call_count == 2
    # Phase 3 spec: tool_choice forces submit_locations, with the ids
    # restricted to what the matcher actually couldn't resolve.
    phase3_kwargs = mock_completion.call_args_list[1].kwargs
    assert phase3_kwargs["tool_choice"]["function"]["name"] == "submit_locations"
    submit_tool = phase3_kwargs["tools"][0]
    id_enum = submit_tool["function"]["parameters"]["properties"]["locations"]["items"][
        "properties"
    ]["id"]["enum"]
    assert id_enum == ["a"]  # one unmatched item ⇒ one id
    # Final values carry the phase-3 bbox patched in.
    title = result.values["title"]
    assert title["locations"] == [{"page_number": 1, "bounding_box": [100, 56, 200, 76]}]


def _phase_log(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The run's INFO lines, with durations masked so they compare exactly."""
    return [
        re.sub(r"\d+\.\ds", "Ns", r.getMessage())
        for r in caplog.records
        if r.name == "dgml_core.grounded" and r.levelno == logging.INFO
    ]


def test_extract_values_logs_each_phase(
    workspace: Workspace, caplog: pytest.LogCaptureFixture
) -> None:
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    _seed_page_image(workspace, fid, 1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    phase1_values = {"title": {"text": "Goodnight", "locations": [{"page_number": 1}]}}
    phase3_args = {"locations": [{"id": "a", "bounding_boxes": [[100, 56, 200, 76]]}]}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    caplog.set_level(logging.INFO, logger="dgml_core")

    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1"),
            _tool_call_response("submit_locations", phase3_args, call_id="p3"),
        ],
    ):
        extract_values(workspace, ds_id, fid, config=config)

    assert _phase_log(caplog) == [
        f"file {fid}: extracting values into docset {ds_id} with {DEFAULT_VALUES_MODEL}",
        f"file {fid}: phase 1 (values) starting",
        f"file {fid}: phase 1 (values) done in Ns",
        f"file {fid}: phase 2 (OCR matching, no LLM) matched 0 of 1 locations in Ns",
        f"file {fid}: phase 3 (locations) starting: 1 items on 1 pages",
        f"file {fid}: phase 3 (locations) matched 1 more locations in Ns; 0 still unmatched",
        f"file {fid}: extracted values into docset {ds_id} (0 tool calls, Ns)",
    ]


def test_describe_run_skips_figures_it_does_not_have() -> None:
    """It runs after the values are stored, so it must not raise: a cost the
    provider did not report is None, and usage is {} when it could not be built."""
    assert _describe_run(2, {"duration_s": 1.25, "cost_usd": 0.5}) == "2 tool calls, 1.2s, $0.5000"
    assert _describe_run(2, {"duration_s": 1.25, "cost_usd": None}) == "2 tool calls, 1.2s"
    assert _describe_run(2, {}) == "2 tool calls"


def test_extract_values_logs_no_start_for_a_refused_file(
    workspace: Workspace, caplog: pytest.LogCaptureFixture
) -> None:
    """An unassigned file is refused before the run starts, so nothing reads as
    started; reporting the refusal is the caller's."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    DocSetStore(workspace).remove_file(ds_id, fid)
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    caplog.set_level(logging.INFO, logger="dgml_core")

    with pytest.raises(FileNotFound):
        extract_values(workspace, ds_id, fid, config=config)

    assert _phase_log(caplog) == []


def test_extract_values_logs_phase3_not_needed(
    workspace: Workspace, caplog: pytest.LogCaptureFixture
) -> None:
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)  # "Hello", "world"
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    phase1_values = {"title": {"text": "Hello world", "locations": [{"page_number": 1}]}}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    caplog.set_level(logging.INFO, logger="dgml_core")

    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {"values": phase1_values}),
    ):
        extract_values(workspace, ds_id, fid, config=config)

    assert _phase_log(caplog)[-3:-1] == [
        f"file {fid}: phase 2 (OCR matching, no LLM) matched 1 of 1 locations in Ns",
        f"file {fid}: phase 3 (locations) not needed",
    ]


def test_extract_values_phase3_words_are_toon_encoded(
    workspace: Workspace,
) -> None:
    """Phase 3 unconditionally renders the OCR word listing as the compact TOON
    table under the TOON system prompt — no env flag involved.

    The words reach the model as ``words[N]{idx,text,left,top,right,bottom}:``
    plus one row per word (never the old ``json.dumps(words, indent=2)`` array),
    the system prompt documents that TOON table, and the ``submit_locations``
    response contract is unchanged (the mocked reply patches the bbox in)."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)  # "Hello", "world"
    _seed_page_image(workspace, fid, 1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    phase1_values = {"title": {"text": "Goodnight", "locations": [{"page_number": 1}]}}
    phase3_args = {"locations": [{"id": "a", "bounding_boxes": [[100, 56, 200, 76]]}]}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1"),
            _tool_call_response("submit_locations", phase3_args, call_id="p3"),
        ],
    ) as mock_completion:
        result = extract_values(workspace, ds_id, fid, config=config)

    messages = mock_completion.call_args_list[1].kwargs["messages"]
    system_text = messages[0]["content"]
    user_text = messages[1]["content"][0]["text"]

    # The word listing is the compact TOON table, and the JSON block is gone.
    assert "words[2]{idx,text,left,top,right,bottom}:" in user_text
    assert "TOON table" in system_text
    assert json.dumps(get_page_words(workspace, fid, 1)["words"], indent=2) not in user_text

    # Response contract unchanged: the bbox is patched in from submit_locations.
    assert result.values["title"]["locations"] == [
        {"page_number": 1, "bounding_box": [100, 56, 200, 76]}
    ]


def test_extract_values_phase3_page_without_words_uses_the_grid(workspace: Workspace) -> None:
    """A page with no OCR words (a scan added in digital mode) gives the model
    nothing to measure pixels against. Phase 3 then asks for boxes on a 0-1000
    grid, says the page has no words, and scales the answer to page pixels."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1, width=2550, height=3300, words=[])
    workspace.blobs.put_blob(layout.file_page_image_key(fid, 1), _png_header(2550, 3300))
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    phase1_values = {"title": {"text": "Goodnight", "locations": [{"page_number": 1}]}}
    phase3_args = {"locations": [{"id": "a", "bounding_boxes": [[100, 50, 200, 60]]}]}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1"),
            _tool_call_response("submit_locations", phase3_args, call_id="p3"),
        ],
    ) as mock_completion:
        result = extract_values(workspace, ds_id, fid, config=config, write_stats=True)

    kwargs = mock_completion.call_args_list[1].kwargs
    messages = kwargs["messages"]
    assert "0-1000 grid" in messages[0]["content"]
    assert "IMAGE PIXELS" not in messages[0]["content"]
    user_text = messages[1]["content"][0]["text"]
    assert "no OCR words" in user_text and "words[" not in user_text
    assert kwargs["reasoning_effort"] == "medium"
    assert result.values["title"]["locations"] == [
        {"page_number": 1, "bounding_box": [255, 165, 510, 198]}
    ]
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None
    phase3 = stats["phases"]["phase3"]
    assert (phase3["grid_pages"], phase3["boxes_dropped"]) == (1, 0)


def test_extract_values_rejects_a_phase3_box_on_the_wrong_words(workspace: Workspace) -> None:
    """Phase 3 boxes "Goodnight" on the words "Hello world". The text layer
    says the box is wrong, so it is stripped, and with no box left the value
    is dropped rather than written pointing at the wrong span."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1, width=2550, height=3300)  # "Hello", "world"
    workspace.blobs.put_blob(layout.file_page_image_key(fid, 1), _png_header(2550, 3300))
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    phase1_values = {"title": {"text": "Goodnight", "locations": [{"page_number": 1}]}}
    phase3_args = {"locations": [{"id": "a", "bounding_boxes": [[100, 210, 290, 242]]}]}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1"),
            _tool_call_response("submit_locations", phase3_args, call_id="p3"),
        ],
    ):
        result = extract_values(workspace, ds_id, fid, config=config, write_stats=True)

    assert "title" not in result.values
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None
    assert stats["matching"]["matched_phase3"] == 1
    assert stats["matching"]["rejected_boxes"] == 1
    assert stats["matching"]["dropped_unboxed_values"] == 1


def _word(idx: int, text: str, box: list[int]) -> dict[str, Any]:
    return {"idx": idx, "text": text, "location": {"page_number": 1, "bounding_box": box}}


_RANGE_WORDS = {
    w["idx"]: w
    for w in [
        _word(0, "Gas", [100, 100, 150, 130]),
        _word(1, "Delivery", [160, 100, 330, 130]),
        _word(2, "Charge", [100, 140, 190, 170]),  # next line
        _word(3, "$", [400, 100, 410, 130]),
        _word(4, "318", [410, 100, 460, 130]),
        _word(5, ".", [460, 100, 465, 130]),
        _word(6, "40", [465, 100, 490, 130]),
    ]
}


def test_word_ranges_become_one_box_per_line() -> None:
    from dgml_core.grounded import _boxes_from_word_ranges

    assert _boxes_from_word_ranges([[3, 6]], _RANGE_WORDS) == [[400, 100, 490, 130]]
    # A value wrapping onto a second line: two ranges, two boxes.
    assert _boxes_from_word_ranges([[0, 1], [2, 2]], _RANGE_WORDS) == [
        [100, 100, 330, 130],
        [100, 140, 190, 170],
    ]


@pytest.mark.parametrize("ranges", [[], [[6, 3]], [[3]], [[3, 99]], [["3", "4"]], "3-6"])
def test_malformed_or_unknown_word_ranges_locate_nothing(ranges: Any) -> None:
    from dgml_core.grounded import _boxes_from_word_ranges

    assert _boxes_from_word_ranges(ranges, _RANGE_WORDS) is None


def test_extract_values_phase3_locates_by_word_ranges(workspace: Workspace) -> None:
    """On a page with words, phase 3 names the value's words and code builds
    the box from them: the model never writes a coordinate."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    # "286" printed twice, with nothing to tell phase 2 which is the value.
    _seed_page_text(
        workspace,
        fid,
        page=1,
        width=2550,
        height=3300,
        words=[
            {"t": "286", "l": [2366, 1163, 2415, 1192]},
            {"t": "286", "l": [1544, 1592, 1600, 1625]},
        ],
    )
    workspace.blobs.put_blob(layout.file_page_image_key(fid, 1), _png_header(2550, 3300))
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    phase1_values = {"title": {"text": "286", "locations": [{"page_number": 1}]}}
    phase3_args = {"locations": [{"id": "a", "words": [[1, 1]]}]}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1"),
            _tool_call_response("submit_locations", phase3_args, call_id="p3"),
        ],
    ) as mock_completion:
        result = extract_values(workspace, ds_id, fid, config=config)

    assert mock_completion.call_count == 2
    tool = mock_completion.call_args_list[1].kwargs["tools"][0]["function"]
    entry = tool["parameters"]["properties"]["locations"]["items"]
    assert set(entry["properties"]) == {"id", "words"}
    assert result.values["title"]["locations"] == [
        {"page_number": 1, "bounding_box": [1544, 1592, 1600, 1625]}
    ]


def test_extract_values_grounds_a_value_phase1_left_without_locations(
    workspace: Workspace,
) -> None:
    """Phase 1 reads "Hello world" but leaves out where. Bare, it would be
    dropped as unverifiable; placed on the page that prints it, phase 2
    grounds it."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)  # "Hello", "world"
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    phase1_values = {"title": {"text": "Hello world"}}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {"values": phase1_values}),
    ) as mock_completion:
        result = extract_values(workspace, ds_id, fid, config=config, write_stats=True)

    assert mock_completion.call_count == 1  # phase 2 grounded it; no phase 3
    assert result.values["title"]["locations"] == [
        {"page_number": 1, "bounding_box": [100, 210, 290, 242]}
    ]
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None
    assert stats["matching"]["located_pageless"] == 1
    assert stats["matching"]["unsupported_values"] == 0


def test_extract_values_phase3_states_the_image_size(workspace: Workspace) -> None:
    """With words on the page the pixel contract stays, and the prompt says how
    big the image is, so pixel coordinates have a known frame."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1, width=2550, height=3300)
    workspace.blobs.put_blob(layout.file_page_image_key(fid, 1), _png_header(2550, 3300))
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    phase1_values = {"title": {"text": "Goodnight", "locations": [{"page_number": 1}]}}
    phase3_args = {"locations": [{"id": "a", "bounding_boxes": [[100, 56, 200, 76]]}]}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1"),
            _tool_call_response("submit_locations", phase3_args, call_id="p3"),
        ],
    ) as mock_completion:
        result = extract_values(workspace, ds_id, fid, config=config)

    kwargs = mock_completion.call_args_list[1].kwargs
    # Pages with words are answered with word ranges, not pixels; the size
    # line stays to give the table's pixel positions a frame.
    assert "WORD CONTRACT" in kwargs["messages"][0]["content"]
    assert "IMAGE PIXELS" not in kwargs["messages"][0]["content"]
    assert "2550 x 3300 pixels (width x height)" in kwargs["messages"][1]["content"][0]["text"]
    # pages with words keep the default budget; only the grid path is lowered
    assert kwargs["reasoning_effort"] == "high"
    assert result.values["title"]["locations"] == [
        {"page_number": 1, "bounding_box": [100, 56, 200, 76]}
    ]


def test_extract_values_phase3_drops_a_box_off_the_page(workspace: Workspace) -> None:
    """A box that lies outside the page image is dropped, not stored: the value
    stays without a box instead of pointing at the wrong spot."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    workspace.blobs.put_blob(layout.file_page_image_key(fid, 1), _png_header(1000, 1000))
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    phase1_values = {"title": {"text": "Goodnight", "locations": [{"page_number": 1}]}}
    phase3_args = {"locations": [{"id": "a", "bounding_boxes": [[900, 56, 1400, 76]]}]}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1"),
            _tool_call_response("submit_locations", phase3_args, call_id="p3"),
        ],
    ):
        result = extract_values(workspace, ds_id, fid, config=config, write_stats=True)

    # The only box was off the page, so the value has none: it is dropped
    # rather than written with no dg:origin.
    assert "title" not in result.values
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None
    phase3 = stats["phases"]["phase3"]
    assert (phase3["grid_pages"], phase3["boxes_dropped"]) == (0, 1)
    assert stats["matching"]["dropped_unboxed_values"] == 1


@pytest.mark.parametrize(
    ("bbox", "normalized", "expected"),
    [
        ([100, 50, 200, 60], True, [255, 165, 510, 198]),
        ([100, 56, 200, 76], False, [100, 56, 200, 76]),
        # an edge a few pixels past the border is clamped, on either axis
        ([2500, 10, 2590, 40], False, [2500, 10, 2550, 40]),
        ([100, 3250, 200, 3350], False, [100, 3250, 200, 3300]),
        ([100, -20, 200, 40], False, [100, 0, 200, 40]),
        # well off the page, on any side, inverted, or empty: dropped
        ([2700, 10, 2800, 40], False, None),
        ([100, 3400, 200, 3500], False, None),
        ([100, 3000, 200, 3500], False, None),
        ([2400, 10, 2800, 40], False, None),
        ([100, -200, 200, 40], False, None),
        ([200, 10, 100, 40], False, None),
        ([100, 10, 100, 40], False, None),
        ([100.2, 10, 100.4, 40], False, None),
        # a grid box past 1000 is off the page too
        ([100, 50, 1100, 60], True, None),
    ],
)
def test_to_page_pixels(bbox: list[float], normalized: bool, expected: list[int] | None) -> None:
    assert _to_page_pixels(bbox, image_size=(2550, 3300), normalized=normalized) == expected


def test_to_page_pixels_without_a_known_size_keeps_the_box() -> None:
    assert _to_page_pixels([100, 5, 99999, 60], image_size=None, normalized=False) == [
        100,
        5,
        99999,
        60,
    ]


def test_extract_values_phase3_size_from_page_text_when_the_image_header_is_unreadable(
    workspace: Workspace,
) -> None:
    """The size comes from the PNG header, else from ``page_text``. A page with
    no words and an unreadable header still takes the grid path."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1, width=2550, height=3300, words=[])
    _seed_page_image(workspace, fid, 1)  # signature only, no IHDR
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    phase1_values = {"title": {"text": "Goodnight", "locations": [{"page_number": 1}]}}
    phase3_args = {"locations": [{"id": "a", "bounding_boxes": [[100, 50, 200, 60]]}]}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1"),
            _tool_call_response("submit_locations", phase3_args, call_id="p3"),
        ],
    ) as mock_completion:
        result = extract_values(workspace, ds_id, fid, config=config)

    assert "0-1000 grid" in mock_completion.call_args_list[1].kwargs["messages"][0]["content"]
    assert result.values["title"]["locations"] == [
        {"page_number": 1, "bounding_box": [255, 165, 510, 198]}
    ]


def test_extract_values_phase3_zero_size_keeps_the_pixel_prompt(workspace: Workspace) -> None:
    """A header reporting a zero size is no size: no grid, no size line."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1, width=0, height=0, words=[])
    workspace.blobs.put_blob(layout.file_page_image_key(fid, 1), _png_header(0, 0))
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    phase1_values = {"title": {"text": "Goodnight", "locations": [{"page_number": 1}]}}
    phase3_args = {"locations": [{"id": "a", "bounding_boxes": [[100, 56, 200, 76]]}]}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1"),
            _tool_call_response("submit_locations", phase3_args, call_id="p3"),
        ],
    ) as mock_completion:
        extract_values(workspace, ds_id, fid, config=config)

    messages = mock_completion.call_args_list[1].kwargs["messages"]
    assert "IMAGE PIXELS" in messages[0]["content"]
    assert "pixels (width x height)" not in messages[1]["content"][0]["text"]


def test_extract_values_phase3_merges_costs_across_parallel_pages(
    workspace: Workspace,
) -> None:
    """Phase 3 spawns one LLM call per page in a ThreadPoolExecutor and
    merges per-page totals after the join. This test seeds two pages of
    unmatched items, gives each phase-3 call a distinct mocked cost, and
    asserts the merged total equals the sum — locking the merge math
    that the single-page tests never exercise."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid, page_count=2)
    _seed_page_text(workspace, fid, page=1)  # "Hello", "world"
    _seed_page_text(workspace, fid, page=2)  # "Hello", "world"
    _seed_page_image(workspace, fid, 1)
    _seed_page_image(workspace, fid, 2)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    # Two phase-1 values, one per page, neither resolvable by phase 2.
    phase1_values = {
        "title": {"text": "Goodnight", "locations": [{"page_number": 1}]},
        "subtitle": {"text": "Farewell", "locations": [{"page_number": 2}]},
    }
    # Phase 3 patches id 'a' on each page. Same id is fine because the
    # id namespace resets per page (matching.py:551).
    phase3_args = {"locations": [{"id": "a", "bounding_boxes": [[10.0, 20.0, 30.0, 40.0]]}]}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response(
                "submit_values",
                {"values": phase1_values},
                call_id="p1",
                prompt_tokens=100,
                completion_tokens=50,
            ),
            _tool_call_response(
                "submit_locations",
                phase3_args,
                call_id="p3a",
                prompt_tokens=200,
                completion_tokens=10,
            ),
            _tool_call_response(
                "submit_locations",
                phase3_args,
                call_id="p3b",
                prompt_tokens=300,
                completion_tokens=15,
            ),
        ],
    ) as mock_completion:
        extract_values(workspace, ds_id, fid, config=config, write_stats=True)

    assert mock_completion.call_count == 3
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None
    # Phase 3 ran two parallel page-calls; merged cost == sum of both.
    assert stats["phases"]["phase3"]["page_calls"] == 2
    assert stats["phases"]["phase3"]["cost_usd"] == pytest.approx(0.00055)
    assert stats["phases"]["phase3"]["prompt_tokens"] == 500
    assert stats["phases"]["phase3"]["completion_tokens"] == 25
    assert stats["phases"]["phase3"]["total_tokens"] == 525
    # Phase 1's cost stays separate from phase 3's.
    assert stats["phases"]["phase1"]["cost_usd"] == pytest.approx(0.0002)


_JOB_ID: contextvars.ContextVar[str] = contextvars.ContextVar("test_job_id", default="-")


def test_extract_values_phase3_page_calls_run_in_the_callers_context(
    workspace: Workspace,
) -> None:
    """Phase 3's page calls run on a thread pool; each must see what the caller
    bound (a job id its log handler stamps on every record), so the page
    workers' retry and failure lines carry it like the main thread's."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid, page_count=2)
    _seed_page_text(workspace, fid, page=1)
    _seed_page_text(workspace, fid, page=2)
    _seed_page_image(workspace, fid, 1)
    _seed_page_image(workspace, fid, 2)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    phase1_values = {
        "title": {"text": "Goodnight", "locations": [{"page_number": 1}]},
        "subtitle": {"text": "Farewell", "locations": [{"page_number": 2}]},
    }
    phase3_args = {"locations": [{"id": "a", "bounding_boxes": [[10.0, 20.0, 30.0, 40.0]]}]}
    seen: list[tuple[str, bool]] = []  # (job id, on the main thread?)

    def completion(**kwargs: Any) -> Any:
        seen.append((_JOB_ID.get(), threading.current_thread() is threading.main_thread()))
        offered = {t["function"]["name"] for t in kwargs.get("tools") or []}
        if "submit_values" in offered:
            return _tool_call_response("submit_values", {"values": phase1_values})
        return _tool_call_response("submit_locations", phase3_args)

    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    token = _JOB_ID.set("job-42")
    try:
        with patch("litellm.completion", side_effect=completion):
            extract_values(workspace, ds_id, fid, config=config)
    finally:
        _JOB_ID.reset(token)

    # Phase 1 on the caller's thread, then the two page calls on workers.
    assert seen[0] == ("job-42", True)
    assert sorted(seen[1:]) == [("job-42", False), ("job-42", False)]


def test_extract_values_writes_stats_file(workspace: Workspace) -> None:
    """A successful extract_values with write_stats=True (what the CLI passes
    under --debug) stores extraction_stats.json with per-phase timings and
    match counts. The UX reads this directly."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    phase1_values = {"title": {"text": "Hello world", "locations": [{"page_number": 1}]}}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {"values": phase1_values}),
    ):
        extract_values(workspace, ds_id, fid, config=config, write_stats=True)

    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None
    # Lock the top-level shape — this file is read by the UX
    # (StatsPanel) and is part of the on-disk surface.
    assert set(stats.keys()) == {
        "completed_at",
        "model",
        "outcome",
        "error",
        "phases",
        "matching",
        "phase1_layout",
        "phase1_tool_schema",
    }
    assert stats["phase1_tool_schema"] == "inlined"
    assert type(stats["phase1_tool_schema"]) is str  # the wire string, not the enum member
    assert stats["outcome"] == "ok"
    assert stats["error"] is None
    # Phase 2 matched the only location; phase 3 not needed.
    assert stats["matching"] == {
        "total_locations": 1,
        "matched_phase2": 1,
        "matched_phase3": 0,
        "unmatched": 0,
        "unprinted_fields": 0,
        "partly_printed_fields": 0,
        "dropped_inputs": 0,
        "unsupported_values": 0,
        "repaired_inputs": 0,
        "located_pageless": 0,
        "dropped_unboxed_values": 0,
        "dropped_unboxed": [],
        "kept_unboxed_values": 0,
        "kept_unboxed": [],
        "rejected_boxes": 0,
        "snapped_boxes": 0,
        "unnormalized_enum_values": 0,
        "derivations_checked": 0,
        "derivations_mismatched": 0,
        "invariants_checked": 0,
        "invariants_violated": 0,
        "invariant_violations": [],
    }
    # Per-phase shape. Phase 2 has no LLM, so no cost/token fields.
    assert set(stats["phases"].keys()) == {"phase1", "phase2", "phase3"}
    assert set(stats["phases"]["phase1"].keys()) == {
        "duration_s",
        "chunk_calls",
        "truncated_retries",
        "envelope_repairs",
        "no_tool_call_retries",
        "cost_usd",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cache_read_tokens",
        "cache_creation_tokens",
    }
    assert stats["phases"]["phase1"]["chunk_calls"] == 1
    assert stats["phases"]["phase1"]["truncated_retries"] == 0
    assert stats["phases"]["phase1"]["envelope_repairs"] == 0
    assert stats["phases"]["phase1"]["no_tool_call_retries"] == 0
    assert set(stats["phases"]["phase2"].keys()) == {"duration_s"}
    assert set(stats["phases"]["phase3"].keys()) == {
        "duration_s",
        "page_calls",
        "grid_pages",
        "boxes_dropped",
        "pages_out_of_range",
        "cost_usd",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cache_read_tokens",
        "cache_creation_tokens",
    }
    assert stats["phases"]["phase3"]["page_calls"] == 0
    assert "duration_s" in stats["phases"]["phase2"]
    assert stats["phases"]["phase3"]["page_calls"] == 0


def test_extract_values_write_stats_defaults_off(workspace: Workspace) -> None:
    """The default (write_stats=False, what the CLI passes unless --debug)
    skips the extraction_stats.json document; extracted.dgml.xml is still
    written and the caller still gets the numbers on the result."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    phase1_values = {"title": {"text": "Hello world", "locations": [{"page_number": 1}]}}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {"values": phase1_values}),
    ):
        result = extract_values(workspace, ds_id, fid, config=config)

    assert workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}") is None
    assert workspace.blobs.blob_exists(layout.dgml_xml_key(ds_id, fid, "doc"))
    # Nothing persisted, but the caller still gets the numbers on the result.
    assert result.stats["outcome"] == "ok"
    assert result.stats["matching"]["matched_phase2"] == 1
    assert set(result.usage) == {
        "cost_usd",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cache_read_tokens",
        "cache_creation_tokens",
        "duration_s",
    }


# Phase 1 leaves only Anthropic on auto tool choice, so the text-only retry
# path is exercised with an Anthropic values model.
ANTHROPIC_VALUES_MODEL = DEFAULT_SCHEMA_MODEL


def _submit_hello_title() -> SimpleNamespace:
    phase1_values = {"title": {"text": "Hello world", "locations": [{"page_number": 1}]}}
    return _tool_call_response("submit_values", {"values": phase1_values})


def test_extract_values_no_tool_call_errors(workspace: Workspace) -> None:
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=ANTHROPIC_VALUES_MODEL)
    reply = _no_tool_call_response("Here are the values: title is Hello world.", "stop")
    with patch("litellm.completion", return_value=reply) as mock_completion:
        with pytest.raises(ValuesExtractionFailed) as excinfo:
            extract_values(workspace, ds_id, fid, config=config, write_stats=True)

    # The first reply plus one retry per allowed text-only turn, then the error
    # names the stop reason and quotes the reply so the cause is visible.
    assert mock_completion.call_count == 1 + _MAX_NO_TOOL_CALL_RETRIES
    message = str(excinfo.value)
    assert "model returned no tool call" in message
    assert f"after {_MAX_NO_TOOL_CALL_RETRIES} retries on this attempt" in message
    assert "finish_reason='stop'" in message
    assert "title is Hello world" in message
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None
    assert stats["outcome"] == "error"
    assert stats["phases"]["phase1"]["no_tool_call_retries"] == _MAX_NO_TOOL_CALL_RETRIES


def test_extract_values_retries_after_a_text_only_reply(workspace: Workspace) -> None:
    """A reply with no tool call is answered with a reminder and the model is
    asked again under auto tool choice; a submission on that turn completes."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    responses = [
        _no_tool_call_response("The title is Hello world.", "stop"),
        _submit_hello_title(),
    ]
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=ANTHROPIC_VALUES_MODEL)
    with patch("litellm.completion", side_effect=responses) as mock_completion:
        extract_values(workspace, ds_id, fid, config=config, write_stats=True)

    assert mock_completion.call_count == 2
    _, retry_kwargs = mock_completion.call_args_list[1]
    assert "tool_choice" not in retry_kwargs
    # The history list is shared and grows after the call, so read the retry
    # turns by position after the system + user prefix rather than from the end.
    reply, nudge = retry_kwargs["messages"][2:4]
    assert reply == {"role": "assistant", "content": "The title is Hello world."}
    assert nudge["role"] == "user"
    assert "submit_values" in nudge["content"]
    # Phase 1 offers no other tool, so the reminder must not name one.
    assert "get_page_words" not in nudge["content"]
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None
    assert stats["outcome"] == "ok"
    assert stats["phases"]["phase1"]["no_tool_call_retries"] == 1
    assert workspace.blobs.blob_exists(layout.dgml_xml_key(ds_id, fid, "doc"))


def test_extract_values_never_forces_a_retry_on_anthropic(workspace: Workspace) -> None:
    """Retries stay on auto (a forced choice would switch off Claude's
    thinking), and an empty reply is not kept in the history (some providers
    reject an empty assistant turn)."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    responses = [
        *[_no_tool_call_response(None, "stop") for _ in range(_MAX_NO_TOOL_CALL_RETRIES)],
        _submit_hello_title(),
    ]
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=ANTHROPIC_VALUES_MODEL)
    with patch("litellm.completion", side_effect=responses) as mock_completion:
        extract_values(workspace, ds_id, fid, config=config)

    calls = mock_completion.call_args_list
    assert len(calls) == 1 + _MAX_NO_TOOL_CALL_RETRIES
    for _, kwargs in calls:
        assert "tool_choice" not in kwargs
    assert not any(
        m["role"] == "assistant" and not m.get("tool_calls") for m in calls[-1][1]["messages"]
    )


def test_extract_values_requires_a_tool_call_off_anthropic(workspace: Workspace) -> None:
    """Providers that keep their reasoning under a forced choice get
    ``tool_choice="required"`` on every phase-1 call."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch("litellm.completion", return_value=_submit_hello_title()) as mock_completion:
        extract_values(workspace, ds_id, fid, config=config)

    phase1_calls = _phase1_calls(mock_completion)
    assert phase1_calls
    assert all(kwargs["tool_choice"] == "required" for kwargs in phase1_calls)


def _rejection(message: str) -> Exception:
    import litellm.exceptions

    return litellm.exceptions.BadRequestError(
        message, model="gemini-3.1-pro-preview", llm_provider="gemini"
    )


def _phase1_calls(mock_completion: Any) -> list[dict[str, Any]]:
    return [
        kwargs
        for _, kwargs in mock_completion.call_args_list
        if any(t["function"]["name"] == "submit_values" for t in kwargs.get("tools", []))
    ]


def test_extract_values_falls_back_to_auto_when_required_is_rejected(
    workspace: Workspace, caplog: pytest.LogCaptureFixture
) -> None:
    """An endpoint that rejects ``tool_choice="required"`` is resent on auto,
    stays on auto for the rest of the attempt (a later text-only turn gets the
    reminder retry), and is warned about once."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    responses = [
        _rejection("tool_choice 'required' is not supported by this endpoint"),
        _no_tool_call_response("The title is Hello world.", "stop"),
        _submit_hello_title(),
    ]
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with caplog.at_level(logging.WARNING, logger="dgml_core.grounded"):
        with patch("litellm.completion", side_effect=responses) as mock_completion:
            extract_values(workspace, ds_id, fid, config=config, write_stats=True)

    calls = _phase1_calls(mock_completion)
    assert [c.get("tool_choice") for c in calls] == ["required", None, None]
    warnings = [r for r in caplog.records if "rejected tool_choice='required'" in r.message]
    assert len(warnings) == 1
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None
    assert stats["outcome"] == "ok"
    assert stats["phases"]["phase1"]["no_tool_call_retries"] == 1


def test_required_rejection_is_remembered_per_endpoint(
    workspace: Workspace, caplog: pytest.LogCaptureFixture
) -> None:
    """Once "required" is shown to be the cause (the auto resend succeeded),
    later extractions against the same endpoint start on auto instead of
    re-sending a doomed request, and the warning is emitted once."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    responses = [
        _rejection("tool_choice unsupported"),
        _submit_hello_title(),
        _submit_hello_title(),
    ]
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with caplog.at_level(logging.WARNING, logger="dgml_core.grounded"):
        with patch("litellm.completion", side_effect=responses) as mock_completion:
            extract_values(workspace, ds_id, fid, config=config)
            extract_values(workspace, ds_id, fid, config=config)

    calls = _phase1_calls(mock_completion)
    assert [c.get("tool_choice") for c in calls] == ["required", None, None]
    warnings = [r for r in caplog.records if "rejected tool_choice='required'" in r.message]
    assert len(warnings) == 1


def test_unrelated_rejection_fails_with_the_auto_attempts_error(
    workspace: Workspace, caplog: pytest.LogCaptureFixture
) -> None:
    """A 400 that is not about tool choice fails on the auto resend too, and the
    error reported is that resend's, the request ``main`` would have sent."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    responses = [
        _rejection("could not process document (first)"),
        _rejection("could not process document (auto)"),
    ]
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch("litellm.completion", side_effect=responses) as mock_completion:
        with pytest.raises(ValuesExtractionFailed) as excinfo:
            extract_values(workspace, ds_id, fid, config=config)

    assert mock_completion.call_count == 2
    message = str(excinfo.value)
    assert message.startswith("extraction call failed: BadRequestError")
    assert "(auto)" in message
    assert "(first)" not in message
    # The auto resend failed too, so "required" was not shown to be the cause:
    # nothing is warned about or remembered, and the next run probes it again.
    assert not any("rejected tool_choice='required'" in r.message for r in caplog.records)
    with patch("litellm.completion", return_value=_submit_hello_title()) as again:
        extract_values(workspace, ds_id, fid, config=config)
    assert _phase1_calls(again)[0]["tool_choice"] == "required"


@pytest.mark.parametrize("kind", ["timeout", "context_window", "content_policy", "auth"])
def test_non_rejection_errors_do_not_fall_back(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Errors that no tool-choice change can fix are never resent on auto:
    every phase-1 call carries ``"required"`` and the run fails as before."""
    import litellm.exceptions

    # A timeout is retried with backoff inside the wrapper; skip the sleeps.
    monkeypatch.setattr("dgml_core.llm.time.sleep", lambda _s: None)
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    m, p = "gemini-3.1-pro-preview", "gemini"
    exc = {
        "timeout": litellm.exceptions.Timeout("request timed out", model=m, llm_provider=p),
        "context_window": litellm.exceptions.ContextWindowExceededError(
            "too long", model=m, llm_provider=p
        ),
        "content_policy": litellm.exceptions.ContentPolicyViolationError(
            "blocked", model=m, llm_provider=p
        ),
        "auth": litellm.exceptions.AuthenticationError("bad key", model=m, llm_provider=p),
    }[kind]
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch("litellm.completion", side_effect=exc) as mock_completion:
        with pytest.raises(ValuesExtractionFailed, match="extraction call failed"):
            extract_values(workspace, ds_id, fid, config=config)

    calls = _phase1_calls(mock_completion)
    assert calls
    assert all(c["tool_choice"] == "required" for c in calls)


def test_schema_overflow_rejection_keeps_the_permissive_fallback(workspace: Workspace) -> None:
    """Gemini's "too many states" 400 is not resent on auto; it still reaches
    the caller's permissive-schema retry, which keeps "required"."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    responses = [
        _rejection("The specified schema produces too many states for serving"),
        _submit_hello_title(),
    ]
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch("litellm.completion", side_effect=responses) as mock_completion:
        extract_values(workspace, ds_id, fid, config=config, write_stats=True)

    calls = _phase1_calls(mock_completion)
    assert [c["tool_choice"] for c in calls] == ["required", "required"]
    submit_tool = next(t for t in calls[1]["tools"] if t["function"]["name"] == "submit_values")
    assert submit_tool["function"]["parameters"]["properties"]["values"]["type"] == "string"
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None
    assert stats["phase1_tool_schema"] == "permissive"


def test_anthropic_rejection_is_not_resent(workspace: Workspace) -> None:
    """Anthropic never gets "required", so a 400 there has nothing to fall back
    from and fails on the first call, as before."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=ANTHROPIC_VALUES_MODEL)
    with patch("litellm.completion", side_effect=_rejection("bad request")) as mock_completion:
        with pytest.raises(ValuesExtractionFailed, match="bad request"):
            extract_values(workspace, ds_id, fid, config=config)
    assert mock_completion.call_count == 1


@pytest.mark.parametrize("finish_reason", ["content_filter", "refusal"])
def test_extract_values_does_not_retry_an_abnormal_stop(
    workspace: Workspace, finish_reason: str | None
) -> None:
    """A text-only turn that did not stop normally fails at once: a content
    filter or refusal would end the same way again."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=ANTHROPIC_VALUES_MODEL)
    reply = _no_tool_call_response("I can't help with that.", finish_reason)
    with patch("litellm.completion", return_value=reply) as mock_completion:
        with pytest.raises(ValuesExtractionFailed, match="after 0 retries"):
            extract_values(workspace, ds_id, fid, config=config, write_stats=True)

    assert mock_completion.call_count == 1
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None
    assert stats["phases"]["phase1"]["no_tool_call_retries"] == 0


def test_extract_values_retries_a_text_reply_with_no_finish_reason(workspace: Workspace) -> None:
    """OpenAI-compatible servers often report no ``finish_reason``; that is not
    an abnormal stop, so the turn gets the reminder retry."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    responses = [_no_tool_call_response("Here you go.", None), _submit_hello_title()]
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=ANTHROPIC_VALUES_MODEL)
    with patch("litellm.completion", side_effect=responses) as mock_completion:
        extract_values(workspace, ds_id, fid, config=config)
    assert mock_completion.call_count == 2


def test_extract_values_reports_a_reasoning_only_reply(workspace: Workspace) -> None:
    """A reply whose only content is reasoning (the budget went to thinking)
    is told apart from a truly empty one in the error."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=ANTHROPIC_VALUES_MODEL)
    reply = _no_tool_call_response(None, "stop", reasoning_content="Let me think about...")
    with patch("litellm.completion", return_value=reply):
        with pytest.raises(ValuesExtractionFailed) as excinfo:
            extract_values(workspace, ds_id, fid, config=config)

    message = str(excinfo.value)
    assert "no text" in message
    assert "reasoning only" in message


def test_run_extract_loop_retries_do_not_spend_the_turn_budget(workspace: Workspace) -> None:
    """With ``max_tool_iters=1`` a text-only turn is still retried, and the
    submission on the retry completes rather than exhausting the budget."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    responses = [
        _no_tool_call_response("One moment.", "stop"),
        _tool_call_response("submit_values", {"values": _hello_title()}),
    ]
    counters = {"envelope_repairs": 0, "no_tool_call_retries": 0}
    with patch("litellm.completion", side_effect=responses):
        args, _, chunk_calls = llm.drive(
            _phase1_attempt_steps(
                workspace=workspace,
                file_id=fid,
                messages=[{"role": "user", "content": "extract"}],
                tools=[],
                model=ANTHROPIC_VALUES_MODEL,
                api_key=None,
                api_base=None,
                max_tool_iters=1,
                totals=_empty_totals(),
                vocab=_TITLE_VOCAB,
                counters=counters,
            ),
            _phase1_llm_config(ANTHROPIC_VALUES_MODEL, None, None, None),
        )

    assert args["values"] == _hello_title()
    assert chunk_calls == 1
    assert counters["no_tool_call_retries"] == 1


def test_extract_values_unknown_tool_errors(workspace: Workspace) -> None:
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("frobnicate", {}),
    ):
        with pytest.raises(ValuesExtractionFailed, match="unknown tool"):
            extract_values(workspace, ds_id, fid, config=config)


def test_extract_values_submit_without_values_errors(workspace: Workspace) -> None:
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {}),
    ):
        with pytest.raises(ValuesExtractionFailed, match="values"):
            extract_values(workspace, ds_id, fid, config=config)


def test_extract_values_max_iters_exceeded(workspace: Workspace) -> None:
    """Phase 1's tool loop accepts ``get_page_words`` as a continuation
    even though it isn't in the published tools list (defensive). If the
    model keeps calling it instead of submitting, the loop bails after
    ``max_tool_iters``."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    config = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL,
        values_model=DEFAULT_VALUES_MODEL,
        max_tool_iters=3,
    )
    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response("get_page_words", {"page": 1}, call_id=f"c{i}") for i in range(3)
        ],
    ):
        with pytest.raises(ValuesExtractionFailed, match="max_tool_iters"):
            extract_values(workspace, ds_id, fid, config=config)


def test_generate_schema_records_usage_on_success(workspace: Workspace) -> None:
    from dgml_core.usage import read_events

    _seed_file(workspace, "f1aaaaaaaaaa")
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    response = _tool_call_response("submit_schema", {"fields": _MIN_FIELDS})
    response._hidden_params = {"response_cost": 0.012}
    response.usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=200, total_tokens=1200)
    with patch("litellm.completion", return_value=response):
        generate_schema(
            workspace, ["f1aaaaaaaaaa"], config=config, docset_name="D", record_usage=True
        )

    events = read_events(workspace)
    assert len(events) == 1
    e = events[0]
    assert e["operation"] == "schema_generate"
    assert e["model"] == DEFAULT_SCHEMA_MODEL
    # Unstreamed: the row carries litellm's own response_cost, as on main.
    assert e["cost_usd"] == 0.012
    assert e["total_tokens"] == 1200
    assert e["outcome"] == "ok"
    assert e["error"] is None
    assert e["context"]["from_file_ids"] == ["f1aaaaaaaaaa"]


def test_generate_schema_records_usage_on_provider_exception(workspace: Workspace) -> None:
    from dgml_core.usage import read_events

    _seed_file(workspace, "f1aaaaaaaaaa")
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch("litellm.completion", side_effect=RuntimeError("network down")):
        with pytest.raises(SchemaGenerationFailed):
            generate_schema(
                workspace, ["f1aaaaaaaaaa"], config=config, docset_name="D", record_usage=True
            )

    events = read_events(workspace)
    assert len(events) == 1
    e = events[0]
    assert e["operation"] == "schema_generate"
    assert e["outcome"] == "error"
    assert "network down" in (e["error"] or "")
    assert e["cost_usd"] is None  # no response → no cost data


def test_generate_schema_no_usage_recording_without_debug(workspace: Workspace) -> None:
    """Usage recording is gated on --debug: a normal (non-debug) schema
    generation writes no usage.jsonl row."""
    from dgml_core.usage import read_events

    _seed_file(workspace, "f1aaaaaaaaaa")
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    response = _tool_call_response("submit_schema", {"fields": _MIN_FIELDS})
    response._hidden_params = {"response_cost": 0.012}
    response.usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=200, total_tokens=1200)
    with patch("litellm.completion", return_value=response):
        generate_schema(
            workspace, ["f1aaaaaaaaaa"], config=config, docset_name="D"
        )  # debug defaults False

    assert read_events(workspace) == []


def test_extract_values_records_one_event_summing_across_turns(
    workspace: Workspace,
) -> None:
    """A 3-phase extraction produces a SINGLE usage event summing
    cost/tokens across phase 1 + phase 3 (phase 2 is code-only)."""
    from dgml_core.usage import read_events

    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)  # only "Hello" + "world"
    _seed_page_image(workspace, fid, 1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    # Phase 1 returns text not in OCR → phase 2 leaves it unmatched →
    # phase 3 runs and supplies the bbox.
    phase1_values = {"title": {"text": "Goodnight", "locations": [{"page_number": 1}]}}
    p1 = _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1")
    p1._hidden_params = {"response_cost": 0.002}
    p1.usage = SimpleNamespace(prompt_tokens=200, completion_tokens=30, total_tokens=230)
    p3 = _tool_call_response(
        "submit_locations",
        {"locations": [{"id": "a", "bounding_boxes": [[1, 2, 3, 4]]}]},
        call_id="p3",
    )
    p3._hidden_params = {"response_cost": 0.003}
    p3.usage = SimpleNamespace(prompt_tokens=600, completion_tokens=80, total_tokens=680)

    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch("litellm.completion", side_effect=[p1, p3]):
        result = extract_values(
            workspace, ds_id, fid, config=config, record_usage=True, write_stats=True
        )

    events = read_events(workspace)
    assert len(events) == 1
    e = events[0]
    assert e["operation"] == "extract_values"
    assert e["model"] == DEFAULT_VALUES_MODEL
    assert e["cost_usd"] == pytest.approx(0.00102)  # phase 1 + phase 3
    assert e["prompt_tokens"] == 800
    assert e["completion_tokens"] == 110
    assert e["total_tokens"] == 910
    assert e["outcome"] == "ok"
    assert e["context"]["file_id"] == fid
    assert e["context"]["docset_id"] == ds_id
    # The result carries the same accounting the row does, plus the stats
    # document, so a library caller needs neither file.
    assert result.usage["cost_usd"] == pytest.approx(e["cost_usd"])
    assert result.usage["prompt_tokens"] == 800
    assert result.usage["total_tokens"] == 910
    assert result.usage["duration_s"] == e["duration_s"]
    assert result.stats == workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert result.stats["phases"]["phase3"]["page_calls"] == 1


def test_extract_values_records_error_event_when_max_iters_exceeded(
    workspace: Workspace,
) -> None:
    from dgml_core.usage import read_events

    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)

    # Phase 1 loops on get_page_words and never submits.
    r = _tool_call_response("get_page_words", {"page": 1}, call_id="cX")
    r._hidden_params = {"response_cost": 0.001}
    r.usage = SimpleNamespace(prompt_tokens=100, completion_tokens=5, total_tokens=105)
    config = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL,
        values_model=DEFAULT_VALUES_MODEL,
        max_tool_iters=3,
    )
    with patch("litellm.completion", side_effect=[r, r, r]):
        with pytest.raises(ValuesExtractionFailed, match="max_tool_iters"):
            extract_values(workspace, ds_id, fid, config=config, record_usage=True)
    events = read_events(workspace)
    assert len(events) == 1
    e = events[0]
    assert e["outcome"] == "error"
    assert e["cost_usd"] == pytest.approx(0.00033)
    assert "max_tool_iters" in (e["error"] or "")


def test_extract_values_failure_carries_usage_and_stats_on_the_error(
    workspace: Workspace,
) -> None:
    """A failed run hands its partial accounting to the caller on the
    exception, so a host that persists no telemetry still sees what it spent."""
    from dgml_core.usage import read_events

    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    r = _tool_call_response("get_page_words", {"page": 1}, call_id="cX")
    r._hidden_params = {"response_cost": 0.001}
    r.usage = SimpleNamespace(prompt_tokens=100, completion_tokens=5, total_tokens=105)
    config = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL,
        values_model=DEFAULT_VALUES_MODEL,
        max_tool_iters=3,
    )
    with patch("litellm.completion", side_effect=[r, r, r]):
        with pytest.raises(ValuesExtractionFailed, match="max_tool_iters") as excinfo:
            extract_values(workspace, ds_id, fid, config=config)
    assert excinfo.value.usage is not None
    assert excinfo.value.usage["cost_usd"] == pytest.approx(
        0.00033
    )  # three streamed turns, priced from their tokens
    assert excinfo.value.usage["prompt_tokens"] == 300
    assert excinfo.value.stats is not None and excinfo.value.stats["outcome"] == "error"
    # Nothing persisted: both switches were off.
    assert read_events(workspace) == []
    assert workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}") is None


def test_extract_values_usage_write_failure_does_not_mask_the_extraction_error(
    workspace: Workspace,
) -> None:
    """A storage failure appending the usage row is logged, not raised: the
    caller still sees the real extraction error, and the stats doc is still
    written."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    r = _tool_call_response("get_page_words", {"page": 1}, call_id="cX")
    config = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL,
        values_model=DEFAULT_VALUES_MODEL,
        max_tool_iters=3,
    )
    with (
        patch("litellm.completion", side_effect=[r, r, r]),
        patch("dgml_core.grounded._append_usage_event", side_effect=OSError("disk full")),
    ):
        with pytest.raises(ValuesExtractionFailed, match="max_tool_iters"):
            extract_values(
                workspace, ds_id, fid, config=config, record_usage=True, write_stats=True
            )
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None and stats["outcome"] == "error"


def test_extract_values_succeeds_when_building_stats_fails(workspace: Workspace) -> None:
    """The values are stored before telemetry is built, so a telemetry bug
    must not turn a finished extraction into a failed one."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    _seed_page_image(workspace, fid, 1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    phase1_values = {"title": {"text": "Goodnight", "locations": [{"page_number": 1}]}}
    p1 = _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1")
    p3 = _tool_call_response(
        "submit_locations",
        {"locations": [{"id": "a", "bounding_boxes": [[1, 2, 3, 4]]}]},
        call_id="p3",
    )
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with (
        patch("litellm.completion", side_effect=[p1, p3]),
        patch("dgml_core.grounded._build_extraction_stats", side_effect=TypeError("boom")),
    ):
        result = extract_values(workspace, ds_id, fid, config=config, write_stats=True)
    assert result.stats == {}
    assert result.usage["duration_s"] >= 0
    assert workspace.blobs.blob_exists(result.xml_key)
    assert workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}") is None


def test_extract_values_phase3_failure_still_counts_every_pages_spend(
    workspace: Workspace,
) -> None:
    """A failing phase-3 page must not drop phase 3 from the accounting: the
    completed page's cost and the failing page's own (billed) call both reach
    exc.usage, the usage row and the stats. Pages run in parallel, so which
    page fails is not fixed — the totals are the same either way."""
    from dgml_core.usage import read_events

    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid, page_count=2)
    for page in (1, 2):
        _seed_page_text(workspace, fid, page=page)
        _seed_page_image(workspace, fid, page)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    phase1_values = {
        "title": {"text": "Goodnight", "locations": [{"page_number": 1}]},
        "subtitle": {"text": "Farewell", "locations": [{"page_number": 2}]},
    }
    p1 = _tool_call_response(
        "submit_values",
        {"values": phase1_values},
        call_id="p1",
        cost_usd=0.01,
        prompt_tokens=100,
        completion_tokens=20,
    )
    ok = _tool_call_response(
        "submit_locations",
        {"locations": [{"id": "a", "bounding_boxes": [[10.0, 20.0, 30.0, 40.0]]}]},
        call_id="ok",
        cost_usd=0.02,
        prompt_tokens=200,
        completion_tokens=20,
    )
    # Billed, then rejected: an unknown tool fails the page after its usage counts.
    bad = _tool_call_response(
        "bogus_tool", {}, call_id="bad", cost_usd=0.04, prompt_tokens=400, completion_tokens=20
    )
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch("litellm.completion", side_effect=[p1, ok, bad]):
        with pytest.raises(ValuesExtractionFailed, match=r"phase 3 page [12]") as excinfo:
            extract_values(
                workspace, ds_id, fid, config=config, record_usage=True, write_stats=True
            )

    usage = excinfo.value.usage
    assert usage is not None
    assert usage["cost_usd"] == pytest.approx(
        0.00082
    )  # phase 1 + both phase-3 pages, priced from tokens
    assert usage["prompt_tokens"] == 700
    (row,) = read_events(workspace)
    assert row["outcome"] == "error"
    assert row["cost_usd"] == pytest.approx(0.00082)
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None
    assert stats["phases"]["phase3"]["cost_usd"] == pytest.approx(0.00068)
    assert stats == excinfo.value.stats


def test_extract_values_attaches_usage_to_any_dgml_error(workspace: Workspace) -> None:
    """Not only ValuesExtractionFailed: a FileNotFound raised after the LLM
    phases (the file was unassigned mid-run) still carries what they cost."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    phase1_values = {"title": {"text": "Hello world", "locations": [{"page_number": 1}]}}
    response = _tool_call_response(
        "submit_values",
        {"values": phase1_values},
        cost_usd=0.03,
        prompt_tokens=300,
        completion_tokens=20,
    )

    def unassign_then_answer(*args: Any, **kwargs: Any) -> SimpleNamespace:
        DocSetStore(workspace).remove_file(ds_id, fid)
        return response

    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch("litellm.completion", side_effect=unassign_then_answer):
        with pytest.raises(FileNotFound, match="no longer assigned") as excinfo:
            extract_values(workspace, ds_id, fid, config=config)
    assert excinfo.value.usage is not None
    assert excinfo.value.usage["prompt_tokens"] == 300
    assert excinfo.value.usage["completion_tokens"] == 20
    assert excinfo.value.usage["cost_usd"] == pytest.approx(0.00034)
    assert excinfo.value.stats is not None and excinfo.value.stats["outcome"] == "error"


def test_extract_values_telemetry_failure_warns_once_per_process(
    workspace: Workspace, caplog: pytest.LogCaptureFixture
) -> None:
    """A broken docstore fails every file the same way; a bulk run logs the
    first failure as a WARNING with its traceback and the rest at DEBUG."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    phase1_values = {"title": {"text": "Hello world", "locations": [{"page_number": 1}]}}
    response = _tool_call_response("submit_values", {"values": phase1_values})
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    caplog.set_level(logging.DEBUG, logger="dgml_core.grounded")
    with (
        patch("litellm.completion", return_value=response),
        patch("dgml_core.grounded._write_extraction_stats", side_effect=OSError("disk full")),
    ):
        for _ in range(3):
            extract_values(workspace, ds_id, fid, config=config, write_stats=True)
    stats_records = [r for r in caplog.records if "could not write extraction stats" in r.message]
    assert [r.levelno for r in stats_records] == [logging.WARNING, logging.DEBUG, logging.DEBUG]
    assert stats_records[0].exc_info is not None


def test_expand_refs_inlines_definitions(workspace: Workspace) -> None:
    """A schema with `$ref` pointers gets flattened so the resulting
    spec is self-contained — what we hand to a tool-call validator
    can't rely on every provider resolving $ref the same way."""
    from dgml_core.grounded import _expand_refs

    schema = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "definitions": {
            "grounded_field": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "locations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "page_number": {"type": "integer"},
                                "bounding_box": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                },
                            },
                            "required": ["page_number", "bounding_box"],
                        },
                    },
                },
                "required": ["text", "locations"],
            }
        },
        "type": "object",
        "properties": {
            "title": {"$ref": "#/definitions/grounded_field"},
            "lines": {
                "type": "array",
                "items": {"$ref": "#/definitions/grounded_field"},
            },
        },
    }
    expanded = _expand_refs(schema)
    # The `$schema` and `definitions` blocks are stripped because the
    # refs are now inlined.
    assert "$schema" not in expanded
    assert "definitions" not in expanded
    # No "$ref" anywhere in the output — fully self-contained.
    assert "$ref" not in json.dumps(expanded)
    # The grounded_field body landed at every reference site.
    title = expanded["properties"]["title"]
    assert title["type"] == "object"
    assert "page_number" in title["properties"]["locations"]["items"]["properties"]
    lines_item = expanded["properties"]["lines"]["items"]
    assert lines_item["type"] == "object"


def test_expand_refs_passthrough_when_no_refs() -> None:
    """No `$ref`s and no `definitions` to drop, but the object still
    picks up `additionalProperties: false` from the strict-objects
    rule (which is the point — extra-property typos like
    `bounding_2_box` get rejected by the provider even on schemas
    that never used $ref)."""
    from dgml_core.grounded import _expand_refs

    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    assert _expand_refs(schema) == {
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "additionalProperties": False,
    }


def test_expand_refs_forces_additional_properties_false() -> None:
    """Constrained objects get ``additionalProperties: false`` so the
    provider's tool-call validator rejects unknown property names
    (`_page_number`, `bounding_2_box`, etc.). Open-ended objects
    (no `properties`, or with an explicit `additionalProperties`)
    are left alone."""
    from dgml_core.grounded import _expand_refs

    schema = {
        "type": "object",
        "properties": {
            "a": {
                "type": "object",
                "properties": {"x": {"type": "string"}},
            },
            "b": {
                # operator-declared open-ended object — should NOT be tightened.
                "type": "object",
                "additionalProperties": True,
            },
            "c": {
                # No `properties` declared at all — also not tightened.
                "type": "object",
            },
        },
    }
    expanded = _expand_refs(schema)
    assert expanded["additionalProperties"] is False  # top-level constrained
    assert expanded["properties"]["a"]["additionalProperties"] is False
    # Already specified — leave it as the operator wrote it.
    assert expanded["properties"]["b"]["additionalProperties"] is True
    # No properties block → no tightening (open map style).
    assert "additionalProperties" not in expanded["properties"]["c"]


def test_expand_refs_chained_definitions() -> None:
    """A definition that itself references another definition expands
    transitively — chains collapse to a fully inlined tree."""
    from dgml_core.grounded import _expand_refs

    schema = {
        "definitions": {
            "inner": {"type": "string"},
            "outer": {
                "type": "object",
                "properties": {"v": {"$ref": "#/definitions/inner"}},
            },
        },
        "type": "object",
        "properties": {"a": {"$ref": "#/definitions/outer"}},
    }
    expanded = _expand_refs(schema)
    assert expanded["properties"]["a"]["properties"]["v"] == {"type": "string"}


def test_phase1_schema_strips_bbox_and_keeps_evidence_flat() -> None:
    """Phase 1 must not demand bounding boxes, even when the schema has been
    through JSON (no shared ``locations`` object left to alias). Evidence
    items carry only a page_number: they ride on every leaf, so a nested
    locations array there would grow the constrained-decoding state count."""
    schema = json.loads(json.dumps({"definitions": {"extracted_value": EXTRACTED_VALUE}}))
    leaf = _drop_bboxes_from_schema(schema)["definitions"]["extracted_value"]["properties"]
    assert "bounding_box" not in leaf["locations"]["items"]["properties"]
    assert leaf["locations"]["items"]["required"] == ["page_number"]
    item = leaf["evidence"]["items"]
    assert set(item["properties"]) == {"text", "page_number"}


def test_normalize_leaf_provenance_turns_evidence_page_into_locations() -> None:
    from dgml_core.grounded import _normalize_leaf_provenance

    values: dict[str, Any] = {
        "End": {
            "text": "x",
            "method": "calculated",
            "evidence": [{"text": "24 months", "page_number": 2}],
        }
    }
    _normalize_leaf_provenance(values)
    assert values["End"]["evidence"] == [{"text": "24 months", "locations": [{"page_number": 2}]}]


def test_extract_values_phase1_submit_tool_strips_bbox(workspace: Workspace) -> None:
    """Phase 1's ``submit_values`` tool inlines the expanded docset schema
    with ``bounding_box`` stripped from ``extracted_value.locations`` — the
    provider validates only ``page_number`` at the tool-call layer, since
    phase 2 (code) is what attaches the bbox."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    # Seed OCR words containing "hi" so phase 2 matches and we don't
    # have to mock a phase-3 call.
    _seed_page_text(workspace, fid, page=1, words=[{"t": "hi", "l": [10, 20, 30, 40]}])

    store = DocSetStore(workspace)
    ds = store.create(name="Test")
    store.set_schema(ds.id, _TITLE_RNC)
    store.add_file(ds.id, fid)

    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    phase1_values = {"title": {"text": "hi", "locations": [{"page_number": 1}]}}
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {"values": phase1_values}),
    ) as mock_completion:
        extract_values(workspace, ds.id, fid, config=config)

    assert mock_completion.call_count == 1  # phase 2 matched ⇒ no phase 3
    phase1_tools = mock_completion.call_args_list[0].kwargs["tools"]
    submit_tool = next(t for t in phase1_tools if t["function"]["name"] == "submit_values")
    values_param = submit_tool["function"]["parameters"]["properties"]["values"]
    # Schema is expanded and self-contained — no $ref left.
    assert "definitions" not in values_param
    assert "$ref" not in json.dumps(values_param)
    # The leaf is the merged extracted_value shape — every provenance case
    # (printed, printed in part, unprinted) shares one object (no anyOf union).
    leaf = values_param["properties"]["title"]
    assert "inputs" in leaf["properties"]
    assert leaf["properties"]["method"]["enum"] == ["calculated", "inferred", "defaulted"]
    assert "derived_from" not in leaf["properties"] and "computed" not in leaf["properties"]
    assert "value" in leaf["properties"]
    # And crucially: bounding_box is gone from the leaf's locations[].
    location_props = leaf["properties"]["locations"]["items"]["properties"]
    assert "page_number" in location_props
    assert "bounding_box" not in location_props


def test_extract_values_propagates_schema_not_found(workspace: Workspace) -> None:
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    store = DocSetStore(workspace)
    ds = store.create(name="No schema")
    store.add_file(ds.id, fid)

    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch("litellm.completion") as mock_completion:
        with pytest.raises(SchemaNotFound):
            extract_values(workspace, ds.id, fid, config=config)
    # We must not call the LLM if there's nothing to extract against.
    mock_completion.assert_not_called()


# ---------------------------------------------------------------------------
# values the page doesn't print: inputs + method (DGML 0.71)


_COMPUTED_RNC = """\
namespace dg = "http://dgml.io/ns/dg#"
namespace docset = "http://www.dgml.io/ws/Test"

start =
  element dg:chunk {
    (text | title | word_count)*
  }

title =
  element docset:title {
    text
  }

## Prompt: Compute as the number of words in the title
word_count =
  element docset:word_count {
    xsd:integer
  }
"""


def test_extract_values_calculated_field_end_to_end(workspace: Workspace) -> None:
    """A calculated leaf flows through untouched by phases 2/3 (it carries no
    locations to ground), serializes with dg:value, dg:inputs (+ xml:id on the
    input) and dg:method — no dg:origin — and is counted separately in
    extraction_stats.json."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)  # "Hello", "world"
    store = DocSetStore(workspace)
    ds = store.create(name="Test")
    store.set_schema(ds.id, _COMPUTED_RNC)
    store.add_file(ds.id, fid)

    phase1_values = {
        "title": {"text": "Hello world", "locations": [{"page_number": 1}]},
        "word_count": {
            "text": "2",
            "value": "2",
            "inputs": ["title"],
            "method": "calculated",
        },
    }
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {"values": phase1_values}),
    ) as mock_completion:
        result = extract_values(workspace, ds.id, fid, config=config, write_stats=True)

    # One LLM call: phase 2 matched the grounded leaf; the calculated leaf
    # never became an unmatched item, so no phase 3.
    assert mock_completion.call_count == 1
    assert result.values["word_count"] == phase1_values["word_count"]

    xml = workspace.blobs.get_blob(result.xml_key).decode("utf-8")
    assert 'xsi:type="integer" dg:value="2" dg:inputs="#title" dg:method="calculated"' in xml
    assert "computed" not in xml and "dg:href" not in xml
    assert 'xml:id="title"' in xml
    # Round-trip through the persisted XML reproduces the values tree.
    vocab = parse_rnc(DocSetStore(workspace).get_schema(ds.id))
    assert dgml_xml_to_values(xml, vocab=vocab) == result.values

    stats = workspace.docs.get_doc("extraction_stats", f"{ds.id}/{fid}")
    assert stats is not None
    assert stats["matching"] == {
        "total_locations": 1,
        "matched_phase2": 1,
        "matched_phase3": 0,
        "unmatched": 0,
        "unprinted_fields": 1,
        "partly_printed_fields": 0,
        "dropped_inputs": 0,
        "unsupported_values": 0,
        "repaired_inputs": 0,
        "located_pageless": 0,
        "dropped_unboxed_values": 0,
        "dropped_unboxed": [],
        "kept_unboxed_values": 0,
        "kept_unboxed": [],
        "rejected_boxes": 0,
        "snapped_boxes": 0,
        "unnormalized_enum_values": 0,
        "derivations_checked": 0,
        "derivations_mismatched": 0,
        "invariants_checked": 0,
        "invariants_violated": 0,
        "invariant_violations": [],
    }


def test_extract_values_never_writes_a_calculation_the_model_added(workspace: Workspace) -> None:
    """The values tool schema has no ``calculation`` key. One the model
    returns anyway is removed: only a custom extractor supplies
    ``dg:calculation``."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)  # "Hello", "world"
    store = DocSetStore(workspace)
    ds = store.create(name="Test")
    store.set_schema(ds.id, _COMPUTED_RNC)
    store.add_file(ds.id, fid)

    phase1_values = {
        "title": {"text": "Hello world", "locations": [{"page_number": 1}]},
        "word_count": {
            "text": "2",
            "value": "2",
            "inputs": ["title"],
            "method": "calculated",
            "calculation": "count(tokenize($in[1]))",
        },
    }
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {"values": phase1_values}),
    ):
        result = extract_values(workspace, ds.id, fid, config=config)

    assert "calculation" not in result.values["word_count"]
    xml = workspace.blobs.get_blob(result.xml_key).decode("utf-8")
    assert 'dg:inputs="#title" dg:method="calculated"' in xml
    assert "dg:calculation" not in xml


def test_extract_values_counts_dropped_inputs_in_stats(workspace: Workspace) -> None:
    """An unprinted leaf whose inputs reference values that were never
    extracted still lands in the XML, but the unresolvable entries are
    counted in stats so the incomplete provenance is visible. The 0.7 leaf
    keys (computed/derived_from) are still accepted from the model."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    store = DocSetStore(workspace)
    ds = store.create(name="Test")
    store.set_schema(ds.id, _COMPUTED_RNC)
    store.add_file(ds.id, fid)

    phase1_values = {
        "title": {"text": "Hello world", "locations": [{"page_number": 1}]},
        "word_count": {
            "text": "2",
            "value": "2",
            "computed": True,
            # One resolvable ref, two that dangle (never extracted / malformed).
            "derived_from": ["title", "subtitle", "not a [valid path"],
        },
    }
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {"values": phase1_values}),
    ):
        extract_values(workspace, ds.id, fid, config=config, write_stats=True)

    stats = workspace.docs.get_doc("extraction_stats", f"{ds.id}/{fid}")
    assert stats is not None
    assert stats["matching"]["unprinted_fields"] == 1
    assert stats["matching"]["dropped_inputs"] == 2


def test_extract_values_grounds_evidence_into_chunks(workspace: Workspace) -> None:
    """Evidence (printed text no schema field extracts) is grounded by phase 2
    like any leaf and lands as a dg:chunk the value names in dg:inputs."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)  # "Hello", "world"
    store = DocSetStore(workspace)
    ds = store.create(name="Test")
    store.set_schema(ds.id, _COMPUTED_RNC)
    store.add_file(ds.id, fid)

    phase1_values = {
        "word_count": {
            "text": "2",
            "value": "2",
            "method": "calculated",
            "evidence": [{"text": "Hello world", "page_number": 1}],
        },
    }
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {"values": phase1_values}),
    ) as mock_completion:
        result = extract_values(workspace, ds.id, fid, config=config, write_stats=True)

    assert mock_completion.call_count == 1  # phase 2 boxed the evidence
    xml = workspace.blobs.get_blob(result.xml_key).decode("utf-8")
    assert '<dg:chunk xml:id="word_count--in-0" dg:origin="1 ' in xml
    assert ">Hello world</dg:chunk>" in xml
    assert 'dg:inputs="#word_count--in-0" dg:method="calculated"' in xml
    stats = workspace.docs.get_doc("extraction_stats", f"{ds.id}/{fid}")
    assert stats is not None
    assert stats["matching"]["unprinted_fields"] == 1
    assert stats["matching"]["dropped_inputs"] == 0
    assert stats["matching"]["matched_phase2"] == 1


def test_extract_values_never_writes_an_evidence_type_or_value_the_model_added(
    workspace: Workspace,
) -> None:
    """The values tool schema gives an evidence item ``text`` and
    ``page_number`` only. A ``type`` or ``value`` the model returns anyway is
    removed: only a custom extractor supplies a chunk's ``xsi:type`` and
    ``dg:value``, and dgml would write them unchecked."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)  # "Hello", "world"
    store = DocSetStore(workspace)
    ds = store.create(name="Test")
    store.set_schema(ds.id, _COMPUTED_RNC)
    store.add_file(ds.id, fid)

    phase1_values = {
        "word_count": {
            "text": "2",
            "value": "2",
            "method": "calculated",
            "evidence": [
                {"text": "Hello world", "page_number": 1, "type": "duration", "value": "P24M"}
            ],
        },
    }
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {"values": phase1_values}),
    ):
        result = extract_values(workspace, ds.id, fid, config=config)

    (item,) = result.values["word_count"]["evidence"]
    assert set(item) == {"text", "locations"}
    xml = workspace.blobs.get_blob(result.xml_key).decode("utf-8")
    chunk = next(line for line in xml.splitlines() if "<dg:chunk xml:id=" in line)
    assert ">Hello world</dg:chunk>" in chunk
    assert "xsi:type" not in chunk and "dg:value" not in chunk


def test_normalize_leaf_provenance_keeps_only_groundable_evidence() -> None:
    from dgml_core.grounded import _normalize_leaf_provenance

    values: dict[str, Any] = {
        "End": {
            "text": "2028-01-14",
            "evidence": [
                {"text": "a term of 24 months", "locations": [{"page_number": 1}]},
                {"text": "", "locations": [{"page_number": 1}]},  # nothing to match
                {"text": "no page", "locations": []},  # nowhere to ground it
                "not an object",
            ],
        },
        # defaulted forbids evidence as it forbids inputs
        "Grace": {
            "text": "0",
            "method": "defaulted",
            "evidence": [{"text": "x", "locations": [{"page_number": 1}]}],
        },
    }
    _normalize_leaf_provenance(values)
    assert values["End"] == {
        "text": "2028-01-14",
        "evidence": [{"text": "a term of 24 months", "locations": [{"page_number": 1}]}],
        "method": "inferred",
    }
    assert values["Grace"] == {"text": "0", "method": "defaulted"}


def test_normalize_leaf_provenance_keeps_an_evidence_items_type_and_value() -> None:
    """They become the chunk's ``xsi:type`` and ``dg:value``, which a
    ``dg:calculation`` reads in place of its text. Only strings are kept."""
    from dgml_core.grounded import _normalize_leaf_provenance

    page = [{"page_number": 1}]
    values: dict[str, Any] = {
        "Total": {
            "text": "128.92",
            "method": "calculated",
            "evidence": [
                {"text": "$118.92", "locations": page, "value": "118.92", "type": "decimal"},
                {"text": "10.00", "locations": page, "value": 10, "type": None, "note": "x"},
            ],
        }
    }
    _normalize_leaf_provenance(values)
    assert values["Total"]["evidence"] == [
        {"text": "$118.92", "locations": page, "value": "118.92", "type": "decimal"},
        {"text": "10.00", "locations": page},
    ]


def test_normalize_leaf_provenance_flat_page_survives_empty_locations() -> None:
    from dgml_core.grounded import _normalize_leaf_provenance

    values: dict[str, Any] = {
        "End": {
            "text": "2028-01-14",
            "method": "calculated",
            "evidence": [{"text": "a term of 24 months", "page_number": 2, "locations": []}],
        },
    }
    assert _normalize_leaf_provenance(values) == 0
    assert values["End"]["evidence"] == [
        {"text": "a term of 24 months", "locations": [{"page_number": 2}]}
    ]


def test_normalize_leaf_provenance_wraps_a_lone_input_path() -> None:
    from dgml_core.grounded import _normalize_leaf_provenance

    values: dict[str, Any] = {
        "Currency": {"text": "CAD", "method": "inferred", "inputs": "PremisesAddress"},
    }
    assert _normalize_leaf_provenance(values) == 0
    assert values["Currency"] == {
        "text": "CAD",
        "method": "inferred",
        "inputs": ["PremisesAddress"],
    }


def test_extract_values_repairs_a_miscounted_input(workspace: Workspace) -> None:
    """The slip: the model names the right value at the wrong index.
    Its cited text points at the one entry that matches, so the input is
    re-pointed there before serialization and counted as repaired."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(
        workspace,
        fid,
        page=1,
        words=[
            {"t": "12.75", "l": [100, 100, 160, 120]},
            {"t": "58.20", "l": [100, 200, 160, 220]},
        ],
    )
    store = DocSetStore(workspace)
    ds = store.create(name="Test")
    store.set_schema(ds.id, _CHARGES_RNC)
    store.add_file(ds.id, fid)

    phase1_values = {
        "Bill": {
            "Items": [
                {"Amount": {"text": "12.75", "locations": [{"page_number": 1}]}},
                {"Amount": {"text": "58.20", "locations": [{"page_number": 1}]}},
            ],
            "Tax": {
                "text": "58.20",
                "value": "58.20",
                "method": "calculated",
                "inputs": ["Bill.Items[0].Amount=58.20"],  # right text, wrong index
            },
        }
    }
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {"values": phase1_values}),
    ):
        result = extract_values(workspace, ds.id, fid, config=config, write_stats=True)

    xml = workspace.blobs.get_blob(result.xml_key).decode("utf-8")
    assert 'dg:inputs="#bill-items-1-amount" dg:method="calculated"' in xml
    assert result.values["Bill"]["Tax"]["inputs"] == ["Bill.Items[1].Amount"]
    stats = workspace.docs.get_doc("extraction_stats", f"{ds.id}/{fid}")
    assert stats is not None
    assert stats["matching"]["repaired_inputs"] == 1
    assert stats["matching"]["dropped_inputs"] == 0
    assert stats["matching"]["derivations_mismatched"] == 0


_CHARGES_RNC = """\
namespace docset = "http://www.dgml.io/ws/Test"

Bill =
  element docset:Bill {
    (text | Items | Tax)*
  }

Items =
  element docset:Items {
    Item*
  }

Item =
  element docset:Item {
    (text | Amount)*
  }

Amount =
  element docset:Amount {
    xsd:decimal
  }

## Prompt: Compute as the sum of the tax line amounts
Tax =
  element docset:Tax {
    xsd:decimal
  }
"""


# ── Merged-leaf provenance normalization & enum tool-schema specialization ───


def test_normalize_leaf_provenance_boxes_plus_inputs_is_partly_printed() -> None:
    """Locations and inputs together are a value printed in part: both are
    kept, and the method goes — a boxed value never carries one."""
    from dgml_core.grounded import _normalize_leaf_provenance

    values = {
        "Start": {
            "text": "3/1",
            "value": "2026-03-01",
            "inputs": ["CommencementDate"],
            "method": "inferred",
            "locations": [{"page_number": 1}],
        },
        # The 0.7 keys read the same way.
        "Title": {
            "text": "hi",
            "computed": True,
            "derived_from": ["Other"],
            "locations": [{"page_number": 1}],
        },
    }
    _normalize_leaf_provenance(values)
    assert values["Start"] == {
        "text": "3/1",
        "value": "2026-03-01",
        "inputs": ["CommencementDate"],
        "locations": [{"page_number": 1}],
    }
    assert values["Title"] == {
        "text": "hi",
        "inputs": ["Other"],
        "locations": [{"page_number": 1}],
    }


def test_normalize_leaf_provenance_unprinted_drops_empty_locations() -> None:
    """No usable location: the locations key goes, and inputs with no method
    read as inferred (the safe reading)."""
    from dgml_core.grounded import _normalize_leaf_provenance

    values = {
        "Total": {"text": "$5", "value": "5", "derived_from": ["Items[0].Amount"], "locations": []}
    }
    _normalize_leaf_provenance(values)
    assert values["Total"] == {
        "text": "$5",
        "value": "5",
        "inputs": ["Items[0].Amount"],
        "method": "inferred",
    }


def test_normalize_leaf_provenance_enforces_method_rules() -> None:
    from dgml_core.grounded import _normalize_leaf_provenance

    values: dict[str, Any] = {
        # defaulted forbids inputs
        "Grace": {"text": "0", "method": "defaulted", "inputs": ["Notes"]},
        # calculated requires inputs: without them the claim is unsupported
        "Months": {"text": "12", "method": "calculated", "inputs": []},
        # an unknown method is dropped
        "Region": {"text": "EMEA", "method": "guessed", "inputs": ["Hq"]},
        "Kept": {"text": "12", "method": "calculated", "inputs": ["Start", "End"]},
    }
    assert _normalize_leaf_provenance(values) == 1  # Months: a claim naming nothing
    assert values["Grace"] == {"text": "0", "method": "defaulted"}
    assert values["Months"] == {"text": "12"}
    assert values["Region"] == {"text": "EMEA", "inputs": ["Hq"], "method": "inferred"}
    assert values["Kept"] == {"text": "12", "method": "calculated", "inputs": ["Start", "End"]}


def test_normalize_leaf_provenance_filters_and_defaults() -> None:
    from dgml_core.grounded import _normalize_leaf_provenance

    values: dict[str, Any] = {
        "A": {"text": "x", "value": "", "locations": [{"page_number": 1}]},  # empty value dropped
        "B": {"text": "y", "computed": True, "derived_from": ["ok", 7]},  # non-str ref filtered
        "C": {"text": "z", "locations": []},  # unusable locations removed
        "Nested": [{"D": {"text": "w", "locations": [{"page_number": 2}]}}],
    }
    _normalize_leaf_provenance(values)
    assert values["A"] == {"text": "x", "locations": [{"page_number": 1}]}
    assert values["B"] == {"text": "y", "inputs": ["ok"], "method": "inferred"}
    assert values["C"] == {"text": "z"}
    assert values["Nested"][0]["D"]["locations"] == [{"page_number": 2}]


def test_normalize_leaf_provenance_empty_inputs_keep_legacy_refs() -> None:
    """A model mixing shapes (``inputs: []`` or ``null`` beside 0.7
    ``derived_from``) keeps the legacy paths rather than losing them."""
    from dgml_core.grounded import _normalize_leaf_provenance

    values: dict[str, Any] = {
        "A": {"text": "x", "inputs": [], "derived_from": ["B"], "computed": True},
        "C": {"text": "y", "inputs": None, "derived_from": ["B"]},
    }
    assert _normalize_leaf_provenance(values) == 0
    assert values["A"] == {"text": "x", "inputs": ["B"], "method": "inferred"}
    assert values["C"] == {"text": "y", "inputs": ["B"], "method": "inferred"}


def test_expand_refs_specializes_value_enum_and_carries_annotations() -> None:
    from dgml_core.extraction_schema import rnc_to_json_schema
    from dgml_core.grounded import _expand_refs

    rnc = (
        'namespace docset = "http://dgml.io/x/y"\n\n'
        "## Commodity being billed\n"
        "## Prompt: Classify by the service section heading\n"
        "MeterType =\n"
        "  element docset:MeterType {\n"
        '    ( "electric" | "water" )\n  }\n'
    )
    expanded = _expand_refs(rnc_to_json_schema(rnc))
    leaf = expanded["properties"]["MeterType"]
    # The enum lands on the leaf's `value` so providers constrain-decode it.
    assert leaf["properties"]["value"]["enum"] == ["electric", "water"]
    # Annotation sidecars survive expansion (guidance reaches the tool schema).
    assert leaf["prompt"] == "Classify by the service section heading"
    assert "value_enum" not in leaf
    # And the object is still tightened.
    assert leaf["additionalProperties"] is False


def test_extract_values_injects_docset_guidance(workspace: Workspace) -> None:
    """When the docset has extraction-guidance.md set, its text is appended to
    the phase-1 user prompt (after the schema, before the PDF block)."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1, words=[{"t": "hi", "l": [10, 20, 30, 40]}])

    store = DocSetStore(workspace)
    ds = store.create(name="Test")
    store.set_schema(ds.id, _TITLE_RNC)
    store.set_guidance(ds.id, "Classify charges by behavior, not by name.")
    store.add_file(ds.id, fid)

    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    phase1_values = {"title": {"text": "hi", "locations": [{"page_number": 1}]}}
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {"values": phase1_values}),
    ) as mock_completion:
        extract_values(workspace, ds.id, fid, config=config)

    messages = mock_completion.call_args_list[0].kwargs["messages"]
    user_text = messages[1]["content"][0]["text"]
    assert "DOCSET GUIDANCE" in user_text
    assert "Classify charges by behavior, not by name." in user_text
    # Guidance follows the schema (stable prefix for prompt caching).
    assert user_text.index("SCHEMA:") < user_text.index("DOCSET GUIDANCE")
    # And not set → not present.
    store.clear_guidance(ds.id)
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {"values": phase1_values}),
    ) as mock_completion:
        extract_values(workspace, ds.id, fid, config=config)
    user_text = mock_completion.call_args_list[0].kwargs["messages"][1]["content"][0]["text"]
    assert "DOCSET GUIDANCE" not in user_text


# ── Tier-3 robustness: annotation stripping, permissive fallback, truncation ─


def test_strip_annotations_drops_prose_keeps_enum() -> None:
    from dgml_core.extraction_schema import rnc_to_json_schema
    from dgml_core.grounded import _expand_refs, _strip_annotations

    rnc = (
        'namespace docset = "http://dgml.io/x/y"\n\n'
        "## Commodity being billed\n"
        "## Example: Electric Service\n"
        "## Prompt: Classify by the service section heading\n"
        "MeterType =\n"
        "  element docset:MeterType {\n"
        '    ( "electric" | "water" )\n  }\n'
    )
    stripped = _strip_annotations(_expand_refs(rnc_to_json_schema(rnc)))
    leaf = stripped["properties"]["MeterType"]
    assert "prompt" not in leaf and "example" not in leaf and "description" not in leaf
    assert "description" not in leaf["properties"]["text"]
    # Structure and the load-bearing enum survive.
    assert leaf["properties"]["value"]["enum"] == ["electric", "water"]
    assert leaf["additionalProperties"] is False
    assert "required" in leaf


def test_prune_to_vocabulary_drops_unknown_keys() -> None:
    from dgml_core.extraction_schema import parse_rnc
    from dgml_core.grounded import _prune_to_vocabulary

    rnc = (
        'namespace docset = "http://dgml.io/x/y"\n\n'
        "Bill =\n"
        "  element docset:Bill {\n"
        "    (text | Total | Items)*\n  }\n\n"
        "Total =\n"
        "  element docset:Total {\n"
        "    xsd:decimal\n  }\n\n"
        "Items =\n"
        "  element docset:Items {\n"
        "    Item*\n  }\n\n"
        "Item =\n"
        "  element docset:Item {\n"
        "    (text | Name)*\n  }\n\n"
        "Name =\n"
        "  element docset:Name {\n"
        "    text\n  }\n"
    )
    vocab = parse_rnc(rnc)
    values = {
        "Bill": {
            "Total": {"text": "$5", "locations": [{"page_number": 1}]},
            "Fabricated": {"text": "x"},  # not in the vocabulary
            "Items": [
                {"Name": {"text": "a", "locations": [{"page_number": 1}]}, "Extra": 1},
                "not-a-dict",  # wrong shape
            ],
        },
        "Unknown": {"text": "y"},
    }
    pruned = _prune_to_vocabulary(values, vocab)
    assert pruned == {
        "Bill": {
            "Total": {"text": "$5", "locations": [{"page_number": 1}]},
            "Items": [{"Name": {"text": "a", "locations": [{"page_number": 1}]}}],
        }
    }


def test_extract_values_permissive_fallback_on_too_many_states(workspace: Workspace) -> None:
    """A Gemini 'too many states for serving' rejection retries phase 1 once
    with the permissive parameter (the values tree as JSON text), decodes
    and prunes the result against the vocabulary, and records the mode in
    extraction_stats.json."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1, words=[{"t": "hi", "l": [10, 20, 30, 40]}])

    store = DocSetStore(workspace)
    ds = store.create(name="Test")
    store.set_schema(ds.id, _TITLE_RNC)
    store.add_file(ds.id, fid)

    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    phase1_values = {
        "title": {"text": "hi", "locations": [{"page_number": 1}]},
        "bogus_key": {"text": "fabricated"},
    }
    with patch(
        "litellm.completion",
        side_effect=[
            Exception("BadRequestError: The specified schema produces too many states for serving"),
            _tool_call_response("submit_values", {"values": json.dumps(phase1_values)}),
        ],
    ) as mock_completion:
        result = extract_values(workspace, ds.id, fid, config=config, write_stats=True)

    assert mock_completion.call_count == 2
    # Retry used the permissive values parameter: JSON text, no inlined schema.
    retry_tools = mock_completion.call_args_list[1].kwargs["tools"]
    submit_tool = next(t for t in retry_tools if t["function"]["name"] == "submit_values")
    values_param = submit_tool["function"]["parameters"]["properties"]["values"]
    assert values_param["type"] == "string"
    assert "properties" not in values_param
    # ...and its user prompt carries the permissive block (values as JSON
    # text, absent roots null, never `{}`) as its own block after the schema,
    # which the first attempt did not have.
    first_user = mock_completion.call_args_list[0].kwargs["messages"][1]["content"]
    retry_user = mock_completion.call_args_list[1].kwargs["messages"][1]["content"]
    assert first_user[0] == retry_user[0]  # the cached schema block is untouched
    assert not any("SUBMISSION FORMAT" in b.get("text", "") for b in first_user)
    assert "SUBMISSION FORMAT" in retry_user[1]["text"]
    assert "``null``" in retry_user[1]["text"]
    # Fabricated key pruned code-side.
    assert "bogus_key" not in result.values
    assert result.values["title"]["text"] == "hi"

    stats = workspace.docs.get_doc("extraction_stats", f"{ds.id}/{fid}")
    assert stats is not None
    assert stats["phase1_tool_schema"] == "permissive"


def test_extract_values_other_provider_errors_do_not_fall_back(workspace: Workspace) -> None:
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    store = DocSetStore(workspace)
    ds = store.create(name="Test")
    store.set_schema(ds.id, _TITLE_RNC)
    store.add_file(ds.id, fid)

    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        side_effect=Exception("BadRequestError: something unrelated"),
    ) as mock_completion:
        with pytest.raises(ValuesExtractionFailed, match="something unrelated"):
            extract_values(workspace, ds.id, fid, config=config)
    assert mock_completion.call_count == 1


def test_extract_values_truncated_output_reports_length(workspace: Workspace) -> None:
    """finish_reason == 'length' surfaces as an explicit truncation error, not
    an opaque malformed-JSON one."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    store = DocSetStore(workspace)
    ds = store.create(name="Test")
    store.set_schema(ds.id, _TITLE_RNC)
    store.add_file(ds.id, fid)

    call = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name="submit_values", arguments='{"values": {"tr'),
    )
    msg = SimpleNamespace(content=None, tool_calls=[call])
    truncated = _StreamableResponse(choices=[SimpleNamespace(message=msg, finish_reason="length")])

    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch("litellm.completion", return_value=truncated):
        with pytest.raises(ValuesExtractionFailed, match="truncated"):
            extract_values(workspace, ds.id, fid, config=config)


def test_pdf_cached_only_in_chunked_mode(workspace: Workspace) -> None:
    """The per-file PDF earns a cache breakpoint only where a read can happen.

    Chunked mode is several turns over one unchanged prefix, so turns after the
    first read the document back. On the ordinary single-turn path a breakpoint
    could only ever pay the write premium, so the document stays untagged and
    the only markers are the transport's system message and the cross-file
    schema block.
    """
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1, words=[{"t": "hi", "l": [10, 20, 30, 40]}])
    store = DocSetStore(workspace)
    ds = store.create(name="Test")
    store.set_schema(ds.id, _TITLE_RNC)
    store.add_file(ds.id, fid)

    values = {"title": {"text": "hi", "locations": [{"page_number": 1}]}}
    config = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL, values_model="anthropic/claude-sonnet-5"
    )

    def pdf_cached(call: Any) -> bool:
        blocks = call.kwargs["messages"][1]["content"]
        pdf = next(b for b in blocks if b.get("type") == "file")
        return "cache_control" in pdf

    # Single shot: schema block + system only.
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {"values": values}),
    ) as m:
        extract_values(workspace, ds.id, fid, config=config)
    assert pdf_cached(m.call_args_list[0]) is False
    assert _cache_control_paths(m.call_args_list[0].kwargs["messages"]) == [
        "[0].content[0]",
        "[1].content[0]",
    ]

    # After a truncation, the chunked retry tags the document too.
    with patch(
        "litellm.completion",
        side_effect=[
            _truncated_response(),
            _tool_call_response("submit_values", {"values": values}),
        ],
    ) as m:
        extract_values(workspace, ds.id, fid, config=config)
    assert pdf_cached(m.call_args_list[0]) is False
    assert pdf_cached(m.call_args_list[1]) is True


def test_merge_values_semantics() -> None:
    from dgml_core.grounded import _merge_values

    base = {
        "Title": {"text": "old", "locations": [{"page_number": 1}]},
        "Items": [{"A": {"text": "1"}}],
        "Group": {"X": {"text": "x"}},
    }
    extra = {
        "Title": {"text": "new", "locations": [{"page_number": 2}]},  # leaf replaces
        "Items": [{"A": {"text": "2"}}],  # lists concatenate
        "Group": {"Y": {"text": "y"}},  # non-leaf dicts merge
    }
    merged = _merge_values(base, extra)
    assert merged["Title"]["text"] == "new"
    assert [e["A"]["text"] for e in merged["Items"]] == ["1", "2"]
    assert set(merged["Group"]) == {"X", "Y"}


def test_apply_append_entries_paths_and_errors() -> None:
    from dgml_core.grounded import _apply_append_entries

    assert "error" in _apply_append_entries(None, {"path": "Items", "entries": []})
    acc = {"values": {"Items": [{"A": {"text": "1"}}], "Scalar": {"text": "s"}}}
    assert "error" in _apply_append_entries(acc, {"entries": []})  # no path
    assert "error" in _apply_append_entries(acc, {"path": "Items"})  # no entries
    assert "error" in _apply_append_entries(acc, {"path": "Nope", "entries": []})
    assert "error" in _apply_append_entries(acc, {"path": "Scalar", "entries": []})
    ok = _apply_append_entries(acc, {"path": "Items", "entries": [{"A": {"text": "2"}}]})
    assert ok == {"recorded": 1, "total_entries": 2}
    assert len(acc["values"]["Items"]) == 2


_CHUNK_RNC = """\
namespace docset = "http://dgml.io/x/chunky"

Bill =
  element docset:Bill {
    (text | Total | Items)*
  }

Total =
  element docset:Total {
    xsd:decimal
  }

Items =
  element docset:Items {
    Item*
  }

Item =
  element docset:Item {
    (text | Name)*
  }

Name =
  element docset:Name {
    text
  }
"""


def test_extract_values_chunked_submission_merges_and_prunes(workspace: Workspace) -> None:
    """submit_values(done=false) + append_entries(...) + append_entries(done=true)
    merge into one values tree; fabricated keys in appended entries are pruned
    (appends bypass provider-side validation); stats record the chunk calls."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(
        workspace,
        fid,
        page=1,
        words=[
            {"t": "a", "l": [10, 20, 30, 40]},
            {"t": "b", "l": [50, 20, 70, 40]},
            {"t": "$3", "l": [90, 20, 120, 40]},
        ],
    )
    store = DocSetStore(workspace)
    ds = store.create(name="Chunky")
    store.set_schema(ds.id, _CHUNK_RNC)
    store.add_file(ds.id, fid)

    first = {
        "Bill": {
            "Total": {"text": "$3", "value": "3", "locations": [{"page_number": 1}]},
            "Items": [{"Name": {"text": "a", "locations": [{"page_number": 1}]}}],
        }
    }
    responses = [
        # Chunked mode is reachable only after a truncated attempt — that is
        # what puts append_entries on the tool list in the first place.
        _truncated_response(),
        _tool_call_response("submit_values", {"values": first, "done": False}, call_id="c1"),
        _tool_call_response(
            "append_entries",
            {
                "path": "Bill.Items",
                "entries": [
                    {
                        "Name": {"text": "b", "locations": [{"page_number": 1}]},
                        "Bogus": {"text": "x"},
                    }
                ],
            },
            call_id="c2",
        ),
        _tool_call_response(
            "append_entries", {"path": "Bill.Items", "entries": [], "done": True}, call_id="c3"
        ),
    ]
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch("litellm.completion", side_effect=responses) as mock_completion:
        result = extract_values(workspace, ds.id, fid, config=config, write_stats=True)

    assert mock_completion.call_count == 4  # truncated attempt + 3 chunked calls
    items = result.values["Bill"]["Items"]
    assert [e["Name"]["text"] for e in items] == ["a", "b"]
    assert "Bogus" not in items[1]  # pruned — appends bypass API-layer validation
    # Non-terminal calls were acknowledged with tool results.
    final_messages = mock_completion.call_args_list[3].kwargs["messages"]
    tool_msgs = [m for m in final_messages if m.get("role") == "tool"]
    assert len(tool_msgs) == 2
    assert "recorded" in tool_msgs[0]["content"]

    stats = workspace.docs.get_doc("extraction_stats", f"{ds.id}/{fid}")
    assert stats is not None
    assert stats["phases"]["phase1"]["chunk_calls"] == 3
    assert stats["phases"]["phase1"]["truncated_retries"] == 1


def test_extract_values_append_error_lets_model_correct(workspace: Workspace) -> None:
    """A bad append path is answered with an error tool result (not a run
    failure); the model corrects and completes."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1, words=[{"t": "a", "l": [10, 20, 30, 40]}])
    store = DocSetStore(workspace)
    ds = store.create(name="Chunky")
    store.set_schema(ds.id, _CHUNK_RNC)
    store.add_file(ds.id, fid)

    first = {"Bill": {"Items": [{"Name": {"text": "a", "locations": [{"page_number": 1}]}}]}}
    responses = [
        _truncated_response(),  # enables chunked mode
        _tool_call_response("submit_values", {"values": first, "done": False}, call_id="c1"),
        _tool_call_response(
            "append_entries", {"path": "Wrong.Path", "entries": [], "done": True}, call_id="c2"
        ),
        _tool_call_response(
            "append_entries", {"path": "Bill.Items", "entries": [], "done": True}, call_id="c3"
        ),
    ]
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch("litellm.completion", side_effect=responses) as mock_completion:
        result = extract_values(workspace, ds.id, fid, config=config)
    assert mock_completion.call_count == 4
    # The bad-path call got an error tool result and did NOT end the run.
    final_messages = mock_completion.call_args_list[3].kwargs["messages"]
    errs = [m for m in final_messages if m.get("role") == "tool" and "error" in m["content"]]
    assert len(errs) == 1
    assert result.values["Bill"]["Items"][0]["Name"]["text"] == "a"


def test_extract_values_truncation_retries_with_chunk_directive(workspace: Workspace) -> None:
    """First attempt truncates (finish_reason='length'); the retry carries the
    mandatory chunking directive and succeeds chunked."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1, words=[{"t": "a", "l": [10, 20, 30, 40]}])
    store = DocSetStore(workspace)
    ds = store.create(name="Chunky")
    store.set_schema(ds.id, _CHUNK_RNC)
    store.add_file(ds.id, fid)

    call = SimpleNamespace(
        id="t1", function=SimpleNamespace(name="submit_values", arguments='{"values": {"Bi')
    )
    truncated = _StreamableResponse(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=None, tool_calls=[call]), finish_reason="length"
            )
        ]
    )
    first = {"Bill": {"Items": [{"Name": {"text": "a", "locations": [{"page_number": 1}]}}]}}
    responses = [
        truncated,
        _tool_call_response("submit_values", {"values": first, "done": False}, call_id="c1"),
        _tool_call_response(
            "append_entries", {"path": "Bill.Items", "entries": [], "done": True}, call_id="c2"
        ),
    ]
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch("litellm.completion", side_effect=responses) as mock_completion:
        result = extract_values(workspace, ds.id, fid, config=config, write_stats=True)

    assert mock_completion.call_count == 3

    # First attempt: no directive. Retry: directive present in the user text.
    def user_text(call: Any) -> str:
        blocks = call.kwargs["messages"][1]["content"]
        return "\n".join(b["text"] for b in blocks if b.get("type") == "text")

    assert "MANDATORY CHUNKED SUBMISSION" not in user_text(mock_completion.call_args_list[0])
    assert "MANDATORY CHUNKED SUBMISSION" in user_text(mock_completion.call_args_list[1])
    # The directive rides its own block so the cached schema block is unchanged
    # between the two attempts — the retry can still read the entry the first
    # attempt wrote.
    first_blocks = mock_completion.call_args_list[0].kwargs["messages"][1]["content"]
    retry_blocks = mock_completion.call_args_list[1].kwargs["messages"][1]["content"]
    assert first_blocks[0]["text"] == retry_blocks[0]["text"]
    assert result.values["Bill"]["Items"][0]["Name"]["text"] == "a"

    stats = workspace.docs.get_doc("extraction_stats", f"{ds.id}/{fid}")
    assert stats is not None
    assert stats["phases"]["phase1"]["truncated_retries"] == 1
    assert stats["phases"]["phase1"]["chunk_calls"] == 2


def test_chunking_tools_are_offered_only_after_truncation(workspace: Workspace) -> None:
    """The chunked protocol is an escalation, not a standing option: a normal
    run must not be offered append_entries or a `done` flag it has no reason
    to use, and the retry must be offered both."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1, words=[{"t": "hi", "l": [10, 20, 30, 40]}])
    store = DocSetStore(workspace)
    ds = store.create(name="Test")
    store.set_schema(ds.id, _TITLE_RNC)
    store.add_file(ds.id, fid)

    values = {"title": {"text": "hi", "locations": [{"page_number": 1}]}}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)

    def tool_names(call: Any) -> set[str]:
        return {t["function"]["name"] for t in call.kwargs["tools"]}

    def submit_params(call: Any) -> set[str]:
        tools = call.kwargs["tools"]
        submit = next(t for t in tools if t["function"]["name"] == "submit_values")
        return set(submit["function"]["parameters"]["properties"])

    # Ordinary run: single-shot tool set only.
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {"values": values}),
    ) as mock_completion:
        extract_values(workspace, ds.id, fid, config=config)
    call = mock_completion.call_args_list[0]
    # NOTE: get_page_words is never offered — see the dead-dispatch finding in
    # _phase1_attempt_steps; phase 1 currently exposes submit_values alone.
    assert tool_names(call) == {"submit_values"}
    assert submit_params(call) == {"values", "layout"}  # no `done`

    # After a truncation, the retry carries the chunked protocol.
    with patch(
        "litellm.completion",
        side_effect=[
            _truncated_response(),
            _tool_call_response("submit_values", {"values": values}),
        ],
    ) as mock_completion:
        extract_values(workspace, ds.id, fid, config=config)
    first, retry = mock_completion.call_args_list[0], mock_completion.call_args_list[1]
    assert "append_entries" not in tool_names(first)
    assert "append_entries" in tool_names(retry)
    assert "done" in submit_params(retry)


def test_append_entries_rejected_when_chunking_is_off(workspace: Workspace) -> None:
    """Gating the tool is the primary defense; the loop also refuses the call
    outright, so 'appends ran' always implies chunked mode (and therefore
    code-side pruning of the unvalidated batches)."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    store = DocSetStore(workspace)
    ds = store.create(name="Test")
    store.set_schema(ds.id, _TITLE_RNC)
    store.add_file(ds.id, fid)

    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        return_value=_tool_call_response(
            "append_entries", {"path": "title", "entries": [], "done": True}
        ),
    ):
        with pytest.raises(ValuesExtractionFailed, match="unknown tool"):
            extract_values(workspace, ds.id, fid, config=config)


def _cache_control_paths(obj: Any, path: str = "") -> list[str]:
    """Every location a ``cache_control`` key appears at, for assertions."""
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "cache_control":
                found.append(path)
            else:
                found.extend(_cache_control_paths(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(_cache_control_paths(v, f"{path}[{i}]"))
    return found


def test_phase1_caches_by_default(workspace: Workspace) -> None:
    """Phase 1 marks its stable prefix with no configuration required.

    The system prompt and the schema block ahead of the per-file PDF are
    byte-identical for every file in a docset, so each file after the first
    reads that prefix. This is on unconditionally for Anthropic values models —
    the test pins that so a refactor cannot silently drop the marker.
    """
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    values = {"title": {"text": "Hello world", "locations": [{"page_number": 1}]}}
    response = _tool_call_response("submit_values", {"values": values})
    config = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL, values_model="anthropic/claude-sonnet-4-6"
    )
    with patch("litellm.completion", return_value=response) as m:
        extract_values(workspace, ds_id, fid, config=config)
    # System message (tagged by the transport) plus the schema-text block.
    assert _cache_control_paths(m.call_args_list[0].kwargs["messages"]) == [
        "[0].content[0]",
        "[1].content[0]",
    ]


def test_phase1_schema_block_not_cached_off_anthropic(workspace: Workspace) -> None:
    """The phase-1 schema block is Anthropic-gated, like the transport's marker.

    ``cache_control`` is Anthropic-specific. ``call_with_tools`` guards its own
    system-message marker with ``is_anthropic_model``; the schema-text block in
    ``extract_values`` must do the same, or a Gemini values model would get an
    Anthropic-only key injected into its user content.
    """
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    values = {"title": {"text": "Hello world", "locations": [{"page_number": 1}]}}
    response = _tool_call_response("submit_values", {"values": values})

    gemini_cfg = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL, values_model="gemini/gemini-3.1-pro-preview"
    )
    with patch("litellm.completion", return_value=response) as m:
        extract_values(workspace, ds_id, fid, config=gemini_cfg)
    assert _cache_control_paths(m.call_args_list[0].kwargs["messages"]) == []

    anthropic_cfg = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL, values_model="anthropic/claude-sonnet-4-6"
    )
    with patch("litellm.completion", return_value=response) as m:
        extract_values(workspace, ds_id, fid, config=anthropic_cfg)
    # System message (tagged by the transport) plus the schema-text block.
    assert _cache_control_paths(m.call_args_list[0].kwargs["messages"]) == [
        "[0].content[0]",
        "[1].content[0]",
    ]


def test_schema_gen_never_cached(workspace: Workspace) -> None:
    """Schema generation carries no cache marker.

    Its cacheable prefix (tools + a short system prompt) is below the provider's
    minimum cacheable length, so a breakpoint creates no entry — and schema-gen
    runs once per docset, so there is no reuse to capture regardless.
    """
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    response = _tool_call_response("submit_schema", {"fields": _MIN_FIELDS})
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch("litellm.completion", return_value=response) as m:
        generate_schema(workspace, [fid], config=config, docset_name="D")
    assert _cache_control_paths(m.call_args_list[0].kwargs["messages"]) == []
    assert "stream" not in m.call_args_list[0].kwargs
    assert "stream_options" not in m.call_args_list[0].kwargs
    assert m.call_args_list[0].kwargs["timeout"] == 1800


def test_phase3_never_cached(workspace: Workspace) -> None:
    """Phase-3 page calls carry no cache marker.

    ``_submit_locations_tool`` is built from the page's own unmatched ids, so the
    tools+system prefix differs on every call and no read can ever match; the
    calls also run in parallel, and the system prompt alone is under the minimum
    cacheable prefix. A marker could only cost the write premium.
    """
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid, page_count=1)
    _seed_page_text(workspace, fid, page=1, words=[{"t": "Hello", "l": [0, 0, 10, 10]}])
    _seed_page_image(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    # A phase-1 value whose text will not match page_text, forcing phase 3.
    phase1_values = {"title": {"text": "Unmatchable zzzz", "locations": [{"page_number": 1}]}}
    config = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL, values_model="anthropic/claude-sonnet-4-6"
    )
    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1"),
            _tool_call_response(
                "submit_locations",
                {"locations": [{"id": "a", "bounding_boxes": [[1.0, 2.0, 3.0, 4.0]]}]},
                call_id="p3",
            ),
        ],
    ) as m:
        extract_values(workspace, ds_id, fid, config=config)
    assert len(m.call_args_list) >= 2, "phase 3 did not run; test would be vacuous"
    for call in m.call_args_list[1:]:
        assert _cache_control_paths(call.kwargs["messages"]) == []


def test_extract_values_refuses_a_stored_schema_whose_invariant_cannot_resolve(
    workspace: Workspace,
) -> None:
    """A schema stored before the load-time check (written here around
    ``set_schema``, which now refuses it) still reads back, but an extraction
    with it fails before any model call instead of never checking the rule."""
    from dgml_core.errors import SchemaInvalid

    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    bad = _TITLE_RNC.replace("title =\n", "## Invariant: count(Missing)\ntitle =\n", 1)
    assert bad != _TITLE_RNC
    workspace.blobs.put_blob(layout.docset_extraction_schema_key(ds_id), bad.encode("utf-8"))
    assert DocSetStore(workspace).get_schema(ds_id) == bad
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch("litellm.completion") as completion:
        with pytest.raises(SchemaInvalid, match="names no collection"):
            extract_values(workspace, ds_id, fid, config=config)
    assert completion.call_count == 0


# ---------------------------------------------------------------------------
# phase 3 and a page the file does not have (dgml-io/dgml#155)
# ---------------------------------------------------------------------------


_TITLE_SUBTITLE_RNC = """\
namespace dg = "http://dgml.io/ns/dg#"
namespace docset = "http://www.dgml.io/ws/Test"

start =
  element dg:chunk {
    (text | title | subtitle)*
  }

title =
  element docset:title {
    text
  }

subtitle =
  element docset:subtitle {
    text
  }
"""


def _seed_two_leaves_one_missing_page(
    workspace: Workspace, fid: str, *, page_count: int
) -> tuple[str, dict[str, Any]]:
    """A file with ``page_count`` pages, page 1 seeded, a schema with two
    fields, and a phase-1 tree with an unmatchable leaf on page 1 and
    another leaf on page 2."""
    _seed_file(workspace, fid, page_count=page_count)
    _seed_page_text(workspace, fid, page=1)  # "Hello", "world"
    _seed_page_image(workspace, fid, 1)
    store = DocSetStore(workspace)
    ds = store.create(name="Test")
    store.set_schema(ds.id, _TITLE_SUBTITLE_RNC)
    store.add_file(ds.id, fid)
    ds_id = ds.id
    phase1_values = {
        "title": {"text": "Goodnight", "locations": [{"page_number": 1}]},
        "subtitle": {"text": "Farewell", "locations": [{"page_number": 2}]},
    }
    return ds_id, phase1_values


def test_extract_values_phase3_skips_a_page_the_file_does_not_have(
    workspace: Workspace, caplog: pytest.LogCaptureFixture
) -> None:
    """Phase 1 cited page 2 of a one-page file. Phase 3 still runs for page
    1 (and patches its leaf), makes no call for page 2, keeps the whole
    tree with that leaf unmatched, and counts the page in the stats."""
    fid = "f1aaaaaaaaaa"
    ds_id, phase1_values = _seed_two_leaves_one_missing_page(workspace, fid, page_count=1)
    phase3_args = {"locations": [{"id": "a", "bounding_boxes": [[10.0, 20.0, 30.0, 40.0]]}]}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    caplog.set_level(logging.INFO, logger="dgml_core")
    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1"),
            _tool_call_response("submit_locations", phase3_args, call_id="p3"),
        ],
    ) as mock_completion:
        result = extract_values(workspace, ds_id, fid, config=config, write_stats=True)

    assert mock_completion.call_count == 2  # phase 1, then phase 3 for page 1 only
    assert result.values["title"]["locations"] == [
        {"page_number": 1, "bounding_box": [10, 20, 30, 40]}
    ]
    # Cited on a page the file doesn't have, so never boxed: dropped.
    assert "subtitle" not in result.values
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None and stats["outcome"] == "ok"
    assert stats["phases"]["phase3"]["page_calls"] == 1
    assert stats["phases"]["phase3"]["pages_out_of_range"] == 1
    assert stats["matching"]["matched_phase3"] == 1
    assert stats["matching"]["unmatched"] == 1
    assert stats["matching"]["dropped_unboxed_values"] == 1
    assert [line for line in _phase_log(caplog) if "phase 3 (locations)" in line][:2] == [
        f"file {fid}: phase 3 (locations) skipping 1 items on 1 pages the file does not "
        "have (it has 1); they stay unmatched",
        f"file {fid}: phase 3 (locations) starting: 1 items on 1 pages",
    ]


def test_extract_values_keeps_a_value_with_no_box_when_configured(workspace: Workspace) -> None:
    """The same unboxable leaf, with ``keep_unboxed_values``: it is written
    without dg:origin, not dropped, and the stats list it as kept.

    Intended: "Farewell" cites page 2 of a one-page file, which phase 3
    skipped, and is written all the same. A kept value is no evidence it was
    found on the page (the docs of ``keep_unboxed_values`` say so)."""
    fid = "f1aaaaaaaaaa"
    ds_id, phase1_values = _seed_two_leaves_one_missing_page(workspace, fid, page_count=1)
    phase3_args = {"locations": [{"id": "a", "bounding_boxes": [[10.0, 20.0, 30.0, 40.0]]}]}
    config = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL,
        values_model=DEFAULT_VALUES_MODEL,
        keep_unboxed_values=True,
    )
    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1"),
            _tool_call_response("submit_locations", phase3_args, call_id="p3"),
        ],
    ):
        result = extract_values(workspace, ds_id, fid, config=config, write_stats=True)

    assert result.values["subtitle"] == {"text": "Farewell", "locations": [{"page_number": 2}]}
    xml = workspace.blobs.get_blob(result.xml_key).decode("utf-8")
    assert "<docset:subtitle>Farewell</docset:subtitle>" in xml
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None and stats["outcome"] == "ok"
    assert stats["matching"]["unmatched"] == 1
    assert stats["matching"]["dropped_unboxed_values"] == 0
    assert stats["matching"]["dropped_unboxed"] == []
    assert stats["matching"]["kept_unboxed_values"] == 1
    assert stats["matching"]["kept_unboxed"] == ["subtitle=Farewell"]


def test_extract_values_phase3_makes_no_call_when_every_page_is_missing(
    workspace: Workspace, caplog: pytest.LogCaptureFixture
) -> None:
    """Every unmatched item is on a page the file lacks, so phase 3 is skipped,
    and the log says so rather than calling it "not needed"."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid, page_count=1)
    _seed_page_text(workspace, fid, page=1)
    _seed_page_image(workspace, fid, 1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    phase1_values = {"title": {"text": "Hello world", "locations": [{"page_number": 3}]}}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    caplog.set_level(logging.INFO, logger="dgml_core")
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {"values": phase1_values}),
    ) as mock_completion:
        result = extract_values(workspace, ds_id, fid, config=config, write_stats=True)

    assert mock_completion.call_count == 1
    # Like any printed value grounding couldn't box, it is dropped rather
    # than written with no dg:origin.
    assert "title" not in result.values
    xml = workspace.blobs.get_blob(result.xml_key).decode("utf-8")
    assert dgml_xml_to_values(xml) == {}
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None and stats["outcome"] == "ok"
    assert stats["phases"]["phase3"]["page_calls"] == 0
    assert stats["phases"]["phase3"]["pages_out_of_range"] == 1
    assert stats["matching"]["unmatched"] == 1
    phase3_log = [line for line in _phase_log(caplog) if "phase 3 (locations)" in line]
    assert phase3_log == [
        f"file {fid}: phase 3 (locations) skipping 1 items on 1 pages the file does not "
        "have (it has 1); they stay unmatched",
    ]


def test_extract_values_phase3_counts_the_dropped_page_even_when_a_page_call_fails(
    workspace: Workspace,
) -> None:
    """The drop happens before any call, so the error stats of a run whose
    in-range page call then fails still carry the count."""
    fid = "f1aaaaaaaaaa"
    ds_id, phase1_values = _seed_two_leaves_one_missing_page(workspace, fid, page_count=1)
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1"),
            Exception("provider down"),
        ],
    ):
        with pytest.raises(ValuesExtractionFailed, match="phase 3 page 1 call failed"):
            extract_values(workspace, ds_id, fid, config=config, write_stats=True)
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None and stats["outcome"] == "error"
    assert stats["phases"]["phase3"]["pages_out_of_range"] == 1


def test_extract_values_phase3_still_calls_a_page_the_file_has(workspace: Workspace) -> None:
    """The negative case of the guard: on a two-page file, page 2 is inside
    the range and gets its phase-3 call as before."""
    fid = "f1aaaaaaaaaa"
    ds_id, phase1_values = _seed_two_leaves_one_missing_page(workspace, fid, page_count=2)
    _seed_page_text(workspace, fid, page=2)
    _seed_page_image(workspace, fid, 2)
    phase3_args = {"locations": [{"id": "a", "bounding_boxes": [[10.0, 20.0, 30.0, 40.0]]}]}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1"),
            _tool_call_response("submit_locations", phase3_args, call_id="p3a"),
            _tool_call_response("submit_locations", phase3_args, call_id="p3b"),
        ],
    ) as mock_completion:
        result = extract_values(workspace, ds_id, fid, config=config, write_stats=True)

    assert mock_completion.call_count == 3
    assert result.values["subtitle"]["locations"] == [
        {"page_number": 2, "bounding_box": [10, 20, 30, 40]}
    ]
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None
    assert stats["phases"]["phase3"]["page_calls"] == 2
    assert stats["phases"]["phase3"]["pages_out_of_range"] == 0
    assert stats["matching"]["unmatched"] == 0


def test_extract_values_phase3_still_calls_a_rendered_page_past_a_stale_page_count(
    workspace: Workspace,
) -> None:
    """A page outside the recorded count that has an image was rendered, so
    the count is stale, not the page: it keeps its phase-3 call."""
    fid = "f1aaaaaaaaaa"
    ds_id, phase1_values = _seed_two_leaves_one_missing_page(workspace, fid, page_count=1)
    _seed_page_text(workspace, fid, page=2)
    _seed_page_image(workspace, fid, 2)
    phase3_args = {"locations": [{"id": "a", "bounding_boxes": [[10.0, 20.0, 30.0, 40.0]]}]}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response("submit_values", {"values": phase1_values}, call_id="p1"),
            _tool_call_response("submit_locations", phase3_args, call_id="p3a"),
            _tool_call_response("submit_locations", phase3_args, call_id="p3b"),
        ],
    ) as mock_completion:
        result = extract_values(workspace, ds_id, fid, config=config, write_stats=True)

    assert mock_completion.call_count == 3
    assert result.values["subtitle"]["locations"] == [
        {"page_number": 2, "bounding_box": [10, 20, 30, 40]}
    ]
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None
    assert stats["phases"]["phase3"]["page_calls"] == 2
    assert stats["phases"]["phase3"]["pages_out_of_range"] == 0


@pytest.mark.parametrize("page_count", [0, -1])
def test_extract_values_phase3_treats_a_non_positive_page_count_as_unknown(
    workspace: Workspace, page_count: int
) -> None:
    """A record whose count is 0 or negative says nothing about the pages,
    so nothing is dropped: a page with no image keeps the loud failure."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid, page_count=1)
    _seed_page_text(workspace, fid, page=1)
    _seed_page_image(workspace, fid, 1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    record = workspace.docs.get_doc("files", fid)
    assert record is not None
    workspace.docs.put_doc("files", fid, {**record, "page_count": page_count})
    phase1_values = {"title": {"text": "Hello world", "locations": [{"page_number": 3}]}}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {"values": phase1_values}),
    ):
        with pytest.raises(ValuesExtractionFailed, match=r"no page image .* page 3"):
            extract_values(workspace, ds_id, fid, config=config, write_stats=True)
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None and stats["outcome"] == "error"
    assert stats["phases"]["phase3"]["pages_out_of_range"] == 0


def test_extract_values_phase3_still_raises_without_a_page_count(workspace: Workspace) -> None:
    """The guard needs the file's page count. A record without one keeps
    today's loud failure for a page that has no image."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid, page_count=1)
    _seed_page_text(workspace, fid, page=1)
    _seed_page_image(workspace, fid, 1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    record = workspace.docs.get_doc("files", fid)
    assert record is not None
    workspace.docs.put_doc("files", fid, {**record, "page_count": None})
    phase1_values = {"title": {"text": "Hello world", "locations": [{"page_number": 3}]}}
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {"values": phase1_values}),
    ):
        with pytest.raises(ValuesExtractionFailed, match="no page image"):
            extract_values(workspace, ds_id, fid, config=config)


def test_extract_values_names_the_conversion_error_when_there_is_no_pdf(
    workspace: Workspace,
) -> None:
    """A legacy .xls is accepted at file add: the record is created, the
    converter's error is recorded against the file, and no PDF exists. The
    extraction error repeats that error instead of the bare 'has no source
    PDF' that used to point at the wrong cause."""
    fid = "f1aaaaaaaaaa"
    record = FileRecord(
        id=fid,
        original_path="/fake/invoice.xls",
        original_filename="invoice.xls",
        sha256="0" * 64,
        added_at="2026-01-01T00:00:00Z",
        page_count=None,
        pdf_converter="xlsx-islands",
    )
    workspace.docs.put_doc("files", fid, record.to_json())
    workspace.blobs.put_blob(layout.file_source_key(fid, "invoice.xls"), b"\xd0\xcf\x11\xe0")
    append_recorded_error(
        workspace,
        fid,
        RecordedError(
            operation="convert_to_pdf",
            message=(
                "could not open workbook invoice.xls: openpyxl does not support the old "
                ".xls file format, please use xlrd to read this file, or convert it to the "
                "more recent .xlsx file format."
            ),
            occurred_at="2026-01-01T00:00:00Z",
            permanent=True,
        ),
    )
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with pytest.raises(ConversionFailed) as info:
        extract_values(workspace, ds_id, fid, config=config)
    message = str(info.value)
    assert message.startswith(f"file '{fid}' has no source PDF: converting it failed: ")
    assert "openpyxl does not support the old .xls file format" in message


@pytest.mark.parametrize(
    "doc",
    [
        pytest.param({"errors": None}, id="wrong-shape"),
        pytest.param(
            {"errors": [{"operation": "convert_to_pdf", "occurred_at": "2026-01-01T00:00:00Z"}]},
            id="missing-message",
        ),
        pytest.param(
            {
                "errors": [
                    {
                        "operation": "convert_to_pdf",
                        "message": None,
                        "occurred_at": "2026-01-01T00:00:00Z",
                    }
                ]
            },
            id="null-message",
        ),
    ],
)
def test_extract_values_keeps_file_not_found_when_the_errors_document_is_malformed(
    workspace: Workspace, doc: dict[str, Any]
) -> None:
    """The recorded-errors lookup is a diagnostic; a malformed document, or a
    conversion record without a usable message, must not turn the missing
    PDF into an internal error or a `CONVERSION_FAILED: ... None`."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid, filename="doc.docx")
    workspace.docs.put_doc(layout.Collection.ERRORS, fid, doc)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with pytest.raises(FileNotFound, match=f"file '{fid}' has no source PDF$"):
        extract_values(workspace, ds_id, fid, config=config)


def test_extract_values_keeps_the_bare_message_without_a_conversion_error(
    workspace: Workspace,
) -> None:
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid, filename="doc.docx")  # a record, a non-PDF source, no PDF
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with pytest.raises(FileNotFound, match=f"file '{fid}' has no source PDF$"):
        extract_values(workspace, ds_id, fid, config=config)


def _recorded(operation: str, message: str, when: str) -> RecordedError:
    return RecordedError(operation=operation, message=message, occurred_at=when, permanent=True)


def test_extract_values_ignores_a_recorded_error_of_another_operation(
    workspace: Workspace,
) -> None:
    """Only a conversion error explains a missing PDF; a page-render error
    recorded on the file does not change the bare message."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid, filename="doc.docx")
    append_recorded_error(
        workspace, fid, _recorded("render_pages", "ghostscript exited 1", "2026-01-01T00:00:00Z")
    )
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with pytest.raises(FileNotFound, match=f"file '{fid}' has no source PDF$"):
        extract_values(workspace, ds_id, fid, config=config)


def test_extract_values_repeats_the_latest_conversion_error(workspace: Workspace) -> None:
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid, filename="doc.docx")
    append_recorded_error(
        workspace, fid, _recorded("convert_to_pdf", "first attempt", "2026-01-01T00:00:00Z")
    )
    append_recorded_error(
        workspace, fid, _recorded("convert_to_pdf", "second attempt", "2026-01-02T00:00:00Z")
    )
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with pytest.raises(ConversionFailed, match=r"converting it failed: second attempt$"):
        extract_values(workspace, ds_id, fid, config=config)


# ---------------------------------------------------------------------------
# submit_values envelope repair (dgml-io/dgml#154, #150)
# ---------------------------------------------------------------------------

_TITLE_LAYOUT = {"title": {"kind": "free_form"}}
_TITLE_VOCAB = parse_rnc(_TITLE_RNC)
# The same schema with its root named after the envelope's own key.
_VALUES_ROOT_RNC = """\
namespace dg = "http://dgml.io/ns/dg#"
namespace docset = "http://www.dgml.io/ws/Test"

start =
  element dg:chunk {
    (text | values)*
  }

values =
  element docset:values {
    text
  }
"""
_VALUES_ROOT_VOCAB = parse_rnc(_VALUES_ROOT_RNC)


def _hello_title() -> dict[str, Any]:
    return {"title": {"text": "Hello world", "locations": [{"page_number": 1}]}}


def _extract_with_submit_args(
    workspace: Workspace, args: dict[str, Any]
) -> tuple[Any, dict[str, Any] | None]:
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch("litellm.completion", return_value=_tool_call_response("submit_values", args)):
        result = extract_values(workspace, ds_id, fid, config=config, write_stats=True)
    return result, workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(
            {"values": {"values": _hello_title(), "layout": _TITLE_LAYOUT}},
            id="envelope-repeated-under-values",
        ),
        pytest.param(
            {"values": {"values": _hello_title()}, "layout": _TITLE_LAYOUT},
            id="values-nested-layout-beside",
        ),
        pytest.param(
            {
                "values": json.dumps({"values": _hello_title()})
                + ', "layout": '
                + json.dumps(_TITLE_LAYOUT)
                + " }"
            },
            id="values-as-json-string-with-trailing-layout",
        ),
    ],
)
def test_extract_values_repairs_a_mis_shaped_submit_values(
    workspace: Workspace, args: dict[str, Any]
) -> None:
    """The three envelope shapes seen from Anthropic models carry a complete
    tree one level down or inside a string. Each is repaired before the tree
    is read: the value is grounded by phase 2 exactly as a well-formed call
    would be, the repair is counted in the stats sidecar, and the layout
    survives wherever the model left it."""
    result, stats = _extract_with_submit_args(workspace, args)
    assert result.values["title"]["text"] == "Hello world"
    assert result.values["title"]["locations"] == [
        {"page_number": 1, "bounding_box": [100, 210, 290, 242]}
    ]
    xml = workspace.blobs.get_blob(result.xml_key).decode("utf-8")
    assert "<dg:extraction>" in xml and "<dg:extraction/>" not in xml
    assert stats is not None
    assert stats["phases"]["phase1"]["envelope_repairs"] == 1
    assert stats["phase1_layout"] == _TITLE_LAYOUT


@pytest.mark.parametrize(
    "args",
    [
        pytest.param({"values": {"values": {}, "layout": _TITLE_LAYOUT}}, id="nested-empty"),
        pytest.param({"values": json.dumps({"values": {}})}, id="string-empty"),
    ],
)
def test_extract_values_unwraps_an_empty_tree_from_an_envelope(
    workspace: Workspace, args: dict[str, Any]
) -> None:
    """An empty tree fits nothing, so the envelope around it is recognized
    by its keys instead; "nothing found" stays legal inside a mis-shaped call."""
    result, stats = _extract_with_submit_args(workspace, args)
    assert result.values == {}
    assert stats is not None
    assert stats["outcome"] == "ok"
    assert stats["phases"]["phase1"]["envelope_repairs"] == 1


def test_extract_values_keeps_an_all_null_tree_as_a_legal_outcome(workspace: Workspace) -> None:
    """A null root is "not extracted" to the serializer, the same as an
    absent one; it is not a tree that fits nothing."""
    result, stats = _extract_with_submit_args(workspace, {"values": {"title": None}})
    assert result.values == {"title": None}
    assert stats is not None
    assert stats["outcome"] == "ok"


def test_extract_values_does_not_continue_a_single_shot_call_over_a_stray_done(
    workspace: Workspace,
) -> None:
    """``done`` belongs to the chunked protocol; a ``done: false`` the model
    left inside a nested envelope must not buy it a second turn."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    args = {"values": {"values": _hello_title(), "done": False}}
    with patch(
        "litellm.completion", return_value=_tool_call_response("submit_values", args)
    ) as completion:
        result = extract_values(workspace, ds_id, fid, config=config)
    assert result.values["title"]["text"] == "Hello world"
    assert completion.call_count == 1


def test_extract_values_records_a_repair_even_when_the_run_fails_later(
    workspace: Workspace,
) -> None:
    """The count lives in a counter the caller owns, so the error stats of a
    run that fails after phase 1 still show the repair."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid, page_count=2)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    # A leaf on page 2, which has no image: phase 3 fails after the repair.
    tree = {"title": {"text": "Goodnight", "locations": [{"page_number": 2}]}}
    with patch(
        "litellm.completion",
        return_value=_tool_call_response("submit_values", {"values": {"values": tree}}),
    ):
        with pytest.raises(ValuesExtractionFailed, match="no page image"):
            extract_values(workspace, ds_id, fid, config=config, write_stats=True)
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None
    assert stats["outcome"] == "error"
    assert stats["phases"]["phase1"]["envelope_repairs"] == 1


def test_phase1_attempt_keeps_the_repair_count_when_a_later_turn_fails(
    workspace: Workspace,
) -> None:
    """The counter the caller owns survives a loop that fails after the
    repair: a chunked first batch arrives in a nested envelope (repaired,
    ``done: false`` carried), and the next turn is an unknown tool."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    counters = {"envelope_repairs": 0}
    first = _tool_call_response(
        "submit_values", {"values": {"values": _hello_title(), "done": False}}, call_id="p1"
    )
    second = _tool_call_response("not_a_tool", {}, call_id="p2")
    with patch("litellm.completion", side_effect=[first, second]):
        with pytest.raises(ValuesExtractionFailed):
            llm.drive(
                _phase1_attempt_steps(
                    workspace=workspace,
                    file_id=fid,
                    messages=[{"role": "user", "content": "extract"}],
                    tools=[],
                    model=DEFAULT_VALUES_MODEL,
                    api_key=None,
                    api_base=None,
                    max_tool_iters=3,
                    totals=_empty_totals(),
                    vocab=_TITLE_VOCAB,
                    counters=counters,
                    chunked=True,
                ),
                _phase1_llm_config(DEFAULT_VALUES_MODEL, None, None, None),
            )
    assert counters["envelope_repairs"] == 1


def test_run_extract_loop_mid_chunk_text_reply_continues_without_forcing(
    workspace: Workspace,
) -> None:
    """A text-only turn after a recorded ``done: false`` submission is told to
    continue with ``append_entries`` and is never forced to ``submit_values``:
    lists merge by concatenation, so a forced full resend would duplicate the
    entries already recorded."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    counters = {"envelope_repairs": 0, "no_tool_call_retries": 0}
    first_entry = {"A": {"text": "1"}}
    second_entry = {"A": {"text": "2"}}
    responses = [
        _tool_call_response(
            "submit_values",
            {"values": {**_hello_title(), "Items": [first_entry]}, "done": False},
            call_id="p1",
        ),
        *[
            _no_tool_call_response("Still working.", "stop")
            for _ in range(_MAX_NO_TOOL_CALL_RETRIES)
        ],
        _tool_call_response(
            "append_entries",
            {"path": "Items", "entries": [second_entry], "done": True},
            call_id="p2",
        ),
    ]
    with patch("litellm.completion", side_effect=responses) as mock_completion:
        args, _, chunk_calls = llm.drive(
            _phase1_attempt_steps(
                workspace=workspace,
                file_id=fid,
                messages=[{"role": "user", "content": "extract"}],
                tools=[],
                model=ANTHROPIC_VALUES_MODEL,
                api_key=None,
                api_base=None,
                max_tool_iters=6,
                totals=_empty_totals(),
                vocab=_TITLE_VOCAB,
                counters=counters,
                chunked=True,
            ),
            _phase1_llm_config(ANTHROPIC_VALUES_MODEL, None, None, None),
        )

    for _, kwargs in mock_completion.call_args_list:
        assert "tool_choice" not in kwargs
    nudges = [
        m["content"]
        for m in mock_completion.call_args_list[-1][1]["messages"]
        if m["role"] == "user" and m["content"] != "extract"
    ]
    assert len(nudges) == _MAX_NO_TOOL_CALL_RETRIES
    assert all("append_entries" in n and "do not resubmit" in n for n in nudges)
    assert args["values"]["Items"] == [first_entry, second_entry]
    assert chunk_calls == 2
    assert counters["no_tool_call_retries"] == _MAX_NO_TOOL_CALL_RETRIES


def test_extract_values_records_the_phase1_duration_on_the_refusal(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The duration is captured before the refusal raises, so the error
    stats carry the phase-1 time (the clock here advances one second per
    reading)."""
    import itertools
    import time

    ticks = itertools.count(start=100.0, step=1.0)
    monkeypatch.setattr(time, "monotonic", lambda: next(ticks))
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    bogus = {"values": {"Bogus": {"text": "x", "locations": [{"page_number": 1}]}}}
    with patch("litellm.completion", return_value=_tool_call_response("submit_values", bogus)):
        with pytest.raises(ValuesExtractionFailed, match="nothing that fits the schema"):
            extract_values(workspace, ds_id, fid, config=config, write_stats=True)
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None and stats["outcome"] == "error"
    assert stats["phases"]["phase1"]["duration_s"] >= 1.0


def test_extract_values_records_phase1_tool_calls_and_layout_on_the_refusal(
    workspace: Workspace,
) -> None:
    """A refused run still reports what phase 1 did: the ``get_page_words``
    calls it made reach the ``--debug`` usage row, and the layout it
    submitted reaches the stats sidecar. Both were counted after the refusal
    raised, so a refused run read ``tool_calls: 0`` and no layout."""
    from dgml_core.usage import read_events

    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    bogus = {
        "values": {"Bogus": {"text": "x", "locations": [{"page_number": 1}]}},
        "layout": {"pages": [{"page_number": 1, "orientation": "portrait"}]},
    }
    with patch(
        "litellm.completion",
        side_effect=[
            _tool_call_response("get_page_words", {"page": 1}, call_id="c1"),
            _tool_call_response("get_page_words", {"page": 1}, call_id="c2"),
            _tool_call_response("submit_values", bogus, call_id="c3"),
        ],
    ):
        with pytest.raises(ValuesExtractionFailed, match="nothing that fits the schema"):
            extract_values(
                workspace, ds_id, fid, config=config, record_usage=True, write_stats=True
            )
    (event,) = read_events(workspace)
    assert event["outcome"] == "error"
    assert event["context"]["tool_calls"] == 2
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None and stats["outcome"] == "error"
    assert stats["phase1_layout"] == bogus["layout"]


def test_extract_values_names_the_keys_it_refused_and_how_many_more(workspace: Workspace) -> None:
    values = {f"Bogus{i}": {"text": "x", "locations": [{"page_number": 1}]} for i in range(8)}
    with pytest.raises(ValuesExtractionFailed, match=r"'Bogus5' and 2 more, expected roots"):
        _extract_with_submit_args(workspace, {"values": values})


@pytest.mark.parametrize(
    "values",
    [
        pytest.param({"Bogus": {"text": "x", "locations": [{"page_number": 1}]}}, id="no-root"),
        pytest.param({"title": "Hello world"}, id="root-with-wrong-shape"),
    ],
)
def test_extract_values_refuses_a_tree_nothing_of_which_fits_the_schema(
    workspace: Workspace, values: dict[str, Any]
) -> None:
    """A key that names no root, or a root whose value has the wrong shape,
    is dropped at serialization; a tree made only of those would be written
    as an empty extraction reported as success, the silent failure behind
    #154. Refuse it by name instead, on the ordinary inlined path too, and
    record the error in the stats sidecar."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    response = _tool_call_response("submit_values", {"values": values})
    with patch("litellm.completion", return_value=response):
        with pytest.raises(ValuesExtractionFailed, match=r"nothing that fits the schema.*'title'"):
            extract_values(workspace, ds_id, fid, config=config, write_stats=True)
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None and stats["outcome"] == "error"
    assert workspace.blobs.blob_exists(layout.dgml_xml_key(ds_id, fid, "doc")) is False


def test_extract_values_refuses_a_tree_pruned_to_nothing_in_permissive_mode(
    workspace: Workspace,
) -> None:
    """Permissive mode prunes code-side; the same refusal applies there."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        side_effect=[
            Exception("BadRequestError: The specified schema produces too many states for serving"),
            _tool_call_response("submit_values", {"values": json.dumps({"title": "Hello world"})}),
        ],
    ):
        with pytest.raises(ValuesExtractionFailed, match="nothing that fits the schema"):
            extract_values(workspace, ds_id, fid, config=config, write_stats=True)
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None and stats["outcome"] == "error"


def test_extract_values_refuses_an_empty_tree_in_permissive_mode(workspace: Workspace) -> None:
    """The permissive fallback used to return `{}` for every file on Gemini
    and write an empty <dg:extraction/> as "ok". An empty tree on that path
    now fails the file, with the stats still recording the fallback."""
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    with patch(
        "litellm.completion",
        side_effect=[
            Exception("BadRequestError: The specified schema produces too many states for serving"),
            _tool_call_response("submit_values", {"values": "{}", "layout": {}}),
        ],
    ):
        with pytest.raises(ValuesExtractionFailed, match="empty values tree under the permissive"):
            extract_values(workspace, ds_id, fid, config=config, write_stats=True)
    stats = workspace.docs.get_doc("extraction_stats", f"{ds_id}/{fid}")
    assert stats is not None and stats["outcome"] == "error"
    assert stats["phase1_tool_schema"] == "permissive"


def test_extract_values_keeps_an_empty_tree_as_a_legal_outcome(workspace: Workspace) -> None:
    """A model that finds nothing submits an empty object; that is not the
    failure above and must still write the (empty) extraction."""
    result, stats = _extract_with_submit_args(workspace, {"values": {}})
    assert result.values == {}
    assert stats is not None and stats["outcome"] == "ok"


def test_extract_values_still_fails_loudly_on_a_string_it_cannot_decode(
    workspace: Workspace,
) -> None:
    fid = "f1aaaaaaaaaa"
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    config = GroundedConfig(schema_model=DEFAULT_SCHEMA_MODEL, values_model=DEFAULT_VALUES_MODEL)
    bad = {"values": '{"title": {"text": "Hello world"}} trailing prose'}
    with patch("litellm.completion", return_value=_tool_call_response("submit_values", bad)):
        with pytest.raises(ValuesExtractionFailed, match="without a 'values' object"):
            extract_values(workspace, ds_id, fid, config=config)


def test_repair_never_touches_a_tree_the_schema_keeps() -> None:
    """The decision is by shape. A tree that fits is left alone even when its
    root is literally called ``values``; the same object under a schema it
    does not fit is the nested envelope."""
    leaf = {"text": "x", "locations": [{"page_number": 1}]}
    args = {"values": {"values": leaf}}
    assert _repair_submit_values_args(args, _VALUES_ROOT_VOCAB) == (args, None)
    nested = {"values": {"values": {"title": leaf}}}
    assert _repair_submit_values_args(nested, _TITLE_VOCAB)[1] == "nested"


def test_repair_reads_a_string_bare_tree_rooted_at_values_as_the_tree() -> None:
    args = {"values": '{"values": {"text": "x", "locations": [{"page_number": 1}]}}'}
    repaired, label = _repair_submit_values_args(args, _VALUES_ROOT_VOCAB)
    assert label == "string"
    assert repaired["values"] == {"values": {"text": "x", "locations": [{"page_number": 1}]}}


_VALUES_AND_CHILD_RNC = """\
namespace dg = "http://dgml.io/ns/dg#"
namespace docset = "http://www.dgml.io/ws/Test"

start =
  element dg:chunk {
    (text | values | title)*
  }

values =
  element docset:values {
    (text | title)*
  }

title =
  element docset:title {
    text
  }
"""


def test_repair_refuses_a_string_both_readings_of_which_fit() -> None:
    """A schema that names both a ``values`` container and its child as
    roots makes a stringified bare ``values`` tree ambiguous: the whole
    object fits, and so does its ``values`` member. No guess is made; the
    call fails loudly as it does today."""
    vocab = parse_rnc(_VALUES_AND_CHILD_RNC)
    assert {tag.name for tag in vocab.roots} == {"values", "title"}
    args = {"values": '{"values": {"title": {"text": "x", "locations": [{"page_number": 1}]}}}'}
    assert _repair_submit_values_args(args, vocab) == (args, None)


def test_repair_leaves_a_string_that_is_not_an_object_alone() -> None:
    args = {"values": "not json at all"}
    assert _repair_submit_values_args(args, _TITLE_VOCAB) == (args, None)


def test_repair_refuses_a_string_envelope_it_cannot_fully_decode() -> None:
    args = {"values": '{"values": {"title": {"text": "x"}}} and then some prose'}
    assert _repair_submit_values_args(args, _TITLE_VOCAB) == (args, None)


def test_repair_keeps_the_done_flag_that_trails_a_string_envelope() -> None:
    """A chunked first batch serialized as a string, closed one brace early:
    the trailing ``done: false`` must survive or the loop would stop after
    the first batch and silently drop the append_entries that follow."""
    args = {"values": '{"values": {"title": {"text": "1"}}}, "done": false }'}
    repaired, label = _repair_submit_values_args(args, _TITLE_VOCAB, chunked=True)
    assert label == "string"
    assert repaired == {"values": {"title": {"text": "1"}}, "done": False}


def test_repair_prefers_the_call_s_own_layout_over_the_string_s() -> None:
    args = {
        "values": '{"values": {"title": {"text": "x"}}, "layout": {"title": {"kind": "list"}}}',
        "layout": _TITLE_LAYOUT,
    }
    repaired, _ = _repair_submit_values_args(args, _TITLE_VOCAB)
    assert repaired["layout"] == _TITLE_LAYOUT


def test_repair_carries_envelope_fields_by_validity() -> None:
    """An outer field of the wrong type does not shadow a valid inner one:
    ``done: "false"`` is a truthy string that would end a chunked run."""
    args = {
        "values": {"values": {"title": {"text": "x"}}, "done": False, "layout": _TITLE_LAYOUT},
        "done": "false",
        "layout": None,
    }
    repaired, label = _repair_submit_values_args(args, _TITLE_VOCAB, chunked=True)
    assert label == "nested"
    assert repaired == {"values": {"title": {"text": "x"}}, "done": False, "layout": _TITLE_LAYOUT}


def test_repair_prefers_a_valid_inner_layout_over_an_invalid_outer_one() -> None:
    """Validity, not presence, decides: an outer ``layout`` of unknown
    descriptors must not shadow the usable one inside the envelope."""
    inner_layout = {"Items": {"kind": "table", "columns": ["Amount"]}}
    args = {
        "values": {"values": _hello_title(), "layout": inner_layout},
        "layout": {"Items": {"kind": "scalar"}},
    }
    repaired, label = _repair_submit_values_args(args, _TITLE_VOCAB)
    assert label == "nested"
    assert repaired["layout"] == inner_layout


def test_repair_prefers_a_populated_inner_layout_over_an_empty_outer_one() -> None:
    """An empty ``layout: {}`` describes no array, so it does not shadow the
    populated layout inside the envelope; phase 2 would otherwise lose the
    table's column order."""
    inner_layout = {"Items": {"kind": "table", "columns": ["Amount"]}}
    args = {"values": {"values": _hello_title(), "layout": inner_layout}, "layout": {}}
    repaired, label = _repair_submit_values_args(args, _TITLE_VOCAB)
    assert label == "nested"
    assert repaired["layout"] == inner_layout


def test_repair_carries_no_layout_when_both_copies_are_empty() -> None:
    args = {"values": {"values": _hello_title(), "layout": {}}, "layout": {}}
    repaired, _ = _repair_submit_values_args(args, _TITLE_VOCAB)
    assert "layout" not in repaired


def test_repair_carries_a_string_bare_tree_s_layout_out_as_an_envelope_field() -> None:
    text = json.dumps({**_hello_title(), "layout": _TITLE_LAYOUT})
    repaired, label = _repair_submit_values_args({"values": text}, _TITLE_VOCAB)
    assert label == "string"
    assert repaired["values"]["title"] == _hello_title()["title"]
    assert repaired["layout"] == _TITLE_LAYOUT


def test_repair_carries_done_only_under_the_chunked_protocol() -> None:
    args = {"values": {"values": _hello_title(), "done": False}}
    repaired, _ = _repair_submit_values_args(args, _TITLE_VOCAB)
    assert "done" not in repaired
    repaired, _ = _repair_submit_values_args(args, _TITLE_VOCAB, chunked=True)
    assert repaired["done"] is False


def test_repair_rejects_a_layout_whose_descriptor_has_the_wrong_shape() -> None:
    """A descriptor with a string ``columns`` or an unknown key is not a
    layout, so it does not shadow the valid one inside the envelope."""
    inner = {"Items": {"kind": "table", "columns": ["Amount"]}}
    for outer in (
        {"Items": {"kind": "table", "columns": "Amount"}},
        {"Items": {"kind": "table", "columns": ["Amount"], "rows": 3}},
        {"Items": "table"},
    ):
        args = {"values": {"values": _hello_title(), "layout": inner}, "layout": outer}
        repaired, _ = _repair_submit_values_args(args, _TITLE_VOCAB)
        assert repaired["layout"] == inner, outer


def test_pdf_bytes_reads_a_source_stored_with_an_uppercase_suffix(
    workspace: Workspace, sample_pdf: Path
) -> None:
    """`file add` lowercases the suffix to validate a source, so `INVOICE.PDF`
    is accepted as a PDF and stored under that name; the extraction lookup
    used to match the stored key against `.pdf` case-sensitively and refuse
    the file as having no source PDF."""
    upper = sample_pdf.with_name("INVOICE.PDF")
    upper.write_bytes(sample_pdf.read_bytes())
    record = FileStore(workspace).add(upper).record
    assert record.original_filename == "INVOICE.PDF"

    assert _pdf_bytes(workspace, record.id) == upper.read_bytes()

    # The negative side is unchanged: a record whose only blob is not a PDF
    # under any casing still has no source PDF.
    _seed_file(workspace, "f2bbbbbbbbbb", filename="doc.docx")
    with pytest.raises(FileNotFound, match=r"file 'f2bbbbbbbbbb' has no source PDF$"):
        _pdf_bytes(workspace, "f2bbbbbbbbbb")


def test_pdf_bytes_reads_the_pdf_converted_from_a_source(workspace: Workspace) -> None:
    """A convertible source's PDF is the `<stem>.pdf` sibling `file add` persists."""
    fid = "f3cccccccccc"
    _seed_file(workspace, fid, filename="report.docx", pdf_bytes=b"the docx")
    workspace.blobs.put_blob(layout.file_pdf_key(fid, "report.docx"), b"%PDF converted")

    assert _pdf_bytes(workspace, fid) == b"%PDF converted"


def test_pdf_bytes_does_not_read_another_pdf_under_the_file_prefix(workspace: Workspace) -> None:
    """The PDF is read only at its derived key. A filename is not unique in the
    workspace, so a PDF found elsewhere under the file's prefix is not taken
    for it: the file has no source PDF."""
    fid = "f4dddddddddd"
    _seed_file(workspace, fid, filename="doc.pdf")
    workspace.blobs.delete_blobs(layout.file_source_key(fid, "doc.pdf"))
    workspace.blobs.put_blob(layout.file_source_key(fid, "other.pdf"), b"%PDF other")

    with pytest.raises(FileNotFound, match=r"file 'f4dddddddddd' has no source PDF$"):
        _pdf_bytes(workspace, fid)
