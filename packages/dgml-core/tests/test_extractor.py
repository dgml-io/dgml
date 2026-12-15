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

"""Custom extractors (:mod:`dgml_core.extractor`): config loading, output
validation, the GROUNDED run through dgml's tail, fallback and its logging,
telemetry, batch mode and job replay."""

from __future__ import annotations

import dataclasses
import json
import logging
import sys
import threading
import uuid
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import patch

import pytest
from dgml_core import Provider, layout, llm
from dgml_core.batch import FakeBackend, active_session, provider_of, register_backend
from dgml_core.batch import registry as batch_registry
from dgml_core.batch.jobs import (
    BatchJobStore,
    credential_ref,
    resolve_credential,
    start_session,
)
from dgml_core.configuration import Configuration, Identity, Model, Models, ProviderSpec, Storage
from dgml_core.configuration import Extractor as ExtractorSection
from dgml_core.dg_refs import SUPPLIED_INPUTS_KEY
from dgml_core.docsets import DocSetStore
from dgml_core.errors import (
    AuthError,
    BatchPending,
    BatchUnavailable,
    ConflictError,
    CorruptMetadata,
    DocSetNotFound,
    ExtractorConfigInvalid,
    ExtractorFailed,
    ExtractorNotConfigured,
    ExtractorOutputInvalid,
    InvalidArgument,
    ModelsConfigInvalid,
    ValuesExtractionFailed,
)
from dgml_core.extraction import auto_extract, extract_file, extraction_config
from dgml_core.extraction_schema import parse_rnc
from dgml_core.extraction_xml import DG_NS, dgml_xml_to_values
from dgml_core.extractor import (
    ExtractionRequest,
    ExtractorConfig,
    ExtractorOutput,
    ValueExtractor,
    check_extractor_name,
    load_extractor_configs,
    make_extractor,
    output_from_json,
    output_to_json,
    output_values,
    validate_extractor_output,
    vocabulary_problems,
)
from dgml_core.grounded import (
    GroundedConfig,
    _pdf_bytes,
    extract_values,
    extract_values_batch_pairs,
    extract_values_many,
    load_grounded_config,
    no_batch_block,
)
from dgml_core.models import DocSet
from dgml_core.models_config import ConfigSection
from dgml_core.storage import Workspace
from dgml_core.usage import read_events

from .conftest import write_config
from .test_grounded import (
    _COMPUTED_RNC,
    DEFAULT_SCHEMA_MODEL,
    DEFAULT_VALUES_MODEL,
    _png_header,
    _seed_docset_with_schema,
    _seed_file,
    _seed_page_text,
    _tool_call_response,
)

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

#: The seeded page prints "Hello" [100,210,182,242] and "world" [190,210,290,242].
HELLO_WORLD_BOX = [100, 210, 290, 242]


def good_values() -> dict[str, Any]:
    """A tree for the `title` schema whose one box reads as its text."""
    return {
        "title": {
            "text": "Hello world",
            "locations": [{"page_number": 1, "bounding_box": list(HELLO_WORLD_BOX)}],
        }
    }


def good_output(**extra: Any) -> ExtractorOutput:
    return ExtractorOutput(values=good_values(), **extra)


def dgml_doc(body: str, *, head: str = "") -> str:
    """A DGML document whose root holds a ``dg:extraction`` with *body*."""
    return (
        f'{head}<dg:chunk xmlns:dg="{DG_NS}" xmlns:docset="http://www.dgml.io/test#">'
        f"<dg:extraction>{body}</dg:extraction></dg:chunk>"
    )


#: :func:`good_values` as a DGML document.
GOOD_XML = dgml_doc('<docset:title dg:origin="1 100 210 290 242">Hello world</docset:title>')


class FakeExtractor(ValueExtractor):
    """Answers from a class-level table (by file id); records every call."""

    name: ClassVar[str] = "fake"
    config_fields: ClassVar[frozenset[str]] = frozenset({"mode"})

    outputs: ClassVar[dict[str, ExtractorOutput | BaseException]] = {}
    calls: ClassVar[list[str]] = []
    many_calls: ClassVar[list[list[str]]] = []
    constructed: ClassVar[int] = 0
    requests: ClassVar[list[ExtractionRequest]] = []

    @classmethod
    def parse_config(cls, config: ExtractorConfig) -> ExtractorConfig:
        cls._check_no_extra_fields(config.options)
        mode = config.options.get("mode", "ok")
        if mode not in ("ok", "bad"):
            raise ExtractorConfigInvalid(f"fake extractor: 'mode' must be ok or bad (got {mode!r})")
        return config

    def __init__(self, config: ExtractorConfig) -> None:
        type(self).constructed += 1
        self.config = config

    def extract(self, request: ExtractionRequest) -> ExtractorOutput:
        type(self).calls.append(request.file_id)
        type(self).requests.append(request)
        out = type(self).outputs.get(request.file_id, good_output())
        if isinstance(out, BaseException):
            raise out
        return out

    def extract_many(
        self, requests: Sequence[ExtractionRequest], *, max_concurrency: int
    ) -> list[ExtractorOutput | Exception]:
        type(self).many_calls.append([r.file_id for r in requests])
        return super().extract_many(requests, max_concurrency=max_concurrency)


class SelfVerifyingExtractor(FakeExtractor):
    """An extractor that checks its own boxes and returns normalized text."""

    name: ClassVar[str] = "selfverify"
    verifies_boxes: ClassVar[bool] = True


class NotAnExtractor:
    pass


class HalfExtractor(ValueExtractor):
    """Misses ``extract``: abstract, so a config error."""

    name: ClassVar[str] = "half"

    @classmethod
    def parse_config(cls, config: ExtractorConfig) -> ExtractorConfig:
        return config

    def __init__(self, config: ExtractorConfig) -> None:
        pass


class ForgetfulExtractor(FakeExtractor):
    name: ClassVar[str] = "forgetful"

    @classmethod
    def parse_config(cls, config: ExtractorConfig) -> ExtractorConfig:
        return None  # type: ignore[return-value]  # validates, forgets to return


class RaisingParse(FakeExtractor):
    name: ClassVar[str] = "raising"
    config_fields: ClassVar[frozenset[str]] = frozenset({"timeout"})

    @classmethod
    def parse_config(cls, config: ExtractorConfig) -> ExtractorConfig:
        config.options["timeout"]  # a required option, read without a check
        return config


class CrashingInit(FakeExtractor):
    name: ClassVar[str] = "crashing"

    def __init__(self, config: ExtractorConfig) -> None:
        raise RuntimeError("no SDK")


class KeyedExtractor(FakeExtractor):
    """Asks for the Anthropic key; records the config each hook saw."""

    name: ClassVar[str] = "keyed"
    api_key_providers: ClassVar[frozenset[Provider]] = frozenset({Provider.ANTHROPIC})

    parsed: ClassVar[list[ExtractorConfig]] = []
    configs: ClassVar[list[ExtractorConfig]] = []

    @classmethod
    def parse_config(cls, config: ExtractorConfig) -> ExtractorConfig:
        cls.parsed.append(config)
        return super().parse_config(config)

    def __init__(self, config: ExtractorConfig) -> None:
        super().__init__(config)
        type(self).configs.append(config)


def install(monkeypatch: pytest.MonkeyPatch, cls: type) -> str:
    """Publish *cls* on this module so the resolver imports it by dotted path."""
    monkeypatch.setattr(sys.modules[__name__], cls.__name__, cls, raising=False)
    return f"{__name__}:{cls.__name__}"


@pytest.fixture(autouse=True)
def _reset_fakes() -> Iterator[None]:
    for cls in (
        FakeExtractor,
        SelfVerifyingExtractor,
        ForgetfulExtractor,
        CrashingInit,
        KeyedExtractor,
    ):
        cls.outputs = {}
        cls.calls = []
        cls.many_calls = []
        cls.constructed = 0
        cls.requests = []
    KeyedExtractor.parsed = []
    KeyedExtractor.configs = []
    yield


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> str:
    return install(monkeypatch, FakeExtractor)


#: The extractor name the seeded docset is bound to.
NAME = "test_ext"


def _config(provider: str, **extractor: Any) -> GroundedConfig:
    """A workspace-wide config defining one extractor, :data:`NAME`."""
    return GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL,
        values_model=DEFAULT_VALUES_MODEL,
        extractors={NAME: ExtractorConfig(provider=provider, name=NAME, **extractor)},
    )


def _bind(workspace: Workspace, ds_id: str, name: str | None = NAME) -> None:
    """Bind *ds_id* to *name* without the store's not-in-config warning."""
    ds = DocSetStore(workspace).get(ds_id)
    ds.extractor = name
    workspace.docs.put_doc(layout.Collection.DOCSETS, ds_id, ds.to_json())


def _seed(workspace: Workspace, fid: str = "f1aaaaaaaaaa", *, bind: str | None = NAME) -> str:
    """A file assigned to a docset with a schema, the docset bound to *bind*."""
    _seed_file(workspace, fid)
    _seed_page_text(workspace, fid, page=1)
    workspace.blobs.put_blob(layout.file_page_image_key(fid, 1), _png_header(1000, 1000))
    ds_id, _ = _seed_docset_with_schema(workspace, fid)
    _bind(workspace, ds_id, bind)
    return ds_id


def _phase1(values: dict[str, Any]) -> Any:
    return _tool_call_response("submit_values", {"values": values})


_PHASE1_VALUES = {"title": {"text": "Hello world", "locations": [{"page_number": 1}]}}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_no_section_means_no_extractors(workspace: Workspace) -> None:
    write_config(workspace, {"grounded": {"values_model": "m", "schema_model": "s"}})
    assert load_extractor_configs(workspace) == {}
    assert load_grounded_config(workspace).extractors == {}
    write_config(
        workspace, {"grounded": {"values_model": "m", "schema_model": "s"}, "extractors": {}}
    )
    assert load_extractor_configs(workspace) == {}


def test_load_config_reads_every_table(workspace: Workspace, fake: str) -> None:
    write_config(
        workspace,
        {
            "grounded": {"values_model": "m", "schema_model": "s"},
            "extractors": {
                NAME: {"provider": fake, "fallback": False, "max_concurrency": 2, "mode": "ok"},
                "other": {"provider": fake},
            },
        },
    )
    configs = load_extractor_configs(workspace)
    assert configs == {
        NAME: ExtractorConfig(
            provider=fake, name=NAME, fallback=False, max_concurrency=2, options={"mode": "ok"}
        ),
        "other": ExtractorConfig(provider=fake, name="other"),
    }
    grounded = load_grounded_config(workspace)
    # Workspace-wide: every definition, and no docset's extractor yet.
    assert grounded.extractors == configs and grounded.extractor is None
    assert "mode" in repr(configs[NAME]) and f"name={NAME!r}" in repr(configs[NAME])


@pytest.mark.parametrize(
    ("section", "match"),
    [
        ({"provider": ""}, f"extractors.{NAME}.provider"),
        ({"provider": 3}, f"extractors.{NAME}.provider"),
        ({"provider": f"{__name__}:FakeExtractor", "fallback": "yes"}, f"{NAME}.fallback"),
        ({"provider": f"{__name__}:FakeExtractor", "max_concurrency": 0}, "max_concurrency"),
        ({"provider": f"{__name__}:FakeExtractor", "max_concurrency": True}, "max_concurrency"),
        ("not a table", "must be a table"),
    ],
)
def test_load_config_rejects(workspace: Workspace, section: Any, match: str) -> None:
    """dgml's own keys are checked at load, for every table."""
    write_config(
        workspace,
        {"grounded": {"values_model": "m", "schema_model": "s"}, "extractors": {NAME: section}},
    )
    with pytest.raises(ExtractorConfigInvalid, match=match) as exc:
        load_extractor_configs(workspace)
    assert f"extractors.{NAME}" in str(exc.value)  # every message names the table
    # A config error reaches every extraction caller through the grounded loader.
    with pytest.raises(ExtractorConfigInvalid):
        load_grounded_config(workspace)


@pytest.mark.parametrize(
    ("section", "match"),
    [
        ({"provider": "nodots"}, "dotted path"),
        ({"provider": "no.such.module:Thing"}, "could not import"),
        ({"provider": f"{__name__}:NoSuchClass"}, "has no attribute"),
        ({"provider": f"{__name__}:NotAnExtractor"}, "not a ValueExtractor subclass"),
        ({"provider": f"{__name__}:HalfExtractor"}, "abstract class"),
        ({"provider": f"{__name__}:ForgetfulExtractor"}, "must return an ExtractorConfig"),
        ({"provider": f"{__name__}:RaisingParse"}, "parse_config raised KeyError: 'timeout'"),
        ({"provider": f"{__name__}:FakeExtractor", "typo": 1}, "unknown fields"),
        ({"provider": f"{__name__}:FakeExtractor", "mode": "weird"}, "'mode' must be"),
    ],
)
def test_class_problems_fail_at_construction_not_load(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch, section: Any, match: str
) -> None:
    """The class is imported and its ``parse_config`` run only when the
    extractor is built for a docset bound to it; the load does neither. The
    extraction then fails with the config error, never falling back."""
    for cls in (NotAnExtractor, HalfExtractor, ForgetfulExtractor, RaisingParse, FakeExtractor):
        install(monkeypatch, cls)
    write_config(
        workspace,
        {"grounded": {"values_model": "m", "schema_model": "s"}, "extractors": {NAME: section}},
    )
    configs = load_extractor_configs(workspace)
    with pytest.raises(ExtractorConfigInvalid, match=match) as exc:
        make_extractor(configs[NAME])
    assert f"extractors.{NAME}" in str(exc.value)  # every message names the table
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)  # bound to NAME, fallback = true
    with (
        patch("litellm.completion", side_effect=AssertionError("no fallback expected")),
        pytest.raises(ExtractorConfigInvalid, match=match),
    ):
        extract_file(workspace, ds_id, fid)


def test_a_flat_extractors_table_never_echoes_an_option_value(workspace: Workspace) -> None:
    """Keys written straight under ``[extractors]`` are read as extractor names;
    the error names the key and the fix, not the value, which may be a secret."""
    write_config(
        workspace,
        {
            "grounded": {"values_model": "m", "schema_model": "s"},
            "extractors": {"api_key": "sk-live-secret", "provider": "pkg:Cls"},
        },
    )
    with pytest.raises(ExtractorConfigInvalid, match=r"\[extractors\.<name>\]") as exc:
        load_extractor_configs(workspace)
    assert "extractors.api_key" in str(exc.value) and "got a str" in str(exc.value)
    assert "sk-live-secret" not in str(exc.value)


_BROKEN_MODULES = {
    "no.such:Nope": None,  # not importable at all
    "dgml_test_broken_syntax:Nope": "def broken(:\n",
    "dgml_test_broken_name:Nope": "undefined_name\n",
    "dgml_test_broken_runtime:Nope": "raise RuntimeError('sdk refused to load')\n",
}


@pytest.mark.parametrize("provider", sorted(_BROKEN_MODULES))
def test_a_broken_module_fails_only_the_docsets_bound_to_it(
    workspace: Workspace,
    fake: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    provider: str,
) -> None:
    """A module that fails to import, whatever it raises, fails the docsets
    bound to it with EXTRACTOR_CONFIG_INVALID, and nothing else: the class is
    imported when a bound docset is extracted, not at config load."""
    source = _BROKEN_MODULES[provider]
    if source is not None:
        module = provider.partition(":")[0]
        (tmp_path / "mods").mkdir()
        (tmp_path / "mods" / f"{module}.py").write_text(source, encoding="utf-8")
        monkeypatch.syspath_prepend(str(tmp_path / "mods"))
        monkeypatch.delitem(sys.modules, module, raising=False)
    write_config(
        workspace,
        {
            "grounded": {"values_model": "m", "schema_model": "s"},
            "extractors": {NAME: {"provider": fake}, "broken": {"provider": provider}},
        },
    )
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)  # bound to the working extractor
    assert extract_file(workspace, ds_id, fid).extractor == NAME
    _bind(workspace, ds_id, "broken")
    with pytest.raises(ExtractorConfigInvalid, match=r"extractors\.broken"):
        extract_file(workspace, ds_id, fid)
    block = auto_extract(workspace, ds_id, fid)
    assert block["error"].startswith("EXTRACTOR_CONFIG_INVALID")


@pytest.mark.parametrize(
    ("name", "suggestion"),
    [
        ("Contract", "'contract'"),
        ("acme.contract", "'acme-contract'"),
        ("Acme..Contract", "'acme-contract'"),
        ("123E4567-E89B-42D3-A456-426614174000", "'123e4567-e89b-42d3-a456-426614174000'"),
        ("a__b", "'a_b'"),
        ("abc_", "'abc'"),
        ("Acme__Contract_", "'acme_contract'"),
        ("ab_", None),
        ("ab", None),
        ("", None),
        ("_x", None),
        ("-x", None),
        ("a b", None),
        ("a/b", None),
        ("x" * 41, None),
    ],
)
def test_extractor_names_are_checked_with_a_suggested_fix(
    name: str, suggestion: str | None
) -> None:
    with pytest.raises(InvalidArgument) as exc:
        check_extractor_name(name)
    assert "3 to 40 characters using only lowercase letters" in str(exc.value)
    if suggestion is None:
        assert "try" not in str(exc.value)
    else:
        assert f"(try {suggestion})" in str(exc.value)


@pytest.mark.parametrize(
    "name",
    [
        "contract",
        "acme_contract",
        "acme-contract",
        "contract_v2",
        "x" * 40,
        "2contract",
        "123",
        "a_b",
        "a_-_b",
        "abc-",
        "123e4567-e89b-42d3-a456-426614174000",
    ],
)
def test_valid_extractor_names(name: str) -> None:
    """The File and DocSet id grammar, with no ``__`` and no trailing ``_``."""
    assert check_extractor_name(name) == name


def test_a_bad_name_in_config_is_a_config_error(workspace: Workspace, fake: str) -> None:
    write_config(
        workspace,
        {
            "grounded": {"values_model": "m", "schema_model": "s"},
            "extractors": {"Acme-Contract": {"provider": fake}},
        },
    )
    with pytest.raises(ExtractorConfigInvalid, match="try 'acme-contract'"):
        load_extractor_configs(workspace)


def test_a_uuid_names_an_extractor_end_to_end(
    workspace: Workspace, fake: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A UUID is a bare TOML key, binds a docset, and takes an env override set
    by a process (a shell cannot ``export`` a variable name with ``-``)."""
    name = str(uuid.uuid4())
    write_config(
        workspace,
        {
            "grounded": {"values_model": DEFAULT_VALUES_MODEL, "schema_model": "s"},
            "extractors": {name: {"provider": fake}},
        },
    )
    assert f"[extractors.{name}]" in workspace.config_path.read_text(encoding="utf-8")
    monkeypatch.setenv(f"DGML_EXTRACTORS__{name}__MAX_CONCURRENCY", "7")
    assert load_extractor_configs(workspace)[name].max_concurrency == 7
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid, bind=None)
    DocSetStore(workspace).update(ds_id, extractor=name)
    with patch("litellm.completion", side_effect=AssertionError("no model call expected")):
        assert extract_file(workspace, ds_id, fid).extractor == name


def test_env_var_overrides_one_key_of_a_named_extractor(
    workspace: Workspace, fake: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_config(
        workspace,
        {
            "grounded": {"values_model": "m", "schema_model": "s"},
            "extractors": {NAME: {"provider": fake, "mode": "ok"}},
        },
    )
    monkeypatch.setenv(f"DGML_EXTRACTORS__{NAME.upper()}__MAX_CONCURRENCY", "7")
    config = load_extractor_configs(workspace)[NAME]
    assert config.max_concurrency == 7 and config.options == {"mode": "ok"}


def test_callers_that_never_extract_skip_a_broken_section(workspace: Workspace) -> None:
    """``extractors=False`` (schema generation, a batch job's key lookup) does
    not read ``[extractors]``, so a broken table cannot fail it."""
    write_config(
        workspace,
        {
            "grounded": {"values_model": "m", "schema_model": "s", "schema_api_key": "sk-schema"},
            "extractors": {NAME: {"provider": ""}},
        },
    )
    with pytest.raises(ExtractorConfigInvalid):
        load_grounded_config(workspace)
    assert load_grounded_config(workspace, extractors=False).extractors == {}
    ref = credential_ref("grounded", "schema", None)
    assert resolve_credential(workspace, ref) == "sk-schema"


def test_section_must_hold_tables(workspace: Workspace) -> None:
    workspace.config_path.write_text('extractors = "x"\n', encoding="utf-8")
    with pytest.raises((ExtractorConfigInvalid, CorruptMetadata)):
        load_extractor_configs(workspace)


def test_make_extractor_constructs_once_per_call(fake: str) -> None:
    ext = make_extractor(ExtractorConfig(provider=fake))
    assert isinstance(ext, FakeExtractor) and FakeExtractor.constructed == 1


def test_configuration_build_round_trip(fake: str, tmp_path: Path) -> None:
    cfg = Configuration.build(
        identity=Identity(workspace_id="tenant-1", name="n", organization="o"),
        storage=Storage.combined(ProviderSpec("dgml_core.storage_local:LocalStore")),
        models=Models(advanced=Model("adv"), expert=Model("exp")),
        extractors={
            NAME: ExtractorSection(provider=fake, fallback=False, options={"mode": "ok"}),
            "other": ExtractorSection(provider=fake),
        },
    )
    # Unset keys are left out, as in every other section.
    assert cfg.sections[ConfigSection.EXTRACTORS] == {
        NAME: {"provider": fake, "fallback": False, "mode": "ok"},
        "other": {"provider": fake},
    }
    ws = Workspace.open(configuration=cfg, root=tmp_path)
    assert load_extractor_configs(ws) == {
        NAME: ExtractorConfig(provider=fake, name=NAME, fallback=False, options={"mode": "ok"}),
        "other": ExtractorConfig(provider=fake, name="other"),
    }


def test_library_caller_configures_the_extractor_in_memory(fake: str, tmp_path: Path) -> None:
    """A workspace opened from a Configuration (no config.toml) runs the
    docset's extractor through the public entry point, with the table's
    fallback setting, and the per-call override still applies."""
    cfg = Configuration.build(
        identity=Identity(workspace_id="tenant-1", name="n", organization="o"),
        storage=Storage.combined(ProviderSpec("dgml_core.storage_local:LocalStore")),
        models=Models(advanced=Model(DEFAULT_VALUES_MODEL), expert=Model(DEFAULT_SCHEMA_MODEL)),
        extractors={NAME: ExtractorSection(provider=fake, fallback=False)},
    )
    ws = Workspace.open(configuration=cfg, root=tmp_path)
    assert ws.config_path.exists() is False
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(ws, fid, bind=None)
    DocSetStore(ws).update(ds_id, extractor=NAME)

    with patch("litellm.completion", side_effect=AssertionError("no model call expected")):
        result = extract_file(ws, ds_id, fid)
    assert result.extractor == NAME and FakeExtractor.calls == [fid]

    # fallback = false from the table: the extractor's error is raised ...
    FakeExtractor.outputs[fid] = RuntimeError("boom")
    with pytest.raises(ExtractorFailed, match=f"extractor {NAME} failed: .*boom"):
        extract_file(ws, ds_id, fid)
    # ... and the per-call override turns the fallback back on.
    with patch("litellm.completion", return_value=_phase1(_PHASE1_VALUES)):
        fell_back = extract_file(ws, ds_id, fid, extractor_fallback=True)
    assert fell_back.extractor is None


def test_each_docset_extracts_with_its_own_extractor(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two names over the same class with different options, and an unbound
    docset: each docset gets its own, and the unbound one dgml's pipeline."""
    fake = install(monkeypatch, FakeExtractor)
    write_config(
        workspace,
        {
            "grounded": {"values_model": DEFAULT_VALUES_MODEL, "schema_model": "s"},
            "extractors": {
                "first": {"provider": fake, "mode": "ok"},
                "second": {"provider": fake, "mode": "bad", "fallback": False},
            },
        },
    )
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid, bind="first")
    store = DocSetStore(workspace)
    other = store.create("Other", extractor="second")
    plain = store.create("Plain")
    for target in (other.id, plain.id):
        store.add_file(target, fid)
        store.set_schema(target, store.get_schema(ds_id))

    with patch("litellm.completion", side_effect=AssertionError("no model call expected")):
        assert extract_file(workspace, ds_id, fid).extractor == "first"
        assert extract_file(workspace, other.id, fid).extractor == "second"
    seen = [r.docset_id for r in FakeExtractor.requests]
    assert seen == [ds_id, other.id]
    with patch("litellm.completion", return_value=_phase1(_PHASE1_VALUES)):
        result = extract_file(workspace, plain.id, fid)
    assert result.extractor is None and len(FakeExtractor.requests) == 2

    # The stats name the extractor and its class.
    config = load_grounded_config(workspace)
    with patch("litellm.completion", side_effect=AssertionError("no model call expected")):
        stats = extract_values(workspace, other.id, fid, config=config).stats
    assert stats["extractor"]["name"] == "second" and stats["extractor"]["provider"] == fake


def test_a_name_the_config_does_not_define_fails_before_the_file_is_read(
    workspace: Workspace, fake: str
) -> None:
    write_config(
        workspace,
        {
            "grounded": {"values_model": DEFAULT_VALUES_MODEL, "schema_model": "s"},
            "extractors": {NAME: {"provider": fake}},
        },
    )
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid, bind="missing")
    with (
        patch("dgml_core.grounded._pdf_bytes", side_effect=AssertionError("read")),
        patch("litellm.completion", side_effect=AssertionError("no model call expected")),
    ):
        with pytest.raises(ExtractorNotConfigured, match=r"\[extractors.missing\]"):
            extract_file(workspace, ds_id, fid)
        block = auto_extract(workspace, ds_id, fid)
        # A multi-file run is refused whole, before any file.
        with pytest.raises(ExtractorNotConfigured):
            extract_values_many(workspace, ds_id, [fid], config=load_grounded_config(workspace))
    assert block["error"].startswith("EXTRACTOR_NOT_CONFIGURED")
    assert FakeExtractor.calls == []


def test_binding_checks_the_name_and_warns_about_an_undefined_one(
    workspace: Workspace, fake: str, caplog: pytest.LogCaptureFixture
) -> None:
    write_config(
        workspace,
        {
            "grounded": {"values_model": DEFAULT_VALUES_MODEL, "schema_model": "s"},
            "extractors": {NAME: {"provider": fake}},
        },
    )
    store = DocSetStore(workspace)
    with pytest.raises(InvalidArgument, match="try 'acme-contract'"):
        store.create("Bad", extractor="acme.contract")
    assert store.list_all() == []  # nothing written
    with caplog.at_level(logging.WARNING, logger="dgml_core"):
        ds = store.create("Contracts", extractor=NAME)
    assert ds.extractor == NAME and store.get(ds.id).to_json()["extractor"] == NAME
    assert not caplog.records
    with caplog.at_level(logging.WARNING, logger="dgml_core"):
        store.update(ds.id, extractor="elsewhere")
    assert store.get(ds.id).extractor == "elsewhere"
    assert any("not defined in this workspace's config" in r.getMessage() for r in caplog.records)
    with pytest.raises(InvalidArgument):
        store.update(ds.id, extractor="Bad-Name")
    store.update(ds.id, name="Renamed")  # None leaves the binding as it is
    assert store.get(ds.id).extractor == "elsewhere"
    assert store.clear_extractor(ds.id).extractor is None
    assert store.get(ds.id).extractor is None


def test_a_failed_binding_call_logs_no_undefined_name_warning(
    workspace: Workspace, caplog: pytest.LogCaptureFixture
) -> None:
    """The warning says extraction from the docset will fail, so it is logged
    only for a binding that was made: not when the docset does not exist, and
    not when a create is refused for its id."""
    store = DocSetStore(workspace)
    held = store.create("Held", docset_id="held-id")
    with caplog.at_level(logging.WARNING, logger="dgml_core"):
        with pytest.raises(DocSetNotFound):
            store.update("no-such-id", extractor="elsewhere")
        with pytest.raises(ConflictError):
            store.create("Again", docset_id=held.id, extractor="elsewhere")
    assert not caplog.records
    # A malformed name is still refused before the docset is looked up.
    with pytest.raises(InvalidArgument):
        store.update("no-such-id", extractor="Bad-Name")


@pytest.mark.parametrize("raw", [["contract"], {"name": "contract"}, 3, True, "", None])
def test_docset_from_json_reads_a_non_string_extractor_as_none(raw: Any) -> None:
    """A hand-edited record cannot make the binding an unhashable or non-string
    value that later fails as an internal error."""
    ds = DocSet.from_json({"id": "d1", "name": "n", "extractor": raw})
    assert ds.extractor is None
    assert DocSet.from_json({"id": "d1", "name": "n", "extractor": "contract"}).extractor == (
        "contract"
    )


def test_extractor_config_fields_after_provider_are_keyword_only(fake: str) -> None:
    """A field added later cannot shift a positionally built config."""
    assert ExtractorConfig(fake).provider == fake
    with pytest.raises(TypeError):
        ExtractorConfig(fake, False)  # type: ignore[misc, arg-type]


def test_auto_extract_block_says_what_ran(fake: str, tmp_path: Path) -> None:
    """The auto-extract block's ``model`` is what produced the values or ran
    before the failure, and ``extractor`` (present only when the docset has
    one) the name of the extractor whose values were written."""

    def open_with(extractor: ExtractorSection | None) -> Workspace:
        cfg = Configuration.build(
            identity=Identity(workspace_id="tenant-1", name="n", organization="o"),
            storage=Storage.combined(ProviderSpec("dgml_core.storage_local:LocalStore")),
            models=Models(advanced=Model(DEFAULT_VALUES_MODEL), expert=Model(DEFAULT_SCHEMA_MODEL)),
            extractors=None if extractor is None else {NAME: extractor},
        )
        return Workspace.open(configuration=cfg, root=tmp_path)

    ws = open_with(ExtractorSection(provider=fake, fallback=False))
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(ws, fid)

    with patch("litellm.completion", side_effect=AssertionError("no model call expected")):
        block = auto_extract(ws, ds_id, fid)
    # The fake reports no model of its own, so its provider path stands in.
    assert block["error"] is None and block["model"] == fake and block["extractor"] == NAME

    # Extractor failed, no fallback: nothing ran.
    FakeExtractor.outputs[fid] = RuntimeError("boom")
    with patch("litellm.completion", side_effect=AssertionError("no model call expected")):
        block = auto_extract(ws, ds_id, fid)
    assert block["error"].startswith("EXTRACTOR_FAILED")
    assert block["model"] is None and block["extractor"] is None

    # Extractor failed, fallback ran: the values model, whatever its outcome.
    ws = open_with(ExtractorSection(provider=fake))
    bogus = {"Bogus": {"text": "x", "locations": [{"page_number": 1}]}}
    with patch("litellm.completion", return_value=_phase1(bogus)):
        block = auto_extract(ws, ds_id, fid)
    assert block["error"] is not None
    assert block["model"] == DEFAULT_VALUES_MODEL and block["extractor"] is None
    with patch("litellm.completion", return_value=_phase1(_PHASE1_VALUES)):
        block = auto_extract(ws, ds_id, fid)
    assert block["error"] is None
    assert block["model"] == DEFAULT_VALUES_MODEL and block["extractor"] is None

    # The docset bound to none: no key, and a failure still names the values model.
    _bind(ws, ds_id, None)
    with patch("litellm.completion", return_value=_phase1(bogus)):
        block = auto_extract(ws, ds_id, fid)
    assert block["error"] is not None and block["model"] == DEFAULT_VALUES_MODEL
    assert "extractor" not in block


def test_logger_is_under_dgml_core(fake: str) -> None:
    assert FakeExtractor.log().name == "dgml_core.extractor.fake"


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

_CONTRACT_RNC = """\
namespace docset = "http://www.dgml.io/acme/contracts#"

Contract =
  element docset:Contract {
    (text | VendorName | LineItems | Kind | Tags)*
  }

VendorName =
  element docset:VendorName {
    text
  }

LineItems =
  element docset:LineItems {
    LineItem*
  }

LineItem =
  element docset:LineItem {
    (text | Quantity | UnitPrice)*
  }

Quantity =
  element docset:Quantity {
    xsd:integer
  }

UnitPrice =
  element docset:UnitPrice {
    xsd:decimal
  }

Kind =
  element docset:Kind {
    ( "a" | "b" )
  }

Tags =
  element docset:Tags {
    Tag*
  }

Tag =
  element docset:Tag {
    text
  }
"""


def _loc(page: int = 1, box: list[int] | None = None) -> dict[str, Any]:
    return {"page_number": page, "bounding_box": box if box is not None else [10, 10, 50, 20]}


def _contract() -> dict[str, Any]:
    return {
        "Contract": {
            "VendorName": {"text": "Acme", "locations": [_loc()]},
            "LineItems": [
                {
                    "Quantity": {"text": "2", "value": "2", "locations": [_loc()]},
                    "UnitPrice": {
                        "text": "$5",
                        "value": "5",
                        "locations": [_loc(box=[60, 10, 90, 20])],
                    },
                },
            ],
            "Kind": {"text": "A", "value": "a", "locations": [_loc()]},
        }
    }


def _validate(output: Any, values: dict[str, Any] | None = None, **kw: Any) -> None:
    if values is not None:
        output = ExtractorOutput(values=values)
    validate_extractor_output(
        output,
        vocab=parse_rnc(_CONTRACT_RNC),
        page_count=kw.pop("page_count", 2),
        page_size=kw.pop("page_size", lambda _p: (100, 100)),
    )


def test_validate_accepts_a_good_tree_and_nothing_found() -> None:
    _validate(None, _contract())
    _validate(None, {})
    _validate(None, {"Contract": None})
    # Unprinted values with provenance, and evidence with boxes, pass.
    tree = _contract()
    tree["Contract"]["VendorName"] = {
        "text": "Acme",
        "method": "inferred",
        "inputs": ["LineItems[0].Quantity=2"],
        "evidence": [{"text": "Acme Co", "locations": [_loc()]}],
    }
    _validate(None, tree)
    # A calculated value may carry the expression it was computed with.
    tree["Contract"]["VendorName"] = {
        "text": "2",
        "method": "calculated",
        "inputs": ["LineItems[0].Quantity=2"],
        "calculation": "$in[1]",
    }
    _validate(None, tree)


@pytest.mark.parametrize(
    ("mutate", "path"),
    [
        (lambda t: t.__setitem__("Extra", {"text": "x"}), "Extra: unknown key"),
        (lambda t: t["Contract"].__setitem__("Nope", {"text": "x"}), "Contract.Nope: unknown key"),
        (lambda t: t["Contract"].__setitem__("VendorName", "Acme"), "Contract.VendorName: a field"),
        (lambda t: t["Contract"].__setitem__("LineItems", {}), "Contract.LineItems: a collection"),
        (lambda t: t["Contract"]["LineItems"].append("x"), "Contract.LineItems[1]: an entry"),
        (lambda t: t["Contract"]["LineItems"].append(None), "Contract.LineItems[1]: an entry"),
        (
            lambda t: t["Contract"].__setitem__("Tags", [None, {"text": "x"}]),
            "Contract.Tags[0]: an entry",
        ),
        (lambda t: t["Contract"].__setitem__("Tags", ["x"]), "Contract.Tags[0]: a field"),
        (lambda t: t["Contract"]["VendorName"].__setitem__("text", 3), "Contract.VendorName.text"),
        (
            lambda t: t["Contract"]["VendorName"].__setitem__("value", 3),
            "Contract.VendorName.value",
        ),
        (lambda t: t["Contract"]["VendorName"].__setitem__("bogus", 3), "VendorName.bogus"),
        (lambda t: t["Contract"]["VendorName"].__setitem__("method", "guessed"), ".method"),
        (lambda t: t["Contract"]["VendorName"].__setitem__("inputs", []), ".inputs"),
        (
            lambda t: t["Contract"].__setitem__(
                "VendorName",
                {"text": "2", "method": "calculated", "inputs": ["Kind"], "calculation": 3},
            ),
            "VendorName.calculation: must be a non-empty string",
        ),
        (
            lambda t: t["Contract"].__setitem__(
                "VendorName",
                {"text": "2", "method": "calculated", "inputs": ["Kind"], "calculation": " "},
            ),
            "VendorName.calculation: must be a non-empty string",
        ),
        (
            lambda t: t["Contract"].__setitem__(
                "VendorName",
                {"text": "2", "method": "inferred", "inputs": ["Kind"], "calculation": "$in[1]"},
            ),
            'VendorName.calculation: needs method "calculated"',
        ),
        (
            lambda t: t["Contract"]["VendorName"].__setitem__("calculation", "$in[1]"),
            'VendorName.calculation: needs method "calculated"',
        ),
        (
            lambda t: t["Contract"]["VendorName"].__setitem__(SUPPLIED_INPUTS_KEY, [{"id": "a"}]),
            "VendorName.supplied_inputs: must be a list of {id, evidence}",
        ),
        (
            lambda t: t["Contract"]["VendorName"].__setitem__(
                SUPPLIED_INPUTS_KEY, [{"id": 1, "evidence": False}]
            ),
            "VendorName.supplied_inputs: must be a list of {id, evidence}",
        ),
        (lambda t: t["Contract"]["VendorName"].__setitem__("locations", "x"), ".locations: must"),
        (
            lambda t: t["Contract"]["VendorName"]["locations"].append(3),
            "locations[1]: must be a dict",
        ),
        (
            lambda t: t["Contract"]["VendorName"]["locations"].append({"page_number": 3}),
            "locations[1].page_number: must be an int in 1..2",
        ),
        (
            lambda t: t["Contract"]["VendorName"]["locations"].append({"page_number": 1}),
            "locations[1].bounding_box: must be four ints",
        ),
        (
            lambda t: t["Contract"]["VendorName"]["locations"].append(_loc(box=[10, 10, 5, 20])),
            "bounding_box: needs left < right",
        ),
        (
            lambda t: t["Contract"]["VendorName"]["locations"].append(_loc(box=[10, 10, 50, 120])),
            "bounding_box: outside the page",
        ),
        (
            lambda t: t["Contract"]["VendorName"].__setitem__("evidence", [{"text": "x"}]),
            "VendorName.evidence[0]: must be {text, locations}",
        ),
        (
            lambda t: t["Contract"]["VendorName"].__setitem__(
                "evidence", [{"text": "x", "locations": [_loc()], "value": 3}]
            ),
            "VendorName.evidence[0].value: must be a string",
        ),
        (
            lambda t: t["Contract"]["VendorName"].__setitem__(
                "evidence", [{"text": "x", "locations": [_loc()], "type": "xs:decimal"}]
            ),
            "VendorName.evidence[0].type: must be an XSD type name with no prefix",
        ),
        (
            lambda t: t["Contract"]["LineItems"][0]["Quantity"]["locations"].append(_loc(page=0)),
            "Contract.LineItems[0].Quantity.locations[1].page_number",
        ),
    ],
)
def test_validate_rejects_each_rule_with_its_path(mutate: Any, path: str) -> None:
    tree = _contract()
    mutate(tree)
    with pytest.raises(ExtractorOutputInvalid) as exc:
        _validate(None, tree)
    assert path in str(exc.value)


def test_validate_rejects_non_output_and_non_dict_and_non_json() -> None:
    with pytest.raises(ExtractorOutputInvalid, match="must return an ExtractorOutput"):
        _validate({"title": {"text": "x"}})
    with pytest.raises(ExtractorOutputInvalid, match="values must be a dict"):
        _validate(ExtractorOutput(values=[]))  # type: ignore[arg-type]
    with pytest.raises(ExtractorOutputInvalid, match="JSON-serializable"):
        _validate(
            None, {"Contract": {"VendorName": {"text": "x", "locations": [_loc()], "value": {1}}}}
        )


def test_validate_lists_at_most_ten_problems() -> None:
    tree = {"Contract": {f"Bad{i}": {"text": "x"} for i in range(13)}}
    with pytest.raises(ExtractorOutputInvalid) as exc:
        _validate(None, tree)
    message = str(exc.value)
    assert "13 problems" in message and "and 3 more" in message
    assert message.count("unknown key") == 10


def test_validate_skips_the_box_bounds_when_the_page_size_is_unknown() -> None:
    tree = _contract()
    tree["Contract"]["VendorName"]["locations"] = [_loc(box=[10, 10, 500, 500])]
    _validate(None, tree, page_size=lambda _p: None)


def test_vocabulary_problems_reports_instead_of_pruning() -> None:
    vocab = parse_rnc(_CONTRACT_RNC)
    assert vocabulary_problems(_contract(), vocab) == []
    assert vocabulary_problems({"Contract": {"Other": {}}}, vocab) == [
        "Contract.Other: unknown key"
    ]


def test_phase1_shaped_tree_fails_as_grounded_output() -> None:
    """The seam: a phase-1 tree (pages, no boxes) is not a GROUNDED output."""
    with pytest.raises(ExtractorOutputInvalid, match="bounding_box"):
        _validate(
            None, {"Contract": {"VendorName": {"text": "Acme", "locations": [{"page_number": 1}]}}}
        )


def test_output_json_round_trip() -> None:
    out = ExtractorOutput(
        values=_contract(), model="m", usage={"cost_usd": 0.5}, stats={"k": [1]}, tool_calls=2
    )
    assert output_from_json(output_to_json(out)) == out
    named = output_to_json(out, extractor="first")
    assert output_from_json(named, extractor="first") == out
    # Another extractor's record is not this one's output.
    assert output_from_json(named, extractor="second") is None


def test_a_record_holds_values_only_and_one_without_an_xml_key_loads() -> None:
    record = {
        "extractor": "first",
        "values": _contract(),
        "model": "m",
        "usage": None,
        "stats": None,
        "tool_calls": 1,
    }
    out = ExtractorOutput(values=_contract(), model="m", tool_calls=1)
    assert output_from_json(json.dumps(record).encode(), extractor="first") == out
    assert json.loads(output_to_json(out, extractor="first")) == record
    # An XML output is not recordable: it would replay as an output with neither form.
    with pytest.raises(ValueError, match="holds values"):
        output_to_json(ExtractorOutput(xml=_CONTRACT_XML), extractor="first")


# ---------------------------------------------------------------------------
# The XML form
# ---------------------------------------------------------------------------


def _vendor(attrs: str = 'dg:origin="1 10 10 50 20"', text: str = "Acme") -> str:
    return (
        f"<docset:Contract><docset:VendorName {attrs}>{text}</docset:VendorName></docset:Contract>"
    )


#: :func:`_contract` as a DGML document.
_CONTRACT_XML = dgml_doc(
    """
    <docset:Contract>
      <docset:VendorName dg:origin="1 10 10 50 20">Acme</docset:VendorName>
      <docset:LineItems>
        <docset:LineItem>
          <docset:Quantity dg:value="2" dg:origin="1 10 10 50 20">2</docset:Quantity>
          <docset:UnitPrice dg:value="5" dg:origin="1 60 10 90 20">$5</docset:UnitPrice>
        </docset:LineItem>
      </docset:LineItems>
      <docset:Kind dg:value="a" dg:origin="1 10 10 50 20">A</docset:Kind>
    </docset:Contract>
    """
)


def test_xml_is_keyword_only_and_the_other_fields_keep_their_positions() -> None:
    assert ExtractorOutput({"a": 1}, "m") == ExtractorOutput(values={"a": 1}, model="m")
    with pytest.raises(TypeError):
        ExtractorOutput({}, "m", None, None, 0, "<a/>")  # type: ignore[misc]


def test_an_xml_output_converts_to_the_tree_and_is_checked_the_same() -> None:
    vocab = parse_rnc(_CONTRACT_RNC)
    for xml in (_CONTRACT_XML, _CONTRACT_XML.encode()):
        assert output_values(ExtractorOutput(xml=xml), vocab=vocab) == _contract()
        _validate(ExtractorOutput(xml=xml))
    # Bytes may declare their encoding; text may not (below).
    declared = '<?xml version="1.0" encoding="ISO-8859-1"?>' + dgml_doc(_vendor(text="Café"))
    tree = output_values(ExtractorOutput(xml=declared.encode("iso-8859-1")), vocab=vocab)
    assert tree["Contract"]["VendorName"]["text"] == "Café"


def test_an_xml_outputs_evidence_chunk_becomes_evidence() -> None:
    xml = dgml_doc(
        '<dg:chunk xml:id="c1" dg:origin="1 10 10 50 20">Acme Co</dg:chunk>'
        + _vendor('dg:inputs="#c1" dg:method="inferred"')
    )
    tree = output_values(ExtractorOutput(xml=xml), vocab=parse_rnc(_CONTRACT_RNC))
    assert tree == {
        "Contract": {
            "VendorName": {
                "text": "Acme",
                "method": "inferred",
                "evidence": [{"text": "Acme Co", "locations": [_loc()]}],
            }
        }
    }
    _validate(ExtractorOutput(xml=xml))


@pytest.mark.parametrize(
    ("output", "match"),
    [
        (ExtractorOutput(), "neither values nor xml"),
        (ExtractorOutput(values={}, xml=_CONTRACT_XML), "both values and xml"),
        (ExtractorOutput(xml=3), "xml must be bytes or str, got int"),  # type: ignore[arg-type]
        (ExtractorOutput(xml="<a><b></a>"), "xml is not well-formed XML"),
        (ExtractorOutput(xml=b""), "xml is not well-formed XML"),
        (ExtractorOutput(xml=dgml_doc(_vendor(), head="<!DOCTYPE c>")), "xml has a DOCTYPE"),
        (
            ExtractorOutput(
                xml=dgml_doc(_vendor(text="A&a;e"), head='<!DOCTYPE c [<!ENTITY a "cm">]>').encode()
            ),
            "xml has a DOCTYPE",
        ),
        (
            ExtractorOutput(xml='<?xml version="1.0" encoding="utf-8"?>' + _CONTRACT_XML),
            "xml cannot be parsed as text: .*encoding declaration",
        ),
        # Not "nothing found": an error document, an empty root, a document
        # tree alone, and another URI for ``dg``.
        (ExtractorOutput(xml="<error>rate limited</error>"), "xml has no dg:extraction element"),
        (ExtractorOutput(xml=f'<dg:chunk xmlns:dg="{DG_NS}"/>'), "xml has no dg:extraction"),
        (
            ExtractorOutput(xml=dgml_doc(_vendor()).replace("dg:extraction>", "dg:chunk>")),
            "xml has no dg:extraction",
        ),
        (
            ExtractorOutput(xml=dgml_doc(_vendor()).replace(DG_NS, "http://dgml.io/ns/dg")),
            "xml has no dg:extraction",
        ),
    ],
)
def test_an_output_that_is_not_one_readable_form_is_invalid(
    output: ExtractorOutput, match: str
) -> None:
    with pytest.raises(ExtractorOutputInvalid, match=match):
        _validate(output)


@pytest.mark.parametrize(
    ("body", "problem"),
    [
        ("<docset:Extra>x</docset:Extra>", "Extra: unknown key"),
        # An evidence chunk nothing names is a top-level element like any other.
        ('<dg:chunk xml:id="c1" dg:origin="1 10 10 50 20">x</dg:chunk>', "chunk: unknown key"),
        (_vendor('dg:origin="1 10 10 50 120"'), "bounding_box: outside the page"),
        (_vendor('dg:origin="3 10 10 50 20"'), "page_number: must be an int in 1..2"),
        (_vendor('dg:origin="1 50 10 10 20"'), "bounding_box: needs left < right"),
        # What the converter would read past: a box that is not five whole
        # numbers, and a child element, which ends the text it reads.
        (
            _vendor('dg:origin="1 10.5 10 50 20; 1 60 10 90 20"'),
            "Contract.VendorName: dg:origin box '1 10.5 10 50 20' is not five whole numbers",
        ),
        (_vendor('dg:origin="1,10,10,50,20"'), "dg:origin box '1,10,10,50,20' is not five"),
        (_vendor('dg:origin="1 10 10 50"'), "dg:origin box '1 10 10 50' is not five"),
        (
            '<dg:chunk xml:id="c1" dg:origin="1 10 10 50 2x">Acme Co</dg:chunk>'
            + _vendor('dg:inputs="#c1" dg:method="inferred"'),
            "dg:chunk #c1: dg:origin box '1 10 10 50 2x' is not five whole numbers",
        ),
        (
            '<dg:chunk xml:id="c1" dg:origin="1 10 10 50 20">Acme <b>Co</b> Ltd</dg:chunk>'
            + _vendor('dg:inputs="#c1" dg:method="inferred"'),
            "dg:chunk #c1: holds a <b> element; an evidence chunk holds text only",
        ),
        (
            _vendor(text="Acme <b>Corp</b> Inc"),
            "Contract.VendorName: holds a <b> element; a value's element holds text only",
        ),
        (
            _vendor(
                'dg:inputs="#c1" dg:method="inferred"',
                '<dg:chunk xml:id="c1" dg:origin="1 10 10 50 20">Acme Co</dg:chunk>Acme',
            ),
            "Contract.VendorName: holds a <chunk> element",
        ),
    ],
)
def test_an_xml_outputs_tree_gets_the_rules_of_the_values_form(body: str, problem: str) -> None:
    with pytest.raises(ExtractorOutputInvalid) as exc:
        _validate(ExtractorOutput(xml=dgml_doc(body)))
    assert problem in str(exc.value)


def test_an_xml_outputs_text_is_read_past_comments_and_instructions() -> None:
    vocab = parse_rnc(_CONTRACT_RNC)
    for text in ("Acme <!-- c -->Corp", "Acme <?x y?>Corp", "<!-- c -->Acme Corp", "Acme Corp"):
        xml = dgml_doc("<!-- c -->" + _vendor(text=text + "<!-- c -->"))
        tree = output_values(ExtractorOutput(xml=xml), vocab=vocab)
        assert tree["Contract"]["VendorName"]["text"] == "Acme Corp"


def test_an_xml_output_may_be_the_extraction_element_alone() -> None:
    xml = dgml_doc(_vendor()).replace("<dg:extraction>", "").replace("</dg:extraction>", "")
    xml = xml.replace("dg:chunk", "dg:extraction")
    tree = output_values(ExtractorOutput(xml=xml), vocab=parse_rnc(_CONTRACT_RNC))
    assert tree == {"Contract": {"VendorName": {"text": "Acme", "locations": [_loc()]}}}
    # A trailing separator is not a box.
    spaced = dgml_doc(_vendor('dg:origin=" 1 10 10 50 20 ; "'))
    assert output_values(ExtractorOutput(xml=spaced), vocab=parse_rnc(_CONTRACT_RNC)) == tree


def test_what_the_converter_leaves_out_of_an_xml_output() -> None:
    """Unlike the values form, which refuses each of these."""
    vocab = parse_rnc(_CONTRACT_RNC)

    def tree(body: str) -> Any:
        return output_values(ExtractorOutput(xml=dgml_doc(body)), vocab=vocab)

    # A ``dg:method`` that is not one of the three: the value reads as printed.
    assert tree(_vendor('dg:method="guessed"')) == {
        "Contract": {"VendorName": {"text": "Acme", "locations": []}}
    }
    # A nested element the schema does not declare, and all but the last of a
    # repeated one.
    body = _vendor(text="First") + _vendor().replace(
        "</docset:Contract>", "<docset:Nope>x</docset:Nope></docset:Contract>"
    )
    assert tree(body) == {"Contract": {"VendorName": {"text": "Acme", "locations": [_loc()]}}}
    # An id in a discarded repeat names nothing: the reference stays as
    # written, and does not become the same path in the one taken.
    body = _vendor('xml:id="x1" dg:origin="1 10 10 50 20"', "First") + _vendor().replace(
        "</docset:Contract>",
        '<docset:Kind dg:inputs="#x1" dg:method="inferred" dg:value="a">A</docset:Kind>'
        "</docset:Contract>",
    )
    assert tree(body)["Contract"] == {
        "VendorName": {"text": "Acme", "locations": [_loc()]},
        "Kind": {"text": "A", "value": "a", "inputs": ["#x1"], "method": "inferred"},
    }


# ---------------------------------------------------------------------------
# The GROUNDED run
# ---------------------------------------------------------------------------


def test_grounded_extractor_replaces_the_phases(workspace: Workspace, fake: str) -> None:
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    FakeExtractor.outputs[fid] = good_output(model="fake-model", tool_calls=3)
    with patch("litellm.completion", side_effect=AssertionError("no model call expected")):
        result = extract_values(workspace, ds_id, fid, config=_config(fake))

    assert FakeExtractor.calls == [fid]
    assert result.extractor == NAME
    assert result.model == "fake-model"
    assert result.tool_calls == 3
    assert result.values["title"]["locations"] == [
        {"page_number": 1, "bounding_box": HELLO_WORLD_BOX}
    ]
    xml = workspace.blobs.get_blob(result.xml_key).decode("utf-8")
    # The XML does not name the extractor; the result and stats do.
    assert "dg:extractor" not in xml
    vocab = parse_rnc(DocSetStore(workspace).get_schema(ds_id))
    assert dgml_xml_to_values(xml, vocab=vocab) == result.values
    stats = result.stats
    assert stats["model"] == "fake-model"
    ext = stats["extractor"]
    assert ext["provider"] == fake and ext["outcome"] == "ok" and ext["fell_back"] is False
    assert ext["boxes_verified"] == "applied" and ext["locations"] == 1
    # Plain strings in the stats, not the enum members the run holds.
    assert type(ext["outcome"]) is str and type(ext["boxes_verified"]) is str
    assert stats["matching"]["total_locations"] == 1
    assert stats["phases"]["phase3"]["page_calls"] == 0


def _without_durations(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _without_durations(v) for k, v in node.items() if not k.endswith("duration_s")}
    return [_without_durations(v) for v in node] if isinstance(node, list) else node


def test_an_xml_output_writes_what_the_equivalent_tree_writes(
    workspace: Workspace, fake: str
) -> None:
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    telemetry: dict[str, Any] = {"model": "m", "tool_calls": 2, "usage": {"cost_usd": 0.5}}
    runs = []
    for output in (good_output(**telemetry), ExtractorOutput(xml=GOOD_XML, **telemetry)):
        FakeExtractor.outputs[fid] = output
        result = extract_values(workspace, ds_id, fid, config=_config(fake))
        assert result.extractor == NAME
        written = workspace.blobs.get_blob(result.xml_key)
        runs.append((result.values, written, _without_durations(result.stats)))
    assert runs[0] == runs[1]
    assert runs[1][0]["title"]["locations"] == [{"page_number": 1, "bounding_box": HELLO_WORLD_BOX}]
    assert runs[1][2]["extractor"]["usage"] == {"cost_usd": 0.5}


def test_request_carries_the_docset_and_reads_content_on_each_call(
    workspace: Workspace, fake: str
) -> None:
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    extract_values(workspace, ds_id, fid, config=_config(fake))
    (request,) = FakeExtractor.requests
    assert request.docset_id == ds_id
    assert request.file_id == fid and request.page_count == 1
    assert request.original_filename == "doc.pdf"
    assert "element docset:title" in request.schema_rnc
    assert "title" in json.dumps(request.schema)
    assert request.guidance is None
    assert [t.name for t in request.vocab.roots] == ["title"]
    assert request.pdf() == b"%PDF-1.4 fake\n"
    assert [w["text"] for w in request.page_words(1)["words"]] == ["Hello", "world"]
    assert request.page_words(2)["words"] == []
    image = request.page_image(1)
    assert image is not None and image[1] == _png_header(1000, 1000)
    assert request.page_size(1) == (1000, 1000)
    # Nothing is cached on the request: a changed blob is what the next call reads.
    workspace.blobs.put_blob(layout.file_source_key(fid, "doc.pdf"), b"%PDF-1.4 new\n")
    assert request.pdf() == b"%PDF-1.4 new\n"
    assert "_ws" not in repr(request)


def test_dgml_never_reads_the_pdf_when_the_extractor_succeeds(
    workspace: Workspace, fake: str
) -> None:
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    with patch("dgml_core.grounded._pdf_bytes", side_effect=AssertionError("pdf read")):
        extract_values(workspace, ds_id, fid, config=_config(fake))


def test_verify_boxes_and_drop_unboxed_still_run(workspace: Workspace, fake: str) -> None:
    """A box whose words do not read as the text is rejected, and the value
    then dropped, exactly as for the model's boxes."""
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    FakeExtractor.outputs[fid] = ExtractorOutput(
        values={"title": {"text": "Goodbye", "locations": [_loc(box=HELLO_WORLD_BOX)]}}
    )
    result = extract_values(workspace, ds_id, fid, config=_config(fake))
    assert result.values == {}
    assert result.stats["matching"]["rejected_boxes"] == 1
    assert result.stats["matching"]["dropped_unboxed_values"] == 1


@pytest.mark.parametrize("batch", [False, True])
def test_self_verifying_extractor_keeps_its_boxes_and_reports_the_counts(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch, batch: bool
) -> None:
    """The same under ``--batch``, where the run's one instance stays in the
    batch driver and each file's run has none."""
    provider = install(monkeypatch, SelfVerifyingExtractor)
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    # Normalized text the page does not print, on a box the extractor checked.
    SelfVerifyingExtractor.outputs[fid] = ExtractorOutput(
        values={"title": {"text": "2024-01-05", "locations": [_loc(box=HELLO_WORLD_BOX)]}}
    )
    if batch:
        _backend()
        many = extract_values_many(
            workspace, ds_id, [fid], config=_config(provider), batch=True, poll_interval_s=0
        )
        outcome = many.outcomes[fid]
        assert not isinstance(outcome, Exception)
        result = outcome
    else:
        result = extract_values(workspace, ds_id, fid, config=_config(provider))
    assert result.values["title"]["text"] == "2024-01-05"
    assert result.values["title"]["locations"] == [
        {"page_number": 1, "bounding_box": HELLO_WORLD_BOX}
    ]
    assert result.stats["extractor"]["boxes_verified"] == "reported"
    assert result.stats["matching"]["rejected_boxes"] == 1
    assert result.stats["matching"]["dropped_unboxed_values"] == 0


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("keep", [False, True])
def test_an_extractors_value_whose_box_is_rejected_is_dropped_even_with_keep_unboxed(
    workspace: Workspace, fake: str, keep: bool, batch: bool
) -> None:
    """A box the text-layer check rejects leaves the extractor's value with a
    page and no box: dropped and listed, as dgml's own are. The page's words
    contradicted it, so ``keep_unboxed_values`` (for values grounding never
    boxed) does not keep it."""
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    FakeExtractor.outputs[fid] = ExtractorOutput(
        values={"title": {"text": "Goodbye", "locations": [_loc(box=HELLO_WORLD_BOX)]}}
    )
    config = dataclasses.replace(_config(fake), keep_unboxed_values=keep)
    with patch("litellm.completion", side_effect=AssertionError("no model call expected")):
        if batch:
            _backend()
            many = extract_values_many(
                workspace, ds_id, [fid], config=config, batch=True, poll_interval_s=0
            )
            outcome = many.outcomes[fid]
            assert not isinstance(outcome, Exception)
            result = outcome
        else:
            result = extract_values(workspace, ds_id, fid, config=config)
    assert result.extractor == NAME
    matching = result.stats["matching"]
    assert matching["rejected_boxes"] == 1
    xml = workspace.blobs.get_blob(result.xml_key).decode("utf-8")
    assert result.values == {}
    assert "Goodbye" not in xml
    assert (matching["dropped_unboxed_values"], matching["dropped_unboxed"]) == (
        1,
        ["title=Goodbye"],
    )
    assert (matching["kept_unboxed_values"], matching["kept_unboxed"]) == (0, [])


def test_keep_unboxed_values_does_not_admit_an_extractors_value_with_no_box(
    workspace: Workspace, fake: str
) -> None:
    """The setting reaches only a value dgml's own check left unboxed. A
    printed value the extractor returns with a page and no box is refused by
    validation before the drop, even with the setting on."""
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    FakeExtractor.outputs[fid] = ExtractorOutput(
        values={"title": {"text": "Hello world", "locations": [{"page_number": 1}]}}
    )
    config = dataclasses.replace(_config(fake, fallback=False), keep_unboxed_values=True)
    with patch("litellm.completion", side_effect=AssertionError("no model call expected")):
        with pytest.raises(ExtractorOutputInvalid, match=r"title\.locations\[0\]\.bounding_box"):
            extract_values(workspace, ds_id, fid, config=config)
    assert not workspace.blobs.blob_exists(layout.dgml_xml_key(ds_id, fid, "doc"))


def test_keep_unboxed_values_does_not_keep_an_extractors_value_with_empty_locations(
    workspace: Workspace, fake: str
) -> None:
    """``locations: []`` passes validation (there is no location to check)
    but names no page, so normalization reads the value as bare: it is
    dropped as unsupported, and the setting does not keep it."""
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    FakeExtractor.outputs[fid] = ExtractorOutput(
        values={"title": {"text": "Hello world", "locations": []}}
    )
    config = dataclasses.replace(_config(fake), keep_unboxed_values=True)
    with patch("litellm.completion", side_effect=AssertionError("no model call expected")):
        result = extract_values(workspace, ds_id, fid, config=config)
    matching = result.stats["matching"]
    assert result.values == {}
    assert matching["dropped_unboxed"] == ["title=Hello world (unsupported)"]
    assert (matching["unsupported_values"], matching["kept_unboxed"]) == (1, [])


def test_provenance_is_normalized_like_the_models(workspace: Workspace, fake: str) -> None:
    """A boxed leaf loses a stray ``method``; an empty ``value`` goes."""
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    tree = good_values()
    tree["title"]["method"] = "inferred"
    tree["title"]["value"] = ""
    FakeExtractor.outputs[fid] = ExtractorOutput(values=tree)
    result = extract_values(workspace, ds_id, fid, config=_config(fake))
    assert "method" not in result.values["title"] and "value" not in result.values["title"]
    # The extractor's own tree is untouched: dgml worked on a copy.
    assert tree["title"]["method"] == "inferred"


def _word_count_output(inputs: list[str], calculation: str) -> ExtractorOutput:
    """The `title` tree plus a calculated `word_count` carrying *calculation*."""
    tree = good_values()
    tree["word_count"] = {
        "text": "2",
        "value": "2",
        "method": "calculated",
        "inputs": inputs,
        "calculation": calculation,
    }
    return ExtractorOutput(values=tree)


def test_a_calculation_is_written_as_the_extractor_returned_it(
    workspace: Workspace, fake: str
) -> None:
    """A calculated value's ``calculation`` is written as ``dg:calculation``
    (DGML 0.72) and read back from the XML."""
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    DocSetStore(workspace).set_schema(ds_id, _COMPUTED_RNC)
    expression = "count(tokenize($in[1]))"
    FakeExtractor.outputs[fid] = _word_count_output(["title=Hello world"], expression)
    with patch("litellm.completion", side_effect=AssertionError("no model call expected")):
        result = extract_values(workspace, ds_id, fid, config=_config(fake))

    assert result.values["word_count"]["calculation"] == expression
    xml = workspace.blobs.get_blob(result.xml_key).decode("utf-8")
    assert f'dg:inputs="#title" dg:method="calculated" dg:calculation="{expression}"' in xml
    vocab = parse_rnc(DocSetStore(workspace).get_schema(ds_id))
    assert dgml_xml_to_values(xml, vocab=vocab) == result.values


def test_a_calculation_is_not_written_when_dgml_drops_an_input(
    workspace: Workspace, fake: str
) -> None:
    """dgml does not parse the expression, so it cannot tell which inputs it
    reads: an input that does not resolve is dropped from ``dg:inputs`` (and
    counted), and the expression, written against both, is left out."""
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    DocSetStore(workspace).set_schema(ds_id, _COMPUTED_RNC)
    expression = "count(tokenize($in[1])) + count($in[2])"
    FakeExtractor.outputs[fid] = _word_count_output(["title=Hello world", "subtitle"], expression)
    result = extract_values(workspace, ds_id, fid, config=_config(fake))

    xml = workspace.blobs.get_blob(result.xml_key).decode("utf-8")
    assert 'dg:inputs="#title" dg:method="calculated">' in xml
    assert "dg:calculation" not in xml
    assert result.stats["matching"]["dropped_inputs"] == 1


#: A calculated word count as an extractor's XML: an evidence chunk listed
#: ahead of the field, ids that are not dgml's, and an expression that counts
#: on both (``$in[1]`` is the chunk, ``$t1`` the title).
_SUPPLIED_INPUTS = (
    'dg:inputs="#c1; #t1" dg:method="calculated" dg:calculation="count(($in[1], $t1))"'
)
_SUPPLIED_XML = dgml_doc(
    '<docset:title xml:id="t1" dg:origin="1 100 210 290 242">Hello world</docset:title>'
    '<dg:chunk xml:id="c1" dg:origin="1 100 210 290 242">Hello world</dg:chunk>'
    f'<docset:word_count dg:value="2" {_SUPPLIED_INPUTS}>2</docset:word_count>'
)


def test_an_xml_outputs_calculation_keeps_the_inputs_it_was_written_against(
    workspace: Workspace, fake: str
) -> None:
    """dgml writes its own XML from the converted tree. For a value with
    ``dg:calculation`` it keeps the ``dg:inputs`` order and the ``xml:id``\\s
    the extractor's XML had, so the expression still means what it did."""
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    DocSetStore(workspace).set_schema(ds_id, _COMPUTED_RNC)
    FakeExtractor.outputs[fid] = ExtractorOutput(xml=_SUPPLIED_XML)
    with patch("litellm.completion", side_effect=AssertionError("no model call expected")):
        result = extract_values(workspace, ds_id, fid, config=_config(fake))

    xml = workspace.blobs.get_blob(result.xml_key).decode("utf-8")
    assert _SUPPLIED_INPUTS in xml
    assert '<docset:title xml:id="t1"' in xml and '<dg:chunk xml:id="c1"' in xml
    # The values returned are the file's: the writer's key is not among them.
    word_count = result.values["word_count"]
    assert SUPPLIED_INPUTS_KEY not in word_count
    assert (word_count["inputs"], len(word_count["evidence"])) == (["title"], 1)
    vocab = parse_rnc(DocSetStore(workspace).get_schema(ds_id))
    assert dgml_xml_to_values(xml, vocab=vocab) == result.values


def test_an_xml_outputs_chunk_keeps_its_type_and_value(workspace: Workspace, fake: str) -> None:
    """A ``dg:calculation`` reads a chunk's typed value, not its text, so the
    chunk's ``xsi:type`` and ``dg:value`` go through the whole run: the
    conversion, the normalization, the box check and the write."""
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    DocSetStore(workspace).set_schema(ds_id, _COMPUTED_RNC)
    typed = (
        '<dg:chunk xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xml:id="c1" '
        'xsi:type="integer" dg:value="2"'
    )
    assert _SUPPLIED_XML.count('<dg:chunk xml:id="c1"') == 1
    FakeExtractor.outputs[fid] = ExtractorOutput(
        xml=_SUPPLIED_XML.replace('<dg:chunk xml:id="c1"', typed)
    )
    result = extract_values(workspace, ds_id, fid, config=_config(fake))

    xml = workspace.blobs.get_blob(result.xml_key).decode("utf-8")
    assert (
        '<dg:chunk xml:id="c1" xsi:type="integer" dg:value="2" '
        'dg:origin="1 100 210 290 242">Hello world</dg:chunk>'
    ) in xml
    (item,) = result.values["word_count"]["evidence"]
    assert (item["text"], item["type"], item["value"]) == ("Hello world", "integer", "2")
    vocab = parse_rnc(DocSetStore(workspace).get_schema(ds_id))
    assert dgml_xml_to_values(xml, vocab=vocab) == result.values


def test_a_job_record_keeps_an_xml_outputs_supplied_inputs_for_the_replay(
    workspace: Workspace, fake: str
) -> None:
    """A record holds the converted tree, never the XML, so the tree carries
    what the writer needs: a resumed job writes the file the first run wrote."""
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    DocSetStore(workspace).set_schema(ds_id, _COMPUTED_RNC)
    FakeExtractor.outputs[fid] = ExtractorOutput(xml=_SUPPLIED_XML)
    config = dataclasses.replace(
        _config(fake, fallback=False), values_model="nobatchprovider/some-model"
    )

    def written() -> str:
        result = extract_values(workspace, ds_id, fid, config=config)
        return workspace.blobs.get_blob(result.xml_key).decode("utf-8")

    session = start_session(workspace, command="x", argv=["x"], job_id=None, wait=True)
    first = written()
    session.persist()
    recorded = session.recorded_input(f"extractor/{ds_id}/{fid}.json")
    assert recorded is not None
    assert json.loads(recorded)["values"]["word_count"][SUPPLIED_INPUTS_KEY] == [
        {"id": "c1", "evidence": True},
        {"id": "t1", "evidence": False},
    ]
    session.close(BatchPending(session.job_id, submitted_batches=0, requests_in_flight=0))

    resumed = start_session(workspace, command="x", argv=["x"], job_id=session.job_id, wait=True)
    assert written() == first and _SUPPLIED_INPUTS in first
    resumed.close(None)
    assert FakeExtractor.calls == [fid]  # the resume replayed the record


def test_telemetry_is_merged_and_carried(workspace: Workspace, fake: str) -> None:
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    FakeExtractor.outputs[fid] = good_output(
        usage={"cost_usd": 0.25, "prompt_tokens": 10, "completion_tokens": 2},
        stats={"retries": 1},
    )
    result = extract_values(
        workspace, ds_id, fid, config=_config(fake), record_usage=True, write_stats=True
    )
    assert result.usage["cost_usd"] == 0.25 and result.usage["prompt_tokens"] == 10
    ext = result.stats["extractor"]
    assert ext["usage"] == {"cost_usd": 0.25, "prompt_tokens": 10, "completion_tokens": 2}
    assert ext["details"] == {"retries": 1}
    assert result.stats["phases"]["phase1"]["cost_usd"] == 0.25
    (row,) = read_events(workspace)
    assert row["model"] == fake and row["cost_usd"] == 0.25
    assert row["context"]["extractor"] == NAME
    stored = workspace.docs.get_doc(layout.Collection.EXTRACTION_STATS, layout.pair_id(ds_id, fid))
    assert stored is not None and stored["extractor"]["details"] == {"retries": 1}


def test_bad_telemetry_is_dropped_with_a_warning_and_the_values_kept(
    workspace: Workspace, fake: str, caplog: pytest.LogCaptureFixture
) -> None:
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    FakeExtractor.outputs[fid] = good_output(usage={"cost_usd": "lots"}, stats={"x": {1}})
    caplog.set_level(logging.WARNING, logger="dgml_core")
    result = extract_values(workspace, ds_id, fid, config=_config(fake))
    assert result.values["title"]["text"] == "Hello world"
    assert result.stats["extractor"]["usage"] is None
    assert result.stats["extractor"]["details"] is None
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2
    assert "dropping the extractor's usage" in warnings[0]
    assert "dropping the extractor's stats" in warnings[1]


def test_unset_values_key_only_fails_a_run_that_may_fall_back(
    workspace: Workspace, fake: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The values model's key is resolved at setup only when dgml's own phases
    can run: an extractor with ``fallback = false`` never needs it."""
    monkeypatch.delenv("DGML_TEST_UNSET_KEY", raising=False)
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)

    def config(fallback: bool) -> GroundedConfig:
        return dataclasses.replace(
            _config(fake, fallback=fallback), values_api_key_env="DGML_TEST_UNSET_KEY"
        )

    with pytest.raises(AuthError, match="DGML_TEST_UNSET_KEY"):
        extract_values(workspace, ds_id, fid, config=config(fallback=True))
    assert FakeExtractor.calls == []
    result = extract_values(workspace, ds_id, fid, config=config(fallback=False))
    assert result.extractor == NAME and FakeExtractor.calls == [fid]


def test_extractor_logs_go_through_the_dgml_core_logger(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)

    class Chatty(FakeExtractor):
        name: ClassVar[str] = "chatty"

        def extract(self, request: ExtractionRequest) -> ExtractorOutput:
            self.log().warning("hello from the extractor")
            logging.getLogger("my_pkg.extractors").warning("hello from a third-party logger")
            return super().extract(request)

    provider = install(monkeypatch, Chatty)
    # The CLI routes `dgml_core` only: a third-party module's own logger is not
    # under it, so capture what that logger would deliver.
    caplog.set_level(logging.INFO, logger="dgml_core")
    extract_values(workspace, ds_id, fid, config=_config(provider))
    under_dgml_core = [r for r in caplog.records if r.name.startswith("dgml_core")]
    assert any(
        r.name == "dgml_core.extractor.chatty" and r.getMessage() == "hello from the extractor"
        for r in under_dgml_core
    )
    assert not any(r.name == "my_pkg.extractors" for r in under_dgml_core)
    assert any("returned 1 locations" in r.getMessage() for r in under_dgml_core)


# ---------------------------------------------------------------------------
# Fallback
# ---------------------------------------------------------------------------


def test_fallback_on_raise_runs_the_phases_and_logs_once(
    workspace: Workspace, fake: str, caplog: pytest.LogCaptureFixture
) -> None:
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    FakeExtractor.outputs[fid] = RuntimeError("boom")
    caplog.set_level(logging.INFO, logger="dgml_core")
    with patch("litellm.completion", return_value=_phase1(_PHASE1_VALUES)) as completion:
        result = extract_values(workspace, ds_id, fid, config=_config(fake))
        second = extract_values(workspace, ds_id, fid, config=_config(fake))
    assert completion.call_count == 2
    assert result.extractor is None and result.model == DEFAULT_VALUES_MODEL
    assert result.values["title"]["locations"] == [
        {"page_number": 1, "bounding_box": HELLO_WORLD_BOX}
    ]
    xml = workspace.blobs.get_blob(result.xml_key).decode("utf-8")
    assert "dg:extractor" not in xml
    ext = result.stats["extractor"]
    assert ext["outcome"] == "failed" and ext["fell_back"] is True
    assert ext["error"] == "RuntimeError: boom"
    assert second.stats["extractor"]["fell_back"] is True

    fallback_lines = [
        r for r in caplog.records if "extracted with dgml's own pipeline" in r.getMessage()
    ]
    assert [r.levelno for r in fallback_lines] == [logging.WARNING, logging.INFO]
    assert (
        f"extractor {NAME} failed" in fallback_lines[0].getMessage()
        and "RuntimeError: boom" in fallback_lines[0].getMessage()
    )


class SchemaEditingExtractor(FakeExtractor):
    """Edits the request's schema and vocabulary in place, then fails."""

    name: ClassVar[str] = "schema_editing"

    def extract(self, request: ExtractionRequest) -> ExtractorOutput:
        request.schema["properties"].clear()
        request.vocab.roots.clear()
        raise RuntimeError("boom")


def test_the_fallback_uses_the_docsets_schema_whatever_the_extractor_did_to_its_copy(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = install(monkeypatch, SchemaEditingExtractor)
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    with patch("litellm.completion", return_value=_phase1(_PHASE1_VALUES)) as completion:
        result = extract_values(workspace, ds_id, fid, config=_config(provider))
    tools = json.dumps(completion.call_args.kwargs["tools"])
    assert '"title"' in tools
    assert result.values["title"]["text"] == "Hello world"


def test_a_different_error_class_warns_again(
    workspace: Workspace, fake: str, caplog: pytest.LogCaptureFixture
) -> None:
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    caplog.set_level(logging.WARNING, logger="dgml_core")
    with patch("litellm.completion", return_value=_phase1(_PHASE1_VALUES)):
        FakeExtractor.outputs[fid] = RuntimeError("boom")
        extract_values(workspace, ds_id, fid, config=_config(fake))
        FakeExtractor.outputs[fid] = ValueError("other")
        extract_values(workspace, ds_id, fid, config=_config(fake))
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2


def test_fallback_on_invalid_output(workspace: Workspace, fake: str) -> None:
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    FakeExtractor.outputs[fid] = ExtractorOutput(values={"nope": {"text": "x"}})
    with patch("litellm.completion", return_value=_phase1(_PHASE1_VALUES)):
        result = extract_values(workspace, ds_id, fid, config=_config(fake))
    assert result.extractor is None
    ext = result.stats["extractor"]
    assert ext["outcome"] == "invalid" and "nope: unknown key" in ext["error"]


@pytest.mark.parametrize(
    "xml",
    [
        "<a><b></a>",
        dgml_doc("", head="<!DOCTYPE c>"),
        '<?xml version="1.0" encoding="x"?><a/>',
        "<error>rate limited</error>",
    ],
)
def test_an_xml_output_dgml_cannot_read_falls_back_or_fails(
    workspace: Workspace, fake: str, xml: str
) -> None:
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    FakeExtractor.outputs[fid] = ExtractorOutput(xml=xml, usage={"cost_usd": 0.5})
    with patch("litellm.completion", return_value=_phase1(_PHASE1_VALUES)):
        result = extract_values(workspace, ds_id, fid, config=_config(fake))
    assert result.extractor is None and result.usage["cost_usd"] == 0.5
    ext = result.stats["extractor"]
    assert ext["outcome"] == "invalid" and "ExtractorOutput.xml" in ext["error"]

    with pytest.raises(ExtractorOutputInvalid, match=r"ExtractorOutput\.xml") as exc:
        extract_values(workspace, ds_id, fid, config=_config(fake, fallback=False))
    assert exc.value.code == "EXTRACTOR_OUTPUT_INVALID"
    assert str(exc.value).startswith(f"extractor {NAME} failed: ExtractorOutput.xml ")


def test_an_xml_output_with_unreadable_boxes_falls_back(workspace: Workspace, fake: str) -> None:
    """Not written with every value dropped, as boxes left out would be."""
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    FakeExtractor.outputs[fid] = ExtractorOutput(
        xml=GOOD_XML.replace("1 100 210 290 242", "1 100.0 210.0 290.0 242.0")
    )
    with patch("litellm.completion", return_value=_phase1(_PHASE1_VALUES)):
        result = extract_values(workspace, ds_id, fid, config=_config(fake))
    assert result.extractor is None
    ext = result.stats["extractor"]
    assert ext["outcome"] == "invalid" and "title: dg:origin box" in ext["error"]


def test_fallback_keeps_the_extractors_spend(workspace: Workspace, fake: str) -> None:
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    FakeExtractor.outputs[fid] = ExtractorOutput(
        values={"nope": {"text": "x"}}, usage={"cost_usd": 0.5}
    )
    with patch("litellm.completion", return_value=_phase1(_PHASE1_VALUES)):
        result = extract_values(workspace, ds_id, fid, config=_config(fake))
    assert result.usage["cost_usd"] == 0.5


def test_fallback_reads_the_pdf(workspace: Workspace, fake: str) -> None:
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    FakeExtractor.outputs[fid] = RuntimeError("boom")
    with (
        patch("litellm.completion", return_value=_phase1(_PHASE1_VALUES)),
        patch("dgml_core.grounded._pdf_bytes", wraps=_pdf_bytes) as reader,
    ):
        extract_values(workspace, ds_id, fid, config=_config(fake))
    assert reader.call_count == 1


def test_no_fallback_raises_with_usage_attached(workspace: Workspace, fake: str) -> None:
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    FakeExtractor.outputs[fid] = RuntimeError("boom")
    with patch("litellm.completion", side_effect=AssertionError("no model call expected")):
        with pytest.raises(ExtractorFailed, match="boom") as exc:
            extract_values(workspace, ds_id, fid, config=_config(fake, fallback=False))
    assert isinstance(exc.value, ValuesExtractionFailed)
    # A foreign exception is named by type; the message names the extractor.
    assert str(exc.value) == f"extractor {NAME} failed: RuntimeError: boom"
    assert exc.value.usage is not None and "duration_s" in exc.value.usage
    assert exc.value.stats is not None and exc.value.stats["extractor"]["outcome"] == "failed"
    # No model ran: the stats say so, and so does the usage row.
    assert exc.value.stats["model"] is None
    assert not workspace.blobs.blob_exists(layout.dgml_xml_key(ds_id, fid, "doc"))
    with pytest.raises(ExtractorFailed):
        extract_values(
            workspace, ds_id, fid, config=_config(fake, fallback=False), record_usage=True
        )
    (row,) = read_events(workspace)
    assert row["model"] is None and row["outcome"] == "error"
    assert row["context"]["extractor"] is None and "boom" in row["error"]

    FakeExtractor.outputs[fid] = ExtractorOutput(values={"nope": {"text": "x"}})
    with pytest.raises(ExtractorOutputInvalid, match="nope") as invalid:
        extract_values(workspace, ds_id, fid, config=_config(fake, fallback=False))
    assert str(invalid.value).startswith(f"extractor {NAME} failed: extractor output is invalid")

    # An ExtractorFailed the extractor raised itself keeps its message, prefixed
    # the same way and without a type name.
    FakeExtractor.outputs[fid] = ExtractorFailed("no recording for this file")
    with pytest.raises(ExtractorFailed) as own:
        extract_values(workspace, ds_id, fid, config=_config(fake, fallback=False))
    assert str(own.value) == f"extractor {NAME} failed: no recording for this file"
    assert own.value.code == "EXTRACTOR_FAILED"


def test_a_crashing_constructor_falls_back_or_fails(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = install(monkeypatch, CrashingInit)
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    with patch("litellm.completion", return_value=_phase1(_PHASE1_VALUES)):
        result = extract_values(workspace, ds_id, fid, config=_config(provider))
    assert result.extractor is None and result.stats["extractor"]["error"] == "RuntimeError: no SDK"
    # The fallback ran: the values model is what ran.
    assert result.model == DEFAULT_VALUES_MODEL and result.stats["model"] == DEFAULT_VALUES_MODEL
    with pytest.raises(ExtractorFailed, match="no SDK"):
        extract_values(workspace, ds_id, fid, config=_config(provider, fallback=False))


def test_an_interrupt_never_falls_back(workspace: Workspace, fake: str) -> None:
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    FakeExtractor.outputs[fid] = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        extract_values(workspace, ds_id, fid, config=_config(fake))


def test_extract_file_fallback_override(workspace: Workspace, fake: str) -> None:
    write_config(
        workspace,
        {
            "grounded": {
                "values_model": DEFAULT_VALUES_MODEL,
                "schema_model": DEFAULT_SCHEMA_MODEL,
            },
            "extractors": {NAME: {"provider": fake}},
        },
    )
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    FakeExtractor.outputs[fid] = RuntimeError("boom")
    with pytest.raises(ExtractorFailed):
        extract_file(workspace, ds_id, fid, extractor_fallback=False)
    # Workspace-wide, the override reaches every definition; narrowed, the docset's.
    assert extraction_config(workspace).extractor is None
    assert extraction_config(workspace, extractor_fallback=False).extractors[NAME].fallback is False
    narrowed = extraction_config(workspace, docset_id=ds_id, extractor_fallback=False)
    assert narrowed.extractor is not None and narrowed.extractor.fallback is False
    # The docset bound to none: nothing to override for it.
    _bind(workspace, ds_id, None)
    with pytest.raises(InvalidArgument, match="bound to no custom extractor"):
        extract_file(workspace, ds_id, fid, extractor_fallback=False)
    write_config(
        workspace,
        {"grounded": {"values_model": DEFAULT_VALUES_MODEL, "schema_model": DEFAULT_SCHEMA_MODEL}},
    )
    with pytest.raises(InvalidArgument, match="no custom extractor is configured"):
        extraction_config(workspace, extractor_fallback=False)


# ---------------------------------------------------------------------------
# Many files, synchronously
# ---------------------------------------------------------------------------


def _seed_many(workspace: Workspace, n: int) -> tuple[str, list[str]]:
    fids = [f"f{i:011d}" for i in range(n)]
    ds_id = _seed(workspace, fids[0])
    store = DocSetStore(workspace)
    for fid in fids[1:]:
        _seed_file(workspace, fid, filename=f"{fid}.pdf")
        _seed_page_text(workspace, fid, page=1)
        workspace.blobs.put_blob(layout.file_page_image_key(fid, 1), _png_header(1000, 1000))
        store.add_file(ds_id, fid)
    return ds_id, fids


def test_many_files_summarize_fallbacks_in_one_warning(
    workspace: Workspace, fake: str, caplog: pytest.LogCaptureFixture
) -> None:
    ds_id, fids = _seed_many(workspace, 7)
    for fid in fids:
        FakeExtractor.outputs[fid] = RuntimeError("boom")
    caplog.set_level(logging.INFO, logger="dgml_core")
    with patch("litellm.completion", return_value=_phase1(_PHASE1_VALUES)):
        many = extract_values_many(workspace, ds_id, fids, config=_config(fake))
    assert all(not isinstance(o, Exception) for o in many.outcomes.values())
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "RuntimeError for 7 files" in warnings[0]
    assert ", ".join(fids[:5]) in warnings[0] and "and 2 more" in warnings[0]
    assert fids[6] not in warnings[0]
    # --verbose still names every file.
    per_file = [
        r for r in caplog.records if r.levelno == logging.INFO and "falling back" in r.getMessage()
    ]
    assert len(per_file) == 7


# ---------------------------------------------------------------------------
# Batch mode
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _registry() -> Iterator[None]:
    saved = dict(batch_registry._REGISTRY)
    try:
        yield
    finally:
        batch_registry._REGISTRY.clear()
        batch_registry._REGISTRY.update(saved)


@pytest.fixture(autouse=True)
def _no_leaked_session() -> Iterator[None]:
    yield
    session = active_session()
    if session is not None:
        session.close(None)
    assert llm._SYNC_RECORDER is None


def _backend(responder: Any = None) -> FakeBackend:
    def answer(req: Any) -> Any:
        if responder is None:
            raise AssertionError("no model request expected")
        return responder(req.kwargs)

    backend = FakeBackend(answer)
    register_backend(provider_of(DEFAULT_VALUES_MODEL), lambda _cfg: backend)
    return backend


def test_batch_with_an_extractor_makes_no_model_request(workspace: Workspace, fake: str) -> None:
    ds_id, fids = _seed_many(workspace, 3)
    backend = _backend()
    many = extract_values_many(
        workspace, ds_id, fids, config=_config(fake), batch=True, poll_interval_s=0
    )
    assert backend.submitted == []
    assert many.batch is not None and many.batch["requests"] == 0
    assert list(many.outcomes) == fids
    for outcome in many.outcomes.values():
        assert not isinstance(outcome, Exception) and outcome.extractor == NAME
    # One extract_many call over every pair, in input order; one construction.
    assert FakeExtractor.many_calls == [fids] and FakeExtractor.constructed == 1


def test_batch_fallback_pairs_get_a_phase1_unit(workspace: Workspace, fake: str) -> None:
    ds_id, fids = _seed_many(workspace, 3)
    FakeExtractor.outputs[fids[1]] = RuntimeError("boom")

    def respond(kwargs: dict[str, Any]) -> Any:
        return _phase1(_PHASE1_VALUES)

    backend = _backend(respond)
    many = extract_values_many(
        workspace, ds_id, fids, config=_config(fake), batch=True, poll_interval_s=0
    )
    assert len(backend.submitted) == 1  # phase 1 for the fallback pair only
    assert many.batch is not None and many.batch["requests"] == 1
    outcomes = many.outcomes
    assert [getattr(o, "extractor", "ERR") for o in outcomes.values()] == [NAME, None, NAME]


def test_batch_outcomes_apply_in_pair_order_when_the_pool_returns_out_of_order(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds_id, fids = _seed_many(workspace, 3)
    gate = threading.Barrier(3)

    class Slow(FakeExtractor):
        name: ClassVar[str] = "slow"

        def extract(self, request: ExtractionRequest) -> ExtractorOutput:
            gate.wait(timeout=5)  # all three in flight at once
            return super().extract(request)

    provider = install(monkeypatch, Slow)
    for fid in fids:
        Slow.outputs[fid] = ExtractorOutput(
            values={"title": {"text": "Hello world", "locations": [_loc(box=HELLO_WORLD_BOX)]}},
            model=f"model-{fid}",
        )
    _backend()
    many = extract_values_many(
        workspace,
        ds_id,
        fids,
        config=_config(provider, max_concurrency=3),
        batch=True,
        poll_interval_s=0,
    )
    assert [getattr(o, "model", "ERR") for o in many.outcomes.values()] == [
        f"model-{f}" for f in fids
    ]


def test_batch_honors_an_extract_many_override(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Bulk(FakeExtractor):
        name: ClassVar[str] = "bulk"

        def extract_many(
            self, requests: Sequence[ExtractionRequest], *, max_concurrency: int
        ) -> list[ExtractorOutput | Exception]:
            type(self).many_calls.append([r.file_id for r in requests])
            return [
                good_output() if i != 1 else RuntimeError("one bad") for i in range(len(requests))
            ]

    provider = install(monkeypatch, Bulk)
    ds_id, fids = _seed_many(workspace, 3)
    _backend(lambda kwargs: _phase1(_PHASE1_VALUES))
    many = extract_values_many(
        workspace, ds_id, fids, config=_config(provider), batch=True, poll_interval_s=0
    )
    assert Bulk.calls == []  # extract never called
    assert Bulk.many_calls == [fids]
    assert [getattr(o, "extractor", "ERR") for o in many.outcomes.values()] == [NAME, None, NAME]


def test_batch_extract_many_raising_fails_every_pair_or_falls_back(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Broken(FakeExtractor):
        name: ClassVar[str] = "broken"

        def extract_many(
            self, requests: Sequence[ExtractionRequest], *, max_concurrency: int
        ) -> list[ExtractorOutput | Exception]:
            raise RuntimeError("provider down")

    provider = install(monkeypatch, Broken)
    ds_id, fids = _seed_many(workspace, 2)
    _backend()
    many = extract_values_many(
        workspace,
        ds_id,
        fids,
        config=_config(provider, fallback=False),
        batch=True,
        poll_interval_s=0,
    )
    assert all(
        isinstance(o, ExtractorFailed) and "provider down" in str(o) for o in many.outcomes.values()
    )


def test_batch_wrong_length_from_extract_many_is_a_failure(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Short(FakeExtractor):
        name: ClassVar[str] = "short"

        def extract_many(
            self, requests: Sequence[ExtractionRequest], *, max_concurrency: int
        ) -> list[ExtractorOutput | Exception]:
            return [good_output()]

    provider = install(monkeypatch, Short)
    ds_id, fids = _seed_many(workspace, 2)
    _backend()
    many = extract_values_many(
        workspace,
        ds_id,
        fids,
        config=_config(provider, fallback=False),
        batch=True,
        poll_interval_s=0,
    )
    assert all(
        isinstance(o, ExtractorFailed) and "returned 1 outcomes for 2 requests" in str(o)
        for o in many.outcomes.values()
    )


def test_batch_with_an_unset_values_key_extracts_when_the_extractor_may_not_fall_back(
    workspace: Workspace, fake: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DGML_TEST_UNSET_KEY", raising=False)
    ds_id, fids = _seed_many(workspace, 2)
    _backend()
    config = dataclasses.replace(
        _config(fake, fallback=False), values_api_key_env="DGML_TEST_UNSET_KEY"
    )
    many = extract_values_many(workspace, ds_id, fids, config=config, batch=True, poll_interval_s=0)
    # The key is never read, so the run stays a batch run: one extract_many.
    assert many.batch == no_batch_block()
    for outcome in many.outcomes.values():
        assert not isinstance(outcome, Exception) and outcome.extractor == NAME
    assert FakeExtractor.many_calls == [fids]


def test_batch_with_an_unbatchable_values_model_extracts_when_the_extractor_may_not_fall_back(
    workspace: Workspace, fake: str
) -> None:
    """The values model is only checked for a batch backend when it may run."""
    ds_id, fids = _seed_many(workspace, 2)
    unbatchable = "nobatchprovider/some-model"
    may_fall_back = dataclasses.replace(_config(fake), values_model=unbatchable)
    with pytest.raises(BatchUnavailable):
        extract_values_many(
            workspace, ds_id, fids, config=may_fall_back, batch=True, poll_interval_s=0
        )

    config = dataclasses.replace(_config(fake, fallback=False), values_model=unbatchable)
    many = extract_values_many(workspace, ds_id, fids, config=config, batch=True, poll_interval_s=0)
    block = many.batch
    assert block is not None and block["provider"] is None and block["requests"] == 0
    for outcome in many.outcomes.values():
        assert not isinstance(outcome, Exception) and outcome.extractor == NAME
    assert FakeExtractor.many_calls == [fids]


def test_batch_job_with_no_executor_records_and_replays_outputs(
    workspace: Workspace, fake: str
) -> None:
    """With no executor the job still records each accepted output, and the
    resumed run replays them without calling the extractor again."""
    ds_id, fids = _seed_many(workspace, 2)
    config = dataclasses.replace(
        _config(fake, fallback=False), values_model="nobatchprovider/some-model"
    )
    argv = ["extraction", "extract", ds_id, "--all", "--batch"]
    session = start_session(
        workspace, command="extraction extract", argv=argv, job_id=None, wait=True
    )
    extract_values_many(workspace, ds_id, fids, config=config, batch=True, poll_interval_s=0)
    for fid in fids:
        assert session.recorded_input(f"extractor/{ds_id}/{fid}.json") is not None
    session.close(BatchPending(session.job_id, submitted_batches=0, requests_in_flight=0))

    resumed = start_session(
        workspace, command="extraction extract", argv=argv, job_id=session.job_id, wait=True
    )
    many = extract_values_many(workspace, ds_id, fids, config=config, batch=True, poll_interval_s=0)
    resumed.close(None)
    assert all(getattr(o, "extractor", None) == NAME for o in many.outcomes.values())
    assert FakeExtractor.many_calls == [fids]  # only the first run asked


@pytest.mark.parametrize("fallback", [True, False])
def test_bulk_classify_batch_checks_the_values_model_only_when_it_may_run(
    workspace: Workspace, fake: str, fallback: bool
) -> None:
    """`file add --batch` auto-extraction: an extractor that may not fall back
    needs no values-model executor, so an unbatchable values model is not
    refused, and the files are extracted with a zero `batch` block."""
    from dgml_core.auto_classification import _extract_assigned_batch, prepare_bulk_classify
    from dgml_core.classification import ClassificationConfig

    ds_id, fids = _seed_many(workspace, 2)
    _backend()
    write_config(
        workspace,
        {
            "grounded": {
                "values_model": "nobatchprovider/some-model",
                "schema_model": DEFAULT_SCHEMA_MODEL,
            },
            "extractors": {NAME: {"provider": fake, "fallback": fallback}},
        },
    )
    docsets = DocSetStore(workspace).list_all()
    config = ClassificationConfig(model=DEFAULT_VALUES_MODEL)
    if fallback:
        with pytest.raises(BatchUnavailable, match="nobatchprovider"):
            prepare_bulk_classify(workspace, config=config, docsets=docsets, poll_interval_s=0)
        return
    state = prepare_bulk_classify(workspace, config=config, docsets=docsets, poll_interval_s=0)
    assert state.grounded is not None and state.extractor is None
    assert state.extractor_error is None

    items: dict[tuple[str, str], dict[str, Any]] = {(ds_id, fid): {} for fid in fids}
    stats = _extract_assigned_batch(
        workspace, items, batch=state, write_stats=False, record_usage=False
    )
    assert stats is not None and stats["provider"] is None and stats["requests"] == 0
    assert stats["docset_ids"] == [ds_id]
    for block in items.values():
        assert block["extraction"]["error"] is None
        assert block["extraction"]["extractor"] == NAME
    assert FakeExtractor.many_calls == [fids]


def test_bulk_classify_batch_decides_per_docset(workspace: Workspace, fake: str) -> None:
    """The values model is checked when any docset with a schema may call it:
    here an unbound one does, so the unbatchable model is refused. Once that
    docset is bound too, the run needs no executor; a docset bound to a name
    the config does not define gets EXTRACTOR_NOT_CONFIGURED in its block,
    and the rest are extracted by their own extractor."""
    from dgml_core.auto_classification import _extract_assigned_batch, prepare_bulk_classify
    from dgml_core.classification import ClassificationConfig

    fid = "f1aaaaaaaaaa"
    first = _seed(workspace, fid)
    store = DocSetStore(workspace)
    other = store.create("Other")
    store.add_file(other.id, fid)
    store.set_schema(other.id, store.get_schema(first))
    _bind(workspace, other.id, None)
    _backend()
    write_config(
        workspace,
        {
            "grounded": {
                "values_model": "nobatchprovider/some-model",
                "schema_model": DEFAULT_SCHEMA_MODEL,
            },
            "extractors": {NAME: {"provider": fake, "fallback": False}},
        },
    )
    config = ClassificationConfig(model=DEFAULT_VALUES_MODEL)
    with pytest.raises(BatchUnavailable, match="nobatchprovider"):
        prepare_bulk_classify(workspace, config=config, docsets=store.list_all(), poll_interval_s=0)

    _bind(workspace, other.id, "undefined")
    state = prepare_bulk_classify(
        workspace, config=config, docsets=store.list_all(), poll_interval_s=0
    )
    assert state.extractor is None and state.extractor_error is None
    items: dict[tuple[str, str], dict[str, Any]] = {(first, fid): {}, (other.id, fid): {}}
    stats = _extract_assigned_batch(
        workspace, items, batch=state, write_stats=False, record_usage=False
    )
    assert stats is not None and stats["docset_ids"] == [first]
    assert items[(first, fid)]["extraction"]["extractor"] == NAME
    assert items[(other.id, fid)]["extraction"]["error"].startswith("EXTRACTOR_NOT_CONFIGURED")


@pytest.mark.parametrize("rebound_to", [None, "loose"])
def test_bulk_classify_batch_extracts_a_docset_rebound_after_prepare(
    workspace: Workspace, fake: str, rebound_to: str | None
) -> None:
    """The run was prepared when no docset could call the values model, so it
    has no values executor. A docset whose binding changed since (unbound, or
    bound to an extractor that may fall back) is extracted synchronously, as
    it is bound now, and its block carries no error."""
    from dgml_core.auto_classification import _extract_assigned_batch, prepare_bulk_classify
    from dgml_core.classification import ClassificationConfig

    ds_id, fids = _seed_many(workspace, 2)
    _backend()
    write_config(
        workspace,
        {
            "grounded": {
                "values_model": DEFAULT_VALUES_MODEL,
                "schema_model": DEFAULT_SCHEMA_MODEL,
            },
            "extractors": {
                NAME: {"provider": fake, "fallback": False},
                "loose": {"provider": fake, "fallback": True},
            },
        },
    )
    state = prepare_bulk_classify(
        workspace,
        config=ClassificationConfig(model=DEFAULT_VALUES_MODEL),
        docsets=DocSetStore(workspace).list_all(),
        poll_interval_s=0,
    )
    assert state.extractor is None and state.extractor_error is None

    _bind(workspace, ds_id, rebound_to)
    items: dict[tuple[str, str], dict[str, Any]] = {(ds_id, fid): {} for fid in fids}
    with patch("litellm.completion", return_value=_phase1(_PHASE1_VALUES)) as completion:
        stats = _extract_assigned_batch(
            workspace, items, batch=state, write_stats=False, record_usage=False
        )
    assert stats is None  # nothing went through a batch
    for block in items.values():
        assert block["extraction"]["error"] is None
        assert block["extraction"].get("extractor") == rebound_to
    if rebound_to is None:
        # dgml's own pipeline ran, one synchronous call per file.
        assert completion.call_count == len(fids) and FakeExtractor.calls == []
    else:
        assert completion.call_count == 0 and FakeExtractor.calls == fids
    from dgml_core.extraction import get_extracted_values

    for fid in fids:
        assert get_extracted_values(workspace, ds_id, fid)  # the values were written


def test_batch_pairs_need_an_executor_when_the_values_model_may_run(
    workspace: Workspace, fake: str
) -> None:
    ds_id, fids = _seed_many(workspace, 1)
    with pytest.raises(ValueError, match="executor is required"):
        extract_values_batch_pairs(
            workspace, [(ds_id, fids[0])], config=_config(fake), executor=None
        )
    assert FakeExtractor.many_calls == []


def test_batch_summarizes_fallbacks(
    workspace: Workspace, fake: str, caplog: pytest.LogCaptureFixture
) -> None:
    ds_id, fids = _seed_many(workspace, 7)
    for fid in fids:
        FakeExtractor.outputs[fid] = RuntimeError("boom")
    _backend(lambda kwargs: _phase1(_PHASE1_VALUES))
    caplog.set_level(logging.WARNING, logger="dgml_core")
    extract_values_many(workspace, ds_id, fids, config=_config(fake), batch=True, poll_interval_s=0)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "for 7 files" in warnings[0] and "and 2 more" in warnings[0]


def test_job_mode_calls_the_extractor_once_across_a_pause_and_resume(
    workspace: Workspace, fake: str
) -> None:
    """A --no-wait run followed by a resume: each file reaches extract_many once
    across both runs, the recorded outputs are read on the resume, only the
    unrecorded file (whose output was invalid, so never recorded) is passed
    again, and the fallback's phase-1 request digests identically."""
    ds_id, fids = _seed_many(workspace, 3)
    FakeExtractor.outputs[fids[2]] = ExtractorOutput(values={"nope": {"text": "x"}})
    backend = FakeBackend(lambda req: _phase1(_PHASE1_VALUES), polls_until_ended=1)
    register_backend(provider_of(DEFAULT_VALUES_MODEL), lambda _cfg: backend)
    argv = ["extraction", "extract", ds_id, "--all", "--batch"]

    session = start_session(
        workspace, command="extraction extract", argv=argv, job_id=None, wait=False
    )
    with pytest.raises(BatchPending) as pending:
        extract_values_many(
            workspace, ds_id, fids, config=_config(fake), batch=True, poll_interval_s=0
        )
    session.close(pending.value)
    assert FakeExtractor.many_calls == [fids]
    manifest = BatchJobStore(workspace, session.job_id).load()
    recorded = {name for name, present in manifest.inputs.items() if present}
    assert recorded == {f"extractor/{ds_id}/{fid}.json" for fid in fids[:2]}

    resumed = start_session(
        workspace, command="extraction extract", argv=argv, job_id=session.job_id, wait=True
    )
    many = extract_values_many(
        workspace, ds_id, fids, config=_config(fake), batch=True, poll_interval_s=0
    )
    resumed.close(None)
    # The resume asked only for the unrecorded file; nothing was resubmitted.
    assert FakeExtractor.many_calls == [fids, [fids[2]]]
    assert len(backend.submitted) == 1
    assert [getattr(o, "extractor", "ERR") for o in many.outcomes.values()] == [NAME, NAME, None]


def test_a_resume_extracts_with_the_docsets_current_extractor(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resume reads the docset's binding again, as it reads the config again:
    after a rebind mid-job it extracts with the new extractor, and the first
    extractor's records are not replayed under the new name. With the binding
    unchanged the records are replayed. Nothing about the binding is kept in
    the job's state."""
    fake = install(monkeypatch, FakeExtractor)
    ds_id, fids = _seed_many(workspace, 2)
    _backend()
    config = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL,
        values_model=DEFAULT_VALUES_MODEL,
        extractors={
            name: ExtractorConfig(provider=fake, name=name, fallback=False)
            for name in (NAME, "other")
        },
    )
    argv = ["extraction", "extract", ds_id, "--all", "--batch"]

    def run(job_id: str | None) -> tuple[str, list[str]]:
        session = start_session(
            workspace, command="extraction extract", argv=argv, job_id=job_id, wait=True
        )
        many = extract_values_many(
            workspace, ds_id, fids, config=config, batch=True, poll_interval_s=0
        )
        assert "extractors" not in session.state
        session.close(BatchPending(session.job_id, submitted_batches=0, requests_in_flight=0))
        return session.job_id, [getattr(o, "extractor", "ERR") for o in many.outcomes.values()]

    job_id, names = run(None)
    assert names == [NAME, NAME] and FakeExtractor.many_calls == [fids]

    _, names = run(job_id)  # same binding: replayed, not asked again
    assert names == [NAME, NAME] and FakeExtractor.many_calls == [fids]

    _bind(workspace, ds_id, "other")
    _, names = run(job_id)  # rebound: the new extractor is asked for every file
    assert names == ["other", "other"] and FakeExtractor.many_calls == [fids, fids]

    _, names = run(job_id)  # and its records are the ones replayed from then on
    assert names == ["other", "other"] and FakeExtractor.many_calls == [fids, fids]

    # Unbound: under the job too, the docset has no extractor.
    _bind(workspace, ds_id, None)
    session = start_session(
        workspace, command="extraction extract", argv=argv, job_id=job_id, wait=True
    )
    try:
        assert config.for_docset(workspace, ds_id).extractor is None
    finally:
        session.close(BatchPending(job_id, submitted_batches=0, requests_in_flight=0))


def test_a_record_of_another_extractor_is_not_replayed(workspace: Workspace, fake: str) -> None:
    """A record whose name is not the run's extractor's is extracted again."""
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    session = start_session(workspace, command="x", argv=["x"], job_id=None, wait=True)
    session.record_input(
        f"extractor/{ds_id}/{fid}.json", output_to_json(good_output(model="old"), extractor="old")
    )
    result = extract_values(workspace, ds_id, fid, config=_config(fake, fallback=False))
    session.close(None)
    assert FakeExtractor.calls == [fid] and result.model == fake


def test_one_batch_run_calls_each_extractor_once_over_its_docsets(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pairs across docsets bound to different extractors (and one bound to
    none): one extract_many per extractor, each with its own pairs."""
    fake = install(monkeypatch, FakeExtractor)
    fid = "f1aaaaaaaaaa"
    first = _seed(workspace, fid, bind="first")
    store = DocSetStore(workspace)
    schema = store.get_schema(first)
    docsets = [first]
    for name in ("second", None):
        ds = store.create(f"ds {name}")
        store.add_file(ds.id, fid)
        store.set_schema(ds.id, schema)
        _bind(workspace, ds.id, name)
        docsets.append(ds.id)
    config = GroundedConfig(
        schema_model=DEFAULT_SCHEMA_MODEL,
        values_model=DEFAULT_VALUES_MODEL,
        extractors={
            name: ExtractorConfig(provider=fake, name=name) for name in ("first", "second")
        },
    )
    backend = _backend(lambda kwargs: _phase1(_PHASE1_VALUES))
    from dgml_core.grounded import values_batch_executor

    executor = values_batch_executor(config, poll_interval_s=0)
    results = extract_values_batch_pairs(
        workspace, [(ds, fid) for ds in docsets], config=config, executor=executor
    )
    assert [getattr(r, "extractor", "ERR") for r in results.values()] == ["first", "second", None]
    assert FakeExtractor.many_calls == [[fid], [fid]]
    assert [r.docset_id for r in FakeExtractor.requests] == docsets[:2]
    assert len(backend.submitted) == 1  # the unbound docset's phase 1


def test_job_mode_records_an_output_whose_telemetry_does_not_encode(
    workspace: Workspace, fake: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Stats that are not JSON fail neither the file nor the run: the record
    holds the tree without them, the resume replays it, and the drop is warned
    about once."""
    ds_id, fids = _seed_many(workspace, 2)
    FakeExtractor.outputs[fids[0]] = good_output(
        usage={"cost_usd": 0.5}, stats={"when": datetime.now(UTC)}
    )
    _backend()
    caplog.set_level(logging.WARNING, logger="dgml_core")
    argv = ["extraction", "extract", ds_id, "--all", "--batch"]

    session = start_session(
        workspace, command="extraction extract", argv=argv, job_id=None, wait=True
    )
    many = extract_values_many(
        workspace, ds_id, fids, config=_config(fake), batch=True, poll_interval_s=0
    )
    session.close(BatchPending(session.job_id, submitted_batches=0, requests_in_flight=0))
    assert not any(isinstance(o, Exception) for o in many.outcomes.values())
    record = session.recorded_input(f"extractor/{ds_id}/{fids[0]}.json")
    assert record is not None
    replayed = output_from_json(record, extractor=NAME)
    assert replayed is not None
    assert replayed.stats is None and replayed.usage == {"cost_usd": 0.5}

    resumed = start_session(
        workspace, command="extraction extract", argv=argv, job_id=session.job_id, wait=True
    )
    extract_values_many(workspace, ds_id, fids, config=_config(fake), batch=True, poll_interval_s=0)
    resumed.close(None)
    assert FakeExtractor.many_calls == [fids]  # the resume replayed both records
    drops = [r.getMessage() for r in caplog.records if "dropping the extractor's" in r.getMessage()]
    assert len(drops) == 1 and "stats" in drops[0]


def test_sync_run_under_a_job_records_the_output(workspace: Workspace, fake: str) -> None:
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    session = start_session(workspace, command="x", argv=["x"], job_id=None, wait=True)
    extract_values(workspace, ds_id, fid, config=_config(fake))
    session.persist()
    assert session.recorded_input(f"extractor/{ds_id}/{fid}.json") is not None
    session.close(BatchPending(session.job_id, submitted_batches=0, requests_in_flight=0))
    resumed = start_session(workspace, command="x", argv=["x"], job_id=session.job_id, wait=True)
    extract_values(workspace, ds_id, fid, config=_config(fake))
    resumed.close(None)
    assert FakeExtractor.calls == [fid]  # the resume replayed the record


@pytest.mark.parametrize("batch", [False, True])
def test_a_job_records_an_xml_outputs_tree_and_replays_it(
    workspace: Workspace, fake: str, batch: bool
) -> None:
    ds_id, fids = _seed_many(workspace, 2)
    for fid in fids:
        FakeExtractor.outputs[fid] = ExtractorOutput(xml=GOOD_XML, model="m")
    config = dataclasses.replace(
        _config(fake, fallback=False), values_model="nobatchprovider/some-model"
    )

    def run() -> dict[str, Any]:
        if batch:
            many = extract_values_many(
                workspace, ds_id, fids, config=config, batch=True, poll_interval_s=0
            )
            return {fid: getattr(o, "values", o) for fid, o in many.outcomes.items()}
        return {fid: extract_values(workspace, ds_id, fid, config=config).values for fid in fids}

    session = start_session(workspace, command="x", argv=["x"], job_id=None, wait=True)
    first = run()
    session.persist()
    for fid in fids:
        recorded = session.recorded_input(f"extractor/{ds_id}/{fid}.json")
        assert recorded is not None
        record = json.loads(recorded)
        # The tree as validated, and no XML.
        assert set(record) == {"extractor", "values", "model", "usage", "stats", "tool_calls"}
        assert record["values"] == good_values() and record["model"] == "m"
    session.close(BatchPending(session.job_id, submitted_batches=0, requests_in_flight=0))

    calls = len(FakeExtractor.calls)
    resumed = start_session(workspace, command="x", argv=["x"], job_id=session.job_id, wait=True)
    assert run() == first
    resumed.close(None)
    assert len(FakeExtractor.calls) == calls  # the resume replayed the records
    assert first[fids[0]]["title"]["locations"][0]["bounding_box"] == HELLO_WORLD_BOX


def _crash_on_init(self: FakeExtractor, config: ExtractorConfig) -> None:
    raise RuntimeError("credential gone")


def test_sync_resume_replays_the_record_when_the_extractor_cannot_be_constructed(
    workspace: Workspace, fake: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    config = _config(fake, fallback=False)
    session = start_session(workspace, command="x", argv=["x"], job_id=None, wait=True)
    extract_values(workspace, ds_id, fid, config=config)
    session.close(BatchPending(session.job_id, submitted_batches=0, requests_in_flight=0))

    monkeypatch.setattr(FakeExtractor, "__init__", _crash_on_init)
    resumed = start_session(workspace, command="x", argv=["x"], job_id=session.job_id, wait=True)
    result = extract_values(workspace, ds_id, fid, config=config)
    resumed.close(None)
    assert result.extractor == NAME and result.stats["extractor"]["outcome"] == "ok"
    assert FakeExtractor.calls == [fid]


def test_batch_resume_replays_records_when_the_extractor_cannot_be_constructed(
    workspace: Workspace, fake: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the file with no record fails on the constructor; the recorded
    ones are replayed, with no model request (``fallback = false``)."""
    ds_id, fids = _seed_many(workspace, 3)
    FakeExtractor.outputs[fids[2]] = RuntimeError("boom")
    _backend()
    config = _config(fake, fallback=False)
    argv = ["extraction", "extract", ds_id, "--all", "--batch"]
    session = start_session(
        workspace, command="extraction extract", argv=argv, job_id=None, wait=True
    )
    extract_values_many(workspace, ds_id, fids, config=config, batch=True, poll_interval_s=0)
    session.close(BatchPending(session.job_id, submitted_batches=0, requests_in_flight=0))

    monkeypatch.setattr(FakeExtractor, "__init__", _crash_on_init)
    resumed = start_session(
        workspace, command="extraction extract", argv=argv, job_id=session.job_id, wait=True
    )
    many = extract_values_many(workspace, ds_id, fids, config=config, batch=True, poll_interval_s=0)
    resumed.close(None)
    assert [getattr(o, "extractor", None) for o in many.outcomes.values()] == [NAME, NAME, None]
    assert "credential gone" in str(many.outcomes[fids[2]])
    assert FakeExtractor.many_calls == [fids]  # only the first run asked


def test_sync_run_under_a_job_keeps_an_invalid_outputs_cost(
    workspace: Workspace, fake: str
) -> None:
    """A rejected output under a job is reported as invalid, with what the
    extractor spent, exactly as without one; it is not recorded."""
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    bad = good_values()
    bad["title"]["locations"][0]["page_number"] = 9
    FakeExtractor.outputs[fid] = ExtractorOutput(values=bad, usage={"cost_usd": 0.5})
    session = start_session(workspace, command="x", argv=["x"], job_id=None, wait=True)
    with pytest.raises(ExtractorOutputInvalid) as err:
        extract_values(workspace, ds_id, fid, config=_config(fake, fallback=False))
    assert session.recorded_input(f"extractor/{ds_id}/{fid}.json") is None
    session.close(None)
    assert err.value.usage is not None and err.value.usage["cost_usd"] == 0.5


def test_sync_run_under_a_job_records_an_output_whose_telemetry_does_not_encode(
    workspace: Workspace, fake: str, caplog: pytest.LogCaptureFixture
) -> None:
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    FakeExtractor.outputs[fid] = good_output(stats={"when": datetime.now(UTC)})
    caplog.set_level(logging.WARNING, logger="dgml_core")
    session = start_session(workspace, command="x", argv=["x"], job_id=None, wait=True)
    result = extract_values(workspace, ds_id, fid, config=_config(fake, fallback=False))
    record = session.recorded_input(f"extractor/{ds_id}/{fid}.json")
    session.close(BatchPending(session.job_id, submitted_batches=0, requests_in_flight=0))
    assert result.extractor == NAME and result.stats["extractor"]["details"] is None
    replayed = None if record is None else output_from_json(record, extractor=NAME)
    assert replayed is not None and replayed.stats is None

    resumed = start_session(workspace, command="x", argv=["x"], job_id=session.job_id, wait=True)
    extract_values(workspace, ds_id, fid, config=_config(fake, fallback=False))
    resumed.close(None)
    assert FakeExtractor.calls == [fid]  # the resume replayed the record
    drops = [r.getMessage() for r in caplog.records if "dropping the extractor's" in r.getMessage()]
    assert len(drops) == 1 and "stats" in drops[0]


def test_recorded_input_and_record_input_compose_rewind(workspace: Workspace) -> None:
    session = start_session(workspace, command="x", argv=["x"], job_id=None, wait=True)
    assert session.recorded_input("a") is None
    session.record_input("a", b"1")
    session.record_input("b", None)
    assert session.recorded_input("a") == b"1"
    assert session.recorded_input("b") is None
    assert session.rewind_input("a", lambda: b"2") == b"1"
    assert session.rewind_input("b", lambda: b"2") is None
    session.close(None)


# ---------------------------------------------------------------------------
# API keys
# ---------------------------------------------------------------------------

_ANTHROPIC_KEY = "sk-ant-extractor-test-key"
_GOOGLE_KEY = "gk-google-extractor-test-key"


@pytest.fixture
def keyed(monkeypatch: pytest.MonkeyPatch) -> str:
    return install(monkeypatch, KeyedExtractor)


def _write_keyed_config(workspace: Workspace, provider: str, **models: Any) -> None:
    write_config(
        workspace,
        {
            "models": models,
            "grounded": {"values_model": DEFAULT_VALUES_MODEL, "schema_model": "s"},
            "extractors": {NAME: {"provider": provider}},
        },
    )


def test_declared_provider_gets_its_models_key(workspace: Workspace, keyed: str) -> None:
    """The class gets the key of the provider it asks for, not another one, and
    parse_config never sees a key."""
    _write_keyed_config(
        workspace, keyed, anthropic_api_key=_ANTHROPIC_KEY, google_api_key=_GOOGLE_KEY
    )
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    extract_values(workspace, ds_id, fid, config=load_grounded_config(workspace))

    (config,) = KeyedExtractor.configs
    assert config.api_keys == {Provider.ANTHROPIC: _ANTHROPIC_KEY}
    assert config.api_key(Provider.ANTHROPIC) == _ANTHROPIC_KEY
    assert config.api_key(Provider.GOOGLE) is None
    assert KeyedExtractor.parsed and all(c.api_keys == {} for c in KeyedExtractor.parsed)


def test_key_env_is_read_when_the_extractor_is_built(
    workspace: Workspace, keyed: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_keyed_config(workspace, keyed, anthropic_api_key_env="MY_ANTHROPIC_KEY")
    config = load_grounded_config(workspace)  # loading reads no env var
    monkeypatch.setenv("MY_ANTHROPIC_KEY", _ANTHROPIC_KEY)
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    extract_values(workspace, ds_id, fid, config=config)
    (built,) = KeyedExtractor.configs
    assert built.api_key(Provider.ANTHROPIC) == _ANTHROPIC_KEY


def test_unset_key_env_passes_no_key_with_a_warning(
    workspace: Workspace,
    keyed: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv("MY_ANTHROPIC_KEY", raising=False)
    _write_keyed_config(workspace, keyed, anthropic_api_key_env="MY_ANTHROPIC_KEY")
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    with caplog.at_level(logging.WARNING, logger="dgml_core"):
        extract_values(workspace, ds_id, fid, config=load_grounded_config(workspace))
    (built,) = KeyedExtractor.configs
    assert built.api_key(Provider.ANTHROPIC) is None
    assert "MY_ANTHROPIC_KEY, which is not set" in caplog.text


def test_unset_key_env_warns_once_per_run(
    workspace: Workspace,
    keyed: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A sync run builds the extractor per file; the warning is not repeated."""
    monkeypatch.delenv("MY_ANTHROPIC_KEY", raising=False)
    _write_keyed_config(workspace, keyed, anthropic_api_key_env="MY_ANTHROPIC_KEY")
    ds_id, fids = _seed_many(workspace, 3)
    with caplog.at_level(logging.WARNING, logger="dgml_core"):
        extract_values_many(workspace, ds_id, fids, config=load_grounded_config(workspace))
    assert len(KeyedExtractor.configs) == 3
    assert caplog.text.count("MY_ANTHROPIC_KEY, which is not set") == 1


def test_malformed_key_of_a_provider_the_extractor_never_uses_is_not_read(
    workspace: Workspace, keyed: str
) -> None:
    """The extractor asks for anthropic only: a malformed openai pair is the
    values model's loader's to report, not every extraction's."""
    _write_keyed_config(
        workspace,
        keyed,
        anthropic_api_key=_ANTHROPIC_KEY,
        openai_api_key="sk-openai",
        openai_api_key_env="OPENAI_KEY",
    )
    config = load_grounded_config(workspace)
    assert dict(config.credentials_for(config.extractors[NAME])) == {
        Provider.ANTHROPIC: (_ANTHROPIC_KEY, None)
    }
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    assert extract_values(workspace, ds_id, fid, config=config).extractor == NAME


def test_malformed_key_of_a_provider_the_extractor_uses_fails_its_extraction(
    workspace: Workspace, keyed: str
) -> None:
    """Read when the extractor is built, not at load; never a fallback."""
    _write_keyed_config(
        workspace, keyed, anthropic_api_key=_ANTHROPIC_KEY, anthropic_api_key_env="MY_KEY"
    )
    config = load_grounded_config(workspace)
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    with (
        patch("litellm.completion", side_effect=AssertionError("no fallback expected")),
        pytest.raises(ModelsConfigInvalid, match=r"models\.anthropic_api_key"),
    ):
        extract_values(workspace, ds_id, fid, config=config)


def test_no_configured_key_is_none_not_an_error(workspace: Workspace, keyed: str) -> None:
    _write_keyed_config(workspace, keyed)
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    result = extract_values(workspace, ds_id, fid, config=load_grounded_config(workspace))
    assert result.extractor == NAME
    (built,) = KeyedExtractor.configs
    assert built.api_keys == {} and built.api_key(Provider.ANTHROPIC) is None


def test_keys_stay_out_of_repr_stats_usage_and_xml(workspace: Workspace, keyed: str) -> None:
    _write_keyed_config(workspace, keyed, anthropic_api_key=_ANTHROPIC_KEY)
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(workspace, fid)
    config = load_grounded_config(workspace)
    assert _ANTHROPIC_KEY not in repr(config)
    result = extract_values(
        workspace, ds_id, fid, config=config, record_usage=True, write_stats=True
    )
    (built,) = KeyedExtractor.configs
    assert _ANTHROPIC_KEY not in repr(built) and "anthropic" in repr(built)
    assert _ANTHROPIC_KEY not in json.dumps(result.stats)
    assert _ANTHROPIC_KEY not in json.dumps(read_events(workspace))
    assert _ANTHROPIC_KEY not in workspace.blobs.get_blob(result.xml_key).decode("utf-8")


def test_in_memory_configuration_passes_the_key(keyed: str, tmp_path: Path) -> None:
    cfg = Configuration.build(
        identity=Identity(workspace_id="tenant-1", name="n", organization="o"),
        storage=Storage.combined(ProviderSpec("dgml_core.storage_local:LocalStore")),
        models=Models(
            advanced=Model(DEFAULT_VALUES_MODEL),
            expert=Model(DEFAULT_SCHEMA_MODEL),
            anthropic_api_key=_ANTHROPIC_KEY,
        ),
        extractors={NAME: ExtractorSection(provider=keyed)},
    )
    ws = Workspace.open(configuration=cfg, root=tmp_path)
    fid = "f1aaaaaaaaaa"
    ds_id = _seed(ws, fid)
    extract_file(ws, ds_id, fid)
    (built,) = KeyedExtractor.configs
    assert built.api_key(Provider.ANTHROPIC) == _ANTHROPIC_KEY


def test_batch_passes_the_key(workspace: Workspace, keyed: str) -> None:
    _write_keyed_config(workspace, keyed, anthropic_api_key=_ANTHROPIC_KEY)
    ds_id, fids = _seed_many(workspace, 2)
    _backend()
    extract_values_many(
        workspace,
        ds_id,
        fids,
        config=load_grounded_config(workspace),
        batch=True,
        poll_interval_s=0,
    )
    (built,) = KeyedExtractor.configs
    assert built.api_key(Provider.ANTHROPIC) == _ANTHROPIC_KEY


def test_make_extractor_without_credentials_keeps_the_given_keys(keyed: str) -> None:
    given = ExtractorConfig(provider=keyed, api_keys={Provider.ANTHROPIC: "sk-given"})
    ext = make_extractor(given)
    assert isinstance(ext, KeyedExtractor) and ext.config.api_keys == {
        Provider.ANTHROPIC: "sk-given"
    }
    # With credentials, the resolved keys replace what the config held.
    ext = make_extractor(given, credentials={Provider.GOOGLE: (_GOOGLE_KEY, None)})
    assert isinstance(ext, KeyedExtractor) and ext.config.api_keys == {}


@pytest.mark.parametrize(
    ("providers", "match"),
    [
        (frozenset({"mistral"}), "unknown providers \\['mistral'\\]"),
        ("anthropic", "must be a set of providers"),
        (frozenset({3}), "must be a set of providers"),
    ],
)
def test_bad_api_key_providers_fail_at_construction(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch, providers: Any, match: str
) -> None:
    class BadKeys(FakeExtractor):
        name: ClassVar[str] = "badkeys"

    BadKeys.api_key_providers = providers
    provider = install(monkeypatch, BadKeys)
    _write_keyed_config(workspace, provider)
    configs = load_extractor_configs(workspace)
    with pytest.raises(ExtractorConfigInvalid, match=match):
        make_extractor(configs[NAME])
