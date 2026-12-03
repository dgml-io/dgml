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

"""A workspace's configuration as one in-memory object.

Every workspace has exactly one :class:`Configuration` (``Workspace.config``). It is
built one of two ways:

- **In code**, by an application that keeps its settings elsewhere —
  :meth:`Configuration.build` takes typed sections and the storage binding, and the
  workspace is opened with ``Workspace.open(configuration=…)``. No ``config.toml``,
  no user config, no ``DGML_*`` environment variables, nothing written back.
- **From TOML**, for a workspace addressed by path or held in the store of workspaces —
  derived by ``Workspace.config`` from the result of the usual merge (user config →
  workspace config → environment).

Either way the loaders (``load_grounded_config`` and friends) read the same thing: the
``sections`` mapping, in the exact shape ``load_merged_config`` has always returned, so
validation and the ``*_CONFIG_INVALID`` error codes stay where they are. The typed
section classes here are *builders*: each renders itself to the keys its loader reads
and nothing else, so a field name that does not exist cannot be written.

A model is a :class:`Model` wherever one is configured — a ``[models]`` tier or a
task's own — carrying its credentials with it, normally **by value** (``api_key=…``);
``api_key_env`` names an env var instead, as in ``config.toml``. The TOML stays flat:
``Model`` renders to the ``model`` / ``api_key`` / ``api_key_env`` / ``api_base`` key
group its position implies (``label_model`` / ``label_api_key`` …).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from .conversion import FormatFamily
from .models_config import (
    ConfigSection,
    Model,
    ModelsConfig,
    apply_provider_keys,
    load_models_config,
)
from .redaction import redacted
from .storage_service import StorageConfig
from .workspace_id import ID_SHAPE, is_workspace_id

if TYPE_CHECKING:
    from .generation.config import ThinkingMode

__all__ = [
    "Classification",
    "Clustering",
    "Configuration",
    "Conversion",
    "Extractor",
    "Generation",
    "Grounded",
    "Identity",
    "Model",
    "Models",
    "Ocr",
    "Pdf",
    "ProviderSpec",
    "Storage",
    "Style",
    "TextExtraction",
]


# ---------------------------------------------------------------------------
# Identity and storage — the parts of a config.toml that are not merge sections
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Identity:
    """Who the workspace is: the ``[workspace]`` block, minus what only a stored
    config needs (``storage_service``, ``storage_fingerprint``, ``created_at``).

    ``organization`` is embedded in every docset namespace URI
    (``http://dgml.io/<organization>/<DocSetSlug>``); changing it later splits the
    corpus across two namespaces."""

    workspace_id: str | None = None
    name: str | None = None
    organization: str | None = None

    def require_complete(self) -> None:
        """Raise :class:`~dgml_core.errors.InvalidArgument` unless every field is set
        and the id is well-formed — the rule for an identity supplied in memory, as
        ``create_workspace`` applies it. One derived from TOML may be partial (a
        workspace created before ids existed, say).

        The shape matters here as much as on the CLI: the id becomes a directory
        name, an S3 key prefix and a Mongo collection prefix."""
        from .errors import InvalidArgument

        missing = [f.name for f in fields(self) if not getattr(self, f.name)]
        if missing:
            raise InvalidArgument(f"Identity is missing {', '.join(missing)}")
        assert self.workspace_id is not None
        if not is_workspace_id(self.workspace_id):
            raise InvalidArgument(
                f"workspace_id {self.workspace_id!r} is not a valid workspace id: {ID_SHAPE}"
            )


@dataclass(frozen=True)
class ProviderSpec:
    """A provider class plus its options — one ``[storage.<svc>.blobs]`` /
    ``[conversion.<family>]`` table. ``provider`` is the dotted
    ``module.path:ClassName`` the resolver imports; ``options`` is validated by that
    class's ``parse_config`` (unknown keys are rejected there), so a provider's own
    settings — including credential-named ones — pass through untouched. The repr
    prints those as ``***`` (:func:`~dgml_core.redaction.redacted`)."""

    provider: str
    options: Mapping[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        return f"ProviderSpec(provider={self.provider!r}, options={redacted(self.options)!r})"

    def table(self) -> dict[str, Any]:
        return {"provider": self.provider, **dict(self.options)}

    def _frozen(self) -> tuple[Any, ...]:
        return (self.provider, tuple(sorted(self.options.items())))


@dataclass(frozen=True)
class Storage:
    """The storage binding: where blobs and documents go. One provider may serve
    both roles (:meth:`combined`), in which case the workspace builds it once."""

    blobs: ProviderSpec
    docs: ProviderSpec

    @classmethod
    def combined(cls, spec: ProviderSpec) -> Storage:
        return cls(blobs=spec, docs=spec)

    def store_configs(
        self, *, root: Any, workspace_id: str | None
    ) -> tuple[StorageConfig, StorageConfig]:
        """The ``(blob_cfg, doc_cfg)`` pair ``Workspace.store_configs`` hands to the
        store factories. ``root`` only matters to the bundled local store."""
        return (
            StorageConfig(self.blobs.provider, root, self.blobs.options, workspace_id),
            StorageConfig(self.docs.provider, root, self.docs.options, workspace_id),
        )


# ---------------------------------------------------------------------------
# Typed sections — each renders to the keys its loader reads
# ---------------------------------------------------------------------------


def _credential_prefix(name: str) -> str:
    """The key prefix a :class:`Model` field's credentials take: ``model`` → ``""``,
    ``label_model`` → ``label_``, a tier such as ``light`` → ``light_``."""
    return name[: -len("model")] if name.endswith("model") else f"{name}_"


def _table(obj: Any, *, exclude: frozenset[str] = frozenset()) -> dict[str, Any]:
    """The non-``None`` fields of a flat section dataclass, as a TOML-shaped table.
    ``None`` means "not set": the key is omitted so the loader applies its default.
    A :class:`Model` field flattens into its key group."""
    out: dict[str, Any] = {}
    for f in fields(obj):
        value = getattr(obj, f.name)
        if f.name in exclude or value is None:
            continue
        if isinstance(value, Model):
            out.update(value.table(f.name, _credential_prefix(f.name)))
        else:
            out[f.name] = str(value) if isinstance(value, StrEnum) else value
    return out


@dataclass(frozen=True)
class Models:
    """``[models]``: the four tiers, or a provider ``family`` that expands into them
    (an explicit tier wins over its family default). A tier is a :class:`Model`, so it
    may carry its own credentials; ``<provider>_api_key`` goes to every tier and
    section model of that provider in the same :class:`Configuration` that carries
    neither its own key nor an ``api_base`` — and to a per-call override's model —
    when a loader reads it. The keys are left out of the repr."""

    family: str | None = None
    light: Model | None = None
    standard: Model | None = None
    advanced: Model | None = None
    expert: Model | None = None
    anthropic_api_key: str | None = field(default=None, repr=False)
    google_api_key: str | None = field(default=None, repr=False)
    openai_api_key: str | None = field(default=None, repr=False)

    def table(self) -> dict[str, Any]:
        return _table(self)


@dataclass(frozen=True)
class Grounded:
    """``[grounded]``: schema generation (``schema_model``, expert tier) and value
    extraction (``values_model``, advanced tier). Reads
    ``dgml_core.grounded.load_grounded_config``."""

    schema_model: Model | None = None
    values_model: Model | None = None
    max_tool_iters: int | None = None
    values_reasoning_effort: str | None = None
    locations_reasoning_effort: str | None = None
    call_timeout_seconds: float | None = None
    keep_unboxed_values: bool | None = None

    def table(self) -> dict[str, Any]:
        return _table(self)


@dataclass(frozen=True)
class Classification:
    """``[classification]`` (light tier). Reads
    ``dgml_core.classification.load_classification_config``."""

    model: Model | None = None
    max_pages: int | None = None
    naming_attempts: int | None = None

    def table(self) -> dict[str, Any]:
        return _table(self)


@dataclass(frozen=True)
class Ocr:
    """``[ocr]``: ``provider`` is a built-in name (``aws`` / ``azure`` / ``macos``) or a
    dotted path; ``options`` are that provider's own fields (``endpoint``, ``api_key``,
    ``region``, …), validated by its ``parse_config``. Reads
    ``dgml_core.ocr.load_ocr_config``."""

    provider: str
    max_concurrency: int | None = None
    options: Mapping[str, Any] = field(default_factory=dict)

    def table(self) -> dict[str, Any]:
        return {**_table(self, exclude=frozenset({"options"})), **dict(self.options)}


@dataclass(frozen=True)
class Extractor:
    """One ``[extractors.<name>]`` table: a custom extractor that docsets bound to
    ``<name>`` extract with. Passed to :meth:`Configuration.build` as
    ``extractors={name: Extractor(...)}``. ``provider`` is the dotted path of a
    ``dgml_core.ValueExtractor`` subclass; ``options`` are that class's own
    fields, validated by its ``parse_config``; ``fallback`` (default true) runs
    dgml's own pipeline when the extractor fails; ``max_concurrency`` (default 5)
    bounds the default ``extract_many`` under ``--batch``. Reads
    ``dgml_core.extractor.load_extractor_configs``."""

    provider: str
    fallback: bool | None = None
    max_concurrency: int | None = None
    options: Mapping[str, Any] = field(default_factory=dict)

    def table(self) -> dict[str, Any]:
        return {**_table(self, exclude=frozenset({"options"})), **dict(self.options)}


@dataclass(frozen=True)
class Pdf:
    """``[pdf]``: the page engine, ``ghostscript`` (default) or ``pypdfium2``. Reads
    ``dgml_core.pages.load_pdf_config``."""

    provider: str

    def table(self) -> dict[str, Any]:
        return _table(self)


@dataclass(frozen=True)
class Style:
    """``[style]``: image-based ``dg:style`` for OCR'd pages (light tier). Building one
    enables the feature — the TOML section's ``enabled`` switch defaults to ``True``
    here because a caller who constructs it means to use it. Reads
    ``dgml_core.style_config.load_style_config``."""

    model: Model | None = None
    max_tokens: int | None = None
    enabled: bool = True

    def table(self) -> dict[str, Any]:
        return _table(self)


@dataclass(frozen=True)
class TextExtraction:
    """``[text_extraction]``: the LLM merge for hybrid text mode (standard tier).
    Building one enables it, as for :class:`Style`. Reads
    ``dgml_core.text_extraction_config.load_text_extraction_config``."""

    model: Model | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    enabled: bool = True

    def table(self) -> dict[str, Any]:
        return _table(self)


@dataclass(frozen=True)
class Conversion:
    """``[conversion]``: one :class:`ProviderSpec` per :class:`FormatFamily`. Reads
    ``dgml_core.conversion.load_conversion_config``."""

    families: Mapping[FormatFamily, ProviderSpec] = field(default_factory=dict)

    def table(self) -> dict[str, Any]:
        return {str(family): spec.table() for family, spec in self.families.items()}


@dataclass(frozen=True)
class Generation:
    """``[generation]``: transcription (``model``) and labeling (``label_model``), both
    standard tier by default, each with its own credentials, and ``batch`` (run
    ``docset generate`` through the provider's batch API). Reads
    ``dgml_core.generation.config.load_generation_config`` and
    ``load_generation_batch``."""

    model: Model | None = None
    label_model: Model | None = None
    thinking: ThinkingMode | None = None
    batch: bool | None = None

    def table(self) -> dict[str, Any]:
        return _table(self)


@dataclass(frozen=True)
class Clustering:
    """``[clustering]``: free-form overrides deep-merged over the bundled defaults;
    field validation happens in ``dgml_core.run_clustering``. Reads
    ``dgml_core.clustering.load_clustering_overrides``."""

    overrides: Mapping[str, Any] = field(default_factory=dict)

    def table(self) -> dict[str, Any]:
        return dict(self.overrides)


# ---------------------------------------------------------------------------
# The configuration
# ---------------------------------------------------------------------------

Sections = Mapping[ConfigSection, Mapping[str, Any]]


@dataclass(frozen=True)
class Configuration:
    """One workspace's configuration: identity, storage binding, and the merge
    sections every loader reads. See the module docstring for the two ways to get one.

    Equality covers everything; the hash covers identity and storage only (sections
    hold dicts), which is what a per-tenant cache of ``Workspace`` objects keys on.
    ``sections`` is the merge as written: ``Models`` provider keys stay in its
    ``[models]`` table, and ``load_merged_config`` writes them onto the models that
    take them each time a loader reads this configuration — so a per-call model
    override (``values_model=``, a generation flag) of the same provider gets this
    configuration's key rather than the process environment's.
    """

    identity: Identity
    storage: Storage
    sections: Sections = field(default_factory=dict)

    def __repr__(self) -> str:
        """Credential values in ``sections`` print as ``***``, so this can be logged."""
        sections = {k: redacted(v) for k, v in self.sections.items()}
        return (
            f"Configuration(identity={self.identity!r}, storage={self.storage!r}, "
            f"sections={sections!r})"
        )

    def __hash__(self) -> int:
        return hash((self.identity, self.storage.blobs._frozen(), self.storage.docs._frozen()))

    @classmethod
    def build(
        cls,
        *,
        identity: Identity,
        storage: Storage,
        models: Models | None = None,
        grounded: Grounded | None = None,
        classification: Classification | None = None,
        ocr: Ocr | None = None,
        pdf: Pdf | None = None,
        style: Style | None = None,
        text_extraction: TextExtraction | None = None,
        conversion: Conversion | None = None,
        generation: Generation | None = None,
        clustering: Clustering | None = None,
        extractors: Mapping[str, Extractor] | None = None,
    ) -> Configuration:
        """Build from typed sections. A section left ``None`` is absent — the loaders
        already treat ``{}`` and absent alike. ``models.family`` is expanded into
        tiers here, exactly as it is for a TOML layer. ``extractors`` maps each
        extractor's name (what a docset is bound to) to its table, rendered as
        ``[extractors.<name>]``."""
        # Imported here: config.py imports storage.py, which names this module.
        from .config import _drop_none_values, _normalize_layer

        identity.require_complete()
        layer: dict[str, Any] = {}
        if extractors is not None:
            # Nested one level deeper than the other sections, so its ``None``s
            # are dropped here: ``_drop_none_values`` only reaches a section's keys.
            layer[ConfigSection.EXTRACTORS.value] = {
                name: {k: v for k, v in ext.table().items() if v is not None}
                for name, ext in extractors.items()
            }
        typed: dict[ConfigSection, Any] = {
            ConfigSection.MODELS: models,
            ConfigSection.GROUNDED: grounded,
            ConfigSection.CLASSIFICATION: classification,
            ConfigSection.OCR: ocr,
            ConfigSection.PDF: pdf,
            ConfigSection.STYLE: style,
            ConfigSection.TEXT_EXTRACTION: text_extraction,
            ConfigSection.CONVERSION: conversion,
            ConfigSection.GENERATION: generation,
            ConfigSection.CLUSTERING: clustering,
        }
        layer.update({s.value: t.table() for s, t in typed.items() if t is not None})
        # A single layer: normalized for the same provider-key and family rules as a
        # TOML layer, then its explicit ``None``s dropped — there is no lower layer to
        # override.
        sections = _drop_none_values(_normalize_layer(layer))
        return cls._from_merged(identity=identity, storage=storage, sections=sections)

    @classmethod
    def _from_merged(
        cls, *, identity: Identity, storage: Storage, sections: Mapping[Any, Any]
    ) -> Configuration:
        """Wrap an already-merged section mapping (string or :class:`ConfigSection`
        keys), as merged — provider keys are applied when a loader reads it. This is
        how ``Workspace.config`` is derived on the TOML path, and :meth:`build`'s last
        step. Internal: it expands no ``family`` and drops no stray credential, so a
        raw table must not come in this way. :meth:`build` is the public constructor;
        a public one for raw tables can be added when a caller needs it."""
        merged = {ConfigSection(str(k)): dict(v) for k, v in sections.items()}
        return cls(identity=identity, storage=storage, sections=merged)

    @property
    def models(self) -> ModelsConfig:
        """The validated ``[models]`` tiers, provider keys applied — a convenience over
        the loaders."""
        merged = {k: dict(v) for k, v in self.sections.items()}
        apply_provider_keys(merged)
        return load_models_config(merged)
