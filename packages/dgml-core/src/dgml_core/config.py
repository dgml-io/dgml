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

"""Layered configuration resolution, built on ``pydantic-settings``.

The workspace config is assembled by merging, in increasing precedence:

1. built-in defaults ............. the dataclass field defaults in each loader
   (each section defaults to an empty table here — nothing to overlay)
2. user config ................... ``$XDG_CONFIG_HOME/dgml/config.toml`` when
   ``$XDG_CONFIG_HOME`` is set, else ``%APPDATA%\\dgml\\config.toml`` on Windows,
   else ``~/.config/dgml/config.toml`` (see
   :func:`dgml_core.storage.user_config_path`)
3. workspace config .............. ``<workspace>/config.toml`` (optional)
4. environment variables ......... ``DGML_``-prefixed, ``__`` nesting
5. CLI flags ..................... an overlay dict passed by the caller

The merge is pydantic-settings' source combination (``deep_update`` across
sources): each config section is modelled as a permissive ``dict`` field, so a
higher-priority layer overrides only the keys it sets and inherits the rest.
The one exception is a model's credential group: each layer is normalized first
(:func:`_normalize_layer`), so a layer that sets a model also sets ``None`` for
the credentials it leaves unset and replaces the group whole rather than
pairing its model with a lower layer's key. Once every layer is in, the merged
``[models]`` provider keys are written onto the models that take them
(:func:`~dgml_core.models_config.apply_provider_keys`). The env-var convention is the
pydantic-settings standard — ``env_prefix="DGML_"`` with
``env_nested_delimiter="__"`` — so ``DGML_MODELS__ADVANCED=…`` sets
``models.advanced``. (``DGML_HOME`` / ``DGML_DEBUG`` have no ``__`` and match no
declared field, so ``extra="ignore"`` drops them — they never reach the config.)

This layer produces a plain ``dict``; validation, defaults, and the stable
``*_CONFIG_INVALID`` error codes remain in the per-section dataclass loaders.
The returned mapping holds exactly the sections some layer actually *mentioned*
(``exclude_unset``) — including one written with no keys, which arrives as an
empty table. Only a section no layer names at all is omitted. Loaders must
therefore treat ``{}`` and "absent" alike unless they mean to distinguish them
(see :func:`dgml_core.ocr.load_ocr_config`, which does not).
"""

from __future__ import annotations

import copy
import tomllib
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError
from pydantic_settings import (
    BaseSettings,
    InitSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

from .errors import CorruptMetadata, LegacyConfigPresent
from .models_config import (
    LLM_SECTIONS,
    ConfigSection,
    apply_provider_keys,
    normalize_models_layer,
    normalize_task_layer,
)
from .storage import user_config_path

if TYPE_CHECKING:
    from pathlib import Path

    from .storage import Workspace

ENV_PREFIX = "DGML_"
ENV_NESTED_DELIMITER = "__"

_TRUE_STRINGS = frozenset({"true", "1", "yes"})
_FALSE_STRINGS = frozenset({"false", "0", "no"})


def config_bool(value: object) -> bool | None:
    """Read a boolean config value from any layer, or ``None`` if it is not one.

    TOML layers deliver a real ``bool``. The ``DGML_`` env-var layer delivers
    every value as a string (``DGML_GENERATION__BATCH=true`` → ``"true"``), so a
    string is accepted when it is one of ``true/false/1/0/yes/no``, compared
    case-insensitively with surrounding whitespace ignored. Anything else —
    another string, a number, a list — is not a boolean: the caller raises its
    own section's invalid-config error rather than guessing, because a typo
    silently read as either value would do the opposite of what was asked.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _TRUE_STRINGS:
            return True
        if text in _FALSE_STRINGS:
            return False
    return None


def _build_settings_class(user_path: Path, ws_config: dict[str, Any] | None) -> type[BaseSettings]:
    """A ``BaseSettings`` subclass sourcing layer 2 from the TOML file at *user_path*
    and layer 3 from *ws_config*, the workspace's already-parsed config (``None`` when
    it has none). Defined per call so the classmethod source hook closes over the
    runtime values — no module-level state, so it stays thread-safe.

    Layer 3 arrives **parsed** rather than as a path because a workspace's config is not
    necessarily a file: one held in the machine's store of workspaces may be a row in a
    shared database. ``TomlConfigSettingsSource`` only reads paths, but it is itself an
    ``InitSettingsSource`` subclass, so handing the parsed mapping to that base gives an
    identical result — sources are combined by ``deep_update`` over what each returns,
    so precedence and the deep merge are unchanged."""

    class _DgmlSettings(BaseSettings):
        model_config = SettingsConfigDict(
            env_prefix=ENV_PREFIX,
            env_nested_delimiter=ENV_NESTED_DELIMITER,
            extra="ignore",
        )

        # Each config section is a permissive table; validation lives in the
        # per-section dataclass loaders that consume the merged mapping.
        models: dict[str, Any] = {}
        generation: dict[str, Any] = {}
        grounded: dict[str, Any] = {}
        classification: dict[str, Any] = {}
        ocr: dict[str, Any] = {}
        extractors: dict[str, Any] = {}
        pdf: dict[str, Any] = {}
        style: dict[str, Any] = {}
        text_extraction: dict[str, Any] = {}
        conversion: dict[str, Any] = {}
        clustering: dict[str, Any] = {}
        storage: dict[str, Any] = {}

        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: PydanticBaseSettingsSource,
            env_settings: PydanticBaseSettingsSource,
            dotenv_settings: PydanticBaseSettingsSource,
            file_secret_settings: PydanticBaseSettingsSource,
        ) -> tuple[PydanticBaseSettingsSource, ...]:
            # Highest precedence first: CLI-flag overlay (init) > env vars >
            # workspace config > user file. (TomlConfigSettingsSource returns an
            # empty mapping for a missing file; the workspace layer gets an empty
            # mapping when the workspace has no config, which is the same thing.)
            # Each layer is read up front so its `models.family` expands before the
            # merge, overriding lower-layer tiers.
            layers = (
                init_settings(),
                env_settings(),
                ws_config or {},
                TomlConfigSettingsSource(settings_cls, toml_file=user_path)(),
            )
            return tuple(InitSettingsSource(settings_cls, _normalize_layer(lyr)) for lyr in layers)

    return _DgmlSettings


def _normalize_layer(layer: dict[str, Any]) -> dict[str, Any]:
    """One config layer with its model groups made atomic (see
    :func:`~dgml_core.models_config.normalize_models_layer`): ``family`` expanded, and
    every model and provider key pair the layer sets carrying ``None`` for the
    credentials it leaves unset — so the merge replaces a group as a unit instead of
    pairing a new model with a lower layer's key. Raises nothing: what is malformed is
    the loaders' to report, so a bad model setting fails the task that uses it rather
    than every command."""
    out = dict(layer)
    models = layer.get(ConfigSection.MODELS)
    if isinstance(models, dict):
        out[ConfigSection.MODELS.value] = normalize_models_layer(models)
    for section in LLM_SECTIONS:
        table = layer.get(section)
        if isinstance(table, dict):
            out[section.value] = normalize_task_layer(table, section)
    return out


def _drop_none_values(sections: dict[Any, Any]) -> dict[Any, Any]:
    """Drop the explicit ``None``s once the layers are merged. Downstream, a key
    absent and a key ``None`` mean the same thing, and the merged mapping is what
    callers compare and serialize whole."""
    return {
        section: (
            {k: v for k, v in table.items() if v is not None} if isinstance(table, dict) else table
        )
        for section, table in sections.items()
    }


def load_merged_config(
    workspace: Workspace, *, cli_overrides: dict[str, Any] | None = None
) -> dict[ConfigSection, Any]:
    """Return the fully merged config mapping every section loader consumes.

    Merges, in increasing precedence: built-in defaults → user
    ``~/.config/dgml/config.toml`` → workspace ``<workspace>/config.toml`` →
    ``DGML_`` env vars → ``cli_overrides`` (highest). A section no layer mentions
    is omitted; a section written with no keys is kept as an empty table. Keys are
    :class:`~dgml_core.models_config.ConfigSection` members (every declared field
    name is a section), so loaders index the result with the enum rather than a
    bare string.

    A workspace configured in memory has no file, user config or environment layer: its
    sections are exactly what the caller built, plus ``cli_overrides``. One addressed by
    path or id takes the TOML merge directly rather than through ``Workspace.config``:
    deriving that also reads identity and resolves storage, which no loader needs and
    which would cost several extra reads of ``config.toml`` per call.

    Either way the ``[models]`` provider keys are applied last, here, so they reach the
    overrides' models and an override's own provider key reaches every tier.
    """
    if workspace.configuration is None:
        merged = _merge_toml_layers(workspace, cli_overrides=cli_overrides)
    else:
        sections: dict[ConfigSection, Any] = {
            key: dict(value) for key, value in workspace.configuration.sections.items()
        }
        for key, value in _normalize_layer(cli_overrides or {}).items():
            try:
                section = ConfigSection(str(key))
            except ValueError:
                continue  # undeclared section: dropped, as ``extra="ignore"`` does on TOML
            if not isinstance(value, dict):
                raise CorruptMetadata(f"malformed config: '{key}' must be a table")
            sections[section] = _deep_merge(sections.get(section, {}), value)
        merged = _drop_none_values(sections)
    apply_provider_keys(merged)
    return merged


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overrides`` into a copy of ``base``: dict-valued keys
    recurse, everything else replaces. pydantic-settings' source combination for one
    section, and how ``run_clustering`` overlays a partial ``clustering`` config on its
    bundled defaults. Returns a fresh dict — neither input is mutated, and nothing in
    the result is shared with them."""
    out = copy.deepcopy(base)
    for key, value in overrides.items():
        existing = out.get(key)
        if isinstance(value, dict) and isinstance(existing, dict):
            out[key] = _deep_merge(existing, value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _merge_toml_layers(
    workspace: Workspace, *, cli_overrides: dict[str, Any] | None = None
) -> dict[ConfigSection, Any]:
    """The TOML-path merge: user file → workspace config → env → ``cli_overrides``.

    What ``Workspace.config`` derives a :class:`~dgml_core.configuration.Configuration`
    from for a workspace addressed by path or id, and what :func:`load_merged_config`
    starts from for one. Provider keys are not applied here — the loaders' read does
    that, once, with the overrides in.
    """
    user_path = user_config_path()
    if not user_path.exists() and workspace.has_legacy_json_config():
        raise LegacyConfigPresent(
            f"{workspace.root / 'config.json'} uses the old JSON config format, which is "
            "no longer supported. Config is now TOML — run 'dgml init' to write "
            f"{user_path}, then migrate any settings from the old file."
        )

    try:
        # Parsed here rather than inside the settings class so an unparseable workspace
        # config raises the same CorruptMetadata as an unparseable user config, whichever
        # backing it came from.
        ws_text = workspace.config_text
        ws_config = tomllib.loads(ws_text) if ws_text else None
        settings_cls = _build_settings_class(user_path, ws_config)
        settings = settings_cls(**(cli_overrides or {}))
    except tomllib.TOMLDecodeError as exc:
        raise CorruptMetadata(f"invalid TOML in a config file: {exc}") from exc
    except ValidationError as exc:
        # A section set to a non-table (e.g. `generation = "haiku"`) — a
        # malformed config, surfaced uniformly like a TOML parse error.
        raise CorruptMetadata(f"malformed config: {exc}") from exc
    dump: dict[str, Any] = settings.model_dump(exclude_unset=True)
    # Field names are exactly the section names, so every key is a ConfigSection.
    return _drop_none_values({ConfigSection(section): value for section, value in dump.items()})
