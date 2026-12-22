# `dgml` CLI Reference

The `dgml` CLI is designed for both humans and LLM-agent consumption.
Output is JSON by default; errors are structured envelopes; commands are
flag-driven (no interactive prompts) and idempotent where reasonable.

## Conventions

- **stdout** carries the success payload as a JSON object. When stdout or
  stderr is a pipe or a file it is written as UTF-8 whatever the locale, and
  even when `PYTHONIOENCODING` names another encoding, so a wrapper that
  captures either must decode it as UTF-8. A terminal keeps its own encoding.
  A character a stream cannot encode (or a lone surrogate, e.g. from a file
  name) never fails the command: in `--format json` output it is written as a
  JSON `\u` escape, so the payload stays valid JSON; in `--format text`,
  `--help` and stderr diagnostics it is written as a Python backslash escape
  such as `→`.
- **stderr** carries error envelopes:
  ```json
  { "error": { "code": "FILE_NOT_FOUND", "message": "..." } }
  ```
  It also carries plain-text diagnostics from Python `logging` (the `dgml` and
  `dgml_core` loggers). By default only warnings are shown: a model tier
  fallback, an unreachable style model, a changed `--organization`, and similar.
  `--verbose` (or `DGML_DEBUG=1` in the environment) adds INFO lines. `--debug`
  does **not** change what is logged; it controls which intermediate files are
  kept.
- Exit codes:
  - `0` — success
  - `1` — error (anything in the `error` envelope)
  - `2` — the command ran and printed its payload, but the outcome is not
    clean: `dgml check` found issues, or a multi-file `extraction extract`
    (or the extract step of `docset run`) failed on every file

`--format text` switches to a basic key/value text format if a human is
driving the CLI directly.

**Boolean flags** follow one convention: a positive `--flag` (e.g.
`--recursive`, `--force`, `--skip-existing`) turns on a behavior that is
**off by default**; a `--no-*` flag (e.g. `docset generate`'s
`--no-coverage`) opts **out** of a step that is **on by default**. So
`--no-*` appears only where the default is "do it"; everything else is
opt-in. `--auto-classify` is the one opt-in flag that also accepts an
optional value to pick *which* variant of the behavior to run — see
"Auto-classification".

A complete list of error `code` values is in the [Error code
reference](#error-code-reference) at the end of this document.

## Global flags

These parse in **any position** — before the subcommand
(`dgml --format text file list`), after it (`dgml file list --format text`),
or after a command group (`dgml docset --format text list`).

| Flag             | Description |
|------------------|-------------|
| `--workspace`    | Override the workspace to open — a filesystem path **or** a workspace id from `dgml workspace list`. An id is 3 to 40 characters using only lowercase letters, digits, hyphens and underscores, starting with a letter or digit (`my-workspace`, or a generated `ws_…`), so it can also be a directory name; the two are told apart by **looking**: a value the store of workspaces holds is that workspace, an existing directory of that name is a path, and a value that is neither fails with `WORKSPACE_NOT_FOUND` rather than being treated as a path to create. A listed id wins over a same-named directory — address the directory as `./name`. Anything carrying a separator, a dot or an uppercase letter is always a path. Default: `$DGML_HOME` (also either form) then `./dgml-workspace`. |
| `--workspace-config` | **Removed.** Still accepted so an existing caller gets a JSON error envelope instead of an argparse usage dump; passing it (or setting `$DGML_CONFIG`) fails with `INVALID_ARGUMENT` naming the replacement. It only ever worked as an address because the per-machine index recorded the location and handed it back on the next open. To start a workspace from a config you authored, use `dgml workspace create --from-config <path>`. |
| `--format`       | `json` (default) or `text`. |
| `--verbose`      | Emit informational diagnostics (INFO-level log lines) to stderr: hybrid text-mode warnings (digital/OCR conflicts, OCR misses) and the per-page merge summary, per-page style-annotation failures, workspace-upgrade notices, and the `docset generate` pipeline's progress lines. Off by default, so stderr carries only error envelopes and warnings. `DGML_DEBUG=1` in the environment has the same effect (plus the full traceback on an uncaught error, which `--verbose` also shows). |
| `--debug`        | Keep intermediate debug files in the workspace **and** record LLM cost/token telemetry to `<workspace>/usage.jsonl`. Off by default, so only final files (and the small functional cache the next run reloads) are kept. With `--debug` off: no `usage.jsonl` rows are written for **any** operation (classify, cluster, transcribe, label, links, schema/value extraction, hybrid merge); `docset generate` skips the debug-only `cache/` artifacts (raw LLM dumps, `*.concept.xml`/`*.semantic.xml`, prompt listings) and `coverage_report.json`; the in-place grounding pass skips the `<stem>.dgml.grounding_stats.json` sidecar; and a value extraction skips the per-file `extraction_stats.json`. The functional `cache/` files (`*_blocks.json`, `label_*_cNN_raw.json`, `concept_roster.json`) are **always** written — incremental generation reloads them. Pass `--debug` to retain the debug artifacts and log usage. (Coverage summaries still print on stderr under `--verbose` either way.) `--debug` does not change log output — log verbosity is `--verbose` / `DGML_DEBUG=1`. In the library these are separate switches, all off by default: `debug` keeps the generation artifacts, `write_stats` the stats files, and `record_usage` logs usage. |
| `--time-limit DURATION` | Stop the command once this much time has passed — seconds (`780`) or a duration (`90s`, `13m`, `2h`; at most `30d`). One limit covers the whole command, however many model calls it makes: each call gets only the time left (its timeout is capped at it, the provider SDK's own retries are turned off, and a failed call is retried only when the time left covers the backoff), so no request is still running — and billing — when the limit passes. The command then fails with `TIME_LIMIT_EXCEEDED` instead of soft-failing the file it was on; whatever earlier files wrote stays written. Set it below an outer limit you run under (a container function's, a job scheduler's) so the command stops cleanly before being killed mid-request. Not bounded: work that makes no model call (OCR, page rendering, storage) and a `--batch` run's wait on the provider, which has `--batch-deadline`; a `--batch` job stopped by the limit is kept for `dgml batch resume`, like an interrupted one. Default: no limit. A bad value is `INVALID_ARGUMENT`. In the library: `with dgml_core.time_limit(seconds): …`. |

## Workspace commands

### `dgml init [--provider PROVIDER] [--force]`
Establish the **user-level config** — nothing else. `init` writes the
user-level config with a `[models]` block, choosing its location in this order:

- `$XDG_CONFIG_HOME/dgml/config.toml` when `$XDG_CONFIG_HOME` is set;
- otherwise `%APPDATA%\dgml\config.toml` on Windows;
- otherwise `~/.config/dgml/config.toml`.

It does **not** create `docsets/`, `files/`, or any workspace config — that is
`dgml workspace create`. Configure once per machine; every workspace inherits
this config (see [storage-layout.md](storage-layout.md) for the full resolution
order).

The written `[models]` block names a single **family** — `family = "<provider>"`
— which dgml expands at runtime into the four tiers (`light`, `standard`,
`advanced`, `expert`) that back the per-task models (classification/style,
transcription/text-extraction, labeling/value-extraction, schema-generation
respectively). The expansion uses dgml's curated per-family defaults, so a
family-based config picks up updated defaults across dgml upgrades; set an
explicit tier (`[models] advanced = "..."`) to override its family default and
pin a model. A family expands within its own config layer, so it overrides
tiers set in lower layers (e.g. a workspace `family` replaces user-level tiers).
`DGML_MODELS__FAMILY=<provider>` overrides the family from the environment. An
env var set to an empty value is an error (`MODELS_CONFIG_INVALID`), not an
unset — unset the variable instead.

- **`--provider {anthropic,anthropic_google,google,openai}`:** write that
  family. Omit to **auto-detect** from the API-key env vars that are set: both
  `ANTHROPIC_API_KEY` + `GEMINI_API_KEY` → `anthropic_google`; either one alone
  → that provider; `OPENAI_API_KEY` alone → `openai`. Only presence is checked,
  not validity. `OPENAI_API_KEY` is checked **last**, so adding it to a machine
  never changes what the other two keys already detected — pass `--provider
  openai` to choose OpenAI where several keys are present. With no keys, a
  commented-out `[models]` placeholder is written. (A provider with no curated
  family — Azure OpenAI, Bedrock, a self-hosted endpoint — is still usable by
  setting an explicit `<provider>/<model>` per tier or per task.)
- **`--force`:** overwrite an existing `config.toml` (backing it up to
  `config.toml.bak` first). Without `--force`, a present file is **never**
  clobbered — a re-run with `--provider` but no `--force` is a no-op whose
  `next_action` tells you to pass `--force`.

Output (JSON):

```json
{
  "config_path": "~/.config/dgml/config.toml",
  "config_created": true,
  "provider": "anthropic_google",
  "detected_keys": ["ANTHROPIC_API_KEY", "GEMINI_API_KEY"],
  "forced": false,
  "next_action": "dgml workspace create --organization <org>"
}
```

The human-readable report (detected keys, what the family expands to with
inline tier→capability comments, next steps) goes to **stderr**; stdout stays
the JSON contract. `provider` is `null` when no keys were detected.

### `dgml workspace create [PATH] --organization ORG [--name NAME] [--id WORKSPACE_ID] [--storage NAME] [--from-config PATH]`

**Where the workspace goes depends on whether you name a place for it.**

- **No `PATH`, no global `--workspace`, no `$DGML_HOME`** → the workspace is created in
  [the store of workspaces](storage-layout.md#the-store-of-workspaces): its root becomes
  `~/dgml-workspaces/<workspace_id>/` on the local-disk default, its config is written
  there, and it is listed by `dgml workspace list` and openable as
  `--workspace <workspace_id>` from any directory. This is the default, and a change in
  behavior — it used to create `./dgml-workspace` relative to the current directory.
  It says nothing about where the workspace's *data* goes; that is whatever `[storage]`
  names.
- **`PATH` given** (`dgml workspace create ./ws …`), or the root resolved from
  `--workspace` / `$DGML_HOME` → a **detached** workspace in that directory, exactly as
  before. It is addressed by path and is not listed.

Steps:
1. Writes the workspace's own `config.toml` — the `[storage.<service>]` binding it will
   resolve from, plus a machine-managed `[workspace]` identity block (`workspace_id`,
   `name`, `organization`, `storage_service`, `storage_fingerprint`, `created_at`) —
   to whichever of the two places above applies. This happens **first**: everything
   after it is built through the backend that config names.
2. Creates `docsets/` and `files/` on that storage service.
3. Writes the workspace identity (`name` + `organization` + the generated stable
   `workspace_id`) to `workspace.json`, through the store.

Re-running is safe: an existing `[storage.<service>]` is never overwritten, and the
recorded `workspace_id`, `name` and `created_at` are reused rather than regenerated.

Note one consequence of the config *being* the record: for a listed workspace it must
exist before any store can be built, so it can no longer be written last. The
`[storage]` binding — its shape *and* its `provider` classes — is validated before
anything is built, and if a new listed workspace's `create` fails after its row was
written, that row is removed again, so the same `create` (same `--id`) can simply be
retried once the cause is fixed. Only a hard kill mid-command can leave a listed but
unfinished workspace; re-running the same `create` addressed to it
(`dgml --workspace <id> workspace create …`) finishes it — an unsealed workspace opens
fine, so there is nothing to clean up first.

The **user-level** config (`~/.config/dgml/config.toml`) is owned by `dgml init` —
`workspace create` does not create or touch it. If it is **absent**, the workspace is
still created (the command never blocks) and a warning is printed to **stderr**
telling you to run `dgml init` and set your API key.

`--organization` is **required for a new workspace** and optional once the workspace's
`config.toml` records one — so re-running `create`, or adopting an existing workspace on
another machine, does not make you retype it. Omitting it with nothing to inherit from
fails with `INVALID_ARGUMENT`.

It is embedded in this workspace's docset namespace URIs
(`http://dgml.io/<organization>/<DocSetSlug>`) — pick a stable identifier for your org,
as changing it later shifts the namespaces of newly generated XML. Passing a value that
differs from the recorded one **re-organizes the workspace** and prints a warning to
stderr: the change applies to newly generated XML only, so a typo would otherwise split
the corpus across two namespaces with nothing to flag it later.

`--name` is optional human-readable identity metadata; it likewise falls back to the
recorded name, then to the workspace directory name.

`--id WORKSPACE_ID` sets the workspace's stable handle instead of generating one — useful
when the id is decided elsewhere (a tenant id, a fixture, an IaC template) or when a
workspace is being re-created deterministically. It must be **3 to 40 characters using
only lowercase letters, digits, hyphens and underscores, and starting with a letter or
digit** — the id is what `--workspace` addresses the workspace by and the folder name the
local store of workspaces gives it, so it has to be a safe, unambiguous path segment.
Anything else fails with `INVALID_ARGUMENT`. No `ws_` prefix is required:
`--id my-workspace` is as valid as the generated `ws_…` form.

Three rules keep it from doing damage, all checked **before** anything is written, so a
rejected `--id` never leaves a half-built workspace behind:

- An id this machine's store of workspaces already holds fails with `CONFLICT`. It is
  never an overwrite — the store's write is an upsert, so proceeding would replace that
  workspace's config (and its `[storage]` binding) while its corpus stayed where it was.
  If the held workspace *is* the one you mean, re-run addressed to it —
  `dgml --workspace <id> workspace create …` — which is the idempotent path; the error
  message says so.
- An `--id` matching the id the workspace already has is a **no-op**, so `create` stays
  safe to re-run.
- An `--id` that *differs* from the id the workspace already has fails with
  `INVALID_ARGUMENT`. An id is how every other record refers to a workspace, so `create`
  never re-identifies an existing one.

`--storage NAME` selects the **storage service** the workspace is created on — a
`[storage.<name>]` template in your user-level `config.toml` (see
[storage-layout.md](storage-layout.md)). It is **materialized into the workspace's
own `config.toml`**, which becomes the authoritative record of where the workspace's
data lives. Omit `--storage` for the bundled local-disk default. A `--storage NAME`
that names no configured service fails with `STORAGE_CONFIG_INVALID` before anything
is created.

`--from-config PATH` starts the workspace from a `config.toml` you authored: its
contents are copied **verbatim**, comments included, into the config the workspace owns.
It is a **template, not an adopted file** — the source is not tracked, and later edits to
it have no effect on the workspace. A `[workspaces]` table in it is rejected rather than
ignored: that table selects the store of workspaces, is read only from the user config,
and would be silently inert here.

A seed only initializes a workspace that has **no** config yet (or an empty one). Against
a workspace whose config already exists, `create` accepts `--from-config` only when
everything the seed declares already stands in that config — the re-run of the same
seeded `create`, a no-op. A seed whose declared values differ fails with
`INVALID_ARGUMENT` rather than being silently ignored or replacing the workspace's
config; edit that config directly instead. The comparison reads only the keys the seed
declares, so a seed never **removes** a setting either: a key set by an earlier seed and
dropped from this one stays set in the workspace — removal, like replacement, is an edit
to the workspace's own config.

`--storage` **composes with** `--from-config`: that flag supplies a config to start
from, `--storage` says *which* `[storage.<name>]` table in it to bind to.

If the seed declares services but not the one selected, `create` fails with
`INVALID_ARGUMENT` naming what the file does declare. It does **not** fall back to the
local default: a config passed explicitly exists to name a backend, and silently
building the workspace on local disk instead is only discovered once the data appears
to be missing.

Output (JSON):

```json
{
  "workspace": "…/dgml-workspaces/ws_qf7imkc7f6oqzfwt",
  "workspace_id": "ws_qf7imkc7f6oqzfwt",
  "name": "Acme Contracts",
  "organization": "Acme",
  "storage_service": "default",
  "initialized": true,
  "workspace_config_path": "…/dgml-workspaces/ws_qf7imkc7f6oqzfwt/config.toml",
  "config_location": "…/dgml-workspaces/ws_qf7imkc7f6oqzfwt/config.toml",
  "listed": true,
  "storage_fingerprint": "sha256:…",
  "config_path": "~/.config/dgml/config.toml",
  "config_present": true
}
```

`workspace_config_path` is the workspace's own config **as a filesystem path**, and is
`null` for a listed workspace — whose config may not be a file at all. `config_location`
always names where that config lives, as a path or as `<store>/<workspace_id>`, and is
what error messages quote. `listed` says which of the two kinds of workspace this is.
`config_path`/`config_present` refer to the **user-level** config.

`workspace_id` is the stable handle for this workspace — generated (`ws_` + 16 base32
chars) unless `--id` supplied one; pass it to any command as `--workspace
<workspace_id>`. It survives a directory rename, is written to `workspace.json`, and is
how the store of workspaces keys it. `config_present` reports whether the user-level config exists. When it
is `false`, an extra `next_action` field is present and the stderr warning above
is emitted — but the workspace is created regardless (exit `0`).

### `dgml workspace list`
List the workspaces held in [the store of workspaces](storage-layout.md#the-store-of-workspaces).
With the local-disk default that is per-machine; with a shared backend two machines see
one list. Opens no storage backend, so it works when a workspace's own blob store is
unreachable.

A **detached** workspace — one addressed by path — is not in the store of workspaces and
so is not listed. `dgml workspace import` adds one.

Every field is derived from each workspace's own config, so a row cannot disagree with
the workspace it describes.

Output (JSON), sorted by id:

```json
{
  "workspaces": [
    {
      "workspace_id": "ws_7qxdm2pjk3n5rwts",
      "name": "Acme Contracts",
      "organization": "Acme",
      "storage_service": "default",
      "root": "/Users/me/dgml-workspaces/ws_7qxdm2pjk3n5rwts",
      "created_at": "2026-08-05T12:00:00Z"
    }
  ],
  "workspaces_store": "/Users/me/dgml-workspaces"
}
```

The index is a **regenerable cache**: it records where workspaces are, not how they
store data. Deleting it loses only enumeration — each workspace is re-added, with its
id intact, the next time it is opened by path. Opening a workspace that has **moved**
corrects its recorded `root` automatically.

### `dgml workspace import [PATH…] [--move] [--dry-run] [--on-conflict skip|fail|replace]`
Add existing workspaces to [the store of workspaces](storage-layout.md#the-store-of-workspaces).

With `PATH`s, imports those directories. **With no arguments**, sweeps every workspace
listed in the legacy `~/.config/dgml/workspaces.json` — the migration path off the old
per-machine index. Nothing happens automatically: adopting a machine's existing
workspaces is a decision, so it is a command.

**Data never moves by default.** A workspace on local disk keeps its directory, recorded
as `workspace_path` in its own `[storage.<service>]` table. That does **not** re-seal it:
`workspace_path` is excluded from the storage fingerprint, because a workspace that has
not moved is the same workspace on the same backend. `--move` relocates the directory
under the store of workspaces instead, and is opt-in because relocating a corpus of page images is not
something to do on the caller's behalf.

**A missing `config.toml` is reconstructed.** If the legacy row carries an inline
`storage` snapshot, that backend is written back — it is a record of where the data
already is. If nothing recorded a binding at all (a workspace older than the index
carrying one, or one whose config was deleted) local disk is assumed, because that is the
only backend such a workspace could have used, and because in the deleted-config case the
real binding is unrecoverable anyway — refusing would preserve nothing. The assumption is
reported as `assumed_local_storage` in the row, on stderr, and in a banner comment in the
config itself; if the data was in fact remote, edit `[storage]` and run `workspace
reseal`.

Two things are still refused, because neither can be reconstructed:

- **No workspace identity** — no `[workspace] workspace_id`, no `workspace.json`, and no
  legacy row. A directory that merely has `docsets/` and `files/` in it is not a
  workspace; generating an id would adopt an arbitrary directory as one.
- **A malformed `workspace_id`** — anything that is not 3 to 40 characters using only
  lowercase letters, digits, hyphens and underscores, starting with a letter or digit.
  Such an id addresses nothing: the local backend filters its folders by that same test,
  so the workspace would be written where `workspace list` never looks and
  `--workspace <id>` never resolves. dgml's generator only emits
  well-formed ids, so this is a hand-edited value; the failure names both places to
  correct it.

`--on-conflict` decides what happens when the store already holds that id: `skip`
(default), `fail`, or `replace` the stored config. The legacy index is left in place, so
import is re-runnable and a half-finished sweep can simply be repeated.

Exit `0` when everything imported, `2` on partial success — one dead directory in an old
index must not strand every other workspace in it.

Output (JSON):

```json
{
  "workspaces_store": "/Users/me/dgml-workspaces",
  "imported": [
    {
      "root": "/Users/me/acme-ws",
      "workspace_id": "ws_7qxdm2pjk3n5rwts",
      "moved": false,
      "workspace_path_recorded": true,
      "config_location": "/Users/me/dgml-workspaces/ws_7qxdm2pjk3n5rwts/config.toml",
      "status": "imported"
    }
  ],
  "skipped": [],
  "failed": [],
  "dry_run": false,
  "source": "~/.config/dgml/workspaces.json",
  "source_removed": false
}
```

`source` and `source_removed` appear only for a legacy sweep. `status` is `imported`,
`would-import` (under `--dry-run`), `skipped` or `failed`; a skipped or failed row
carries a `reason`.

### `dgml workspace reseal [PATH|WORKSPACE_ID] [--check]`
Accept a change to a workspace's `[storage]` configuration: recompute its
`storage_fingerprint` from the currently-resolved backends and record it in the
workspace's `config.toml`. `PATH` is optional and defaults to the globally-resolved
workspace; the workspace must already be initialized (else
`WORKSPACE_NOT_INITIALIZED`).

This is the repair for `STORAGE_BACKEND_MISMATCH`. The usual sequence is: edit
`[storage]` in the workspace's `config.toml`, then reseal.

⚠️ Resealing tells dgml the new configuration is correct — it does **not** move any
data. If the workspace already holds files, migrate them to the new backend first, or
you will be pointing an existing workspace at an empty store.

`--check` compares without writing and exits `1` with the `STORAGE_BACKEND_MISMATCH`
envelope when the storage has drifted — for CI and agents that want to detect the
condition without consenting to it.

Output (JSON):

```json
{
  "workspace": "/Users/me/acme-ws",
  "workspace_id": "ws_7f3k9q2m4b8xr5wa",
  "config_path": "/Users/me/acme-ws/config.toml",
  "storage": {
    "blobs": { "provider": "dgml_storage_s3:S3BlobStore" },
    "docs": { "provider": "dgml_storage_mongo:MongoDocStore" }
  },
  "storage_fingerprint": "sha256:…",
  "previous_fingerprint": "sha256:…",
  "resealed": true
}
```

`previous_fingerprint` is `null` for a workspace that was not yet sealed; `resealed`
is `false` under `--check`.

### `dgml workspace register` — **removed**
Indexing is now automatic: any command that opens a workspace adds it to this
machine's index and corrects its recorded `root` if the directory moved. To change a
workspace's storage backend, edit `[storage]` in its `config.toml` and run
`dgml workspace reseal` — `register --storage` is gone.

For one release the subcommand still parses and returns an `INVALID_ARGUMENT`
envelope naming the replacement, rather than an argparse usage dump.

### `dgml status`
Summary: workspace path, count of docsets, count of files.

### `dgml check [--retry-errors]`
Walk the workspace and report inconsistencies. Issue kinds emitted today:

| Kind | Target | Meaning |
|---|---|---|
| `missing_metadata` | file/docset | `file.json` or `docset.json` missing (or missing required field like `original_filename`) |
| `corrupt_metadata` | file/docset | `file.json`/`docset.json` exists but is not valid JSON |
| `missing_pdf` | file | The PDF named in `file.json` is missing from the file directory |
| `hash_mismatch` | file | Stored sha256 doesn't match current PDF bytes |
| `pdf_unreadable` | file | pypdf can't parse the PDF (records a permanent error so the next check skips re-parsing) |
| `pdf_unreadable_permanent` | file | A previous parse recorded a permanent failure; not retried without `--retry-errors` |
| `page_count_mismatch` | file | `page_images/` has the wrong number of page images (`repaired: true` if rerendered successfully) |
| `page_render_failed` | file | the configured page renderer failed during rerender |
| `page_render_failed_permanent` | file | A previous render recorded a permanent failure; not retried without `--retry-errors` |
| `page_text_count_mismatch` | file | `page_text/` has the wrong number of per-page JSONs (`repaired: true` if re-extracted successfully) |
| `page_text_corrupt` | file | A `page_text/page_N.json` exists but is not valid JSON / missing required fields |
| `text_extraction_failed` | file | pdfminer.six failed to extract any words (records a permanent error so future checks skip retry) |
| `text_extraction_failed_permanent` | file | A previous extraction recorded a permanent failure; not retried without `--retry-errors` |
| `dangling_file_reference` | docset | DocSet references a File ID that doesn't exist |
| `value_unsupported` | docset | A 0.7 `dg:origin="computed"` element in a file's DGML XML has no `dg:href` sources, so it claims a derivation and names nothing a verifier can check. This replaces `computed_field_unattributed`. A 0.71 value with no `dg:origin`, `dg:inputs` or `dg:method` isn't flagged here; extraction doesn't write one (it drops it and counts it as `unsupported_values` in `extraction_stats.json`) |
| `method_misplaced` | docset | A `dg:method` that contradicts the element: on an element with `dg:origin`, an unknown method, `defaulted` with `dg:inputs`, or `calculated`/`inferred` without them |
| `inputs_dangling` | docset | A `dg:inputs` target (`#id`) names an `xml:id` no element in the file carries. Cross-file (`fileid#id`) inputs are not checked |
| `inputs_cycle` | docset | An element is its own input, directly or through other inputs |
| `semlink_dangling_href` | docset | A semantic link's `dg:href` names an `xml:id` no element in the document carries |
| `semlink_nested` | docset | A semantic link points at the subject's own ancestor or descendant, stating a relationship the tree's nesting already states. Newly generated files can't carry one — re-generating clears it |

`--retry-errors` clears recorded permanent errors and re-attempts the
failed operations. A cleared error for scanned pages OCR could not recover
re-runs text extraction even though every `page_text/` file is present, so
an OCR provider configured since then is used.

> **Note:** `check` validates the stored **original** for each file (the
> `original_filename` named in `file.json` — its presence and sha256). For a
> file added from a convertible source (docx/xlsx/…), the converted
> `<stem>.pdf` persisted alongside it (see [Document conversion](conversion.md))
> is a derived artifact that `check` does **not** verify — a missing or
> corrupted converted PDF is not reported. `page_images/` and `page_text/`
> (derived from it at add time) are checked as usual; if the converted PDF is
> gone, generation falls back to re-converting from the original.

### `dgml cluster [--skip-existing] [--config PRESET|PATH] [--mode auto|fresh|incremental] [--method auto|embedding|llm] [--small-corpus-threshold N]`

Requires the `clustering` extra — `uv sync --extra clustering` from a repo
checkout (`pip install dgml[clustering]` once DGML is published to PyPI).
The extra pulls in the
`dgml-clustering` workspace package and its ML stack (embedding models,
`leidenalg`, `scipy`, `sklearn`); without it the
command exits 1 with `MISSING_EXTRA`.

`--skip-existing` makes the command a no-op when **every** file is already
assigned to a DocSet — the clusterer is not run and the payload comes back
with `skipped: true` (and empty `clusters`/`failed_file_ids`).
Use it to make resume/re-run loops cheap. Without the flag (or when at least
one file is still unassigned) the command clusters as normal and reports
`skipped: false`.

`--config PRESET|PATH` selects the clustering configuration for this run. It is
unrelated to the removed global `--workspace-config`, which pointed at the workspace's own
`config.toml`.
It is either a **bundled preset name** — `small` (CPU-only tf-idf + Leiden, no
UMAP; for tiny corpora), `light` (CPU-only tf-idf + Leiden/UMAP; the default),
`medium` (tf-idf text fused with a 2B vision encoder, large CPU / Apple MPS),
or `heavy` (8B vision encoder alone + Leiden/UMAP, GPU) — or a **path** to a
standalone clustering config JSON. The JSON holds the same fields as the
`clustering` section of `<workspace>/config.toml` (`encoder_text`,
`encoder_image`, `fusion`, `manifold`, `training`, `scenario`); it is
deep-merged over the bundled defaults exactly like the workspace section, and
**replaces** that section for this run (the two are not combined). An unknown
preset name, or a path that doesn't exist / isn't valid JSON / isn't a JSON
object, exits 1 with `CLUSTERING_CONFIG_INVALID`. Use it to A/B configs without
editing `config.toml`, or to move up the CPU → MPS → GPU tiers on a specific
run.

`--mode auto|fresh|incremental` selects fresh vs incremental clustering
(default `auto`):

- `fresh` — cluster all unassigned files from scratch into emergent clusters
  (scenario S1), ignoring any existing DocSets as prototypes.
- `incremental` — the "S3" workflow: grow an **existing** clustering. Each
  existing DocSet becomes a category whose prototype is reconstructed from
  *all* of its already-assigned members' embeddings (few-shot S3). New files
  are assigned to the nearest existing DocSet when they fit; the rest form
  emergent `unknown_N` clusters that are LLM-named into new DocSets. Forcing
  this mode on a workspace with no DocSets exits 1 with
  `INCREMENTAL_WITHOUT_CLUSTERS`.
- `auto` — resolves to `incremental` when the workspace already has DocSets,
  else `fresh`.

`--method auto|embedding|llm` selects *how* documents are grouped, orthogonal
to `--mode` (default `auto`):

- `auto` — on a **fresh** run, route to `llm` when at most
  `--small-corpus-threshold` files are clusterable, else `embedding`. An
  **incremental** run always takes `embedding`, whatever the batch size: it
  scores each document against prototypes rebuilt from DocSet members that
  already exist, so two new files are assigned as reliably as two hundred and
  the size of the batch says nothing about whether the statistics hold. The
  default, because neither engine covers every fresh corpus size on its own:
  below the threshold the neighbor graph connects every document to every
  other and the batch comes back as one group, and a corpus of one or two
  files gives the tf-idf fit no document-frequency signal at all.
- `embedding` — force the statistical pipeline (encode → project → cluster)
  described below. The right choice once a corpus is large enough for tf-idf /
  neighbor statistics to be meaningful. On a very small corpus it still runs,
  but tends to return a single group: measured on an internal corpus, 3 to 6
  files come back as one cluster whatever they contain.
- `llm` — force sending **every** document's rendered first pages to the vision
  LLM in a single call and letting it partition them by document type. Built for
  **very small corpora**, where the embedding pipeline has too little signal to
  cluster reliably (tf-idf has almost nothing to weight, k-NN graphs are
  dominated by noise). The model partitions *and* names emergent groups in the
  one call, so no second per-cluster naming round-trip is needed. `--config` is
  ignored on this path (there is no embedding pipeline to configure).

`--small-corpus-threshold N` (default `8`) is the cutoff `--method auto` uses on
a fresh run: corpora of at most `N` clusterable files go to the LLM partitioner,
larger ones to the embedding pipeline. Ignored for `--method embedding` /
`--method llm`, and for incremental runs.

Both `--method llm` and `--method auto` (when it routes to the LLM) require the
same `classification` config as `--auto-classify` (see "Auto-classification"
above) — the LLM partitioner *is* the classifier's vision machinery. With
`--method llm` a missing or malformed `classification` section is an error
(`CLASSIFICATION_CONFIG_MISSING` / `CLASSIFICATION_CONFIG_INVALID`), and a
*runtime* failure — provider down, model rejected — soft-fails instead: every
clusterable file lands in `failed_file_ids`. Under `--method auto` the routing, not the caller,
picked that engine, so a partitioner it cannot use does not fail the run. A
missing `classification` section, a malformed one, or a credential the config
names but the environment does not hold, all group the corpus with the embedding
pipeline instead. The last two also warn, since a config that was written and
cannot be used is a mistake worth reporting. A call that fails once started does
the same, because some of those failures are the partitioner's own and the
embedding pipeline can still name the corpus. The `method` field of the result
says which engine ran.

One case is out of reach of that check: a workspace that leaves its API key to
the provider's own environment variable, as `dgml init` sets up, looks usable
until the call is made. There the run reports `method` as `llm` with every file
in `failed_file_ids`, the same as a pinned `--method llm` run.

`--config` is ignored on the LLM path but still validated there, so a mistyped
preset name or config path is an error under every method — on any run that
reaches the clusterer at all. A run with nothing to cluster returns before the
config is read. The LLM path caps a single call at 24 files; any
beyond that are reported in `failed_file_ids` so you can fall back to the
embedding pipeline for larger corpora.

Cluster files not currently assigned to any DocSet, and **assign each
clustered file to a DocSet**. Runs in two passes:

1. Files whose cluster name matches an existing DocSet are assigned to
   that DocSet immediately.
2. Files whose cluster doesn't match are grouped by cluster name; for
   each unmatched cluster the vision LLM is sent up to
   `MAX_FILES_PER_CLUSTER_NAMING` files and asked to propose
   a `(name, description)` for a fresh DocSet. The DocSet is created and
   every file in that cluster is assigned to it.

Partial success is the contract: if classification config is missing/
invalid, or the LLM call for a given cluster fails, the files in that
cluster fall into `failed_file_ids`. Every other cluster (matched or
successfully named) is still assigned. The command always exits `0`.

```json
{
  "clusters": {
    "k7q3xb91pmrf": "Contracts",
    "abc123def456": "Receipts",
    "xyz789": "unknown_1"
  },
  "failed_file_ids": ["xyz789"],
  "skipped": false,
  "mode": "incremental",
  "n_assigned_existing": 2,
  "n_new_clusters": 1,
  "assignments": {
    "k7q3xb91pmrf": {
      "docset": "Contracts", "confidence": 0.83,
      "naming_confidence": null, "is_new": false, "review": false
    },
    "abc123def456": {
      "docset": "Receipts", "confidence": 0.71,
      "naming_confidence": null, "is_new": false, "review": false
    }
  },
  "review_queue": []
}
```

The first three fields are the core contract. The remaining
fields are **additive** (optional — consumers can ignore them) and describe
the incremental workflow:

| Field | Meaning |
|---|---|
| `clusters` | Map from file id to the DocSet name the file ended up in. Either an existing DocSet's name (the algorithm matched the file to it) or the LLM-proposed name for a newly-created DocSet. A file whose cluster was found but whose *naming* failed keeps its algorithmic placeholder label (e.g. `"unknown_1"`) here *and* appears in `failed_file_ids`. A file that was never in a cluster at all — no page image, or the clusterer placed it nowhere — is **absent from this map** and appears only in `failed_file_ids`, so don't assume `clusters` covers every file in the workspace. |
| `failed_file_ids` | Files that ended up in no DocSet: their cluster needed LLM naming and that naming failed (missing config, no page images, provider error, …), their first page never rendered, or the clusterer put them in no cluster at all. Re-run after fixing the underlying cause; assignments are idempotent. |
| `skipped` | `true` only when `--skip-existing` was passed and there were no unassigned files (the clusterer never ran); `false` on every actual clustering run. Always present. |
| `mode` | The effective run mode after resolving `auto` — `"fresh"` or `"incremental"`. |
| `method` | The engine that actually grouped the files after resolving `auto` — `"embedding"` or `"llm"`, or `null` when no engine ran (a `skipped` run, an empty workspace, or nothing clusterable). Never `"auto"`: that is a request, not an outcome. Under the default `--method auto` the caller does not pick the engine, and an `auto` run that fell back off an unusable LLM partitioner is otherwise indistinguishable from one that never routed there. |
| `n_assigned_existing` | Number of files assigned to a DocSet that already existed before this run (the incremental "fit an existing cluster" case). |
| `n_new_clusters` | Number of new DocSets created this run (emergent clusters that were LLM-named). |
| `assignments` | Per-file detail: `docset` (final DocSet name), `confidence` (in `[0, 1]`, or `null`), `naming_confidence` (see below), `is_new` (whether the DocSet was created this run), and `review`. `confidence` means different things per `method`. Under `embedding` it is the nearest-prototype softmax peak when the file was matched against an existing DocSet, and the clustering-geometry peak (`0.0` for files the algorithm called noise) for files placed by a fresh clustering run. Under `llm` it is the model's self-reported confidence in the group the file was placed in — shared by every file in that group, `null` when the model declined to report one. Neither is a calibrated probability: both are *ordinal* scores, comparable within one run and not across runs, so use them to rank which assignments to review first rather than as a threshold. `review` is `true` when the run wants a human to confirm that assignment; the file is assigned either way, so `review` never changes `docset`. |
| `review_queue` | The file ids whose `review` flag is set, as a list — the assignments to confirm, without scanning `assignments`. Always present, and always empty unless the clustering config enables calibration (see below). |

`confidence` and `naming_confidence` answer different questions and are
never interchangeable. `confidence` asks *did this file land in the right
group*. `naming_confidence` asks *is that group's name right* — it is the
share of independent naming attempts that agreed on the name a new DocSet was
created with, in `(0, 1]`. It is `null` for files matched to a DocSet that
already existed (nothing was named), and `null` on new DocSets too unless
[`classification.naming_attempts`](#auto-classification) is raised above 1.
A tightly-grouped cluster can still be badly named, so sort new DocSets by
`naming_confidence` to see which names were near-unanimous and which were coin
tosses worth a human look.

LLM naming requires the same workspace setup as `--auto-classify`:

- A `classification` section in `<workspace>/config.toml` (see
  "Auto-classification" above).
- `litellm`, which ships with the base `dgml` install (no extra needed).

If neither is in place, every unmatched cluster's files end up in
`failed_file_ids`; matched files still get assigned. The clustering
algorithm runs via the `dgml-clustering` workspace package
([packages/dgml-core/src/dgml_core/run_clustering.py](../packages/dgml-core/src/dgml_core/run_clustering.py))
— in incremental mode, S3 (few-shot) when existing DocSets have usable
members, S2 (partial-labels, name-only) when they don't; in fresh mode, S1
(unsupervised). See [docs/incremental-clustering.md](incremental-clustering.md)
for the full incremental ("S3") workflow and the evaluation harness.
Files whose first-page image is missing (page render failed at ingest)
are routed into `failed_file_ids` along with LLM-naming failures.

The clustering algorithms are density-based, so they can also decline to
place a document in any cluster — it looks like neither an existing DocSet
nor like the other unassigned files. Those documents are **not** grouped
into a catch-all DocSet (they have nothing in common but the fact that
nothing matched them); they are reported in `failed_file_ids` too, and are
absent from `clusters`. Assign them by hand with `docset add-file`, or
re-run once more of the corpus has been ingested and they have neighbours.

Algorithm settings (encoder, fusion, manifold, training, …) come from
the bundled
[clustering_config.json](../packages/dgml-core/src/dgml_core/clustering_config.json).
Operators can override any subset of them in one of two ways: an optional
`clustering` section in `<workspace>/config.toml` (peer to `classification`),
or a standalone file passed with `--config PATH` (which replaces that section
for the run). Both use the same field schema — see the
[`clustering`](storage-layout.md#clustering-optional) entry in the
storage-layout doc for the field rules. Missing section and no `--config` ⇒
bundled defaults stand.

Errors:

| Code | Cause |
|---|---|
| `MISSING_EXTRA` | The `clustering` extra is not installed. |
| `CLUSTERING_CONFIG_INVALID` | `<workspace>/config.toml` has a `clustering` section that isn't a JSON object, or a field inside it failed schema validation (typo, out-of-enum value, etc.). |

## DocSet commands

```
dgml docset create --name NAME [--id DOCSET_ID] [--description DESC] [--key-question Q ...] [--extractor NAME]
dgml docset list
dgml docset show <docset_id>
dgml docset update <docset_id> [--name NAME] [--description DESC] [--extractor NAME | --clear-extractor]
dgml docset delete <docset_id>
dgml docset add-file <file_id> --docset <docset_id>   # auto-extracts when the
                                                     # DocSet has an extraction schema
dgml docset remove-file <file_id> --docset <docset_id>
dgml docset list-files <docset_id>
dgml docset generate <docset_id> [--generation-config <profile|path>] [--model <id>] [--label-model <id>] [--window-size <n>] [--max-tokens <n>] [...]
dgml docset run <docset_id> [--schema-from <file_id> ...] [--no-generate] [--no-extract] [generate flags] [--batch] [--no-wait] [--batch-deadline <duration>]
```

`docset create --id DOCSET_ID` sets the DocSet's id instead of generating one. It takes
the same grammar as `file add --id`: **3 to 40 characters using only lowercase letters,
digits, hyphens and underscores, and starting with a letter or digit**. Omit it for a
generated 12-character id. Fails with `CONFLICT` if a DocSet already holds the id (the
existing DocSet is left untouched) and with `INVALID_ARGUMENT` if the id is malformed.

`--extractor NAME` (on `create` and `update`) binds the DocSet to the
[custom extractor](custom-extractors.md) defined as `[extractors.NAME]` in the
config: its files are extracted with that extractor instead of dgml's own
pipeline. `update --clear-extractor` removes the binding. NAME follows the
DocSet id rule (3 to 40 lowercase letters, digits, hyphens and underscores,
starting with a letter or digit), with no double underscore and no underscore
at the end; another name is
`INVALID_ARGUMENT`, with nothing written, and the message
suggests a fixed name where one exists. The name is not checked against the
config, since machines that share a docstore can configure different
extractors: a name this workspace's config does not define is bound with a
warning on stderr, and extracting from the DocSet fails with
`EXTRACTOR_NOT_CONFIGURED` until it is defined.

Every DocSet payload (`create`, `show`, `update`, each entry of `list`)
carries `extractor`, the bound name or `null`:

```json
{"id": "o8vr8rs488vg", "name": "Contracts", "description": "", "key_questions": [], "extractor": "contract"}
```

`docset delete` removes the DocSet and its file-assignment markers, but
**does not delete the underlying Files**. Files remain in
`<workspace>/files/` and may still belong to other DocSets.

**Auto-extract on assignment.** When the target DocSet has an extraction
schema set (`extraction-schema.rnc`), every assignment path fires value
extraction on the newly-assigned file: `docset add-file`, `file add
--auto-classify` (existing-DocSet decisions only — never a `"none"`
decision under `--auto-classify existing`, which leaves the file
unassigned), and `cluster` (existing-DocSet
matches — a DocSet created mid-run can't have a schema yet). The payload
gains an `extraction` block; extraction failures are **soft** (the error
lands in `extraction.error`, the assignment stands, exit stays 0). No schema
→ plain assignment, no block.

`extraction.usage` is the run's cost and token totals — the same numbers the
`extract_values` row in `usage.jsonl` carries — reported with or without
`--debug`, so a caller can account for auto-extraction cost without reading
`usage.jsonl`. A failed extraction reports what it spent before failing;
`usage` is `null` when nothing was spent (e.g. a config error).
`cost_usd` and the token counts are `null` when the provider did not report
them.

`extraction.model` is what produced the values, or what ran before the
failure: the values model, or for a DocSet bound to a
[custom extractor](custom-extractors.md) the extractor's reported model (or
its provider path) when its values were written. After an extractor failure it
is the values model when the fallback ran, whether or not that succeeded, and
`null` when no fallback ran (`fallback = false`), since no model ran at all.
For a DocSet bound to an extractor the block also carries `extractor`, as
`extraction extract` does: the name of the extractor whose values were
written, `null` on a failure or after a fallback.

```json
{
  "docset_id": "o8vr8rs488vg",
  "file_id": "5kqt9r5fowno",
  "assigned": true,
  "extraction": {
    "performed": true,
    "model": "gemini/gemini-3.1-pro-preview",
    "tool_calls": 0,
    "usage": {
      "cost_usd": 0.0123,
      "prompt_tokens": 12345,
      "completion_tokens": 234,
      "total_tokens": 12579,
      "cache_read_tokens": 0,
      "cache_creation_tokens": 0,
      "duration_s": 15.2
    },
    "error": null
  }
}
```

### `dgml docset generate <docset_id> [flags]`

Run the typed-block PDF→DGML pipeline over every file in a DocSet: each
PDF is transcribed window-by-window into a flat list of typed JSON blocks
(`generation.model`), then ONE batch-wide semantic-labeling call assigns
concept tags across all of the docset's documents at once
(`generation.label_model`), and the result is rendered deterministically
into a namespaced `dg:chunk`
document. The labeling vocabulary (the "roster") is planned automatically
from the documents, or supplied up front with `--schema-path` — which skips
planning and **closes** the vocabulary, so the output carries your tag names and
no others (see [Supplying your own tag schema](#supplying-your-own-tag-schema)). Unseeded runs are staged: the largest documents label first (a
pilot), their observed evidence — verbatim example values, kinds, hierarchy —
confirms the planned vocabulary, and the rest of the batch labels against it.
There is no separate transform pass.

**Incremental, consistent growth.** Already-generated files are skipped (see
resume below), so adding a document and re-running generates only the new one.
To keep its tags consistent with the existing docset, the new document is
labeled seeded with the docset's own `authored-schema.json` if a previous
`--schema-path` run supplied one, else its derived `schema.json` — full
fidelity: role descriptions, observed examples, kind, hierarchy — else the flat
`cache/concept_roster.json` (default; disable all three with `--no-roster`).
A remembered **authored** schema closes the vocabulary, so an added document is
labeled against exactly the tags you supplied; a **derived** `schema.json` only
seeds, and labeling still coins for roles it doesn't cover. Every concept is emitted in the per-docset
`docset:` vocabulary namespace (`dg:` is framework-only), so growing the docset
never flips a tag's prefix. An already-generated file is still re-rendered
deterministically when its output changes as the docset's schema/roster grows
(e.g. entity-container grouping) — no re-transcription or re-labeling. These
show up in the top-level `rerendered` list.

Output always goes to the docset directory in the workspace
(`<workspace>/docsets/<docset-id>/`) — there is no output-directory flag,
so artifact placement is deterministic. Each file's generated DGML lands in
its per-(docset, file) directory at
`<workspace>/docsets/<docset-id>/files/<file-id>/<stem>.dgml.xml`. The
`cache/` at the docset root holds the small functional files the next run
reloads (`*_blocks.json`, `label_*_cNN_raw.json`, `concept_roster.json`) and
is always written. Its debug-only artifacts (raw LLM dumps,
`*.concept.xml`/`*.semantic.xml`, prompt listings) and `coverage_report.json`
are written only under the global `--debug` flag — a default run leaves the
workspace with final files plus that functional cache. The docset root also
gets `schema.json` (the generation tag schema, written during labeling) and —
at the very end of the run, after grounding and the semlink pass —
`full-schema.rnc`: the same schema rendered as RELAX NG Compact with the data
types observed in the final XML, losslessly reversible back to `schema.json`
(see [storage-layout.md](storage-layout.md)). The RNC render is the form that
ships in DGMLX bundles and is hashed into the file attestation.

**Grounding is part of generation.** After each `<stem>.dgml.xml` is
rendered it is grounded *in place* against the file's page OCR — a
`dg:origin` bounding-box attribute is added to every element whose
subtree grounded (leaf elements, mixed-content parents, *and* pure
containers), so the canonical `<stem>.dgml.xml` already carries page
positions. This pass is fully
deterministic (no LLM, no config): the DGML tree and the OCR word stream
are both "the document in reading order", so it is solved as a sequence
alignment (rare-n-gram anchoring + windowed diff), with a
weighted-similarity recovery pass for OCR noise, a span-search rescue for
repeated content, and a row-context pass for punctuation-only cells,
interleaved multi-line table cells, and digit-discrepant text. A file
with no `page_text/`
is written but left ungrounded, with a warning — it does not fail the run.

**The `dg:origin` attribute.** Qualified to whatever URI the document binds
the `dg` prefix to (the open `dgml.io` scheme on generated DGML; plain
`origin` on namespace-free XML). Its value is a `"; "`-separated list of
boxes, each `<page> <x1> <y1> <x2> <y2>` (space-separated) in integer image
pixels — top-left origin, relative to the page's
`page_images/page_N.{png,jpg}`:

```xml
<docset:Body structure="h3"
    dg:origin="3 307 367 1098 428; 4 307 254 1093 376">...
```

Elements with text-node children carry one box per visual line on each
page — the CSS `getClientRects()` analogue, uniform for leaves and
mixed-content parents. Pure containers (all-element children — sections,
lists, tables, rows, the document root) carry one union box per page — the
`getBoundingClientRect()` analogue — covering their grounded subtree. An
element is annotated only when at least half of its subtree's tokens
grounded.

**The `dg:style` attribute.** Alongside `dg:origin`, the grounding pass also
emits `dg:style` — observed visual formatting as inline CSS that can be copied
verbatim into an HTML `style` attribute. It is **sparse**: emitted only when a
property is evident in the source and applied at the most specific element
where observable, chosen by char-weighted majority over the element's own text
(if more than half a chunk's characters are bold, the whole chunk is bold).
Like `dg:origin`, it is qualified to the document's `dg` URI.

An inheriting property (`color`, `font-*`, `text-align`, `text-transform`,
`white-space`) is emitted only on the element that *introduces* it — a
descendant that would merely inherit the same value from an ancestor does not
repeat it (`dg:style` is copied verbatim into HTML `style`, where these
properties inherit). So a paragraph rendered entirely red carries
`color: red` once, on the paragraph — not again on every inner span.
Conversely, a descendant whose own formatting *differs* from what it would
inherit carries the overriding value **even when that value is the CSS
default** — e.g. a plain run inside a bold heading emits `font-weight: normal`,
so it doesn't render bold under HTML inheritance. Non-inheriting properties
(`text-decoration`, `background-color`) are never suppressed this way.

```xml
<docset:CompanyName dg:structure="span" dg:style="font-weight: bold; color: gray">Acme Corp</docset:CompanyName>
```

For `--text-mode digital` and `hybrid`, the facts are read deterministically
from the PDF's glyphs via pdfminer (font weight/slant from the font name, size,
and text fill color), carried through `page_text/page_N.json`. The deterministic
path derives `font-weight`, `font-style`, `font-size` (an `em` bucket relative to
the page's modal body size: `0.75em | 1em | 1.25em | 1.5em | 2em`), `color` (any
CSS named color), and `text-transform: uppercase` (all-caps text).
`--text-mode ocr` carries no font facts, so `dg:style` is empty there unless the
workspace opts into the image-based path by setting `enabled = true` in the
`style` section of `config.toml` (the section ships disabled; it optionally
names a vision `model` — see [storage-layout.md](storage-layout.md)). That path assesses the
same properties from the page image **plus `text-align`** (which needs the
rendered layout to judge). It is honored only for OCR files and never competes
with the deterministic digital/hybrid path. A malformed `style` section fails
`generate` up front with `STYLE_CONFIG_INVALID`.

Requires only the base `dgml` install — the generation pipeline reuses
the workspace's pre-rendered `page_images/page_N.{png,jpg}` files at LLM
input time, so no extra rasterizer is needed at run time (and no
GPL/poppler escape hatch). For non-workspace inputs (library callers
passing arbitrary paths), the pipeline renders to a tempdir via the
same canonical `pages.render_pages` (the configured engine — ghostscript by
default; see [PDF engine configuration](#pdf-engine-configuration)).

Each model resolves from its per-task field (`generation.model`,
`generation.label_model`) or, when unset, the `standard` `[models]` tier — for
both tasks, since measurement did not support paying the `advanced` tier for
labeling. There is no code default: if neither a
field nor a tier names a model it fails with `GENERATION_CONFIG_MISSING`, a
malformed one with `GENERATION_CONFIG_INVALID`. Each model carries its own
credentials (`api_key`/`api_key_env`/`api_base` for transcription,
`label_api_key`/`label_api_key_env`/`label_api_base` for labeling), written beside
it — a section credential in a layer that sets no section model is
`GENERATION_CONFIG_INVALID` when generation runs (other commands are unaffected),
and a tier model takes its tier's credentials.

`--generation-config <profile|file>` and `--model` / `--label-model` override the
models for one run (precedence: flags > `--generation-config` > the merged
config). A model's credentials move with it, so a model a flag names takes none
of the file's, the workspace's or a tier's key or `api_base`, and a model the
file names takes only the file's credentials.

A profile's, flag's or file's model that carries no credentials of its own takes
the `[models]` provider key for its provider (`anthropic_api_key_env`, …, from
the highest config layer that sets one), as a tier does; a model at a custom
`api_base` never does. With no such key it reads LiteLLM's per-provider env var
(`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, …). To run a model with a different key
or a custom endpoint, write the model and its credentials together in
`[generation]` or in the `--generation-config` file.

Anthropic extended thinking is off for both passes
unless `generation.thinking = "adaptive"` says otherwise — a Claude 4.6+/5 model
thinks adaptively when a request omits the field, so the mode is stated rather
than inherited. See the [`generation` config
section](storage-layout.md#generation-required-for-dgml-docset-generate).
| `--window-size <n>` | `10` | Pages per transcription window. |
| `--temperature <f>` | `0.0` | LLM temperature. |
| `--max-tokens <n>` | `64000` | LLM max output tokens per call, clamped to each model's own ceiling. A long document produces *more* calls rather than bigger ones (transcription is windowed, labeling is chunked), so this is headroom rather than a target — the largest reply measured across 1,884 cached calls was ~29.9K tokens, from the roster-sized `describe_concepts` call. Raising the ceiling costs nothing on calls that don't use it, since billing is on tokens actually produced. |
| `--thinking <mode>` | from config | Anthropic extended thinking for both generation passes: `disabled`, `adaptive`, or `between_tools` (Claude Sonnet 5.5's off switch: it rejects `disabled`). Overrides `generation.thinking`, whose default is `disabled`. Omitting the field on the wire is **not** the same as turning thinking off — Claude 4.6+/5 models reason adaptively unless told not to, so the mode is stated rather than inherited. Ignored for non-Anthropic models. |
| `--no-coverage` | off | Skip word-coverage metrics (unique-lexicon recall, ROUGE-1/2) computed against the workspace `page_text/`. |
| `--cache-dir <dir>` | `<docset-dir>/cache` | Directory for the generation cache (functional `*_blocks.json` / `label_*_cNN_raw.json` / `concept_roster.json`, always written; plus per-window debug snapshots when `--debug` is set). |

The global `--debug` flag also writes the per-file
`<stem>.dgml.grounding_stats.json` sidecar (grounding match rates,
ungrounded snippets); the `dg:origin` boxes themselves are always written
into `<stem>.dgml.xml` regardless.
| `--max-parallel-calls <n>` | `4` | Max documents transcribed concurrently (windows *within* a document stay serial). The LLM call is network-bound, so threads overlap the latency. Set to `1` to disable. Tune to your provider's RPM tier — e.g. Gemini free ~10-15 RPM, Gemini paid Flash 500 RPM, OpenAI free 500 RPM, Anthropic tier-1 ~50 RPM. |
| `--schema-path <f>` | none | The tag schema to label against, in any of four forms detected by **content** (not by file extension) — see [Supplying your own tag schema](#supplying-your-own-tag-schema). Supplying a schema means the generated DGML uses **those tag names and no others**: the planning pass is skipped and the vocabulary is closed. Content whose role has no matching tag is **not** dropped — it renders as `dg:chunk` with its text, structure, and `dg:origin` intact. Role descriptions, curated examples, and kind all feed the labeling prompt; the tag hierarchy (`parent_role`) seeds entity-container grouping. To let labeling invent its own vocabulary instead, don't supply a schema. |
| `--extend-schema` | off | Treat the supplied schema as a **foundation** rather than the whole vocabulary: your tag names are reused wherever one fits, and labeling may coin a new name for a recurring role your schema doesn't cover. Coined names are reported per file under `added_concepts` — the candidate list for your next revision. Requires a supplied schema (`--schema-path`, or one a previous run remembered); errors without one. The mode is **per-run**, not remembered — a later run with no flags goes back to strict. |
| `--no-roster` | off | Disable automatic vocabulary reuse. By default an incremental generate seeds labeling from the docset's own `authored-schema.json` (whatever a previous `--schema-path` run supplied), else its derived `schema.json` (full fidelity: descriptions, observed examples, kind, hierarchy), else the flat `cache/concept_roster.json`, so newly-added documents stay tag-consistent with the existing docset; this flag labels them in isolation instead. A remembered **authored** schema closes the vocabulary exactly as `--schema-path` does; a schema the pipeline **derived** only seeds, and labeling keeps coining. Only the authored slot seeds entity-container grouping. Ignored when `--schema-path` is given. |
| `--no-semlinks` | off | Skip the final semantic-link pass. By default each grounded `<stem>.dgml.xml` gets semantic links added in place — relationships the tree's nesting can't capture, written as `dg:itemprop` (predicate) + `dg:href` (`#id`, or space-separated `#id`s) on the subject, with `xml:id`s assigned to both ends. Covers references (`references`, `incorporates`, `signatoryOf`, …), relative dates (`relativeTo`/`effectiveOn`, ISO-8601 offset in `dg:value`), and derived values (`greaterOf`/`lesserOf` formulas, `escalates`, `valueFrom`). The model proposes links on the labeling model (`generation.label_model`), then a skeptical pass verifies them. Each converted file's `results` entry carries a `links` count. |
| `--no-semlink-cache` | off | Always call the model for the semantic-link pass. By default the pass is cached on what the model actually reads — tag names and text, plus the labeling model, the link prompts, and whether the review pass runs. Attributes are deliberately excluded, because the prompt never shows them: grounding a document or renaming a namespace prefix does not change its links, so those runs replay the cache instead of paying again. The cache stores the links themselves, not a second copy of the XML, and they are written onto whatever the current render produced. This flag forces a fresh call — use it when something the key cannot see has changed, such as a provider-side model update behind a stable model id. |
| `--no-semlink-verify` | off | Skip the second, skeptical pass that reviews each proposed link. The link pass then makes one model call per document instead of two, which cuts its wall-clock time by about 60%, and keeps roughly twice as many links — including the weaker ones the review would have dropped. Use it when you want breadth and speed over precision. Reviewed and unreviewed results are cached separately. |
| `--batch` / `--no-batch` | `[generation] batch`, else off | Send the batchable model calls through the provider's batch API: half the price per token, but results can take up to 24 hours. See **Batch mode** below and [batch-mode.md](batch-mode.md). `--no-batch` forces the synchronous pipeline even when the config enables batch mode. |
| `--no-batch-label` / `--batch-label` | `[generation] batch_label`, else on | Under `--batch`, labeling batches by default: every document at once under a closed vocabulary, otherwise (open or `--extend-schema`) one document at a time in the synchronous order, so the output is byte-identical at batch price but each document waits about one batch round trip (pair it with `--no-wait`). `--no-batch-label` labels with ordinary synchronous calls instead, under every vocabulary; everything else still batches. `--batch-label` forces batch labeling over `batch_label = false`. Requires batch mode (`BATCH_JOB_INVALID` without it). |
| `--batch-poll-interval <seconds>` | `30` | Seconds between batch status checks under `--batch`. Must be positive. |
| `--no-wait` / `--job <job_id>` | off | Batch job mode (requires batch mode): `--no-wait` submits a wave and exits with a `batch_job` payload; `--job` continues a job. See [Batch jobs](#batch-jobs---no-wait-and-dgml-batch). |
| `--batch-deadline <duration>` | none | Stop waiting on the provider's batches this long after the run (or job) starts: `90m`, `6h`, `1d`, or seconds. Past it, open batches are canceled, results already produced are kept, and the rest of the run runs synchronously. Requires batch mode. See [Batch deadline](#batch-deadline---batch-deadline). |

**Document-level resume.** If a file's per-(docset, file)
`<stem>.dgml.xml` already holds a generated document tree, that file is
skipped — a crashed run can be re-invoked with the same arguments and only
unfinished documents are re-processed. Within a re-processed document,
transcription itself also resumes: a cached `cache/<stem>_blocks.json`
(written right after Pass A) is reloaded verbatim instead of re-transcribing,
so re-running a document whose output was removed — or relabeling a docset
after deleting its `.dgml.xml` outputs and label caches — pays only for
labeling and rendering. Delete the `_blocks.json` file to force a fresh
transcription. When *every* assigned file is already
converted the command exits 0 with the same envelope
(`summary.converted == 0`, each file a `skipped` entry in `results`) and no
LLM call is made. An **extraction-only** file (a `dg:extraction` with no
tree, from running `extraction extract` first) does *not* count as
converted: generate builds its tree and carries the existing
`dg:extraction` over into the fresh render (`full-extraction`). The same
carry-over protects re-rendered files — a namespacing-driven re-render
never drops extracted values.

Payload on a normal run — the shared batch envelope (`summary` count block +
per-item `results`, each carrying a `status`), matching the bulk `file add`:

```json
{
  "docset_id": "p9pjusnwg50l",
  "docset_name": "Q2 contracts",
  "summary": { "total": 3, "converted": 2, "skipped": 1, "failed": 0 },
  "models": { "model": "anthropic/claude-haiku-5-5", "label_model": "anthropic/claude-sonnet-4-6", "source": "config" },
  "rerendered": [],
  "output_key": "docsets/p9pjusnwg50l",
  "coverage_report": "docsets/p9pjusnwg50l/coverage_report.json",
  "results": [
    {"status": "skipped", "file_id": "ab55kdjs93kk", "source": "already-done.pdf", "output": "docsets/p9pjusnwg50l/files/ab55kdjs93kk/already-done.dgml.xml"},
    {"status": "converted", "file_id": "k7q3xb91pmrf", "source": "contract-a.pdf", "output": "docsets/p9pjusnwg50l/files/k7q3xb91pmrf/contract-a.dgml.xml", "grounded": true, "matched_token_pct": 99.6, "elements_annotated": 445}
  ]
}
```

`models` records the effective transcription/labeling models actually used for
the run and a `source` recording where they came from — `config` (workspace
`generation` section), `profile:<name>` or `file` (from `--generation-config`),
`override` (from `--model`/`--label-model`), or a combination such as
`profile:fast+override`. This keeps the model choice visible/recorded in the
run's own output, not just in `config.json`.

**Batch mode.** `--batch` (or `batch = true` under `[generation]` in
`config.toml`, or `DGML_GENERATION__BATCH=true`; the flag wins, `--no-batch`
turns it off, and anything but a boolean is `GENERATION_CONFIG_INVALID`) runs
the batchable stages through the provider's batch endpoint. The requests are
the same bytes the synchronous run sends, so the output is the same; what
changes is the price and the wall-clock time.

- **Transcription** batches one wave per window position: window 1 of every
  document together, then window 2 of the documents that have one, and so on.
- **Roster planning, gap planning and concept descriptions** batch under every
  vocabulary, each as its own one-request stage over the labeling model:
  planning's draft, then its refine turn (`plan`, two waves);
  `--extend-schema`'s gap planning (`plan_gaps`, one wave); the descriptions of
  concepts coined during labeling (`describe`, one wave).
- **Labeling** batches by default. Under a closed `--schema-path`
  vocabulary, where no document's labels can change the next document's
  prompt: every document at once (`mode: "all-at-once"`). Under an open or
  `--extend-schema` vocabulary each document is labeled against what earlier
  documents added, so each document is its own batch stage, in the
  synchronous order (`mode: "per-document"`): its chunks share a wave, the
  roster is updated once it is done, and every request is the synchronous
  run's. Latency is about one queue round trip per document; for more than a
  few documents run with `--no-wait` and `dgml batch resume`.
  `--no-batch-label` (or `batch_label = false` under `[generation]`; anything
  but a boolean is `GENERATION_CONFIG_INVALID`) labels synchronously instead
  (`mode: "sync"`).
- **Image style** (OCR files, when the workspace's `style` section is
  enabled): every OCR page's vision request in one wave (`style`), after
  grounding and before the link pass.
- **Semantic links**: every document's propose request in one wave, then the
  verify requests. The link cache works as usual, and documents that would
  share a cache entry share one request.
- Batch backends exist for `anthropic/` models (Message Batches),
  `gemini/` models (Gemini Developer API Batch API) and `openai/` models
  (Batch API; a model litellm serves through the Responses API, such as
  `gpt-5-pro`, is refused, see [batch-mode.md](batch-mode.md#providers)). The
  transcription, labeling, link and (when enabled) style models are checked
  before any model call; one with no batch backend fails the command with
  `BATCH_UNAVAILABLE`, naming the stage and model. The labeling model is
  checked under every vocabulary, because planning and links batch over it.
  Batch mode never quietly falls back to full price.
- The batch backend supports litellm `>=1.114,<1.115` only, because it reuses
  litellm internals to send exactly the synchronous request. With another
  version installed, `--batch` fails with `BATCH_UNAVAILABLE`.
- A request the provider could not serve is retried once in the next wave,
  then sent synchronously at full price (`sync_fallbacks`). `usage.jsonl` rows
  record which tier each operation used (`tier`); an operation served by both
  tiers writes one row per tier, marked `context.tier_split: true`.

Under batch mode the payload gains a `batch` block. It is absent otherwise,
so a synchronous run's payload is unchanged. Each stage reports its wave
counters and cost, or why it did not batch:

```json
"batch": {
  "enabled": true,
  "stages": {
    "transcribe": {"waves": 3, "batches": 3, "requests": 5, "batch_ok": 5, "sync_fallbacks": 0, "resubmitted": 0, "failed": 0, "batch_ids": ["msgbatch_…"], "cost_usd": 0.021, "standard_cost_usd": 0.042, "saved_usd": 0.021},
    "plan": {"waves": 2, "batches": 2, "requests": 2, "batch_ok": 2, "sync_fallbacks": 0, "resubmitted": 0, "failed": 0, "batch_ids": ["msgbatch_…"], "cost_usd": 0.004, "standard_cost_usd": 0.008, "saved_usd": 0.004},
    "label": {"mode": "per-document", "documents": 2, "waves": 2, "batches": 2, "requests": 2, "batch_ok": 2, "sync_fallbacks": 0, "resubmitted": 0, "failed": 0, "batch_ids": ["msgbatch_…"], "cost_usd": 0.012, "standard_cost_usd": 0.024, "saved_usd": 0.012},
    "links": {"waves": 2, "batches": 2, "requests": 4, "batch_ok": 4, "sync_fallbacks": 0, "resubmitted": 0, "failed": 0, "batch_ids": ["msgbatch_…"], "cost_usd": 0.021, "standard_cost_usd": 0.042, "saved_usd": 0.021}
  }
}
```

The counters are `waves` (round trips), `batches`, `requests`, `batch_ok`,
`sync_fallbacks`, `resubmitted`, `failed` and `batch_ids` (plus `bisections`
when a batch was split after a batch-level rejection). The cost fields:

| Field | Meaning |
|---|---|
| `cost_usd` | What this stage's responses were billed at, at the tier actually used: a batch result at the batch price, a synchronous fallback at the standard price. |
| `standard_cost_usd` | What the same responses cost at the standard price. |
| `saved_usd` | `standard_cost_usd − cost_usd`. |

All three are `null` when a response came back without a price. They cover
the batched stages only; a stage that ran synchronously (labeling under
`--no-batch-label`) has its cost in `usage.jsonl` under `--debug`.

`label` reads `{"mode": "all-at-once", <counters>, <cost fields>}` under a
closed vocabulary, `{"mode": "per-document", "documents": <n>, <counters>,
<cost fields>}` under any other (counters summed over every document's
stage), and `{"skipped": "batch labeling is off (batch_label = false)",
"mode": "sync"}` under `--no-batch-label`. When a per-document labeling stage
fails as a whole, that document and every later one get a `label_error`; the
run's job ends `failed`, and `dgml batch resume` relabels from the failed
document onward, replaying everything served before it.
`links` reads `{"skipped": "--no-semlinks"}` when the pass is off, and
`{"skipped": "every link plan was cached"}` when no request was needed.
`plan`, `plan_gaps`, `describe` and `style` appear only when that call ran
(planning is skipped under a supplied schema; descriptions when no concept was
coined), except that `style` reads `{"skipped": "no OCR document with a page
to style"}` when the `style` section is enabled but nothing needed it.
Wherever `skipped` appears it is a string reason, never a boolean.

`summary` counts always sum to `total`: every assigned file lands in exactly
one of `converted` / `skipped` / `failed`. A per-file problem does not abort
the run — it becomes a `failed` entry in `results` and the batch continues,
exiting 0 (partial success, matching `dgml cluster`).
Three things produce a `failed` entry:

- **`FILE_NOT_FOUND`** — the file's source is missing from
  `<workspace>/files/<file_id>/`.
- **`GENERATION_FAILED`** — the pipeline produced no output for the file
  (transcription failed and was skipped internally), **or** two assigned files
  share a filename (the pipeline keys documents by filename and can't tell them
  apart, so both are failed; rename to convert them). When transcription failed
  with a captured cause (e.g. an LLM/provider error that survived retries), the
  `error.message` carries a short, single-line summary of it — so the reason is
  available without `--verbose`. The full, untruncated error still goes to
  stderr under `--verbose`.

`output_key` is the docset's storage key (`docsets/<docset-id>`); per-file DGML
lands under its `files/<file-id>/` subdirectory (see each `results` entry's
`output`). Both `output_key` and `coverage_report` are store-native keys, not
local paths, so the envelope is meaningful whatever backend the workspace uses.
`coverage_report` is the report key only when a report was actually written;
it is `null` when `--no-coverage` is set, no file had `page_text/`, or
`--debug` was not passed (coverage is still computed and its per-file summary
printed under `--verbose`, but the `coverage_report.json` file is written only
under `--debug`).

A `failed` entry looks like:

```json
{ "status": "failed", "file_id": "ab55kdjs93kk", "source": "gone.pdf",
  "error": { "code": "FILE_NOT_FOUND", "message": "source not found at ..." } }
```

A `converted` entry carries `output` (the written DGML path), `links` (the
semantic-link count; `link_error` appears instead when the link pass could not run, and the document keeps its unlinked DGML), the grounding fields (`grounded`, then either
`matched_token_pct` + `elements_annotated` or `grounding_error`), and — **only
when that file's labeling could not reach the model at all** (a wrong/absent
`generation.label_model` key, a bad model id, or a network error) — a
`label_error`:

```json
{ "status": "converted", "file_id": "k7q3xb91pmrf", "source": "contract-a.pdf",
  "output": "/ws/.../contract-a.dgml.xml", "links": 0, "grounded": true,
  "matched_token_pct": 99.6, "elements_annotated": 445,
  "label_error": { "code": "LABEL_MODEL_UNREACHABLE", "message": "AuthenticationError: ..." } }
```

The document still converts (`status: "converted"`, exit 0) — it just renders
without concept tags. `label_error` makes a misconfigured `label_model` visible
in the normal JSON, not only under `--verbose`. It is present *only* on affected
files (like `grounding_error`), and only for a hard "couldn't reach the model"
failure — a model that runs but simply produces few/no labels is a normal soft
outcome and is not flagged. Most misconfigurations are caught earlier by the
pre-flight check below; `label_error` covers the runtime failures that slip past
it (a transient network/rate-limit error, or a well-formed but nonexistent model
id).

Errors (run-level, error envelope + exit 1):

| Code | Cause |
|---|---|
| `DOCSET_NOT_FOUND` | `<docset_id>` does not exist. |
| `EMPTY_DOCSET` | DocSet exists but has no files assigned. |
| `GENERATION_CONFIG_MISSING` | A generation model can't be resolved — neither the per-task field (`generation.model` / `generation.label_model`) nor its `[models]` tier (`standard` / `advanced`) is set in the merged config. |
| `GENERATION_CONFIG_INVALID` | The `generation` section is malformed (bad model string, both `api_key` and `api_key_env` set, etc.). A **pre-flight check** (before any transcription spend) also raises this for a model string with no resolvable provider. |
| `CONVERSION_CONFIG_INVALID` | The `conversion` section is malformed or has a key that is not a format family (`conversion.doc` instead of `conversion.docx`). A **pre-flight check** (before any transcription spend, and before a `--batch` job is opened) loads the section, so this fails the run even when every file in the DocSet is a PDF. |
| `AUTH_ERROR` | Pre-flight check: the API key for `model` or `label_model`'s provider is absent (and no `api_key` / `api_key_env` set). Skipped when `generation.api_base` is set, since a custom endpoint may authenticate differently. |

> stdout is a single JSON object. The transcription / labeling / render
> progress lines go to stderr, and only when `--verbose` is passed.

#### Supplying your own tag schema

`--schema-path` takes the vocabulary you want to see in the generated DGML.
The pipeline then stops inventing one and labels against yours instead.

There are two ways to use it, for two different situations:

| you want | use | what comes out |
|---|---|---|
| only your vocabulary | `--schema-path X` | your tag names and **no others** |
| your vocabulary, plus whatever you missed | `--schema-path X --extend-schema` | your names reused first; new names coined only for roles you didn't cover, each reported back |

**Strict** is for when the schema *is* the specification — a fixed downstream
contract, a regulated vocabulary, anything where an unexpected tag is a defect.
**Extend** is for when you have a solid foundation but expect gaps: you get your
vocabulary applied first and a reviewed list of what the documents needed beyond
it, which you fold into the next revision.

> **How much of the output stays under your tags depends on how much of the
> document your schema covers** — a property of your documents, not of how many
> tags you wrote. The same schema can carry most of a short, regular document
> and a quarter of a long, dense one.
>
> So on rich documents extend adds far more than it reuses, and
> `added_concepts` gets long. That is the mode working — those are real
> recurring roles your schema does not name — but the output is then mostly not
> your vocabulary. To keep it yours on a dense corpus, either grow the schema
> until it covers the document, or use strict and let unmatched content stay
> untagged.

> **Extend is an authoring aid, not a setting to leave on.** Your supplied tags
> are stable across runs by construction; the names it *coins* are not — the
> supplement is largely re-invented each run, which is the tag drift DGML exists
> to prevent. Treat extend as one step in a loop: run it, review
> `added_concepts`, fold what you want into your schema, then run strict for
> output you intend to keep or query.

Neither mode is a way to improve extraction accuracy — against a no-schema run
neither scores better. What a supplied schema buys is control: your vocabulary,
applied consistently, with a report of what fell outside it.

Neither mode plans a vocabulary of its own, and both keep every downstream pass
— grounding, semantic links, value typing, table and list consolidation — exactly
as a default run does. What a supplied schema removes is vocabulary *invention*,
not augmentation.

> **This drives the whole document, not field extraction.** The schema is
> applied to *every* element of the document tree — heading, clause, paragraph,
> list item, table row, cell, inline value. DGML's separate
> [extraction schema](#extraction-commands) (`extraction-schema.rnc`, driven by
> `dgml extraction`) is what selects a few typed fields into a
> `<dg:extraction>` subtree; that is a different feature and this flag does not
> touch it.

**Four input forms**, detected by content so the flag stays one flag:

*A — a plain tag list.* One name per line; blank lines and `#` comments ignored.

```
# Liquor distribution purchase orders
CustomerName
PurchaseOrderNumber
OrderDate
ProductDescription
Quantity
UnitPrice
PaymentTerms
```

*B — names with descriptions (recommended).* A JSON object mapping each name to
a one-line description of the role it plays.

```json
{
  "CustomerName":        "Legal name of the customer placing the order",
  "PurchaseOrderNumber": "Identifier the customer assigned to this order",
  "OrderDate":           "Date the order was placed",
  "PaymentTerms":        "Terms governing when payment is due"
}
```

*C — a full `schema.json`.* Use this when you need structural `kind`, example
values, or hierarchy. It is also what `docset generate` exports, so a natural
workflow is to generate once, hand-edit the export, and feed it back.

```json
{
  "tags": {
    "OrderLines":  { "role": "The table of ordered products",
                     "kind": "section" },
    "OrderLine":   { "role": "One product line on the order",
                     "kind": "row",    "parent_role": "OrderLines" },
    "OrderQuantity": { "role": "Number of units ordered on a line",
                       "kind": "inline", "parent_role": "OrderLine" }
  },
  "notes": "Free-form notes about this docset's vocabulary."
}
```

*D — `full-schema.rnc`*, the lossless RELAX NG Compact render of the same
information, also written by `docset generate`. Recognized by the `.rnc` suffix.

| field | required | what it does | reaches the model? |
|---|---|---|---|
| **name** | yes | The tag emitted in the DGML, as `<docset:Name>`. | yes, verbatim |
| **role** / description | no, but **recommended** | One line describing what the tag holds; what the model matches content against. This is the field worth writing. | yes, first 100 characters |
| **kind** | no — defaults to `inline` | `section` (a region grouping other content), `row` (a repeating record in a table), `inline` (an atomic value). | yes, as `[section]` / `[row]` / `[value]` |
| **examples** | no — and not recommended | Representative real values; up to 3 stored. Testing found no benefit, and a way they can hurt: tags carrying examples get used less, while tags without them absorb that content — the example reads as a fence rather than a hint. Put the effort into `role` instead. | yes, first 2, 60 characters each |
| **parent_role** | no | Name of the tag that contains this one; groups related values under a shared container. Must name a tag the schema declares. | **no** — used deterministically |

**Tag names are taken verbatim.** `Notes`, `Details` and `Line Items` are all
accepted and preserved. The one transformation: characters illegal in an XML
element name become underscores, so `Line Items` is emitted as `Line_Items` —
`--verbose` reports every such rewrite. Write `LineItems` if that is what you
want to see.

**Matching is forgiving about style, strict about words.** `customername`,
`Customer_Name`, `CUSTOMER-NAME` and `Customer Name` all resolve to
`CustomerName`, so you will not lose values to a capitalization mismatch. A
*semantic* alias does not: `NameOfCustomer`, `ClientName`, `CustFirstLast` and
even `CustomerNames` are **rejected**, and that block renders untagged. Guessing
that two differently-named things mean the same role is how values end up under
the wrong tag, and a wrong tag is harder to notice than a missing one.

**Nothing is deleted.** "Closed" describes the tag vocabulary, not the output.
A block whose role has no matching tag is emitted as a generic `dg:chunk`
carrying its full text, its structural role, and its `dg:origin` page
coordinates. A short schema does not produce a short document — it produces the
same document with fewer semantically-tagged elements.

**Read the off-schema list.** Every converted file's `results` entry reports
the concepts that fell outside your schema — as `unmatched_concepts` under
strict (refused, so this is what your schema is missing) or `added_concepts`
under `--extend-schema` (coined and used, so this is what to consider adding):

```json
{ "status": "converted", "file_id": "k7q3xb91pmrf", "source": "order-a.pdf",
  "unmatched_concepts": { "count": 12, "distinct": 3,
    "examples": ["ProductPartNumber", "ShipVia", "NameOfCustomer"] } }
```

It is the fastest way to find gaps: rejects that look like roles you forgot mean
add them; rejects that look like aliases of tags you already have mean rename
them in your schema.

Two things worth knowing:

- `ColumnHeader` is a tag the renderer itself emits for a table's printed
  column-title row. Under a closed vocabulary it obeys the same rule as
  everything else, so declare it if you want those cells tagged.
- Up to 400 tags are shown to the model per call; a larger vocabulary loses its
  tail. Around 30 tags with one-line descriptions is a good target.

**The schema you supply is protected from the run's own output.** It is stored
verbatim (in canonical Schema v1 form) as `docsets/<id>/authored-schema.json`,
which the derived `schema.json` never overwrites — so a later `generate` with no
flags re-seeds from what you wrote, not from `yours + everything coined`.

```bash
# Strict: the output carries your tag names and no others
uv run dgml docset generate <docset_id> --schema-path ./my-schema.json

# Later runs remember the schema — no need to re-supply the file
uv run dgml docset generate <docset_id>

# Extend: your vocabulary first, gaps coined and reported as added_concepts
uv run dgml docset generate <docset_id> --schema-path ./my-schema.json --extend-schema
```

**Ordinary incremental runs are unaffected.** Closure follows *authorship*, not
the mere presence of a seed. A schema **you** wrote is a specification and is
applied as one; a `schema.json` the **pipeline** derived from its own labels is
a consistency hint, so the automatic reuse an incremental `generate` has always
done still seeds and still coins. Adding a document to a docset that never had
a supplied schema behaves exactly as before.

> **Grounding is part of `generate`.** There is no separate `dgml docset
> ground` command — `generate` writes `dg:origin` boxes into each
> `<stem>.dgml.xml` itself (see above). To re-run *just* the grounding pass
> on already-generated XML without regenerating (a maintenance/debug
> operation outside the public CLI), use `scripts/ground.py`:
> `uv run python scripts/ground.py --docset <id> [--file <id>] [--debug]`.

### `dgml docset run <docset_id> [flags]`

The whole docset pipeline in one command. It runs three steps in order, each
exactly as its standalone command would:

1. **Extraction schema** — `extraction generate-schema <docset_id>
   --from-file ...` from the `--schema-from` samples, but only when the docset
   has no extraction schema yet. A docset that already has one reuses it. With
   no schema and no `--schema-from`, schema generation and extraction are both
   skipped (the payload says why; the samples are never guessed).
2. **DGML** — `docset generate <docset_id>`.
3. **Values** — `extraction extract <docset_id> --all`.

| Flag | Meaning |
|---|---|
| `--schema-from FILE_ID` | Sample file for the schema step. Repeatable. Used only when the docset has no extraction schema. |
| `--no-generate` | Skip step 2. |
| `--no-extract` | Skip steps 1 and 3. |
| `--generation-config`, `--model`, `--label-model`, `--window-size`, `--temperature`, `--max-tokens`, `--transcription`, `--thinking`, `--no-coverage`, `--cache-dir`, `--max-parallel-calls`, `--schema-path`, `--extend-schema`, `--no-roster`, `--no-semlinks`, `--no-semlink-cache`, `--no-semlink-verify`, `--batch-label` / `--no-batch-label` | Passed to `docset generate` unchanged. |
| `--schema-model M` | Passed to `extraction generate-schema`. |
| `--values-model M`, `--values-effort E`, `--locations-effort E`, `--no-extractor-fallback` | Passed to `extraction extract`. |
| `--batch` / `--no-batch` | Every step through the provider's batch API, under **one** batch job. Defaults to `[generation] batch`. |
| `--batch-poll-interval S` | Seconds between batch status polls (default 30). |
| `--no-wait`, `--job ID` | Batch job mode for the whole run (see [Batch jobs](#batch-jobs---no-wait-and-dgml-batch)). |
| `--batch-deadline DURATION` | One deadline for the whole run (and its job), not one per step: once it passes, the step waiting on a batch cancels and collects it, and every later step runs synchronously (see [`--batch-deadline`](#batch-deadline---batch-deadline)). |

Payload: each step's normal payload, or a `skipped` reason, under `steps`:

```json
{
  "docset_id": "o8vr8rs488vg",
  "steps": {
    "schema":   {"docset_id": "o8vr8rs488vg", "schema_format": "rnc", "schema": "...", "from_file_ids": ["..."], "model": "anthropic/claude-opus-5-5"},
    "generate": {"docset_id": "o8vr8rs488vg", "summary": {"total": 12, "converted": 12, "skipped": 0, "failed": 0}, "...": "the docset generate payload"},
    "extract":  {"docset_id": "o8vr8rs488vg", "summary": {"total": 12, "ok": 12, "failed": 0}, "...": "the multi-file extraction payload"}
  }
}
```

A skipped step is `{"skipped": "<reason>"}` — for example `"--no-extract"`,
`"--no-generate"`, `"the docset already has an extraction schema"`, or `"the
docset has no extraction schema and no --schema-from sample files were given"`.

Under `--batch` every step keeps its own `batch` block, and the run adds a
top-level summary summed across steps (a skipped or unbatched step appears as
`{"skipped": "<reason>"}`: the step's own skip reason, such as `"--no-generate"`,
or `"the step ran no batch"`):

```json
"batch": {
  "enabled": true, "waves": 9, "batches": 9, "requests": 21, "batch_ok": 21,
  "sync_fallbacks": 0, "resubmitted": 0, "failed": 0,
  "cost_usd": 0.19, "standard_cost_usd": 0.38, "saved_usd": 0.19,
  "steps": {"schema": {"waves": 1, "...": "..."}, "generate": {"waves": 7, "...": "..."}, "extract": {"waves": 1, "...": "..."}}
}
```

**Exit code.** `0` when every step completed; per-file failures stay per file,
as in the standalone commands. A step that fails on **every** file (as a
multi-file `extraction extract` exits `2`) ends the run there: the full payload
is printed on stdout, each file's error in its entry, any later step is
`skipped` naming it, and the run exits `2`. A step that fails as a whole (an
empty docset, a missing configuration) fails the run: the step's own error code
(or `INTERNAL_ERROR` for an unexpected error), with `details` naming it either
way — plus any details of the step's own error, `completed_steps` (the steps
that ran, in run order) and `skipped_steps`:

```json
{"error": {"code": "EMPTY_DOCSET", "message": "docset run: step 'generate' failed: ...",
           "details": {"step": "generate", "completed_steps": [], "skipped_steps": ["schema"]}}}
```

**Pass-through options are checked up front.** Every step that may run is
parsed with its own command's parser before the first step starts (and before
any batch job is created), so a bad value — `--window-size abc`,
`--thinking sometimes` — fails the run at once with `INVALID_ARGUMENT` naming
the step and the flag, instead of argparse usage text (exit 2) from the
generate step after the schema step has already paid. A bad `--values-effort`
or `--locations-effort` is refused up front too (`GROUNDED_CONFIG_INVALID`), and
so is a missing `grounded` config when the extract step will run
(`GROUNDED_CONFIG_MISSING`), with or without `--batch`. So is
`--no-extractor-fallback` when the DocSet is bound to no custom extractor and
the extract step will run (`INVALID_ARGUMENT`), and a binding the config does
not define (`EXTRACTOR_NOT_CONFIGURED`).

```json
{"error": {"code": "INVALID_ARGUMENT",
           "message": "docset run: invalid option for step 'generate': argument --window-size: invalid int value: 'abc'"}}
```

**Batch pre-flight.** Under `--batch`, every model a planned step will send to
a batch is checked before any work: the schema model (when a schema will be
generated), the transcription, labeling, link and (OCR files) style models, and
the values model. A model with no batch backend fails with `BATCH_UNAVAILABLE`
naming the stage (`stage 'extract' (model '...')`, `stage 'generate.transcribe'
...`), and no job is created.

**One job for the whole run.** With `--batch --no-wait`, the run pauses at
whichever step first has a wave in flight, and `dgml batch resume <job_id>`
continues the pipeline from there. A resume re-runs every step: steps that
already finished replay their responses from the job at no cost, so each
response is billed exactly once. What a job works on is fixed when it starts —
whether it generates the schema, which files it converts, which semantic-link
plans count as cached — so a step's own writes never change a later run.
`dgml batch status` shows the step the job is on. A resume that trips the drift
guard (`BATCH_JOB_NONDETERMINISTIC`, see
[Batch jobs](#batch-jobs---no-wait-and-dgml-batch)) stops the run at that
step: no later step runs or submits anything, and the error's `details.step`
names the step.

## Extraction commands

Schema-driven value extraction pulls a defined set of fields out of a document
and grounds each value back to the source page. It is distinct from `docset
generate`, which transcribes the *whole* document.

Two formats are involved:

- **Schema** — the canonical at-rest form is **RELAX NG Compact**
  (`extraction-schema.rnc`, per the DGML spec §12/§13). The CLI also *accepts*
  a JSON Schema on input and converts it to RNC before storing (see
  `set-schema` below for the accepted dialects). Schemas may carry
  `## Prompt:` annotations guiding the LLM where to find each field, and a
  field's content model may be a **value enumeration**
  (`( "electric" | "water" | … )`) constraining the normalized value to a
  closed token set — extraction then returns the verbatim page text plus the
  classifying token as `dg:value`.
- **Values** — extraction writes a `dg:extraction` element **inside the file's
  core `<stem>.dgml.xml`** (spec §13), holding the schema's fields as `docset:`
  elements with `dg:value`/`xsi:type` and `dg:origin`. There is no separate
  values file. Two modes (reported as `mode` on the `extract` payload):
  `full-extraction` when the file already has a generated document tree (the
  `dg:extraction` is added as a sibling), or `extraction` when the core file is
  created with only the `dg:extraction` element. The CLI can return the values
  as values-shape JSON on request.

The LLM is configurable like every other model-using command — via the
`grounded` section of the workspace `config.toml` (`schema_model`,
`values_model`, `values_reasoning_effort`, `locations_reasoning_effort`, API
keys, `max_tool_iters`, `call_timeout_seconds`), with per-call overrides on the
commands below (`call_timeout_seconds` is config-only; the global `--time-limit`
bounds a whole command).
`keep_unboxed_values` (under "Value provenance" below) has no per-call
override either: it is set in the `[grounded]` table, or by a library caller
with `Grounded(keep_unboxed_values=True)`.

### `dgml extraction generate-schema <docset_id> [--from-file ID ...] [--schema-model M] [--batch]`

Ask the configured `schema_model` to propose an extraction schema from one or
more sample PDFs, then store it as `extraction-schema.rnc`. `--from-file` is repeatable and
defaults to every file in the DocSet. Errors `NO_FILES` if the DocSet is empty
and no `--from-file` is given.

The model submits a **typed field tree** — each leaf carries the XSD datatype it
chose (`date`, `decimal`, `integer`, `boolean`, `gYear`, …, or `text`) — which
is rendered straight to the at-rest RNC (leaves emit `xsd:date`, `xsd:decimal`,
etc.). There is no grounded-field JSON Schema intermediate; datatypes are native
to the generated schema, and downstream extraction normalizes each typed value
to a `dg:value`/`xsi:type`. The output shape is unchanged.

All samples go in one request. If the provider refuses it as too large
(Anthropic's `request_too_large`, an HTTP 413, Gemini's "payload size
exceeds"), every sample stays in the request but the largest are cut to their
leading pages, sharing half the bytes of the refused request fairly, and the
model is told which samples are partial. This repeats until the request is
accepted. A sample whose first page alone does not fit its share is left out,
and each cut or left-out sample is logged as a warning. `from_file_ids` still
lists every requested file.

```json
{
  "docset_id": "o8vr8rs488vg",
  "schema_format": "rnc",
  "schema": "namespace dg = \"http://dgml.io/ns/dg#\"\n...",
  "from_file_ids": ["5kqt9r5fowno"],
  "model": "anthropic/claude-opus-5-5"
}
```

`--batch [--batch-poll-interval SECONDS]` sends the one schema request through
the provider's batch API (about half price; one batch round trip, usually
minutes, at most 24 hours). The request is identical to the synchronous one and
so is the stored schema; the payload gains a top-level `batch` block with the
wave stats (`provider`, `waves`, `batches`, `requests`, `batch_ok`,
`sync_fallbacks`, `resubmitted`, `failed`, `batch_ids`) and the cost fields
(`cost_usd` billed, `standard_cost_usd` what the same responses cost
synchronously, `saved_usd`; `null` when a response carried no price), and the
usage row carries `tier: "batch"`:

```json
"batch": {"provider": "anthropic", "waves": 1, "batches": 1, "requests": 1,
          "batch_ok": 1, "sync_fallbacks": 0, "resubmitted": 0, "failed": 0,
          "batch_ids": ["msgbatch_..."],
          "cost_usd": 0.12, "standard_cost_usd": 0.24, "saved_usd": 0.12}
```

A `schema_model` whose provider has no batch backend fails with
`BATCH_UNAVAILABLE` before any PDF is read or request sent, as does an OpenAI
model litellm serves through the Responses API for this request (gpt-5.4 and
later, which get tools with a reasoning effort here). See
[batch-mode.md](batch-mode.md).

### `dgml extraction set-schema <docset_id> --schema-file PATH`

Set the DocSet's extraction schema from a file. Accepts a `.rnc` (RELAX NG
Compact) or `.json` (JSON Schema) document — JSON is converted to RNC.
Anything outside the supported RNC subset is rejected with `SCHEMA_INVALID`.
RNC is the only on-disk form. Returns `{docset_id, schema_format: "rnc", schema}`.

Accepted JSON dialects (all convert to the same RNC):

- the engine's own projection (`get-schema --schema-format json` output):
  leaves are `{"$ref": "#/definitions/extracted_value"}` with optional
  `datatype` / `value_enum` / `prompt` / `example` / `description` /
  `item_name` sidecar keys on the property node (legacy `grounded_field`
  refs and the grounded/computed `anyOf` union are still accepted);
- **standard-dialect schemas** (e.g. draft 2020-12 exports from another
  system): a root `$ref`, local `$defs`/`definitions` `$ref`s (sibling
  annotation keys merge over the target), `title` as the DGML element name,
  and leaves recognized *structurally* — an object whose properties are a
  subset of `{text, value, locations, inputs, evidence, method, calculation}`
  (or the 0.7 `derived_from`/`computed`) with `text` present is a leaf, its `value`
  subschema mapped to the field type (`enum` list → value enumeration;
  `format: date` / `type: integer` / `boolean` / `number` / a plain-decimal
  `pattern` → the XSD datatype).

Same-named tags must share one identical definition; two definitions with the
same name but different content or annotations are rejected with
`SCHEMA_INVALID` (rename one, e.g. by qualifying it with its parent). When a top-level
field's identical definition is also referenced inside a nested structure, the
rendered RNC carries an explicit `start` rule so the field stays a root.

### `dgml extraction get-schema <docset_id> [--schema-format rnc|json]`

Return the DocSet's schema as canonical RNC (default) or as the engine's
JSON Schema projection (`--schema-format json`), whose leaves are
`extracted_value` refs (`{text, value?, locations?, inputs?, evidence?, method?}`
— note: projections exported before DGML 0.71 carried `computed?` /
`derived_from?` instead of `inputs?` / `method?`, and older ones a
`grounded_field`/`computed_field` union; all are still accepted on
`set-schema` input). Errors `SCHEMA_NOT_FOUND` if none is set.

### `dgml extraction set-guidance <docset_id> --guidance-file PATH`

Set docset-level **extraction guidance** from a markdown/plain-text file —
free-form domain rules that apply to the whole document kind rather than any
one field (classification decision rules, disambiguation conventions,
cross-field consistency rules the extractor should honor). Stored verbatim at
`docsets/<id>/extraction-guidance.md` beside `extraction-schema.rnc`, and
injected into the phase-1 extraction prompt (after the schema, before the
document) on every `extract` against the DocSet. Complements the per-field
`## Prompt:` annotations in the schema; use guidance for rules that span
fields, prompts for where to find one value. Returns
`{docset_id, guidance}`.

### `dgml extraction get-guidance <docset_id>`

Return the DocSet's extraction guidance as `{docset_id, guidance}`. Errors
`GUIDANCE_NOT_FOUND` if none is set.

### `dgml extraction extract <docset_id> <file_id>... [--all] [--values-model M] [--values-effort E] [--locations-effort E] [--no-extractor-fallback] [--batch]`

Extract values from a file against the DocSet schema and write a `dg:extraction`
element into the file's core `<stem>.dgml.xml`. Runs a three-phase pipeline
(LLM text+pages → code OCR matching → per-page LLM location for what matching
couldn't place). On a page with OCR words, phase 3 names the value's words by
index and code builds the boxes from them; on a page without, it draws boxes on
a 0-1000 grid of the page image. If the file already has
a generated document tree the extraction is added alongside it
(`mode: full-extraction`); otherwise a minimal core file is created
(`mode: extraction`). `extraction_stats.json` (per-phase timings, cost and match
counts) and the `usage.jsonl` row are written only under the global `--debug`
flag. Errors `SCHEMA_NOT_FOUND` if the DocSet has no schema, and
`FILE_NOT_FOUND` if the file is not assigned to the DocSet — assign it first with
`docset add-file` (the schema and the assignment can be set in either order; only
this command needs both in place).

When the DocSet is bound to a custom extractor (`docset update --extractor
NAME`, defined as `[extractors.NAME]` in the config; see
[custom-extractors.md](custom-extractors.md)), that class replaces the three
phases and the payload gains an `extractor` key: the name of the extractor
whose values were written, or `null` when the extractor failed and the file
was extracted by the pipeline above instead (the default, `fallback = true`).
The written `dg:extraction` element is the same either way: it does not name
the extractor. `model` is
likewise what produced the values: the extractor's reported model, or the
values model after a fallback. The same rule gives the `model` of the
`extraction_stats.json` file and of the `usage.jsonl` row, which a failed run
also writes: the values model when the fallback ran, whatever its outcome,
and `null` when the extractor failed and no fallback ran, since no model ran.
`--no-extractor-fallback` fails such a file instead, with the
extractor's error (`EXTRACTOR_FAILED` or `EXTRACTOR_OUTPUT_INVALID`); it is
`INVALID_ARGUMENT` when the DocSet is bound to no extractor. A malformed
`[extractors.<name>]` table (its name, `provider`, `fallback` or
`max_concurrency`), used by this DocSet or not, is `EXTRACTOR_CONFIG_INVALID`,
and a binding the config does not define is `EXTRACTOR_NOT_CONFIGURED`, both
before any file is read. The DocSet's own extractor class is imported, and its
options checked, when its files are extracted: a module that will not import
or options it rejects fail those files with `EXTRACTOR_CONFIG_INVALID`, never
falling back, and leave DocSets bound to other extractors (or none) alone.

`--values-model` overrides `grounded.values_model` for this call. A model's
credentials move with it, so the override takes none of
`grounded.values_api_key` / `values_api_key_env` / `values_api_base` and nothing
from the `advanced` tier. It takes the `[models]` provider key for its provider
(`anthropic_api_key_env`, …), as a tier does; with none, it reads LiteLLM's
per-provider env var (`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`,
…). There is no flag for credentials: to run a model with a different key or a
custom endpoint, set it in `[grounded]` instead. `--schema-model` on
`generate-schema` works the same way.

`--values-effort` overrides `grounded.values_reasoning_effort` for this call:
`none`, `minimal`, `low`, `medium` (the default), `high`, `xhigh`, or `default`
to send no reasoning effort and take the provider's own default. Any other value
is refused before the model is called. `--locations-effort` does the same for
`grounded.locations_reasoning_effort`, the budget of the location-grounding call
on pages with OCR words (default `high`; a page that goes through the no-words
grid path keeps its own `medium`). Anthropic models never receive it, since that
call forces its tool; every other provider does. Both efforts are checked by
name, not against what the model supports: a values budget the provider
refuses fails on the first call, but a locations budget it refuses fails in
phase 3, after the values call has been paid for, on the first page that
needs grounding.

```json
{
  "docset_id": "o8vr8rs488vg",
  "file_id": "5kqt9r5fowno",
  "model": "gemini/gemini-3.1-pro-preview",
  "mode": "full-extraction",
  "tool_calls": 2,
  "field_count": 7,
  "xml_key": "docsets/o8vr8rs488vg/files/5kqt9r5fowno/Invoice 2025.dgml.xml"
}
```

For a DocSet bound to a custom extractor, the same payload (and each per-file
entry below) also carries the extractor's name:

```json
  "extractor": "contract"
```

or `"extractor": null` for a file the extractor failed and dgml's own pipeline
extracted, and on a failed per-file entry.

> `generate` and `extract` compose in either order: extract-then-generate
> builds the tree and carries the `dg:extraction` over; generate-then-extract
> embeds the extraction alongside the existing tree. Both end at
> `full-extraction`.

#### Several files, and `--batch`

`dgml extraction extract <docset_id> (<file_id>... | --all) [--values-model M] [--values-effort E] [--no-extractor-fallback] [--batch] [--batch-poll-interval SECONDS] [--no-wait] [--job JOB_ID] [--batch-deadline DURATION]`

With more than one file id, or `--all` (every file in the DocSet), the command
extracts each file independently and returns one entry per file. A file that
fails is reported in its entry (`status: failed` with an `{code, message}`
error) and the others still run. The top-level `model` is the run's values
model; each entry's `model` is what produced that file's values, or what ran
before its failure, as the single-file `model` above (so with a custom
extractor bound it is the extractor's model, the values model after a fallback, and
`null` for a file whose extractor failed with no fallback). The command exits `0` once the run completes
— unless **every** file failed, when it exits `2` with the same payload on
stdout, so a script can detect a total failure from the exit code alone. A
partial failure exits `0` (read `.summary.failed`), and so does `--all` on a
DocSet with no files.
A single file id keeps the single-file output above, with or without `--batch`:
under `--batch` it gains only the `batch` block below, and a failure is the
same top-level error envelope a synchronous single-file run gives. Passing both
ids and `--all`, or neither, is `INVALID_ARGUMENT`.

`--batch` submits both LLM phases through the values model's batch API — phase
1 for every file as one wave, phase 3 for every file's unresolved pages as a
second — at about half price, with results usually within an hour and at most
24h (`--batch-poll-interval` sets the seconds between status polls, default
30). A file whose phase 1 takes extra turns (chunked output, a truncation
retry, the permissive-schema fallback) rides extra waves. A request the batch
cannot serve is retried or run synchronously for that request only. Values,
the XML written and `extraction_stats` are the same as a synchronous run; the
`usage.jsonl` rows (under `--debug`) carry `"tier": "batch"`. A values model
whose provider has no batch backend (Anthropic, Gemini and OpenAI have one),
or an OpenAI model litellm serves through the Responses API, is refused with
`BATCH_UNAVAILABLE` before any request. Without `--batch` there is no `batch`
block.

```json
{
  "docset_id": "o8vr8rs488vg",
  "model": "anthropic/claude-sonnet-4-6",
  "summary": {"total": 2, "ok": 1, "failed": 1},
  "results": [
    {"file_id": "5kqt9r5fowno", "status": "ok", "model": "anthropic/claude-sonnet-4-6",
     "mode": "extraction", "tool_calls": 0, "field_count": 7,
     "xml_key": "docsets/o8vr8rs488vg/files/5kqt9r5fowno/Invoice 2025.dgml.xml"},
    {"file_id": "9mzn2c4q1abx", "status": "failed", "model": "anthropic/claude-sonnet-4-6",
     "error": {"code": "FILE_NOT_FOUND", "message": "..."}}
  ],
  "batch": {"provider": "anthropic", "waves": 2, "batches": 2, "requests": 5,
            "batch_ok": 5, "sync_fallbacks": 0, "resubmitted": 0, "failed": 0,
            "batch_ids": ["msgbatch_...", "msgbatch_..."],
            "cost_usd": 0.041, "standard_cost_usd": 0.082, "saved_usd": 0.041}
}
```

`batch` totals cover both phases of the run. For a DocSet bound to a custom
extractor, `--batch` calls its `extract_many` once with every file and
batches only the phases of the files that fell back, so a run the extractor
handled entirely reports zero `requests`. A resumed batch job extracts with the
extractor the DocSet is bound to at the resume; outputs recorded under another
extractor's name are not replayed.
With `fallback = false` or
`--no-extractor-fallback` the values model never runs, so it is not checked
for a batch backend (no `BATCH_UNAVAILABLE`) or a key, and `batch` is all zeros
with `"provider": null`.

### `dgml extraction get-values <docset_id> <file_id> [--as values|xml]`

Return previously extracted values from the file's core `<stem>.dgml.xml`.
`--as values` (default) projects the `dg:extraction` element to values-shape
JSON; `--as xml` returns the core DGML document. Errors: `DOCSET_NOT_FOUND` for
an unknown DocSet, `FILE_NOT_FOUND` for an unknown file or one not assigned to
the DocSet, `DGML_NOT_FOUND` if the file has no `<stem>.dgml.xml` yet (neither
generated nor extracted), and `VALUES_NOT_FOUND` if it has one with no
`dg:extraction` element (generated, but extraction not run). Library callers get
the same reads from `dgml_core.get_extracted_values` and `dgml_core.read_dgml`.

```json
{
  "docset_id": "o8vr8rs488vg",
  "file_id": "5kqt9r5fowno",
  "format": "values",
  "values": {
    "LiabilityCap": {
      "text": "$500,000",
      "value": "500000",
      "locations": [{"page_number": 2, "bounding_box": [460, 310, 1800, 355]}]
    }
  }
}
```

#### Value provenance (DGML 0.71)

Every leaf says where its value came from, with keys that mirror XML
attributes:

| JSON | XML | Question it answers |
| --- | --- | --- |
| `locations` | `dg:origin` | Where is the element's own text printed? (boxes only) |
| `inputs` (+ `evidence`) | `dg:inputs` | Which elements did the value use? |
| `method` | `dg:method` | How was a value the page doesn't print produced? `calculated`, `inferred` or `defaulted` |
| `calculation` | `dg:calculation` | With which XPath 3.1 expression was a `calculated` value computed from its inputs? Optional (DGML 0.72) |

That gives four cases:

| | No inputs | Has inputs |
| --- | --- | --- |
| **Has `locations`** | Read from its printed text ("$4,200.00" → `4200.00`) | Printed in part, completed from the inputs ("3/1" + the commencement year) |
| **No `locations`** | `method: "defaulted"`: the field's stated default. Without a method: unsupported, and extraction doesn't write it (`matching.unsupported_values`) | `method: "calculated"` (recomputable) or `"inferred"` (a judgment). Without a method: read as `inferred` |

Where the page has a text layer, every box is checked against it: the words
inside a box must read as its value (a piece of a wrapped value, a loose box
that also takes in the label, and OCR noise all pass). A box that also takes in
other words (a label, or the whole row) shrinks to the words that spell the
value. A value printed in several places at once (a line-item name made of a
section heading and a tier column header) is kept when its boxes, read in
order, spell it through a run of words each, and each box shrinks to its run. Choosing words within a box, or snapping it,
respects capitalization when the value has letters: a box over "Gas
Delivery Charges" in a sentence doesn't locate the "GAS DELIVERY
CHARGES" heading. When nothing on the box's own line matches, it moves to the
nearest exact copy of the value elsewhere on the page. The text of every box
is checked against the page; when a value is printed several times, which
copy it gets is not. A box
holding nothing but the value is kept whatever its capitalization. A box drawn on the wrong span, such as a total boxed on a neighbouring
number, moves to the nearest span
whose words match the value exactly, preferring its own line (or lines)
(`matching.snapped_boxes`). When the page prints no such span, or two are
equally near, the box is stripped (`matching.rejected_boxes`).

A value phase 1 returns as bare text, with no locations (a model sometimes
reads a value off the page and leaves out where), is first placed on the first
page that prints its exact text, so phase 2 can ground it
(`matching.located_pageless`).

Every value extraction writes can be verified, so two kinds are **dropped**,
not written:

- a printed value (in full or in part) left with no bounding box: without
  `dg:origin` it would read as unsupported, or, if it named inputs, as an
  inferred judgment (`matching.dropped_unboxed_values`);
- a value with no box, no default and nothing it used: the model returned it
  bare, or claimed a calculation or inference and named nothing that
  resolves (`matching.unsupported_values`).

Inputs that named a dropped value are dropped too, and array indices after it
are renumbered; a value left with nothing it used is dropped in turn. Each
dropped value is listed as `"path=text"` in `matching.dropped_unboxed`
(unsupported ones marked `(unsupported)`).

With `grounded.keep_unboxed_values = true`, a printed value left with no box is
written anyway, without `dg:origin`, and listed as `"path=text"` in
`matching.kept_unboxed` (counted in `matching.kept_unboxed_values`). It is
written as plain printed text: a value printed in part loses its `inputs` and
`evidence` (counted in `matching.dropped_inputs`), since with `dg:inputs` and
no `dg:origin` it would read as an inferred judgment, and its normalized value
too (what completed it may have supplied part of it, such as a year the page
didn't print), so `dg:value` is normalized from the printed text alone. A value
whose box the text-layer check rejected (counted in `matching.rejected_boxes`)
is still dropped: the page's own words contradicted it. On a scanned page, where
grounding can miss most boxes, that keeps the values phase 1 read; nothing in
the XML ties them to the page. A kept value names a page and no box, and that
page may be one the file does not have (phase 3 skips it, counted in
`phases.phase3.pages_out_of_range`, and the value stays unboxed), so a kept
value is not evidence it was found on the page. The setting does not reach a
custom extractor's values: one arrives with no box only when the text-layer
check rejected its box, and that value is dropped either way.

A value printed in part keeps its boxes **and** names its inputs, so one
element holds the whole fact:

```json
{
  "PeriodStart": {
    "text": "3/1",
    "value": "2026-03-01",
    "locations": [{"page_number": 2, "bounding_box": [410, 980, 520, 1025]}],
    "inputs": ["CommencementDate"]
  },
  "InvoiceTotal": {
    "text": "$349.85",
    "value": "349.85",
    "method": "calculated",
    "inputs": ["LineItems[0].Amount", "LineItems[1].Amount"]
  }
}
```

`inputs` are dotted paths of other extracted values (cross-file or
unresolvable targets stay as raw references). The paths are positional, and a
model miscounting its own array entries would name a real but wrong element,
which no check could catch. So the model cites the text it read with each
input (`"LineItems[6].Amount=$58.20"`), and extraction checks every citation
before writing. A matching target is kept. A mismatch is re-pointed
(`matching.repaired_inputs`) when the cited text matches the same path under
one of the value's own ancestors (a path written relative to the value) or at
exactly one sibling index (a miscounted index). Otherwise it is dropped
(`matching.dropped_inputs`). The citation
text itself is not stored. When a value used printed text
that **no schema field extracts**, that text comes back in `evidence` —
`[{text, locations}]` — instead, so the schema doesn't need a field per piece
of evidence.

In the XML form (`--as xml`) the same fields read:

```xml
<docset:PeriodStart xsi:type="date" dg:value="2026-03-01"
    dg:origin="2 410 980 520 1025" dg:inputs="#commencement-date">3/1</docset:PeriodStart>
<docset:InvoiceTotal xsi:type="decimal" dg:value="349.85"
    dg:inputs="#line-items-0-amount; #line-items-1-amount"
    dg:method="calculated">$349.85</docset:InvoiceTotal>

<dg:chunk xml:id="end-date--in-0" dg:origin="1 300 410 620 450">January 15, 2026</dg:chunk>
<dg:chunk xml:id="end-date--in-1" dg:origin="1 300 520 980 560">a term of twenty-four (24) months</dg:chunk>
<docset:EndDate xsi:type="date" dg:value="2028-01-14"
    dg:inputs="#end-date--in-0; #end-date--in-1" dg:method="calculated">2028-01-14</docset:EndDate>
```

Every element an input names gets a matching `xml:id`. An `evidence` item
becomes an anonymous `dg:chunk` (its boxes and printed text) just ahead of the
field that uses it. `dg:itemprop`/`dg:href` are semantic links only and never
carry provenance.

**`calculation` (DGML 0.72).** A `calculated` value may state the XPath 3.1
expression it was computed with. `$in` is the sequence of its inputs, in
`dg:inputs` order:

```json
{
  "InvoiceTotal": {
    "text": "$349.85",
    "value": "349.85",
    "method": "calculated",
    "inputs": ["LineItems[0].Amount", "LineItems[1].Amount"],
    "calculation": "sum($in)"
  }
}
```

```xml
<docset:InvoiceTotal xsi:type="decimal" dg:value="349.85"
    dg:inputs="#line-items-0-amount; #line-items-1-amount"
    dg:method="calculated" dg:calculation="sum($in)">$349.85</docset:InvoiceTotal>
```

- `get-values` returns `calculation` on every leaf whose element carries
  `dg:calculation`. The key is optional and new in the JSON output; a leaf
  without the attribute is unchanged.
- Extraction writes `dg:calculation` only when a
  [custom extractor](custom-extractors.md) returns the key. dgml's own
  pipeline never produces one.
- It is written only on an element that carries `dg:method="calculated"`,
  and only while every input the expression was written against is written
  too. Where dgml drops one, or cannot keep an input's `xml:id`, the value is
  written without `dg:calculation`.
- The expression reads each input's typed value, so an `evidence` item may
  carry `value` and `type`: the `dg:value` and `xsi:type` of its `dg:chunk`
  (`{"text": "$118.92", "locations": [...], "value": "118.92", "type":
  "decimal"}`). `get-values` returns the two keys on an item whose chunk has
  the attributes. They are optional and new in the JSON output; an item
  without them is unchanged.
- dgml writes the expression as returned. It does not evaluate it or check it
  against `dg:inputs`.

**Reading 0.7 files.** DGML 0.7 wrote an unprinted value as
`dg:origin="computed"` plus `dg:itemprop="computedFrom"`/`dg:href`. Those
files still read: the `"computed"` origin is ignored and the `dg:href`
targets read as `inputs` (with `method: "inferred"`, the safe reading), so
the values JSON no longer carries 0.7's `computed`/`derived_from` keys. New extractions
write only the 0.71 form, and since rewriting an element changes its hash,
re-anchor any attested file you re-extract. There is no JSON-LD export yet.

**Schema-authoring rule for derivations:** prefer making every input a
`## Prompt:` derivation rule mentions an extracted field in the schema, so
`dg:inputs` can point at it. An input the schema doesn't extract can only be
recorded as `evidence` text. An `inputs` entry that doesn't resolve is
dropped from `dg:inputs`, and so is `evidence` that phases 2/3 couldn't box.
Both are counted in `extraction_stats.json` under `matching.dropped_inputs`
(written under `--debug`). A calculated or inferred value left with nothing
it used is dropped, and counted under `matching.unsupported_values`.

Extraction asks each model for its own maximum output (128K on current
Claude and Gemini Pro, lower on some smaller models — read from the provider's model
metadata and clamped per model, so no request exceeds a model's ceiling).
A phase-1 turn that still clips that ceiling (`finish_reason='length'`)
reports the truncation explicitly and is retried once in **chunked** mode:
the model calls `submit_values` with `done: false` (scalars + first array
batches) and extends arrays with repeated `append_entries` calls, `done: true`
on the last — merged and vocabulary-checked code-side, transparent in the CLI
payloads. Chunking is strictly that escalation: an ordinary run is never
offered the continuation tool or the `done` flag, so it can't split output
that fits in one call. `extraction_stats.json` records both under
`phases.phase1`: `chunk_calls` (1 = ordinary single submission),
`truncated_retries`, `envelope_repairs`, and `no_tool_call_retries`.
`envelope_repairs` counts `submit_values`
calls that arrived with the tool's argument envelope repeated one level down,
or serialized as a JSON string, and were unwrapped before the tree was read.
`no_tool_call_retries` counts the reminder retries given to phase-1 turns that
ended with plain text and no tool call (the turn that finally fails a run is
not counted). Phase 1 sends `tool_choice="required"` to every provider except
Anthropic, so these occur only where phase 1 runs on auto: on Claude models,
which stay on auto because a forced tool choice switches off their extended
thinking; where litellm silently drops the parameter for a provider it
believes lacks it; and on an endpoint that rejects `"required"` as an invalid
request (HTTP 400/422). Such a call is resent once on auto; when the resend
succeeds, the endpoint is remembered for the rest of the process (later
attempts start on auto) and a warning names the model once. Timeouts, auth,
rate-limit, context-window and content-policy errors are never resent this way.
A text-only turn that stopped normally is answered with a reminder to call `submit_values` (or,
for a chunked run that already recorded part of its submission, to continue
with `append_entries`, since a resent full tree would duplicate its entries)
and the model is asked again. Retries are never forced, so the turn that
produces the values keeps its thinking budget, and they do not count against
`max_tool_iters`. A third text-only turn in one attempt, or any text-only turn
that did not stop normally (a content filter or refusal stop; a missing
`finish_reason` counts as normal), fails the run;
the error quotes the reply's opening text, its `finish_reason`, and whether it
was reasoning only. The counter totals every attempt of the run (a truncation
or schema retry starts a new attempt), so it can exceed the per-attempt limit
the error reports.
A submission of which the vocabulary keeps nothing (no key names a schema
root, or every named root carries a value of the wrong kind) is refused as an
extraction error rather than written as an empty result; an empty tree, or
one whose roots are all null, is still "nothing found". Leaf internals are
not checked here.

`phases.phase3.pages_out_of_range` counts the pages
phase 1 cited that the file does not have (outside `1..page_count`, with no
page image): their items make no phase-3 call and stay unmatched, like any
other leaf phase 3 could not resolve, and the run still writes the tree.

Phase 1 sends the whole PDF in one request. If the provider refuses that
request as too large (Anthropic's `request_too_large`, an HTTP 413, Gemini's
"payload size exceeds"), the PDF is sliced in half with the workspace's PDF
engine and each half is sent on its own, halving again until every part is
accepted. The parts' values are merged in page order: arrays concatenate,
page numbers refer to the full document, and a field found in more than one
part keeps the first non-empty value. `phases.phase1.pdf_parts` lists the
`[first_page, last_page]` of each part, and appears only when a split happened.
A single page the provider still refuses fails the file.

**Schema-declared invariants.** A field may carry a `## Invariant:` annotation
naming a checkable relation against the rest of the submission — the
machine-checkable counterpart to the prose rules in a docset's
`extraction-guidance.md`, which a model can silently ignore:

```rnc
## Number of line items on the invoice
## Invariant: count(LineItems)
LineItemCount =
  element docset:LineItemCount {
    xsd:integer
  }
```

Two forms: `count(Path.To.Collection)` (exact) and
`sum(Path.To.Collection[].LeafName)` (within $0.05). Both are **report-only** —
values are never adjusted to satisfy one — and results land in
`extraction_stats.json` as `invariants_checked` / `invariants_violated`, with
each violation's text under `invariant_violations`. A field or collection that
wasn't extracted is skipped rather than counted, since every field is nullable.

The path is checked against the schema when the schema is stored
(`set-schema`) and when an extraction runs with it: a collection the schema
does not have, a path that ends at a field, a sum leaf its entries do not
carry (or that is not a value field), or a path that runs through a
collection (the second limit below) is a `SCHEMA_INVALID` error naming what
the schema does have, rather than an annotation that is accepted and then
silently never checked. A schema stored before this check still reads back;
`set-schema` with the corrected path is the remedy. Under a schema with one
root the path may leave that root out (`sum(LineItems[].LineAmount)` on a
`CommercialInvoice` schema reads as `CommercialInvoice.LineItems`); with
several roots it must start at one.

Two limits are deliberate and decide whether a rule is expressible: an
invariant is **one term** (`sum(A[].x) + sum(B[].y)` has no form — a rule
spanning two collections must not be approximated by one of them, which would
flag correct output), and paths resolve **from the submission root through
object hops only** (a field inside a collection entry cannot reference a
sibling collection within that entry). Anything outside the two forms is
rejected with `SCHEMA_INVALID` at load, so an unexpressible rule fails loudly
instead of never running.

`extraction_stats.json`'s `matching` block also reports
`unnormalized_enum_values` (enum-field leaves whose returned value wasn't one
of the schema's tokens — those serialize text-only, never guessed) and a
report-only derivation recompute: `derivations_checked` /
`derivations_mismatched` (`calculated` leaves whose numeric inputs all
resolve are recomputed; a leaf mismatches when its value agrees with neither
the sum, the count, nor any single input within $0.05; `inferred` values and
values calculated from `evidence` text are not recomputed). It also counts
`unprinted_fields` (values with no `locations`), `partly_printed_fields`
(`locations` plus `inputs`), `dropped_inputs` and `unsupported_values`
(values with no box, no default and nothing they used, which are not
written), and
`repaired_inputs` (inputs re-pointed to where their cited text matched), and
`dropped_unboxed_values` (printed values no box was found for, which are not
written; `dropped_unboxed` lists each as `"path=text"`), `kept_unboxed_values`
and `kept_unboxed` (the same, written anyway under
`grounded.keep_unboxed_values`), `snapped_boxes` and `rejected_boxes` (boxes whose words on the text
layer didn't read as their value: moved to the exact match on their line, or
stripped). The first four replace 0.7's
`computed_fields` and `dropped_refs`. The top-level
`phase1_tool_schema` field records whether the docset schema rode inside the
`submit_values` tool parameter (`"inlined"`, provider-enforced shape) or
extraction fell back to a permissive parameter with code-side vocabulary
pruning (`"permissive"` — the retry path when a provider rejects a very large
inlined schema, e.g. Gemini's "too many states for serving"). On that path the
values tree travels as JSON text rather than a typed object (an untyped object
is one Gemini's decoder can only leave empty), the fallback is logged as a
warning once per model, and a run that submits an empty tree fails instead of
writing an empty extraction as success.

Errors across the group: `DOCSET_NOT_FOUND`, `FILE_NOT_FOUND`,
`SCHEMA_NOT_FOUND`, `SCHEMA_INVALID`, `GUIDANCE_NOT_FOUND`, `NO_FILES`,
`DGML_NOT_FOUND`, `VALUES_NOT_FOUND`, `GROUNDED_CONFIG_MISSING`, `GROUNDED_CONFIG_INVALID`,
and `CONVERSION_FAILED` when the file has no PDF because its conversion
failed at `file add` (the message repeats the converter's error).

## File commands

### `dgml file add <path> [--id FILE_ID] [--recursive] [--on-conflict POLICY] [--text-mode MODE] [--dpi N] [--auto-classify [MODE]] [--batch]`

Add a File. The source is copied into the workspace, hashed, its pages
are rendered via `gs` (300 dpi by default — see `--dpi`) and stored, each as
the smaller of PNG and JPEG, with the longest edge fit between 1000 and 3508
pixels (see
[Page images](storage-layout.md#page-images-jpeg-edge-bounds)), and per-page
word boxes are written to `page_text/` according to `--text-mode`.

`<path>` is a `.pdf`, or a convertible source
(`.docx`/`.doc`/`.xlsx`/`.xls`/`.pptx`/`.ppt`) when a converter is configured for its format family in the workspace
`conversion` config. A convertible source is converted to PDF at add time and
the result is **persisted** alongside the stored original at
`files/<file_id>/<stem>.pdf`; pages are rendered from it and generation reuses
it (the document is converted exactly once). With no converter configured for a
non-PDF format, the add fails with `UNSUPPORTED_FILE_TYPE`; there is no default
converter. See [Document conversion](conversion.md).

`<path>` may also be a **directory**, in which case every ingestible file
(`.pdf` plus the convertible source extensions, case-insensitive) in it is
added in a single run — see [Bulk add (a directory)](#bulk-add-a-directory)
below. `--recursive` controls whether subdirectories are walked; it is
ignored when `<path>` is a single file.

`--id FILE_ID` sets the File's id instead of generating one — useful when the id is decided
elsewhere (a tenant id, a source-system document number). It must be **3 to 40 characters
using only lowercase letters, digits, hyphens and underscores, and starting with a letter
or digit**. Omit it for a generated
12-character id.

Fails with `CONFLICT` if another File already holds the id with different content, under
every `--on-conflict` policy — except when re-ingesting a revised document under its own
id with `--on-conflict replace`, which keeps it. Re-adding identical content under the
same id is a no-op. Fails with `INVALID_ARGUMENT` if the id is malformed, if `<path>` is
a directory (one id cannot name many Files), or if `--on-conflict` would return an
existing record that does not carry the requested id.

| `--on-conflict` | Behavior |
|---|---|
| `error` (default) | Fail loudly on any conflict. |
| `skip` | Return the existing record; no new record. |
| `replace` | On path-conflict: delete the old record (and its DocSet assignments) and add a new one. On hash-conflict: equivalent to `skip` (content already matches). |
| `duplicate` | Always create a new record, even when an exact duplicate exists. |

| `--text-mode` | Behavior |
|---|---|
| `digital` (default) | Extract digital text from the PDF with `pdfminer.six`. A permanent text-extraction error is recorded for files with no digital text — the File record is still created (soft fail). A page that is a full-page image with no text, or fewer than 10 words (a stamp, a page number), is taken from OCR instead, with the provider `--text-mode ocr` would use (the `ocr` config, or Apple Vision on macOS). Other pages keep their digital text, and a file with no such page never reads the OCR config. With no OCR provider, a warning names the pages and a permanent error is recorded; configure a provider and run `dgml check --retry-errors` to recover them. |
| `ocr` | Send each rendered page image to the provider configured in `<workspace>/config.toml` (a bundled one, or your own — see [ocr-providers.md](ocr-providers.md)). The bundled cloud providers require the `azure` or `aws` extra (`uv sync --extra azure` / `uv sync --extra aws` from a repo checkout; `pip install dgml[azure]`/`dgml[aws]` once DGML is published to PyPI). See "OCR configuration" below. |
| `hybrid` | Run `digital` then `ocr` and merge the two per-page results by grouping words covering the same area into overlap regions (boxes overlap on IoU > 0.5 *or* one mostly contained in the other, so split/merge tokenization is resolved as a unit). Each region is resolved as a whole: OCR-only regions are kept; digital-only regions (no overlapping OCR) are assumed invisible to the human eye and dropped; mixed regions compare both sides' concatenated text by dash-normalized Levenshtein distance — if they agree (distance ≤ 2) digital wins (its characters come straight from the PDF font, more reliable than OCR even when OCR's tokenization is finer), and if they disagree OCR wins. A page whose digital text is mostly unresolved glyphs (pdfminer `(cid:N)` sentinels) falls back to OCR entirely. Default is silent — pass the global `--verbose` flag to surface per-page warnings and the merge summary on stderr. Requires the same `ocr` workspace config as `--text-mode ocr`. Optionally, an LLM can make the per-region decision instead of this heuristic — declare a `text_extraction` section in `config.toml` (e.g. a local Ollama model); see [storage-layout.md](storage-layout.md#text_extraction-optional). Any LLM failure falls back to the heuristic for that page. |

`--dpi N` sets the resolution page images are rasterized at, in dots per
inch (default `300`, must be a positive integer — `0` or a negative value is
an argparse usage error, exit 2, before the workspace is touched). Lower
values roughly linearly reduce render time and `page_images/` disk use: 150
is usually ample for OCR and for the clustering vision encoder, which
downscales anyway. The value is stored on the File as `page_image_dpi`, and
`dgml check --retry-errors` re-renders and re-extracts at that recorded value
rather than the current default, so a repair reproduces the file's existing
geometry.

Note that `--dpi` also governs `page_text/` word boxes, which are expressed
in **page-image pixel space** (`round(pdf_pts * dpi / 72)`, refit with the
image when the page falls outside the edge bounds) rather than PDF points — so
the coordinates in a File added with `--dpi 150` are half those of the same
File added at 300. Anything consuming `dg:origin` boxes should take the page's
size from its `page_text/` `width` / `height` (or the image itself) rather
than assuming 300 dpi. The edge bounds override `--dpi`: one low enough to put
a page's long edge under 1000 pixels is brought back up to 1000, and one high
enough to put it over 3508 is brought down (ghostscript resizes its render;
the `pypdfium2` engine rasterizes such a page straight at the fitted size).

Conflict types recorded in the success payload as `conflict_kind`:

- **`hash`** — exact byte-for-byte duplicate of an existing File.
- **`path`** — different content but the same source path
  (`original_path`) as an existing File.
- **`id`** — `--id` named an id another File already holds. Only ever a
  `CONFLICT` error, never a success payload.

The `dgml file add` response also includes:

- `created` — `false` if an existing record was returned instead of creating a new one.
- `note` — human-readable explanation when the policy did something
  surprising (e.g. `replace` on a hash-conflict is a no-op since content is
  already identical).
- `page_render_error` — set if the page renderer failed or rendered a wrong page count.
- `page_count_error` — set if pypdf could not parse the PDF to extract a
  page count. The File record is still created (with `page_count: null`)
  and a permanent error is recorded; consistency check will skip retrying
  unless invoked with `--retry-errors`.
- `text_extraction_error` — set if pdfminer.six failed to parse the PDF or
  the PDF had no extractable digital text on any page. The File record is
  still created and a permanent error is recorded.
- `text_extraction` — summary object on success: `{ mode, pages_written,
  pages_with_words, total_words }`. `null` when extraction itself failed. A
  digital-mode summary also carries `form_field_words` (words added for the
  values of filled PDF form fields) when it is non-zero, and
  `ocr_fallback_pages` (scanned pages taken from OCR) and `unusable_pages`
  (`{page: reason}` for scanned pages OCR could not recover; reasons
  `image_only`, `stray_text`), each only when non-empty.
- `conversion_error` — set if a convertible source (docx/xlsx/…) could not be
  converted to PDF (missing converter binary/SDK, conversion failure). The
  File record is still created (with `page_count: null`) and a permanent error
  is recorded. `null` for PDFs and successful conversions.
- `classification` — present **only** when `--auto-classify` is passed.
  `decision` is `"existing"` or `"new"`; under `--auto-classify existing` it
  is `"existing"` or `"none"` (no DocSet fits; file left unassigned); under
  `--auto-classify existing-forced` it is always `"existing"`. See
  "Auto-classification" below.

Error codes that can come back on `file add`:

| Code | Cause |
|---|---|
| `OCR_CONFIG_MISSING` | `--text-mode ocr` or `--text-mode hybrid` but `<workspace>/config.toml` is missing or has no `ocr` section. No record is created. |
| `OCR_CONFIG_INVALID` | `<workspace>/config.toml` has an `ocr` section with invalid fields, or names a provider that cannot be imported / is not an `OcrProvider`. No record is created. |
| `TEXT_EXTRACTION_CONFIG_INVALID` | `--text-mode hybrid` but the optional `text_extraction` section in `<workspace>/config.toml` is malformed. No record is created. |
| `UNSUPPORTED_FILE_TYPE` | Path is not a `.pdf` and is not a convertible source with a converter configured for its format family. |
| `INVALID_PDF` | File does not start with the `%PDF-` magic. |
| `CONVERSION_CONFIG_INVALID` | The `conversion` section is malformed, has a key that is not a format family (`conversion.doc` instead of `conversion.docx`), or names an unresolvable/invalid provider. The section is the merge of every config layer, so the offending key may be in the user-level config or a `DGML_CONVERSION__*` environment variable, not only `<workspace>/config.toml`. |
| `CONFLICT` | Hash- or path-conflict and `--on-conflict error`; or `--id <id>` naming an id another File already holds (`conflict_kind: "id"`, under any policy). (Also `workspace create --id <id>` when the store of workspaces already holds that id.) |
| `INVALID_ARGUMENT` | `--id` is malformed, was passed with a directory `<path>`, or cannot be honoured because `--on-conflict` would return an existing record with a different id. |
| `CLASSIFICATION_CONFIG_MISSING` | `--auto-classify` was passed but `<workspace>/config.toml` is missing or has no `classification` section. |
| `CLASSIFICATION_CONFIG_INVALID` | The `classification` section exists but a required field is missing or malformed. |
| `NO_EXISTING_DOCSETS` | `--auto-classify existing` (or `existing-forced`) was passed but the workspace has no DocSets to assign to. |

The classification config is a precondition for `--auto-classify`, so a
missing/invalid one is a **hard** error (exit 1) rather than a per-file
soft error — every file would otherwise report the same thing. Having at
least one DocSet is the same kind of precondition for `--auto-classify
existing` and `existing-forced`, and is treated the same way. For a bulk directory add both are
checked once up front, so the run aborts before any file is added.

Soft-fail codes recorded on the File rather than returned as an envelope (OCR/hybrid-specific):

- `OCR_FAILED` / `AUTH_ERROR` — provider API or credential failure during OCR (also applies to `hybrid` since it runs OCR per page). File record is created with `text_extraction_error` set and a permanent error recorded.

Soft-fail codes surfaced in the `classification.error` field (auto-classify-specific). These cover failures of the classification *call*, after a valid config is in hand — the File record is still created and exit code stays `0`:

- `CLASSIFICATION_FAILED` — the LLM call itself failed (network, malformed response, missing `litellm`, unknown DocSet id, …).
- `AUTH_ERROR` — `classification.api_key_env` names an env var that isn't set.

### Bulk add (a directory)

When `<path>` is a directory, `dgml file add` walks it for ingestible
files, lex-sorts them, and runs the same per-file pipeline on each — one
subprocess, one config load, one DocSet-store read for the whole batch
instead of per file. "Ingestible" means `.pdf` always, plus the convertible
source extensions (`.docx`/`.doc`/`.xlsx`/`.xls`/`.pptx`/`.ppt`,
case-insensitive) **whose
format family has a converter configured** in the workspace `conversion`
config. Convertible sources with no configured converter are skipped, not
gathered — so a folder of PDFs with stray Office docs doesn't produce a pile
of per-file failures. Deciding what to gather means loading the `conversion`
config, so a malformed section or a key that is not a format family aborts
the run with `CONVERSION_CONFIG_INVALID` **before anything is added — even
when the folder holds only PDFs**. (A single `dgml file add <file>.pdf` never
reads that section, so it is unaffected.) Hidden files and directories (names
starting with `.`, such as macOS `._` files) and Office lock files (`~$…`) are
never gathered. `--recursive` descends into subdirectories; the
default scans the top level only (the `find -maxdepth 1` equivalent).

`--on-conflict`, `--text-mode`, and `--auto-classify` apply per file
exactly as for a single add. `--on-conflict skip` is the recommended
bulk flag — it makes re-runs idempotent. With `--auto-classify`, a
DocSet created for one file becomes visible to the files processed
after it, so similar PDFs in the batch cluster into the same DocSet.
Under `--auto-classify existing` no DocSets are created, so that in-run
growth doesn't happen: each file is either assigned within the same curated
set the run started with or left unassigned (`decision: "none"`).
`existing-forced` likewise creates nothing, but assigns every file.

`--batch` (with `--batch-poll-interval SECONDS`, default 30) submits the
directory's classifications through the classification model's batch API once
every file is added, then runs the auto-extraction of the files assigned to a
DocSet with a schema as one more batch run (a phase-1 wave and, when needed, a
phase-3 wave), however many DocSets the files land in. How the classifications
go out depends on the mode:

- **`--auto-classify existing`** / **`existing-forced`**: one wave for every
  file. No file can create a DocSet, so every request is built from the same
  DocSet list.
- **The default mode** (`--auto-classify`, `existing-or-new`): the files are
  classified **in order, one wave per file**. Any reply may create a DocSet,
  and each later file's request lists it (by id), exactly as the synchronous
  run's file-by-file loop does. No two files can share a wave without changing
  what the later one is offered, so a directory of *N* files takes *N*
  classification round trips. A file that makes no request (no rendered page)
  takes none. Use `existing` mode for a large curated ingest where that latency
  matters.

`--batch` requires `--auto-classify` (refused with `INVALID_ARGUMENT`
otherwise: classification is what a directory add batches). It is also refused
for a single-file add, and with `BATCH_UNAVAILABLE` when the classification
model (or the values model, when a DocSet already has an extraction schema) has
no batch backend, or is an OpenAI model from gpt-5.6 on (its classification
request goes to the Responses API, see [batch-mode.md](batch-mode.md#providers))
— in every case before any file is added. Anthropic and
Gemini models have one, so an `anthropic_google` workspace (Gemini light tier)
classifies in batch too. Ingest itself
(including `--text-mode hybrid`'s optional LLM merge, see below) stays
synchronous. Each entry's `classification` block is the one a synchronous run
writes; the payload gains a top-level `batch` block:

```json
"batch": {
  "classification": {"provider": "anthropic", "waves": 1, "batches": 1, "requests": 12,
                     "batch_ok": 12, "sync_fallbacks": 0, "resubmitted": 0,
                     "failed": 0, "batch_ids": ["msgbatch_..."],
                     "cost_usd": 0.006, "standard_cost_usd": 0.012, "saved_usd": 0.006},
  "extraction": {"provider": "anthropic", "docset_ids": ["o8vr8rs488vg", "k2p0x9w3mm7q"],
                 "waves": 2, "batches": 2, "requests": 14, "batch_ok": 14,
                 "sync_fallbacks": 0, "resubmitted": 0, "failed": 0,
                 "batch_ids": ["msgbatch_...", "msgbatch_..."],
                 "cost_usd": 0.11, "standard_cost_usd": 0.22, "saved_usd": 0.11}
}
```

`extraction` is present only when a batch auto-extraction ran. A credential
failure (an unset `api_key_env`) never aborts the command: as in a run without
`--batch`, each file's `classification.error` / `extraction.error` carries it
and the command exits `0`. `--verbose` streams batch progress to stderr.

Each file commits independently: a single bad PDF (or a conflict under
`--on-conflict error`) is recorded in its entry and the run continues.
The command exits `0` as long as the run completes — per-file failures
are reported, not raised. Only a run-level abort (workspace not
initialized, directory unreadable) returns a non-zero error envelope.

The payload is a single envelope — the shared batch shape (`summary` count
block + per-item `results`, each carrying a `status`), matching `docset
generate`.

```json
{
  "directory": "/path/to/pdfs",
  "recursive": false,
  "summary": {
    "total": 3,
    "added": 1,
    "skipped": 1,
    "soft_failed": 1,
    "hard_failed": 1
  },
  "results": [
    {
      "status": "added",
      "path": "/path/to/pdfs/clean.pdf",
      "file": { "id": "kxlv1o15powg", "...": "..." },
      "created": true,
      "conflict_kind": null,
      "page_render_error": null,
      "page_count_error": null,
      "text_extraction_error": null,
      "conversion_error": null,
      "text_extraction": { "mode": "digital", "...": "..." },
      "note": null
    },
    {
      "status": "hard_failed",
      "path": "/path/to/pdfs/broken.pdf",
      "error": { "code": "INVALID_PDF", "message": "..." }
    }
  ]
}
```

Each entry's `status` is one of `added` / `skipped` / `soft_failed` /
`hard_failed`, matching the summary buckets. A successful entry otherwise
carries the same fields as a single `file add` response (plus `path`, and
`classification` when `--auto-classify` is set). A hard-failed entry
has `status`, `path`, and an `error` object instead of a `file` record.

`summary` counts (`added` through `hard_failed` sum to `total`):

| Field | Meaning |
|---|---|
| `total` | Ingestible files found (`.pdf` + convertible sources; other extensions are ignored, not counted). |
| `added` | Newly created File records with no recorded soft error. |
| `skipped` | Existing records returned via `--on-conflict skip`/`replace` (`created: false`). |
| `soft_failed` | Added, but with a `page_render_error`, `page_count_error`, `text_extraction_error`, or `conversion_error` recorded. |
| `hard_failed` | The add raised (bad PDF, conflict under `--on-conflict error`, …); the entry carries an `error` object. |
| `unassigned` | Present only with `--auto-classify`. Files this run classified (`classification.performed: true`) that still sit in no DocSet — a `"none"` decision under `existing`, or a soft-failed classification (`classification.error`). An overlay on the counts above, not a bucket of its own: a declined file is still counted as `added`. Non-zero means some files need routing. Files skipped as duplicates are not counted, since they were not classified this run. |

Run `dgml check` afterward as the authoritative health signal for the
whole workspace.

## Auto-classification

`--auto-classify` on `dgml file add` uses a configured vision LLM to look at
the new file's rendered page images and either assign it to an existing
DocSet or create a new one.

The flag takes an optional `MODE`:

| Invocation | Behavior |
|---|---|
| `--auto-classify` | Same as `existing-or-new` — the historical default. |
| `--auto-classify existing-or-new` | Assign to an existing DocSet if one fits; otherwise create one. |
| `--auto-classify existing` | Assign to an existing DocSet if one fits; otherwise leave the file unassigned (`decision: "none"`). Never creates a DocSet. |
| `--auto-classify existing-forced` | Always assign to the closest existing DocSet, even when the fit is poor. Never creates a DocSet and never declines. |

> **Changed behavior.** Before `existing-forced` existed, `existing` meant
> what `existing-forced` means now: every file was assigned and `decision`
> was always `"existing"`. `existing` can now return `decision: "none"` with
> `docset_id: null`. Callers that relied on forced assignment should switch
> to `existing-forced`. It also changes cost: `existing` against a
> one-DocSet workspace used to make no LLM call, and now makes one per file
> (declining is a possible answer, so the model has to look). A file whose
> pages failed to render, which used to be assigned there, now gets
> `classification.error` instead. `existing-forced` keeps the old
> no-call path for a single DocSet.

Use `existing` when the workspace's DocSets are curated and an ingest run
must not grow new ones — otherwise one odd file anchors a one-document
DocSet that someone has to notice and clean up.

> **`existing` as a fallback router.** A document whose type isn't
> represented in the workspace comes back with `decision: "none"`: the File
> is kept but sits in no DocSet and is not extracted, so a caller's own
> unknown-type handling can take over. With no DocSets to choose from the
> command fails with `NO_EXISTING_DOCSETS` (exit 1) — there is nothing to
> route into.

Use `existing-forced` only when every file is known to belong in one of the
workspace's DocSets: an off-type document is assigned to the closest DocSet
anyway, not flagged. With exactly one DocSet it makes no LLM call — there is
only one possible answer.

> **Argument order matters.** `MODE` is optional, so the parser takes the
> *next* token as its value. Put `<path>` **before** the flag —
> `dgml file add doc.pdf --auto-classify` — or name the mode explicitly:
> `dgml file add --auto-classify existing doc.pdf`. Writing
> `dgml file add --auto-classify doc.pdf` exits 2 with
> `invalid choice: 'doc.pdf'`.

Configure the model via the `classification` section in
`<workspace>/config.toml`:

```json
{
  "classification": {
    "model": "gemini/gemini-3.5-flash-lite",
    "max_pages": 3,
    "api_key_env": "GEMINI_API_KEY"
  }
}
```

| Field | Required | Meaning |
|---|---|---|
| `model` | yes | `<provider>/<model>` in [litellm](https://docs.litellm.ai/docs/providers) form — e.g. `gemini/gemini-3.5-flash-lite`, `anthropic/claude-opus-5-5`, `openai/gpt-4o`. |
| `max_pages` | no (default `3`) | How many rendered page images (`page_images/page_1.{png,jpg}` …) to send to the LLM. Cap is per-classification cost: 1 is the cheap setting, 4+ is the thorough one. |
| `naming_attempts` | no (default `1`) | How many independent proposals to request when naming a *newly clustered* DocSet (`dgml cluster`, not per-file `--auto-classify`). At `1` the single proposal is used as-is. At `2`+ the name the plurality of attempts agreed on wins, and that share is reported as the file's `naming_confidence` — a 3-of-3 agreement is safe to accept unreviewed, a 2-1 split is worth a look. Costs tokens linearly, so raise it only for runs where a wrong DocSet name is expensive to undo. |
| `api_key` | no | Optional literal API key. Use only on per-developer workspaces (config.toml isn't checked in). Mutually exclusive with `api_key_env`. |
| `api_key_env` | no | Optional name of the env var to read the API key from. Mutually exclusive with `api_key`. When neither is set, litellm uses its built-in per-provider lookup (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, …). When `api_key_env` references an unset env var, `AUTH_ERROR` is raised. |

The `litellm` SDK ships in the base install — no extra needed.

The LLM is forced to pick exactly one of two tools:

- `assign_to_existing_docset(docset_id)` — the new file would answer
  the same `key_questions` as one of the existing DocSets above (i.e.
  a single extraction schema would work for both). Topical overlap
  alone is not enough.
- `create_new_docset(name, description, key_questions)` — no existing
  DocSet fits. The LLM proposes a document-type-specific name (e.g.
  "Property Tax Bill", not "Property Tax Records"), a one-sentence
  description, and 3-7 concrete questions the first pages of this
  document type can answer. The `key_questions` are persisted on the
  new DocSet and shown to future classifications.

`--auto-classify existing` swaps `create_new_docset` for
`no_matching_docset(reason)`: the LLM assigns when a DocSet is the new
file's document type, and otherwise declines, giving `decision: "none"` and
a one-sentence `decline_reason`. Fit is judged by each DocSet's description, or by
its name alone when it has none. Key questions only break ties between
DocSets that both fit, so a DocSet created with just a `--name` is still a
candidate. The model is called even when the workspace holds a single DocSet,
since declining is a possible answer.

`--auto-classify existing-forced` offers `assign_to_existing_docset` alone,
so the LLM must pick the closest DocSet.

A model that calls a tool its mode didn't offer (`create_new_docset`
outside the default mode, `no_matching_docset` outside `existing`) is
refused with `CLASSIFICATION_FAILED`.

With **no DocSets** the command fails with `NO_EXISTING_DOCSETS` (exit 1)
and makes no LLM call. Both preconditions (config, and at least one
DocSet) are checked *before* the file is ingested, single and bulk alike,
so a failed run adds nothing.

Classification runs **after** the file is added, and only when `created`
is `true`. Re-runs on a duplicate (`--on-conflict skip`) skip the LLM
call entirely: `classification.performed` is `false` and the existing
record is returned untouched.

The `classification` payload block:

```json
"classification": {
  "performed": true,
  "model": "gemini/gemini-3.5-flash-lite",
  "decision": "existing",
  "docset_id": "k7q3xb91pmrf",
  "docset_created": false,
  "docset_name": "Vendor Invoices",
  "docset_key_questions": [
    "What is the vendor name?",
    "What is the invoice total?",
    "What is the invoice date?"
  ],
  "decline_reason": null,
  "error": null
}
```

`docset_id` is set only once the file is actually stored in that DocSet, so
a block with an `error` and a non-null `docset_id` means the assignment
landed and a later step failed; a `null` one means the file is in no DocSet.
If a newly created DocSet can't take the file, the DocSet is deleted again
rather than left behind empty.

`docset_key_questions` echoes the assigned DocSet's `key_questions`
(empty list for DocSets created without them). When `decision`
is `"new"`, this is the list the LLM just proposed and that has been
persisted on the freshly-created DocSet.

Under `--auto-classify existing` `decision` is never `"new"`. When no
DocSet fits it is `"none"`, the File is left unassigned, no `extraction`
block is added, the DocSet fields stay empty, and `decline_reason` carries
the LLM's one-sentence explanation. `decline_reason` is present on every
performed block and `null` unless `decision` is `"none"`; a decline that
comes back without a reason is treated as a malformed response
(`CLASSIFICATION_FAILED` in `error`), so a `"none"` always says why:

```json
"classification": {
  "performed": true,
  "model": "gemini/gemini-3.5-flash-lite",
  "decision": "none",
  "docset_id": null,
  "docset_created": false,
  "docset_name": null,
  "docset_key_questions": [],
  "decline_reason": "This is a commercial lease, not a vendor invoice or a safety datasheet.",
  "error": null
}
```

When the file already existed (`created: false`):

```json
"classification": {
  "performed": false,
  "reason": "file already existed; classification skipped"
}
```

Classification works even when digital text extraction failed (scanned
PDFs), because it operates on the rendered page images — the same PNGs
the OCR mode uses. It does **not** work when page rendering itself failed
(`page_render_error` set, `page_images/` empty); in that case
`classification.error` is `CLASSIFICATION_FAILED: no page images found …`
and the file is left unassigned.

## OCR configuration

When `--text-mode ocr` is used, the provider and its settings come from
`<workspace>/config.toml`. A workspace is per-developer / not checked
into source control, so secrets *may* live directly in `config.toml`
(`api_key`) — but the safer default is to use `api_key_env` and keep
the key in an environment variable.

`ocr.provider` accepts a bundled short name (`azure`, `aws`, `macos`) **or** a
dotted `"module.path:ClassName"` naming your own `OcrProvider` subclass, with
its options alongside it in the same table:

```json
{
  "ocr": {
    "provider": "my_pkg.tesseract:TesseractProvider",
    "lang": "eng"
  }
}
```

The short names are aliases for the bundled classes' own dotted paths — there
is no privileged built-in set. See [ocr-providers.md](ocr-providers.md) for the
provider contract and a worked example.

### Azure Document Intelligence

```json
{
  "ocr": {
    "provider": "azure",
    "endpoint": "https://<resource>.cognitiveservices.azure.com/",
    "api_key_env": "AZURE_DOCINTEL_KEY"
  }
}
```

Auth resolution, in order of precedence:

- `api_key` (optional, literal string) — used verbatim if set.
- `api_key_env` (optional, env var **name**) — env var is read and used.
- Neither set — falls back to `DefaultAzureCredential` (env vars,
  managed identity, `az login`, …).

`api_key` and `api_key_env` are mutually exclusive; setting both yields
`OCR_CONFIG_INVALID`. A referenced-but-unset env var produces
`AUTH_ERROR`.

### AWS Textract

```json
{
  "ocr": {
    "provider": "aws",
    "region": "us-east-1",
    "profile": "default"
  }
}
```

- `profile` is **optional**. When omitted, boto3's default credential
  chain is used (env vars, `~/.aws/credentials`, IAM role, SSO).
- Textract is invoked once per rendered page image (5 MB sync limit).

## PDF engine configuration

DGML needs two things from a PDF library: rasterizing pages into
`page_images/`, and slicing a page range into a new PDF (the per-window
payload `docset generate` sends to the model). Both come from one
**engine**, selected by the `pdf` section of `<workspace>/config.toml` (or
the user config — the same layered resolution as every other section). With
no section, the system **ghostscript** binary is used, as always. To use
PDFium in-process instead — no system binary needed, `pip install
dgml[pdfium]`:

```toml
[pdf]
provider = "pypdfium2"
```

One key governs both capabilities on purpose: the reason to switch is usually
"don't require a system binary", which is only satisfied when neither
rendering nor slicing shells out.

Valid providers: `ghostscript` (default), `pypdfium2`. An unknown provider or
a stray key yields `PDF_CONFIG_INVALID`. Selecting `pypdfium2` without the
`pdfium` extra installed yields `ENGINE_NOT_AVAILABLE`, recorded as a soft
per-file page-render failure like any other engine error (and as a per-file
`failed` entry during `docset generate`).

The renderer used at add time is recorded on each File
(`page_image_renderer`) and `dgml check --retry-errors` re-renders with the
*recorded* renderer, so repaired pages reproduce the file's existing pixels
(backends differ subtly — anti-aliasing, ±1 px dimension rounding). Changing
the config only affects files added afterwards. PDF page *slicing* is not
Page *slicing* follows the same engine: ghostscript's `pdfwrite` by default,
or PDFium's structural page import when configured. The two are
interchangeable in what a slice contains, but not byte-for-byte — ghostscript
re-encodes images (smaller payloads on scans, lossily), while PDFium copies
them verbatim (higher fidelity, up to ~2x larger). Slices are never persisted
or hashed, so switching engines cannot invalidate an attestation or a cache.

## Managing secrets locally

The CLI reads secrets from environment variables. The lookup path
depends on the feature and is **not** shared across OCR and
classification:

- **OCR — Azure**: reads the env var named by `ocr.api_key_env`. If that
  field is omitted, falls back to the Azure SDK's `DefaultAzureCredential`
  chain (env vars like `AZURE_CLIENT_ID`/`AZURE_TENANT_ID`, managed
  identity, `az login`, …). The classification env vars below are not
  consulted.
- **OCR — AWS**: reads from the boto3 credential chain — `ocr.profile` if
  set, otherwise standard AWS env vars (`AWS_ACCESS_KEY_ID`, …),
  `~/.aws/credentials`, IAM role, SSO. The classification env vars below
  are not consulted.
- **Classification only**: reads the env var named by
  `classification.api_key_env` if set. If that field is omitted, litellm
  looks up its own per-provider env var based on the `model` prefix —
  `GEMINI_API_KEY` for `gemini/…`, `OPENAI_API_KEY` for `openai/…`,
  `ANTHROPIC_API_KEY` for `anthropic/…`, etc. These provider env vars are
  classification-specific; setting `GEMINI_API_KEY` does nothing for OCR.

The CLI does **not** auto-load a `.env` file. Pick whichever of these
patterns your team already uses to populate the environment:

- **Manual export** (one shell session):
  ```bash
  export AZURE_DOCINTEL_KEY="..."
  uv run dgml file add scan.pdf --text-mode ocr
  ```
- **`direnv`** — drop an `.envrc` in the workspace directory; it loads
  automatically on `cd` and unloads on leave.
- **Sourced env file** — keep a gitignored file of `KEY=value` lines
  (`.env`, `config.env`, `secrets.env` — `source` doesn't care which),
  then:
  ```bash
  set -a; source config.env; set +a
  uv run dgml file add scan.pdf --text-mode ocr
  ```
- **Secret-manager wrappers**:
  ```bash
  op run --env-file=.env -- uv run dgml file add scan.pdf --text-mode ocr   # 1Password
  aws-vault exec my-profile -- uv run dgml file add ...                     # aws-vault
  ```
- **Azure token auth** — omit `api_key_env` from `config.toml` entirely
  and run `az login`. `DefaultAzureCredential` will pick up the session
  with no env vars needed.

The CLI doesn't auto-load `.env` deliberately: doing so would surprise
users about file location and override precedence and would pull in a
dependency. Keeping the contract at "we read `os.environ`" lets teams
plug in whichever workflow they already trust.

### `dgml file list`

### `dgml file show <file_id>`

### `dgml file delete <file_id>`
Removes the File and any DocSet assignments to it. Does not affect other
Files or DocSets.

## DGMLX commands

A **DGMLX bundle** is the Merkle-attested, portable export of a file's
*DGML version* — the set of on-disk artifacts that together constitute
everything DGML knows about it: the source document (a `.pdf`, or the
`.docx`/`.xls`/… it was converted from), one image per page, and — when a
DocSet is named — that DocSet's `full-schema.rnc` (and
`extraction-schema.rnc`, when set) plus the file's
`<stem>.dgml.xml`. `schema.json` itself is not bundled: the RNC render is
lossless over it, so attesting the `.rnc` covers the JSON exchange form. The `dgmlx` commands roll those artifacts up to a single
RFC-6962 Merkle root and package them into a portable,
**filename-independent** bundle.

The per-page text JSONs under `page_text/` (the token files from text
extraction) are an intermediate artifact and are **not** included in the
bundle or its Merkle root.

The bundle's ordering is driven by the `META-INF/dgml-attestation.xml`
attestation file, not by filenames. Each page artifact carries an explicit
`number` attribute; the verifier orders leaves by that number, so the
artifact files inside the bundle can be named anything. The attestation
file is **not** part of the attestation — it only records the relative
paths, the per-page numbers, the rendering provenance, and the Merkle root
so a holder of just the bundle can re-verify it.

Canonical leaf order: source → page images (by `number`) → full schema →
extraction schema → DGML XML. Missing slots are simply absent (a smaller
version), not an error.

#### `META-INF/dgml-attestation.xml` (the attestation file)

This single namespaced file is both the **manifest** (artifact inventory +
ordering) and the **provenance record**. It carries:

- the **Merkle root** (`<merkle-root>`, with the `algorithm` attribute);
- the **workspace identity** — `file-id` (always present) and `docset-id`
  (present only when exported with `--docset`);
- the **rendering provenance** from `file.json` — `page-image-dpi`,
  `page-image-renderer`, and (only for a non-PDF source converted to PDF)
  `pdf-converter`. A field absent from `file.json` is omitted, not emitted
  empty. DGML names every converter it runs, so a non-PDF `<source>` with no
  `pdf-converter` means the PDF was supplied by a library caller rather than
  produced by DGML (see [conversion.md](conversion.md));
- the `<artifacts>` **inventory** — each leaf's role mapped to its relative
  path, with per-page `number` attributes.

These are metadata for attribution and verification — the file itself is
not a leaf of the Merkle root.

```xml
<?xml version='1.0' encoding='utf-8'?>
<dgml-attestation xmlns="http://dgml.io/ns/attestation" version="1"
                  page-image-dpi="300" page-image-renderer="ghostscript"
                  pdf-converter="LibreOffice"
                  file-id="f00000000abc" docset-id="ds0000000xyz">
  <merkle-root algorithm="sha256">9f1c…64-hex…</merkle-root>
  <artifacts>
    <source>source/contract.docx</source>
    <page-images>
      <page-image number="1">page_images/page_1.png</page-image>
      <page-image number="2">page_images/page_2.png</page-image>
    </page-images>
    <full-schema>full-schema.rnc</full-schema>
    <dgml-xml>contract.dgml.xml</dgml-xml>
  </artifacts>
</dgml-attestation>
```

The hash algorithm is not user-selectable; `<merkle-root>`'s `algorithm`
attribute records what was used (always `sha256` — both leaf hashes and
Merkle inner nodes). Verification rejects an attestation file recording any
other algorithm (`ATTESTATION_INVALID`), and treats one without the attribute
(written by older versions) as `sha256`.

#### OPC packaging + the `.dgmlx` archive

The bundle is also shaped as an **OPC package** (Open Packaging
Conventions, ECMA-376 Part 2 — the same container family as `.docx`):

- `[Content_Types].xml` (§10.1) — a content-type registry with one
  `<Default>` per extension present (`pdf`/`docx`/…, `png`, `json`,
  `xml`, `rels`). No per-part `<Override>` is needed; an unknown
  extension maps to `application/octet-stream`. This file is not itself a
  part and is not listed inside itself.
- `_rels/.rels` (§9) — the package relationships part. Up to three
  relationships: the **main document**
  (`http://dgml.io/ns/relationships/main-document`) always points at the
  `source/` original; **dgml-xml** (`http://dgml.io/ns/relationships/dgml-xml`)
  points at the generated `<stem>.dgml.xml` when the export is docset-scoped
  and the XML exists; and **attestation**
  (`http://dgml.io/ns/relationships/attestation`) points at
  `META-INF/dgml-attestation.xml` — the verification entry point. Targets
  are percent-encoded, so a source named `My Doc.docx` is referenced as
  `source/My%20Doc.docx`.

The package is zipped into a portable `<stem>.dgmlx` archive (stem = the
source filename's stem) in `<dir>`, with `[Content_Types].xml` as the first
entry. The archive is built from the explicit part list, so it never packs
itself (or a prior run's archive) back in. The OPC parts and the archive
don't participate in the Merkle root.

### `dgml dgmlx export <file_id> --output-dir <dir> [--docset <docset_id>] [--unpacked]`

Attests the file's current artifacts and writes the DGMLX bundle (artifacts
+ `META-INF/dgml-attestation.xml` + `[Content_Types].xml` + `_rels/.rels`).
The two output modes are mutually exclusive:

- **default** — only the `<stem>.dgmlx` archive is written to `<dir>`; the
  bundle is staged in a temp directory and removed after zipping.
- **`--unpacked`** — the loose bundle tree is written into `<dir>` and **no
  archive is produced**.

With `--docset`, the docset-scoped artifacts (`full-schema.rnc`,
`<stem>.dgml.xml`) are included if present; without it, only the file-side
artifacts (source, page images) are attested.

Success payload (exit `0`):

```json
{
  "file_id": "f00000000abc",
  "docset_id": null,
  "output_dir": "/path/to/bundle",
  "dgmlx": "/path/to/bundle/contract.dgmlx",
  "root": "9f1c…64-hex…",
  "slots": ["source", "page_image[1]", "page_image[2]"]
}
```

The payload carries exactly one output path: `dgmlx` (the archive) by
default, or `attestation` (the loose `META-INF/dgml-attestation.xml` path)
with `--unpacked`.

### `dgml dgmlx verify <path>`

`<path>` is either a `.dgmlx` archive or an unpacked bundle directory. An
archive is extracted to a temporary directory first; a directory is read in
place. Either way verify reads `META-INF/dgml-attestation.xml`, re-hashes the
referenced artifacts in canonical order (page ordering from the `number`
attributes, never the filenames), recomputes the Merkle root, and compares it
to the recorded root.

Success payload:

```json
{
  "path": "/path/to/contract.dgmlx",
  "file_id": "f00000000abc",
  "docset_id": null,
  "valid": true,
  "expected_root": "9f1c…",
  "computed_root": "9f1c…",
  "slots": ["source", "page_image[1]", "page_image[2]"]
}
```

Exit codes mirror `dgml check`: `0` when the bundle verifies, `2` when
it verifies-but-fails (a tampered or altered artifact → roots differ,
`valid: false`), and `1` (error envelope, `ATTESTATION_INVALID`) when the
bundle is structurally broken — `<path>` is neither a directory nor a
readable `.dgmlx` archive, a missing/malformed
`META-INF/dgml-attestation.xml`, a referenced artifact absent from disk,
or a bad/duplicate page `number`.

## Node commands

Element-level attestation over a file's generated DGML XML. Every
element of the document is a Merkle leaf (see
[merkle-attestation.md](merkle-attestation.md)); the `node` commands
export the attestation payload for one element — its hash, the
document tree's Merkle root, and the inclusion proof connecting the
two — and later re-verify it. Node attestation is docset-scoped
(`--docset` is required) and reads the same canonical
`docsets/<id>/files/<id>/<stem>.dgml.xml` artifact the DGMLX bundle's
`dgml_xml` slot hashes.

An element is addressed by exactly one coordinate:

- `--leaf <n>` — 0-based DFS pre-order index (the Merkle leaf index).
- `--xpath <expr>` — an XPath matching exactly one element, resolved
  against the document's own namespace prefixes. The UX tree view's
  "Copy XPath" emits a canonical positional form
  (`/dg:chunk/docset:Entry[2]/docset:Amount`).
- `--child-path <path>` — slash-separated 0-based child-element indices
  walked from the document root (e.g. `1/1` = "the root's 2nd child
  element's 2nd child element"), skipping comments/PIs at every level.
  This is the coordinate a DOM tree view naturally has (a browser's
  `Element.children`) when a caller has a node reference but no
  ready-made XPath or leaf index for it. An empty string selects the
  document root.

### `dgml node export <file_id> --docset <docset_id> (--leaf <n> | --xpath <expr> | --child-path <path>)`

Success payload (exit `0`):

```json
{
  "file_id": "f00000000abc",
  "docset_id": "ds0000000xyz",
  "leaf_index": 3,
  "leaf_count": 4,
  "xpath": "/dg:chunk/docset:Entry/docset:Amount",
  "node_hash": "ab12…64-hex…",
  "root_hash": "9f1c…64-hex…",
  "proof": {
    "leaf_hash": "ab12…",
    "leaf_index": 3,
    "leaf_count": 4,
    "path": [{"sibling": "77aa…", "side": "L"}]
  },
  "node_xml": "<docset:Amount xmlns:docset=\"…\">100</docset:Amount>"
}
```

`node_hash` equals `proof.leaf_hash` and is the SHA-256 of `node_xml`'s
UTF-8 bytes (`node_xml` is the element's exclusive-C14N serialization,
so a holder can re-hash it directly). `root_hash` is the Merkle root of
the whole DGML XML tree — the same value the DGMLX bundle records as
the `dgml_xml` slot's leaf hash.

### `dgml node prove <file_id> --docset <docset_id> --proof <path|->`

`--proof` takes a `node export` payload (any JSON object carrying
`root_hash` and `proof`); `-` reads stdin. The element at the proof's
`leaf_index` in the workspace's *current* DGML XML is re-hashed and the
inclusion proof re-walked.

Success payload:

```json
{
  "file_id": "f00000000abc",
  "docset_id": "ds0000000xyz",
  "leaf_index": 3,
  "xpath": "/dg:chunk/docset:Entry/docset:Amount",
  "expected_root": "9f1c…",
  "expected_node_hash": "ab12…",
  "computed_node_hash": "ab12…",
  "valid": true
}
```

On a failed proof, comparing `computed_node_hash` against
`expected_node_hash` distinguishes "this node changed" from "the tree
around it changed". Exit codes mirror `dgml dgmlx verify`: `0` proven,
`2` computed-but-mismatched (`valid: false`), `1` (error envelope) for
structural problems — unknown ids, no generated XML, a malformed proof
payload (`INVALID_ARGUMENT`), or a document so restructured the leaf
index no longer exists.

## Discovery commands

### `dgml discover <file_id> --docset <docset_id> [options]`

Analyse a File's generated DGML XML, group element types by structural role,
and filter them so agents and humans can quickly identify which tag types are
worth staking (via `dgml node export` / `dgml stake node`).

The command works on the grounded DGML XML when available
(`<stem>.dgml.grounded.xml`), falling back to the plain XML.  Each result
entry carries representative element **samples**: the `depth_first` field
is the 0-based DFS pre-order leaf index that `dgml node export --leaf <n>`
accepts directly.

**Flags**

| Flag | Default | Description |
|---|---|---|
| `--docset <id>` | required | DocSet the DGML XML was generated in. |
| `--filter <name>` | `all` | Filter to apply; see the filter table below. |
| `--samples N` | `2` | Maximum element samples per tag type. |
| `--include-structural` | off | Include `dg:`-namespace framework elements in results. |
| `--full` | off | Full output: includes `role`, `filters`, `depth_first`, `page`, and XML attributes in each sample. Default strips attributes and omits those fields. |
| `--search <term>` | — | Case-insensitive substring filter on tag names (e.g. `date`, `price`). |
| `--search-content <term>` | — | Case-insensitive substring filter on sample XML text content. |

**Algorithmic filters** (no LLM call, identical results to the HTML app)

| Filter | What it selects |
|---|---|
| `all` | Every non-root tag type in the document (default). |
| `values` | Tags whose instances are mostly leaf text nodes (`role = leaf-value` or `textRatio ≥ 0.5`). Best for staking individual field values. |
| `sections` | Tags with high betweenness or high ancestor coverage — structural section headers. |
| `density` | Information-dense branches: high token-per-depth, high child type variety, or many leaf descendants. |
| `patterns` | Tags with the highest structural entropy — most variable child composition. |

**Semantic filters** (require a generation LLM config in `<workspace>/config.toml`)

| Filter | Selects tags the LLM categorises as … |
|---|---|
| `Who` | Parties, entities, persons. |
| `When` | Dates, durations, periods. |
| `Amounts` | Monetary values, quantities, rates. |
| `Definitions` | Defined terms, glossary entries. |
| `Rules` | Conditions, obligations, prohibitions. |

If the generation LLM config is absent or the call fails and a semantic
filter was requested, `dgml discover` warns on stderr and falls back to
`All` — it does **not** hard-fail.

**Success output (exit 0)**

```json
{
  "file_id": "f00000000abc",
  "docset_id": "ds0000000xyz",
  "filter": "values",
  "tag_count": 2,
  "tags": [
    {
      "tag": "LiabilityCap",
      "count": 1,
      "role": "leaf-value",
      "filters": ["values"],
      "samples": [
        {
          "depth_first": 5,
          "xpath": "/dg:chunk/docset:IndemnificationClause/docset:LiabilityCap",
          "page": 2,
          "xml": "<docset:LiabilityCap xsi:type=\"decimal\" dg:value=\"500000\" dg:origin=\"2 460 410 1800 455\">$500,000</docset:LiabilityCap>"
        }
      ]
    }
  ]
}
```

**Field notes**

- `role` — `"leaf-value"` | `"container"` | `"hybrid"` | `"mixed"` (same
  roles as the HTML app).
- `filters` — all algorithmic filters the tag would pass (useful when
  `--filter all` is used and you want to know a tag's category).
- `samples[].depth_first` — pass directly to `dgml node export --leaf <n>`
  to get the attestation payload for that specific element.
- `samples[].page` — first token of the element's `dg:origin` attribute
  (the page number); `null` when no origin is present (ungrounded XML).
- `samples[].xml` — the element serialized as XML with namespace
  declarations stripped (for display; not the canonical C14N form).

**Error codes**

`FILE_NOT_FOUND`, `DOCSET_NOT_FOUND`, `NOT_FOUND` (no generated DGML XML),
`INVALID_ARGUMENT` (bad filter name or empty ids).

## Batch jobs (`--no-wait` and `dgml batch`)

A `--batch` run blocks until every wave has come back, and a wave can take up
to 24 hours. A **batch job** lets the command stop as soon as a wave is
submitted, and be continued later: by hand, from a cron entry, or by an agent.
Every command that takes `--batch` (`dgml docset generate`, `dgml docset run`
(one job for all its steps), `dgml extraction generate-schema`, `dgml
extraction extract` and `dgml file add <dir> --auto-classify`) also takes:

| Flag | Meaning |
|---|---|
| `--no-wait` | Submit the current wave, check it once, and exit if it is still running. |
| `--job <job_id>` | Continue an existing job (normally passed by `dgml batch resume`). |
| `--batch-deadline <duration>` | Stop waiting on the provider this long after the job starts (`90m`, `6h`, `1d`, or plain seconds). See [Batch deadline](#batch-deadline---batch-deadline). Also works on a blocking `--batch` run. |

All three require batch mode; without it they fail with `BATCH_JOB_INVALID`.

**A paused run is not an error.** It prints this payload on stdout and exits
`0`:

```json
{
  "batch_job": {
    "job_id": "bj_3f9a1c07d2e4",
    "status": "pending",
    "command": "docset generate",
    "submitted_batches": 1,
    "requests_in_flight": 12,
    "resume": "dgml batch resume bj_3f9a1c07d2e4"
  }
}
```

A job with a `--batch-deadline` also carries `deadline: {at, expired}` after
`resume`, the same object `dgml batch status` shows, so a scheduler
sees when the job stops waiting without a separate status call:

```json
{"batch_job": {"job_id": "bj_3f9a1c07d2e4", "status": "pending", "...": "as above",
  "resume": "dgml batch resume bj_3f9a1c07d2e4",
  "deadline": {"at": "2027-01-15T14:00:00Z", "expired": false}}}
```

A job without a deadline has no `deadline` key: its payload is exactly the one
above. A `docset run` job's block ends with `step`, the step it paused in
(`schema`, `generate` or `extract`), as `dgml batch status` reports it.

A run that finishes prints the command's normal payload. Its `batch` block
gains a `replayed` count (requests served from the job's store) when it is not
zero.

**A job left behind is named in the payload.** When a run ends but leaves a
failed, resumable job (a stage outage, a batch it had to cancel, an uncertain
create), including the silent job of a plain blocking `--batch` run, its
`batch` block gains a `job` entry (created if the payload has no `batch`
block):

```json
"batch": {"...": "the command's counters",
          "job": {"job_id": "bj_3f9a1c07d2e4", "status": "failed",
                  "resume": "dgml batch resume bj_3f9a1c07d2e4"}}
```

A run that fails with an error envelope carries the same object as
`error.details.batch.job` (and, for a job with a `--batch-deadline`, the
`deadline` block as `error.details.batch.deadline`). The entry is absent whenever the run finished its
job, so a successful run's payload is unchanged.

**How resuming works.** A job never saves the pipeline's in-flight state. It
saves every response it receives, keyed by a digest of the request, and a
resume re-runs the whole command:

- a request already answered is served from the store, with no provider call;
- a request inside a provider batch that is still open is collected from that
  batch, never resubmitted;
- anything else is submitted as a new batch.

The pipeline's requests are deterministic, so the re-run reaches exactly where
the paused run stopped, then polls the open batches once. If they are still
running, it pauses again with nothing new submitted. Once they have ended, it
collects them, submits the next wave and pauses on it. Synchronous calls the
command makes (labeling under `--no-batch-label`) are recorded and replayed
the same way, so they are paid for once.

- **Same result as a blocking run.** A job driven to completion leaves the same
  DGML, cache files and `usage.jsonl` rows as one blocking `--batch` run. Runs
  that end paused write no DGML and no usage rows; the run that completes the
  job writes each document's row once, billing every response exactly once.
- **Inputs are pinned.** `docset generate` rewrites some of its own inputs
  mid-run (`schema.json`, `concept_roster.json`, each document's
  `_blocks.json`); a resumed run restores them to what the job started from.
  `file add` ingests the directory on the first run only. PDF page slices and
  documents converted on demand are not byte-reproducible, so a job records
  each one the first time it is made and replays those exact bytes.
- **Changed inputs are detected.** A request whose content changed since the
  job started gets a new digest, so it is submitted afresh rather than served
  a stale response. Its superseded provider batch, if still open, is canceled.
- **Never paying twice for drifted inputs.** If a resume's requests for a
  stage match nothing the job stored or has in flight while open provider
  batches still cover those positions, the resume stops with
  `BATCH_JOB_NONDETERMINISTIC` before submitting anything, and the open
  batches are kept. The run's only output is that error envelope (exit 1);
  `details.batch.job` names the job, left `failed`. If an input really did
  change, run `dgml batch cancel <job_id>` and then `dgml batch resume
  <job_id>`.
- **Job-wide totals.** The `batch` block of the run that completes a job
  counts provider work over every run of the job: `batches`, `batch_ids`,
  `batch_ok`, `sync_fallbacks`, `resubmitted` and `failed` are summed, while
  `waves`, `requests` and `replayed` are the final run's. A job that took more
  than one run adds `runs` and `this_run` (that run's counters alone).
- **Every `--batch` run is a job.** A plain blocking `--batch` run records its
  responses under a job too, silently: its payload is unchanged, and if it
  crashes mid-wave, `dgml batch resume` picks up the submitted batches instead
  of paying again. Under `--verbose` the run names its job on stderr when it
  starts; otherwise find it with `dgml batch list`. When the blocking run
  finishes, its job is deleted.
- **No batch is left running.** When a run ends for any reason other than
  pausing or an interrupt, every provider batch the job still has open is
  collected if it has finished, otherwise canceled so it stops billing; the
  job then ends `failed` and a resume submits those requests again. An
  interrupt (Ctrl-C, a crash) leaves batches open for the resume to collect.
- **Relative paths replay from the original directory.** `batch resume` runs
  the command from the directory it was first run in. Batch mode is recorded
  explicitly (`--batch`), even when it came from `[generation] batch = true`;
  so is `docset generate`'s labeling choice (`--batch-label` or
  `--no-batch-label`), so editing `[generation] batch_label` between resumes
  cannot switch a job half-way.
- **One process at a time.** Running a job (its command with `--job`, `batch
  resume`, `cancel`, `delete`) takes the job's lease. A second process fails
  fast with `BATCH_JOB_BUSY`. `batch status` and `batch list` are read-only and
  take no lease. A running command renews the lease every minute; it expires
  10 minutes after the last renewal. A live run whose lease is broken (`batch
  unlock`) or taken over stops at its next submission, model call or manifest
  write with `BATCH_JOB_BUSY` (`error.details.lease_lost: true`), billing
  nothing more.
- **Retention.** A completed job keeps only a small manifest summary. A run
  that asked the provider for nothing leaves no job. Remove finished jobs with
  `dgml batch prune`, and one job with `dgml batch delete`.
- **What is stored**: see `batches/` in [storage-layout.md](storage-layout.md).
  Never an API key: requests are stored only as digests, a provider batch
  records where its key came from (config section, environment variable name),
  and a stored response keeps no provider headers.

### Batch deadline (`--batch-deadline`)

A provider batch usually ends within an hour but may run for its whole
lifetime (24 hours), and one slow wave holds the whole run. `--batch-deadline
<duration>` (at most `30d`; the deadline is rounded up to the whole second)
bounds that; without it nothing changes. Once the deadline has
passed:

- every open provider batch of the current wave is canceled; the run waits a
  bounded, per-provider time for each cancel to settle (the backend's
  `cancel_settle_s`: Anthropic 450 s, Gemini 60 s, OpenAI 660 s; 180 s for a backend that declares none;
  polled every 10 s; see [Batch mode](batch-mode.md#batch-deadline)) and
  collects the results the provider had already produced. A `--no-wait` run
  never waits out a cancel: it checks once, and keeps what has not settled as
  `settling` at once; Those requests keep
  their batch result, at batch price;
- every other request of that wave, and every request of every later wave of
  the run, runs synchronously at standard price. Nothing new is submitted;
- one `WARNING` is logged (the run's cost is degraded).

A request is never answered twice. A batch whose cancel had not settled when
the wait ended (or whose cancel failed, or whose results could not be read) is
recorded `settling`: its requests run synchronously, and because the provider
may still process them (OpenAI does, while `cancelling`), each counts in
`possibly_double_billed` and a `WARNING` names the batch. A late result never
replaces the one the run used. Once the batch has ended, the job's next run,
`dgml batch cancel`, `delete` or `prune` records what it billed (the batch
entry's `late_billed: {"requests", "cost_usd"}`), cleans it up and marks it
`dropped`; `dgml batch status` only polls it (reporting `done` once it has
ended) and never downloads its results. `dgml batch delete`
refuses a job whose batch is still settling (`BATCH_JOB_INVALID`: its late cost
would be lost) unless `--force`. A batch that ended just before its cancel (the
provider then refuses the cancel) is collected like any ended batch, not run
again. When both apply, the
earlier of the deadline and the polling deadline (the provider's batch
lifetime plus an hour) wins.

The deadline belongs to the **job**: the run that creates it stores it as an
absolute UTC time (wall clock), and every resume (`dgml batch resume` or
`--job`) honors that instant. A resume after the deadline cancels and collects
the open batches and finishes synchronously (the resume short-circuit is off
once the deadline has passed), and the synchronous responses are recorded like
any other, so a later replay serves them. Passing `--batch-deadline` on a
resume is accepted when it is the same duration the job was created with (what
`dgml batch resume` replays) and changes nothing; a different duration fails
with `BATCH_JOB_INVALID`, since a job's deadline cannot be moved. On a job
created without one, the first resume that passes `--batch-deadline` sets it,
from that moment. A resume that starts after the deadline says so on stderr
(`[batch-job] … its batch deadline … has already passed`).

When a deadline is set, the run's payload `batch` block gains `deadline`
(job-wide counts, over every run of the job):

```json
"deadline": {"at": "2026-09-30T18:00:00Z", "expired": true,
             "canceled_batches": 1, "collected_after_cancel": 40,
             "sync_after_deadline": 12, "possibly_double_billed": 0}
```

`expired` says whether the deadline has passed; `canceled_batches` counts the
provider batches canceled because it did, `collected_after_cancel` the
requests collected from them anyway (batch price), and `sync_after_deadline`
the requests run synchronously because of it (standard price, counted in the
block's `sync_fallbacks` and cost fields like any fallback).
`possibly_double_billed` counts the requests among those whose canceled batch
had not settled when the wait ended. The provider may still process them, so
they may be billed twice. It is an upper bound, and `0` whenever every cancel
settled in time. A payload without a deadline has no `deadline` key.

A job that ever had an unsettled cancel also reports, in the same block:

```json
"settling_batches": 0, "late_billed": 7, "late_billed_usd": 0.0042
```

`settling_batches` counts the batches still canceling. `late_billed` counts
the results canceled batches billed after their requests had already run
synchronously, recorded once each batch ended. `late_billed_usd` is their
batch-priced cost, or `null` if any result was unpriced. This cost is **not**
in the block's `cost_usd`, which covers only the responses the run used: what
the job actually cost is `cost_usd + late_billed_usd`. These keys are absent
when no cancel ever failed to settle in time. A blocking run's silent job is
kept (not deleted when the run finishes) while one of its cancels is still
settling, so that cost can be recorded; while any is, the block also names it
(`"job_id": "bj_…"`), for `dgml batch cancel` or `prune` to close out.

### `dgml batch resume <job_id>`

Re-run the job's command, as it was first invoked (abbreviated flags stored in
full), from the directory it was first run in, continuing the job. Prints the
command's own output: another `batch_job` payload if it paused again, the
normal payload if it finished. Fails with `BATCH_JOB_INVALID` when the job
already completed, when its stored command line no longer parses, when its
original directory no longer exists, or when it has an unacknowledged
`uncertain` batch create.

**Short-circuit while nothing has ended.** For a `--no-wait` job whose open
provider batches are all still running, `batch resume` does not re-run the
command: it polls those batches once (read-only, as `batch status` does) and
returns the same pending `batch_job` payload a pausing run prints, exit 0. Any
other state re-runs the command, as does a job whose `--batch-deadline` has
passed (the run cancels, collects and finishes synchronously).

### `dgml batch status <job_id>`

Poll each of the job's open provider batches once and report their state,
without running the command. **Read-only**: it takes no lease and writes
nothing, so it works while another process runs the job and right after a
crash. `status` is `ready` when the job is pending and every open batch has
ended (a resume will make progress without waiting).

```json
{
  "job_id": "bj_3f9a1c07d2e4", "command": "docset generate", "status": "ready",
  "created_at": "2026-09-25T02:00:00Z", "updated_at": "2026-09-25T03:10:00Z",
  "runs": 2, "requests_in_flight": 12, "error": null,
  "lease": {"held_by": "48213-1f0c9a2e", "expires_at": "2026-09-25T03:14:00Z",
            "stale": true},
  "batches": [
    {"batch_id": "msgbatch_01...", "provider": "anthropic", "requests": 12,
     "state": "open", "done": true,
     "last_status": {"state": "ended", "succeeded": 12, "errored": 0,
                     "expired": 0, "canceled": 0, "processing": 0}}
  ]
}
```

A batch's `state` is `open`, `collected`, `dropped` (canceled), `settling`
(canceled at the batch deadline, cancel not yet settled; see
[Batch deadline](#batch-deadline---batch-deadline)), or `uncertain`: a batch
create whose outcome is unknown, so the batch may exist and be billing.
An `uncertain` batch has a placeholder `batch_id` (`uncertain_…`) and an
`error`; the job refuses to run again until `dgml batch cancel` acknowledges
it. A `dropped` batch reports `cleanup`: `done` once deleted at the provider,
`pending` while its cancel has not settled. A batch that cannot be polled
reports an `error`; one the provider no longer knows (404) reports `"done":
true, "gone": true`. `lease` is `null` when no process holds the job;
`stale: true` means the holder is gone.

A job created with `--batch-deadline` also reports `deadline`: `{"at":
"2026-09-30T18:00:00Z", "expired": false}`, when the deadline is and whether it
has passed (a resume after it cancels, collects and finishes synchronously).
Jobs without one have no `deadline` field. A job with a `settling` batch adds
`settling_batches`, `late_billed` and `late_billed_usd` to it, as recorded so
far: status polls each settling batch (its entry's `done`) but never
downloads its results, so a late cost appears once a later run, `cancel`,
`delete` or `prune` has recorded it. Nothing is written.

A `docset run` job also reports `step` (here and in `dgml batch list`): the
step the job is on (`schema`, `generate` or `extract`), or `completed` once the
run has finished. Jobs of other commands have no `step` field.

### `dgml batch list`

Every job in the workspace, newest first: `{"jobs": [...]}`, each entry the
fields of `status` above without `batches` and `lease` (with the stored
`status`: `pending`, never `ready`). Read-only.

### `dgml batch cancel <job_id>`

Cancel the job's open provider batches, acknowledge every `uncertain` batch
(its entry gets `"acknowledged": true`), and mark the job `failed`. A later
`batch resume` submits those requests again at batch price. Prints the
`status` payload plus `"canceled": true|false`; a batch the provider would not
cancel stays `open` with an `error` and `canceled` is `false`. A batch that
had already ended is collected instead (its responses kept for a resume).

### `dgml batch delete <job_id> [--force]`

Delete the job's stored state. Refused with `BATCH_JOB_INVALID` while the job
has open provider batches; `--force` cancels them first, and if any cancel
fails nothing is deleted (`BATCH_EXECUTION_FAILED`). Also refused while a batch
canceled at the `--batch-deadline` is still settling (after one attempt to
record its late cost); `--force` deletes it without that cost. Prints `{"job_id",
"deleted": true, "batches": [...]}`.

### `dgml batch prune [--older-than DAYS]`

Delete every finished job: completed, or failed with no open provider batch
and no unacknowledged `uncertain` batch. Jobs another process holds are kept.
`--older-than` keeps jobs updated within the last DAYS days (default `0`).
Prints `{"deleted": [...], "kept": [...]}`, plus `"cleanup_pending": [...]`
for a job kept because a canceled batch of it still awaits deletion at the
provider, and `"settling": [...]` for a job kept because a batch canceled at
its `--batch-deadline` has not settled yet (its late cost is recorded first).

### `dgml batch unlock <job_id>`

Break the job's lease, whoever holds it. Use it when the process that held it
is gone (`batch status` shows `lease.stale: true`). Prints `{"job_id",
"unlocked": true|false}`.

**Overnight pattern:**

```bash
job=$(dgml docset generate "$DOCSET" --batch --no-wait | jq -r .batch_job.job_id)
# cron, every 30 minutes: resume only when it will make progress.
case "$(dgml batch status "$job" | jq -r .status)" in
  ready) dgml batch resume "$job" ;;
  pending) ;;                                     # the provider is still working
  completed) ;;                                   # done: remove the cron entry
  failed) dgml batch status "$job" | jq .error ;; # read why before resuming
esac
```

## Chain attestation commands

Anchor a DGMLX bundle's Merkle root, or a single node's hash, directly
on an EVM chain — no MCP server. These commands require the `chain`
extra (`uv sync --extra chain` from a repo checkout; `pip install
dgml[chain]` once DGML is published to PyPI); without it they return a
`MISSING_EXTRA` error envelope. The local Merkle/hashing is identical to
the `dgmlx`/`node` commands; these add the chain transport (a stdlib
JSON-RPC client, anchor-precompile ABI encoding, EIP-1559 signing).

The anchored checksum, URI, and metadata are **public on-chain** —
never put document content in them. Node records expose only hashes.

**Configuration & key handling**

- `--chain <name>` selects a configured chain (env `NVNM_CHAIN`,
  default `nvnm-testnet`). `nvnm-testnet` and `nvnm-mainnet` are
  built-in; add others with `dgml chain add`.
- `--registry <name>` is the registry **name** on the chain (env
  `NVNM_REGISTRY`). Create one with `dgml registry create`.
- `--from <addr>` is the sender EVM address (env `NVNM_FROM_ADDRESS`);
  it defaults to the address controlled by the keyring key.
- The signing key lives in the OS keyring (service `nvnm-wallet`,
  account `default`; override with `NVNM_KEY_SERVICE` /
  `NVNM_KEY_ACCOUNT`). It is never read except at signing time and never
  printed. Signing refuses if the key does not control `--from`.
- Write commands (`stake`, `registry create`) build, sign, **and
  broadcast** by default; `--dry-run` stops after signing and emits the
  unsigned + signed transaction for review without spending gas.
  `--legacy` uses a type-0 transaction instead of EIP-1559.

### `dgml chain {list,show,add,remove}`

Manage chain configs. Custom chains persist to a JSON file resolved
`--chain-config` → `$DGML_CHAINS` → `<workspace>/chains.json`. Built-in
chains cannot be removed or redefined.

```bash
dgml chain list
dgml chain show nvnm-testnet
dgml chain add --name local --rpc-url http://localhost:8545 --chain-id 1337 \
  [--anchor-address 0x…] [--explorer https://…] [--native-token TOKEN]
dgml chain remove local
```

A chain entry: `{name, rpc_url, chain_id, anchor_address, explorer?,
native_token?, builtin}`.

### `dgml wallet status --chain <name> [--address <addr>]`

Read-only balance + pending nonce. `--address` defaults to the keyring
key's address. Payload: `{chain, address, balance_wei, balance_eth,
native_token, nonce, funded}`.

### `dgml registry {create,list} --chain <name>`

```bash
dgml registry create --chain nvnm-testnet --name my-registry \
  --description "…" [--metadata '{}'] [--from 0x…] [--dry-run] [--legacy]
dgml registry list --chain nvnm-testnet [--name my-registry]
```

`create` anchors a new registry (the creator becomes its admin) and on
success returns `{chain, registry, from, tx_hash, broadcast,
receipt_status, block_number, explorer_url}`. `list` decodes the
on-chain `registries` view.

### `dgml stake file <file_id> [--docset <id>] [--unpacked] --chain <name> --registry <name>`

Export the file's DGMLX bundle, anchor its Merkle root as the record
checksum (URI `dgmlx://<file_id>[/<docset_id>]`), broadcast, await the
receipt, then fetch and save the anchored record to `record.json` in the
output dir. Success payload includes `checksum` (the Merkle root),
`uri`, `tx_hash`, `receipt_status`, `record`, `record_path`,
`explorer_url`, and `bundle_dir` (the output directory). By default the
bundle is written as a single portable `<stem>.dgmlx` archive whose path
is reported in `dgmlx`; pass `--unpacked` to write the loose bundle tree
instead, in which case the payload reports the loose attestation-file path
in `attestation` (and no `dgmlx`). `--output-dir` overrides the output
location (default `<workspace>/dgmlx-bundles/<ids>`); the archive (or loose
tree) and `record.json` are written there.

The saved record path is reported in `record_path`; keep it for offline
proving. Bundle records save as `record.json`; node records save as
`record-node-<leaf>.json` so a file's bundle and its nodes never clobber
each other in the shared output dir.

### `dgml stake node <file_id> --docset <id> (--leaf <n> | --xpath <expr>) --chain <name> --registry <name>`

Anchor one DGML XML element: the record checksum is the node hash and
the metadata carries `{kind: "dgml-node", root_hash, proof}` (the URI
gains a `#<leaf>` fragment). Same broadcast/confirm/save flow as `stake
file`.

### `dgml prove {file,node} --chain <name> (--registry <name> --checksum <hex> | --record-json <path|->)`

Re-verify an anchored record against the current workspace. Supply the
record either by looking it up on-chain (`--registry` + `--checksum`) or
from a saved `--record-json` (`-` for stdin). `prove file` re-exports
the bundle and compares the recomputed Merkle root to the anchored
checksum; `prove node` re-hashes the element at the record's leaf index
and re-walks its proof against the recorded root. Exit codes mirror
`dgmlx verify`: `0` proven, `2` mismatch (`valid: false`), `1` for
structural errors. Handing a command the other kind of record is a
structural error, not a mismatch: `prove file` rejects a node URI
(`#<leaf>`) and `prove node` rejects a bundle URI, both with
`INVALID_ARGUMENT`.

## Error code reference

Every value the CLI can put in an `error.code` field, plus the soft-fail
codes it records on a File (surfaced in `dgml check` and in `file add`
payload fields like `text_extraction_error`, never in a top-level `error`
envelope). **Hard** = emitted as the stderr `error` envelope with exit `1`;
**soft** = recorded/returned in a payload field, exit unaffected.

| Code | Kind | Meaning |
|---|---|---|
| `WORKSPACE_NOT_INITIALIZED` | hard | A command that needs a workspace ran against a directory that has no workspace **config** — which is what makes a directory a workspace, since the config names the storage backend and cannot be reconstructed. This covers both "never a workspace" and "a workspace whose `config.toml` was deleted"; nothing on disk distinguishes them for a remote-backed workspace, so one error carries all the remedies. The message names the resolved path and offers remedies that work against *that* workspace: `dgml workspace create <path> --organization <org>` to make one there, `dgml workspace list` to find one you already have, or restoring the config from backup. (It deliberately does not say a bare `dgml workspace create`, which would create a workspace elsewhere and leave the command failing identically.) |
| `LEGACY_CONFIG_PRESENT` | hard | A pre-migration `<workspace>/config.toml` is the only config present; the format is now TOML. Run `dgml init` to write `~/.config/dgml/config.toml`, then migrate any settings. |
| `MODELS_CONFIG_INVALID` | hard | The `[models]` block is malformed (a tier, `family` or credential set to a non-string or empty value, `family` naming an unknown provider family, both `*_api_key` and `*_api_key_env` set for one tier or provider, or a tier credential in a layer that does not set its tier). Raised by the commands that read the tiers, not by the merge, so `file add` and `file list` still run. |
| `MISSING_EXTRA` | hard | A command needs an optional extra that isn't installed (e.g. `dgml[clustering]`). |
| `INVALID_ARGUMENT` | hard | An argument is malformed or empty (e.g. blank `file_id`, unreadable `--proof`, a `file add --id` that is malformed, passed with a directory, or unsatisfiable under the chosen `--on-conflict`; a malformed `docset create --id`). |
| `INTERNAL_ERROR` | hard | Unexpected exception; the message is a short, single-line `<ExcType>: <msg>` (capped, whitespace collapsed). Pass `--verbose` (or set `DGML_DEBUG=1`) for the full stderr traceback. |
| `NOT_FOUND` | hard | Generic not-found (base for the specific codes below). |
| `DOCSET_NOT_FOUND` | hard | No DocSet with the given id. |
| `EMPTY_DOCSET` | hard | `docset generate` was pointed at a DocSet that exists but has no files assigned. |
| `FILE_NOT_FOUND` | hard / soft | A File id, assignment, or source is missing. Soft as a per-item `results` entry in `docset generate`/`ground`. |
| `UNSUPPORTED_FILE_TYPE` | hard | `file add` path is neither a PDF nor a convertible source. |
| `INVALID_PDF` | hard | File does not start with the `%PDF-` magic. |
| `CONFLICT` | hard | Hash- or path-conflict under `--on-conflict error`; `file add --id <id>` naming an id another File already holds; `docset create --id <id>` naming an id a DocSet already holds; or `workspace create --id <id>` naming an id the store of workspaces already holds. |
| `CONVERSION_CONFIG_INVALID` | hard | The `conversion` config section is malformed or has a key that is not a format family (`conversion.doc` instead of `conversion.docx`), or a family's converter cannot be resolved or does not handle that family's file types (checked before a file is added or gathered, so a misconfigured family is one error, not one per file). |
| `CONVERSION_FAILED` | hard / soft | A docx/xlsx/pptx→PDF conversion failed (soft as `conversion_error` on a bulk add entry); also raised by `extraction generate-schema` and `extraction extract` for a file that has no PDF because its conversion failed. |
| `OCR_CONFIG_MISSING` | hard | `--text-mode ocr`/`hybrid` with no `ocr` config section. |
| `OCR_CONFIG_INVALID` | hard | The `ocr` config section has invalid fields, or names a provider that cannot be resolved. |
| `OCR_FAILED` | soft | Provider API failure during `--text-mode ocr`/`hybrid`; recorded on the File (`text_extraction_error`). |
| `TEXT_EXTRACTION_CONFIG_INVALID` | hard | The optional `text_extraction` (hybrid-merge) config is malformed. |
| `STYLE_CONFIG_INVALID` | hard | The optional `style` (image-based `dg:style` for OCR files) config section is malformed; fails `generate` up front. |
| `AUTH_ERROR` | hard / soft | A referenced API-key env var is unset (soft in `classification.error`). |
| `MODEL_NOT_SUPPORTED` | hard | A configured model id isn't recognized by litellm (misspelling, wrong/absent `provider/` prefix, or unavailable in this litellm version). Checked up front for every LLM call; skipped when that section's `api_base` is set (custom endpoint). |
| `CLASSIFICATION_CONFIG_MISSING` | hard | `--auto-classify` with no `classification` config. |
| `CLASSIFICATION_CONFIG_INVALID` | hard | The `classification` config has a missing/invalid field. |
| `CLASSIFICATION_FAILED` | soft | The classification LLM call failed; lands in `classification.error`. |
| `NO_EXISTING_DOCSETS` | hard | `--auto-classify existing` or `existing-forced` in a workspace with no DocSets to assign to. |
| `CLUSTERING_CONFIG_INVALID` | hard | The optional `clustering` config section failed validation. |
| `GROUNDING_FAILED` | soft | Grounding a file failed; surfaces as `grounded: false` with a `grounding_error` on that file's `docset generate` result entry. |
| `LABEL_MODEL_UNREACHABLE` | soft | A file's labeling could not reach the `label_model` at all (auth / bad model id / network); surfaces as a `label_error` on that file's `docset generate` result entry. The file still converts, unlabeled. |
| `GENERATION_FAILED` | soft | `docset generate` produced no output for a file (transcription failed) or two files shared a filename; per-item `failed` entry in `results`. |
| `SCHEMA_NOT_FOUND` | hard | An `extraction` command needs an `extraction-schema.rnc` the DocSet doesn't have. |
| `SCHEMA_INVALID` | hard | A schema passed to `extraction set-schema` is not valid RNC (within the supported subset) or not a JSON object. |
| `NO_FILES` | hard | `extraction generate-schema` has no sample files (empty DocSet and no `--from-file`). |
| `DGML_NOT_FOUND` | hard | The file is assigned to the DocSet but has no `<stem>.dgml.xml` yet: neither `docset generate` nor `extraction extract` has run for it. From `extraction get-values` and `dgml_core.read_dgml`. |
| `VALUES_NOT_FOUND` | hard | The file's `<stem>.dgml.xml` has no `dg:extraction` element: `docset generate` ran but `extraction extract` has not. From `extraction get-values`. |
| `GENERATION_CONFIG_MISSING` | hard | A generation model can't be resolved — neither the per-task field (`generation.model` / `generation.label_model`) nor its `[models]` tier (`standard` / `advanced`) is set in the merged config. |
| `GENERATION_CONFIG_INVALID` | hard | The `generation` config section has a missing/invalid field. |
| `GROUNDED_CONFIG_MISSING` | hard | An `extraction` command needs a `grounded` config section that is absent. |
| `GROUNDED_CONFIG_INVALID` | hard | The `grounded` config section has a missing/invalid field. |
| `SCHEMA_GENERATION_FAILED` | hard | The schema-generation LLM call failed or returned a non-object. |
| `VALUES_EXTRACTION_FAILED` | hard | The value-extraction pipeline failed. |
| `EXTRACTOR_NOT_CONFIGURED` | hard / soft | The DocSet is bound to a custom extractor name that no `[extractors.<name>]` table in the config defines. Raised before the file is read; never falls back. Soft (in `extraction.error`) on the auto-extract paths. |
| `EXTRACTOR_CONFIG_INVALID` | hard | An `[extractors.<name>]` table is malformed or has a bad name, or names a class that cannot be resolved, is not a `ValueExtractor`, or rejects its options. A malformed table is reported for every table, used or not, before any file is read; a class or option problem is reported when a DocSet bound to that extractor is extracted, for its files only. Never falls back. |
| `EXTRACTOR_FAILED` | hard / soft | The custom extractor raised and its `fallback` is off (or `--no-extractor-fallback` was passed); with fallback on, the file is extracted by dgml's own pipeline and the payload's `extractor` is `null`. Soft in `extraction.error` on auto-extraction. |
| `EXTRACTOR_OUTPUT_INVALID` | hard / soft | The custom extractor returned a tree that fails validation (the message lists the problems with their paths); same fallback rule as `EXTRACTOR_FAILED`. |
| `CHAIN_CONFIG` | hard | A chain config is missing/invalid, or `dgml chain add/remove` hit a bad/built-in chain. |
| `CHAIN_RPC` | hard | A JSON-RPC call to the chain failed (network, bad RPC URL, node error). |
| `CHAIN_TX_REVERTED` | hard | A broadcast `stake`/`registry create` transaction reverted on-chain. |
| `WALLET_KEY_MISSING` | hard | No signing key in the OS keyring, or it doesn't control `--from`. |
| `RECORD_NOT_FOUND` | hard | `prove` could not find the anchored record (bad checksum/registry). |
| `ATTESTATION_INVALID` | hard | A `dgmlx verify` bundle or an `attestation.xml` is structurally broken — missing/duplicate page number, absent artifact, not well-formed XML, or missing a required attribute. |
| `ENGINE_NOT_AVAILABLE` | soft | The configured PDF engine cannot run (e.g. `pypdfium2` without the `pdfium` extra installed); recorded as a page-render failure, or a per-file `failed` entry when it was slicing. |
| `GHOSTSCRIPT_NOT_FOUND` | soft | The ghostscript binary (`gs`, or `gswin64c`/`gswin32c` on Windows) is not on `PATH` (an `ENGINE_NOT_AVAILABLE` subtype); recorded as a page-render failure. |
| `PAGE_RENDER_FAILED` | soft | The page renderer failed to render a page; recorded on the File (`page_render_error`). |
| `PDF_CONFIG_INVALID` | hard | The `pdf` config section is malformed (unknown provider or stray key). |
| `PDF_SLICE_FAILED` | soft | A PDF page-slice operation failed during generation (bad page range, or a backend error). |
| `TEXT_EXTRACTION_FAILED` | soft | pdfminer.six extracted no digital text; recorded (`text_extraction_error`). |
| `TIME_LIMIT_EXCEEDED` | hard | The command's `--time-limit` (the library's `dgml_core.time_limit`) ran out: no time was left for the next model call, or to retry one that failed. Nothing is left running; files finished before it keep what they wrote, and a `--batch` job is kept for `dgml batch resume`. Raised as `dgml_core.TimeLimitExceeded`, a `BaseException` (like `BatchPending`), so per-file `except Exception` handlers do not swallow it. |
| `CORRUPT_METADATA` | hard / soft | A `file.json`/`docset.json` is not valid JSON (also reported by `dgml check`). |
| `STORAGE_CONFIG_INVALID` | hard | A `[storage]` / `[storage.<name>]` table is malformed, or `--storage NAME` names a service that isn't configured. (A workspace with **no** config reports `WORKSPACE_NOT_INITIALIZED` instead — having a config is what being a workspace means.) |
| `STORAGE_PROVIDER_UNRESOLVABLE` | hard | A storage `provider` dotted path (`module:Class`) can't be imported/resolved. |
| `WORKSPACES_CONFIG_INVALID` | hard | The `[workspaces]` table is malformed, or its provider was handed an option it does not accept. |
| `WORKSPACE_NOT_FOUND` | hard | `--workspace <id>` named something the store of workspaces does not hold and that is not an existing directory either. Deliberately an error rather than falling through to path resolution: with both places looked in and neither answering, the likeliest explanation is a typo'd id, and resolving to a path would turn that typo into a new directory. |
| `WORKSPACES_WRITE_CONFLICT` | hard | Another writer changed this workspace's `config.toml` since it was read. A config is written whole, so overwriting would discard whatever that writer changed; re-run the command to work from the current config. Only backends that make writes conditional on the stored text (Mongo) can report this; the local-dir store has one writer per machine and does not. |
| `STORAGE_BACKEND_MISMATCH` | hard | The `[storage]` configuration a workspace resolves no longer matches the `storage_fingerprint` sealed in its `config.toml` — its data is on the previously sealed backend. Accept the change with `dgml workspace reseal <root>`, or restore the `[storage]` table. |
| `WORKSPACES_UNAVAILABLE` | hard | The store of workspaces could not be reached — it is what *finds* a workspace, so this fails every command, not just the one that touches the backing store. The message names the host, port and driver error. |
| `WORKSPACE_MIGRATION_FAILED` | hard | An automatic in-place workspace upgrade could not complete; the workspace is left as it was, and the message names the migration that stopped. |
| `EMPTY_MODEL_RESPONSE` | hard | An LLM call returned no content at all (as distinct from content that failed to parse). |
| `BATCH_UNAVAILABLE` | hard | Batch mode was requested for a model it cannot serve: the model's provider (as litellm resolves it) has no batch backend, the backend's optional dependency is not installed, or the installed litellm is outside the range the batch backends support. Raised before any request is sent, naming the stage and model; batch mode never falls back to a full-price synchronous run. Every `--batch` command checks every stage it would batch up front. |
| `BATCH_EXECUTION_FAILED` | hard | A submitted batch could not be brought to completion: the provider accepted none of a wave's batches, a batch create was refused at the account's rate limit or quota, a batch create's outcome was unknown (the batch may exist; it is never resubmitted), a batch was still unfinished at the polling deadline (it is cancelled first), or, under a batch job, a batch was not found (404) with an API key other than the one that created it (it may still exist under that key's account; nothing is resubmitted, and its record stays open for a run with the right key). Per-request failures inside a delivered batch are retried or run synchronously instead. Within a `docset generate` stage, only the documents still in flight are affected (a document still transcribing is dropped, one still labeling gets a `label_error` with code `LABEL_MODEL_UNREACHABLE` and this failure as its message, a failed link stage gives each document a `link_error`); the command still exits 0. |
| `BATCH_JOB_NOT_FOUND` | hard | `--job` or a `dgml batch` subcommand named a job id with no job in this workspace. |
| `BATCH_JOB_BUSY` | hard | Another process holds the batch job's lease (it is running, polling or canceling that job). Retry when it finishes, or once the lease expires 10 minutes after its last renewal; `dgml batch unlock <job_id>` breaks a lease left by a process that died. Also the outcome of a run that lost its lease mid-run (broken by `unlock`, or taken over): it stops before submitting anything more, with `details.lease_lost: true`. |
| `BATCH_JOB_NONDETERMINISTIC` | hard | A resumed batch job's requests for a stage matched nothing it stored or has in flight while open provider batches still cover those positions: an input was rebuilt differently, and submitting would pay for the same wave again. Nothing was submitted and the open batches were kept. Fatal to the run: it is the run's only output (no success payload, exit 1), nothing further is sent to the provider, and `docset run` stops at that step (`details.step`); `details.batch.job` names the job, left `failed`. If an input changed on purpose, `dgml batch cancel <job_id>` then `dgml batch resume <job_id>`. |
| `BATCH_JOB_INVALID` | hard | A batch job cannot be used as asked: `--no-wait`/`--job`/`--batch-deadline` without batch mode, a resume passing a `--batch-deadline` different from the job's, resuming a job that already completed, continuing a job with a different command than the one that created it, running a job again while it has an unacknowledged `uncertain` batch create (check the provider's console, then `dgml batch cancel <job_id>`), or resuming a job whose stored command line no longer parses or whose original working directory no longer exists. |
| `INCREMENTAL_WITHOUT_CLUSTERS` | hard | `cluster --skip-existing` in a workspace that has no existing clusters to build on. |
| `LINK_PLAN_FAILED` | soft | The semantic-link pass failed for a document during `docset generate`; the document still converts, unlinked. |
| `GUIDANCE_NOT_FOUND` | hard | An `extraction` command needs DocSet guidance that has not been set. |
| `REGISTRY_NOT_FOUND` | hard | A named on-chain registry does not exist (`stake`, `prove`). |
| `DGML_ERROR` | hard | Generic base code; specific codes above are preferred. |

Codes that read as soft above are the same identifiers, just delivered in a
payload field instead of the `error` envelope — see the `dgml check` section
for the workspace-health view and the `dgml file add` section for the
per-file soft-fail fields.

## System requirements

- Python 3.11+
- Ghostscript (`gs`) — the default PDF engine, installed system-wide for
  page-image rendering and page slicing. See [CLAUDE.md](../CLAUDE.md) for the
  licensing rationale (ghostscript is AGPL but invoked as a subprocess; it is
  not bundled with `dgml`). **Optional:** `pip install dgml[pdfium]` plus
  `[pdf] provider = "pypdfium2"` uses PDFium in-process for both operations,
  removing the system-binary requirement entirely (see
  [PDF engine configuration](#pdf-engine-configuration)).

## Examples for an LLM agent

Add a file, capture its ID, assign it to a docset:

```bash
dgml init
ds=$(dgml docset create --name "Q2 contracts" | jq -r .id)
fid=$(dgml file add /tmp/example.pdf | jq -r .file.id)
dgml docset add-file "$fid" --docset "$ds"
```

Add a file and let the LLM pick (or create) the right DocSet:

```bash
dgml init
# Assumes <workspace>/config.toml has a `classification` section and
# GEMINI_API_KEY (or the env var named in `classification.api_key_env`)
# is set in this shell.
payload=$(dgml file add /tmp/example.pdf --auto-classify)
ds=$(jq -r .classification.docset_id <<<"$payload")
created=$(jq -r .classification.docset_created <<<"$payload")
echo "assigned to docset $ds (newly created: $created)"
```

Bulk-add a directory of PDFs and assign each to one DocSet:

```bash
dgml init
ds=$(dgml docset create --name "Imported PDFs" | jq -r .id)
payload=$(dgml file add /path/to/pdfs --on-conflict skip)   # one call, one envelope
for fid in $(jq -r '.results[] | select(.file) | .file.id' <<<"$payload"); do
  dgml docset add-file "$fid" --docset "$ds"
done
echo "summary:"; jq .summary <<<"$payload"
```

Recover from a failed batch import:

```bash
dgml check                 # see what's broken
dgml check --retry-errors  # try the failed render(s) again
```
