---
name: dgml
description: Use when the user wants to manage a DGML workspace from the shell — initialize a workspace, add PDFs or Office documents (docx/xlsx/pptx, when a converter is configured) single or bulk from a directory, create or manage DocSets, assign files to DocSets, convert PDFs to DGML XML (grounded in place with dg:origin bounding boxes as part of generation), extract structured values against a schema (RNC schema generation, grounded value extraction to DGML), or run a consistency check. Triggers on phrases like "add these PDFs", "ingest these Word/Excel docs", "create a docset", "import documents into DGML", "ingest a folder of PDFs", "ground the DGML", "add bounding boxes", "extract values", "extraction schema", "generate a schema", "pull fields from these docs", "dgml workspace", "check the workspace".
---

# Using the `dgml` CLI

The `dgml` CLI manages a workspace of **Files** (PDFs copied in, hashed, page-rendered) and **DocSets** (named groupings of Files). It is JSON-default and non-interactive — built to be scripted.

Authoritative references in this repo:
- [docs/cli-reference.md](../../../docs/cli-reference.md) — full command surface
- [docs/storage-layout.md](../../../docs/storage-layout.md) — on-disk format
- [packages/dgml/src/dgml/cli.py](../../../packages/dgml/src/dgml/cli.py) — implementation

When in doubt about a flag or response shape, read those first.

## Invocation

From inside this repo, use `uv run dgml …` (the venv is managed by `uv sync`). In an environment where the `dgml` distribution is installed normally, plain `dgml …` works. Examples below use `uv run dgml`; substitute as appropriate.

## Workspace resolution

The workspace root is picked in this order:

1. `--workspace <path-or-id>` flag — a filesystem path **or** a workspace id
   from `dgml workspace list`
2. `$DGML_HOME` — also either form
3. `./dgml-workspace`, relative to cwd — the last resort, and note that **nothing
   creates it by default any more**: `dgml workspace create` with no path puts the
   workspace in the store of workspaces instead. It is what keeps a workspace made by
   an older dgml (or by `create <path>`) working, not a directory to expect.

`--workspace` and `$DGML_HOME` each take a **path or a workspace id** (3–40 chars from
lowercase letters, digits, hyphens and underscores, starting with a letter or digit — a generated `ws_…` or a chosen
`my-workspace`). Since an id can also be a directory name, they are told apart by
looking: a value the machine's **store of workspaces** holds is that workspace, an
existing directory of that name is a path, and a value that is neither fails with
`WORKSPACE_NOT_FOUND` rather than being treated as a path to create. A listed id wins
over a same-named directory — address the directory as `./name`.

The workspace's `config.toml` is **required** — it names the storage backend — and lives
either in the workspace's own directory (a workspace addressed by path) or in the store
of workspaces (one addressed by id). There is no flag for pointing at one kept elsewhere:
`--workspace-config` and `$DGML_CONFIG` are **removed** and now fail with
`INVALID_ARGUMENT`. To start a workspace from a config you authored, use
`dgml workspace create --from-config <path>`, which copies it in.

Setup — the minimum is a **single** command:

1. `dgml init [--provider <anthropic|anthropic_google|google|openai>]` — **run once per machine.** Writes the user-level `~/.config/dgml/config.toml` with a `[models]` block naming one provider **family** (`family = "anthropic_google"`), which dgml expands into its recommended four tiers at runtime; an explicit tier (`[models] advanced = "..."`) in the same or a higher config layer overrides its family default, and a family overrides tiers set in lower layers. Omit `--provider` to auto-detect from the API-key env vars that are set (`ANTHROPIC_API_KEY` / `GEMINI_API_KEY` / `OPENAI_API_KEY`, checked in that order — an OpenAI key never overrides a provider the other two resolve); pass `--force` to overwrite an existing file (backs it up first). Without a family or explicit tier there are **no** default models — an unconfigured model is a hard error, never a silent paid call.
2. `dgml workspace create [path] --organization <org>` — creates the workspace — writing its `config.toml` (the storage binding plus a machine-managed `[workspace]` identity block), records its identity in `workspace.json`, and generates a stable `workspace_id` (echoed in the payload). **Where it goes depends on whether you name a place for it**: with no `path`, no `--workspace` and no `$DGML_HOME`, the workspace is created in the machine's store of workspaces and is listed by `dgml workspace list` (`"listed": true`); give a `path` (`dgml workspace create ./ws …`) and you get a **detached** workspace in that directory, addressed by path and not listed. Prefer the listed form for new work — `--workspace <id>` then opens it from any directory. It does **not** touch the user config; if the config is missing it still creates the workspace and warns on stderr to run `dgml init`. Safe to re-run — an existing `[storage.<name>]` is never overwritten and the recorded id, name and `created_at` are reused. `--organization` is **required for a new workspace** and is embedded in its docset namespace URIs (`http://dgml.io/<org>/<DocSetSlug>`); it becomes **optional** once the config records one (passing a different value re-organizes the workspace and warns on stderr). `--name` is an optional human-readable label. `--id <workspace_id>` sets the stable handle instead of generating one (3 to 40 characters using only lowercase letters, digits, hyphens and underscores, starting with a letter or digit, e.g. `--id my-workspace`) — use it when the id is decided elsewhere or a workspace is being re-created deterministically; an id the store already holds fails with `CONFLICT` (if it *is* the workspace you mean, re-run addressed to it: `dgml --workspace <id> workspace create …`), an `--id` matching the workspace's existing id is a no-op, and one that differs from it fails with `INVALID_ARGUMENT` (`create` never re-identifies a workspace). Use `--storage <name>` to materialize a named service defined as `[storage.<name>]` in the user config into this workspace's own config (omit for the bundled local-disk default); `--from-config <path>` starts from a config you authored, copied in verbatim (a template — the source is not tracked, and later edits to it do nothing). A seed only initializes a workspace with no config; re-running with the same seed is a no-op, and one that differs from the existing config fails with `INVALID_ARGUMENT`. A `create` that fails (bad `provider =`, missing `--organization`, …) leaves no listed row behind, so fix the cause and retry the same command. The two **compose**: `--from-config` supplies the config, `--storage` says which `[storage.<name>]` table in it to bind to — a config declaring `[storage.acme]` needs `--storage acme`, or create fails with `INVALID_ARGUMENT` rather than silently using local disk.

**Per-workspace config overrides need a config that is a file.** `workspace_config_path` (from `workspace create` or `dgml status`) is the path to append a section like `[ocr]` or `[generation]` to — and it is `null` when the store of workspaces does not keep configs as files (the Mongo backend does not; `config_location` names where it is instead). In that case put the section in the user config, which every workspace layers over, or supply it at create time with `--from-config`. Recipes below guard on this rather than appending blindly: `jq -r` renders a JSON null as the string `null`, so an unguarded `cat >> "$cfg"` silently writes a file called `null` and the setting never takes effect.

**A workspace's `config.toml` is required and must travel with it** — it is the only record of which storage backend holds the data. A workspace whose config is missing fails with `WORKSPACE_NOT_INITIALIZED` — having a config is what being a workspace means; do not delete it, and copy it along when moving a *detached* workspace's directory.

A workspace id is not visible in the filesystem the way a path is, so **in a new shell recover it with `dgml workspace list`** rather than guessing (unless you set it yourself with `workspace create --id`, which is the reason to). The recipes below pass `--workspace "$wid"` on every command, which is what works when each command runs in its own shell (as agents usually run them); at an interactive prompt `export DGML_HOME=<id>` once is equivalent and shorter. dgml never sets that variable for you.

Managing multiple workspaces: `dgml workspace list` prints every workspace the store of workspaces holds (`{workspace_id, name, organization, storage_service, root, created_at}`), and any `workspace_id` opens it from anywhere — e.g. `id=$(dgml workspace create --organization Acme | jq -r .workspace_id)` then `dgml --workspace "$id" file list`. Every field is derived from each workspace's own config, so a row cannot disagree with the workspace it describes. A **detached** workspace is not in the store of workspaces and so not listed; `dgml workspace import <path>` adds one, and `dgml workspace import` with no arguments sweeps every workspace an older dgml left in `~/.config/dgml/workspaces.json` (data never moves — the existing directory is recorded as `workspace_path`, which does not re-seal the workspace). A workspace whose `config.toml` is missing gets one reconstructed: from the legacy row's `storage` snapshot when it has one, else local disk is assumed and reported (`assumed_local_storage`). A directory with no workspace identity, or a hand-edited malformed `workspace_id`, is refused with the fix named — the legacy index is never deleted, so nothing is lost. (`dgml workspace register` has been removed.)

Sharing one list across machines: set `[workspaces]` in the user config to `dgml_storage_mongo:MongoWorkspacesStore` with `mongo_database`, and two machines pointed at that database open the same workspaces by id with no config file passed between them. The default is one folder per workspace under `~/dgml-workspaces/` (or `$DGML_WORKSPACES`).

Changing a workspace's storage: edit `[storage]` in its `config.toml`, then run `dgml workspace reseal [path]` to accept the change (`--check` reports drift and exits 1 without writing). Until you do, commands fail with `STORAGE_BACKEND_MISMATCH` — the guard against silently opening a different backend than the one holding your data. Resealing records the new configuration; it does **not** move data.

Configure once per machine: every workspace inherits `~/.config/dgml/config.toml`. Models are set via `[models]` — a `family` and/or explicit tiers (`light`/`standard`/`advanced`/`expert`); per-task sections override a tier. A workspace can override per key via its own `<workspace>/config.toml`, and env vars (`DGML_MODELS__ADVANCED=…`) override on top. **Exception: `[storage]` does not merge** — a service the workspace defines is used whole. Any command other than `init` / `workspace create` on an uninitialized workspace fails with `WORKSPACE_NOT_INITIALIZED`.

## Output contract — parse it with `jq`

- stdout: JSON success payload
- stderr: JSON error envelope `{ "error": { "code": "...", "message": "..." } }`
- exit codes: `0` success, `1` error, `2` `check` ran but found issues

Capture IDs from JSON with `jq`, never by string-munging text output:

```bash
ds=$(uv run dgml docset create --name "Q2 contracts" | jq -r .id)
fid=$(uv run dgml file add /tmp/contract.pdf | jq -r .file.id)
```

Use `--format text` only when a human asked for readable output directly; do not parse it.

## Common workflows

### Add a single PDF and assign it to a DocSet

```bash
# Once: create the workspace and keep its id — that is the handle for every command
# below. `create` prints it, and `dgml workspace list` shows it again in a new shell.
wid=$(uv run dgml workspace create --organization Acme | jq -r .workspace_id)

ds=$(uv run dgml docset create --workspace "$wid" --name "Q2 contracts" | jq -r .id)
fid=$(uv run dgml file add --workspace "$wid" /path/to/contract.pdf --on-conflict skip | jq -r .file.id)
uv run dgml docset add-file --workspace "$wid" "$fid" --docset "$ds"
```

### One-shot: add a PDF and let an LLM pick (or create) its DocSet

When the user has the `classification` section configured in
`<workspace>/config.toml`, `--auto-classify` replaces the three-step
add → choose-docset → assign dance with a single call. The CLI runs a vision LLM against the
file's rendered page images, then either calls `docset add-file` against
the best-fitting existing DocSet or creates a new DocSet and assigns
the file to it. Prefer this when bulk-importing heterogeneous documents
where the right DocSet isn't known upfront.

DocSets are **document-type-specific**, not topical buckets. The
classifier's rubric is schema-shareability: a new file is grouped with
an existing DocSet only when the same extraction schema would fit
both. So a property-tax bill and a tax-abatement (PILOT) agreement
both concern property taxes, but yield different DocSets — and that's
correct. Each new DocSet carries a list of `key_questions` (proposed
by the LLM at creation time, persisted in `docset.json`) describing
what the first pages of that document type can answer; future
classifications match against those questions, not against
topical similarity.

```bash
wid=$(uv run dgml workspace create --organization Acme | jq -r .workspace_id)
payload=$(uv run dgml file add --workspace "$wid" /path/to/doc.pdf --auto-classify)
ds=$(jq -r .classification.docset_id <<<"$payload")
qs=$(jq -r '.classification.docset_key_questions | join(" | ")' <<<"$payload")
err=$(jq -r '.classification.error // empty' <<<"$payload")
if [ -n "$err" ]; then
  echo "auto-classify failed: $err" >&2   # file is still added; just not assigned
else
  echo "assigned to $ds — questions: $qs"
fi
```

When seeding a workspace with hand-curated DocSets that will then
absorb files via `--auto-classify`, pass `--key-question` to anchor
the type:

```bash
uv run dgml docset create --name "Lease Abstract" \
  --description "One-page summary of commercial lease terms" \
  --key-question "Who is the tenant?" \
  --key-question "What is the lease term?" \
  --key-question "What is the monthly base rent?"
```

For that curated case, pass `--auto-classify existing` so the run can
only *route into* those DocSets, never invent more. Without it, one
document that matches nothing anchors a brand-new one-file DocSet that
someone has to notice and clean up; with it, that document is left
unassigned (`decision: "none"`, `docset_name: null`):

```bash
payload=$(uv run dgml file add --workspace "$wid" /path/to/docs \
            --recursive --on-conflict skip --auto-classify existing)
jq -r '.results[] | "\(.classification.docset_name)\t\(.path)"' <<<"$payload"
```

Files with `decision: "none"` are added but sit in no DocSet and are not
extracted. `.summary.unassigned` counts them (plus any file whose
classification soft-failed); list them, with the LLM's reason, via
`jq -r '.results[] | select(.classification.decision == "none") | "\(.path)\t\(.classification.decline_reason)"'`
and route them yourself (or run `dgml cluster` over them). Re-running the
same command with `--on-conflict skip` does **not** retry them — existing
files skip classification — so assign them with `docset add-file`.

For a large ingest nobody is waiting on, add `--batch`: every file is
added first, then the classifications go through the provider's batch API
at about half price, and the auto-extraction of files landing in a DocSet
with a schema is batched too. With `--auto-classify existing` (or
`existing-forced`) all files classify in ONE wave. In the default mode they
classify in order, ONE WAVE PER FILE (each file must be offered the DocSets
created for the files before it), so a directory of N files takes N round
trips of minutes to hours each — prefer `existing` for a big curated
ingest. `--batch` works only on a directory with `--auto-classify` and only
for models with a batch backend (`anthropic/…`, `gemini/…`, `openai/…`);
otherwise it fails before adding anything (`INVALID_ARGUMENT` /
`BATCH_UNAVAILABLE`). The entries are the same as without it, plus a
top-level `batch` block.

```bash
uv run dgml file add --workspace "$wid" /path/to/docs \
  --recursive --on-conflict skip --auto-classify existing --batch | jq .batch
```

⚠️ `--auto-classify` takes an *optional* MODE, so the parser eats the
next token. Always put PATH **before** the flag (as above), or name the
mode explicitly (`--auto-classify existing /path/doc.pdf`).
`dgml file add --auto-classify /path/doc.pdf` exits 2 with
`invalid choice: '/path/doc.pdf'`.

Key contract points:
- `--auto-classify` (bare) == `--auto-classify existing-or-new`: assign
  if something fits, else create. `--auto-classify existing` never
  creates: assign if something fits, else leave the file unassigned with
  `decision: "none"` (no auto-extraction). Fit is judged on each DocSet's
  description (or name, if it has none); key questions only break ties.
  `--auto-classify existing-forced` is the old `existing`: it always
  assigns to the closest DocSet — use it only when every file is known to
  belong in one. With a single DocSet, `existing` still makes one LLM call
  per file (it may decline); `existing-forced` makes none.
- In `existing` / `existing-forced` mode against a workspace with **no** DocSets, the command
  is a **hard** error (exit 1, `NO_EXISTING_DOCSETS`) and makes no LLM
  call — there is nothing it could assign to. Seed the DocSets first.
- A missing or invalid `classification` config is a **hard** error
  (exit 1, `CLASSIFICATION_CONFIG_MISSING` / `_INVALID`): config is a
  precondition, so the command aborts rather than recording the same
  error on every file. For a bulk directory add it's checked once up
  front, before any file is added.
- Once a valid config is in hand, failures of the classification *call*
  itself (LLM/network/auth error) are **soft**: the file is still added
  and the failure lands in `classification.error` with exit 0.
- On `--on-conflict skip` of a duplicate, classification is **skipped**
  (`classification.performed: false`), making bulk loops idempotent
  without burning extra LLM calls.
- Config schema and the full payload shape are in
  [docs/cli-reference.md](../../../docs/cli-reference.md) under
  "Auto-classification".

### Bulk: add every PDF in a directory to one DocSet

The canonical pattern. Pass the **directory** to `file add` and it ingests
every `*.pdf` (case-insensitive) under it in a single run — one subprocess,
one config load — and returns a single envelope with a `summary` count block
and a per-item `results` array (each entry carries a `status`: `added` /
`skipped` / `soft_failed` / `hard_failed`). `--on-conflict skip` makes re-runs
safe (returns the existing record on a hash- or path-collision); `docset
add-file` is also idempotent. `--recursive` walks subdirectories (default: top
level only). Hidden files and directories (`.…`, e.g. macOS `._` files) and
Office lock files (`~$…`) are never gathered.

```bash
DIR=/path/to/pdfs
wid=$(uv run dgml workspace create --organization Acme | jq -r .workspace_id)

ds=$(uv run dgml docset create --workspace "$wid" --name "Imported PDFs" | jq -r .id)

# One call adds every PDF under $DIR. --on-conflict skip → safe to re-run.
payload=$(uv run dgml file add --workspace "$wid" "$DIR" --on-conflict skip)

# The command exits 0 even when individual files soft- or hard-fail. Surface
# those from the payload so they aren't buried (don't just trust the exit code).
jq -r '.results[]
  | select(.status == "soft_failed" or .status == "hard_failed")
  | "  [\(.status)] \(.path) " +
      (.error.message // .text_extraction_error // .page_render_error // .page_count_error)' \
  <<<"$payload"

# Assign every successfully-added file (entries with a `.file` record) to the DocSet.
for fid in $(jq -r '.results[] | select(.file) | .file.id' <<<"$payload"); do
  uv run dgml docset add-file --workspace "$wid" "$fid" --docset "$ds"
done

uv run dgml check --workspace "$wid"   # authoritative health signal afterward
```

The `summary` block (`{total, added, skipped, soft_failed, hard_failed}`,
summing to `total`) is the quick health read; report it to the user.

Variants:
- **Add to an existing DocSet:** skip the `docset create` step; pass its known ID as `$ds`. Find it with `uv run dgml docset list | jq -r '.docsets[] | select(.name=="…") | .id'`.
- **User-supplied DocSet id:** create it with `uv run dgml docset create --name "…" --id "$ds"` and skip the `jq -r .id` capture. Same grammar as `file add --id` (lowercase only).
- **Auto-route heterogeneous PDFs into DocSets**: drop the `docset create` step and the `docset add-file` loop; pass `--auto-classify` to `file add` instead. Each file lands in the best-fitting existing DocSet, or in a new one the LLM proposes — and DocSets created mid-run are visible to later files in the same batch, so similar PDFs cluster. Requires `classification` config in `<workspace>/config.toml`; see the one-shot example above. Read each file's `.results[].classification` block for the outcome. Use `--auto-classify existing` instead when the workspace's DocSets are curated and the run must not create more — a file that fits none of them is left unassigned with `decision: "none"` for you to route.
- **Recurse into subdirectories:** add `--recursive`.
- **Hidden errors:** a PDF that fails to parse, render, or extract digital text still produces an entry — `soft_failed` (the `page_*`/`text_extraction_error` fields are set on its `file` entry) or `hard_failed` (the entry has an `error` object and no `file`). `dgml check` afterward is the authoritative whole-workspace health signal.

**Fallback — one `file add` per PDF.** Only if you're on a build of `dgml`
without the directory form of `file add` (it predates this feature), drop
back to the shell loop. `-print0` / `read -d ''` handles odd filenames;
`-maxdepth 1` makes it non-recursive.

```bash
find "$DIR" -type f -iname '*.pdf' -print0 |
  while IFS= read -r -d '' pdf; do
    payload=$(uv run dgml file add "$pdf" --on-conflict skip)
    fid=$(jq -r .file.id <<<"$payload")
    for field in page_render_error page_count_error text_extraction_error; do
      msg=$(jq -r ".$field // empty" <<<"$payload")
      [ -n "$msg" ] && echo "  [$(basename "$pdf")] $field: $msg"
    done
    uv run dgml docset add-file "$fid" --docset "$ds"
  done
```

### Office documents (docx/xlsx/pptx)

`file add` accepts not just `.pdf` but convertible sources — `.docx`/`.doc`/`.xlsx`/`.xls`/`.pptx`/`.ppt` — **when a converter is configured** for that format family in `<workspace>/config.toml`. The source is converted to PDF at add time, then ingested exactly like a PDF (same `page_images/`, `page_text/`, generation). With no converter configured for a non-PDF format, the add fails with `UNSUPPORTED_FILE_TYPE` — there is no default. Ready-made converters ship in the `translators-pdf` package (LibreOffice, Aspose.Words, an xlsx island-renderer, a generic command runner); or point a family at your own class. Minimal config:

```toml
# <workspace>/config.toml
[conversion.docx]
provider = "translators_pdf.libreoffice:LibreOfficeConverter"
[conversion.xlsx]
provider = "translators_pdf.xlsx:XlsxIslandsConverter"
```

Install the providers you reference: `pip install translators-pdf` (LibreOffice needs `soffice` on PATH; `pip install translators-pdf[xlsx]` for the xlsx renderer). For `pptx`, use the LibreOffice converter: `[conversion.pptx]` with `provider = "translators_pdf.libreoffice:LibreOfficeConverter"`. A convertible source that can't be converted (missing binary/SDK) is a *soft* fail — the File record is created with `conversion_error` set, like `page_render_error`. See [conversion.md](../../../docs/conversion.md).

### Text extraction

`file add` extracts digital text at ingest time (default `--text-mode digital`, via `pdfminer.six`) and writes one compact JSON per page to `<workspace>/files/<file_id>/page_text/page_N.json`. Word locations are integer `[left, top, right, bottom]` pixel boxes that align with the matching `page_images/page_N.{png,jpg}`.

A PDF with no extractable digital text (e.g. a scan) still gets a File record — the failure is *soft*. The response payload has `text_extraction_error` set, a permanent error is recorded, and `dgml check` reports `text_extraction_failed_permanent` until `--retry-errors` clears it. Always look at `text_extraction_error` after `file add`, the same way you look at `page_render_error`.

`--text-mode ocr` runs the provider configured in `<workspace>/config.toml`. `ocr.provider` takes a bundled short name — `azure` (Azure Document Intelligence), `aws` (AWS Textract), `macos` (on-device Apple Vision, the zero-config default on macOS) — or a dotted `"module.path:ClassName"` naming a custom `OcrProvider` subclass, with that provider's options in the same table. The cloud providers require the corresponding extra installed: `pip install dgml[azure]` or `pip install dgml[aws]`. Without a config (off macOS) the command fails with `OCR_CONFIG_MISSING` before any record is created; an unresolvable provider fails with `OCR_CONFIG_INVALID`, also before any record is created. See [storage-layout.md](../../../docs/storage-layout.md) for the config schema and [ocr-providers.md](../../../docs/ocr-providers.md) for the provider contract. Secrets live in env vars, never in `config.toml`.

`--text-mode hybrid` runs digital extraction and OCR per page, then merges them by grouping words that cover the same region into overlap clusters (boxes overlap on IoU > 0.5 *or* one box mostly contained in the other, so split/merge tokenization resolves as a unit). Each cluster is resolved as a whole: OCR-only clusters are kept; digital-only clusters are assumed invisible to the human eye (hidden form layers, white-on-white, off-page text) and **dropped**; mixed clusters compare the two sides' concatenated text by dash-normalized Levenshtein distance — if they agree (distance ≤ 2) **digital wins** (its characters come straight from the PDF font, which is more reliable than OCR even when OCR's tokenization is finer); if they disagree OCR wins as the authority on what's visible. A page whose digital text is mostly unresolved glyphs (pdfminer `(cid:N)` sentinels) falls back to OCR entirely. Default is silent — add the global `--verbose` flag (`uv run dgml --verbose file add … --text-mode hybrid`) to surface per-page warnings and the merge summary on stderr. Needs the same `ocr` workspace config as `--text-mode ocr` (validated up front — missing config returns `OCR_CONFIG_MISSING` before any record is created). Use it when neither pure digital nor pure OCR is good enough on its own (e.g. PDFs with embedded text plus scanned form fields). Optionally, an LLM can make the per-cluster merge decision instead of the Levenshtein heuristic — set `enabled = true` in the `text_extraction` section of `config.toml` (e.g. a local Ollama model); see [storage-layout.md](../../../docs/storage-layout.md). It's opt-in (the section ships with `enabled = false`), and any LLM failure falls back to the heuristic per page.

### OCR setup recipe

```bash
# The workspace to configure — the id `workspace create` printed, or one from
# `dgml workspace list`. (A workspace addressed by path works too: pass that path to
# --workspace instead.)
wid=ws_...

# One-time per workspace: write the provider config. `status` reports where that config
# is — do not construct the path, since for a workspace addressed by id it lives in the
# store of workspaces rather than under the workspace root.
cfg=$(uv run dgml status --workspace "$wid" | jq -r .workspace_config_path)
if [ "$cfg" = "null" ]; then
  # This workspace's config is not a file — its store of workspaces keeps it elsewhere
  # (`config_location` says where). There is no per-workspace file to append to, so put
  # the section in the user config instead (these sections layer over it), or supply it
  # at create time with `--from-config`.
  echo "config is not a file; set the section in ~/.config/dgml/config.toml" >&2
  exit 1
fi
cat >> "$cfg" <<'EOF'

[ocr]
provider = "azure"
endpoint = "https://my-resource.cognitiveservices.azure.com/"
api_key_env = "AZURE_DOCINTEL_KEY"
EOF

# Once per shell session: export the secret.
export AZURE_DOCINTEL_KEY="..."

# Add files using OCR.
uv run dgml file add --workspace "$wid" /path/to/scan.pdf --text-mode ocr
```

### Inspect state

```bash
uv run dgml status                       # workspace + counts
uv run dgml docset list                  # all docsets
uv run dgml docset show <docset_id>      # one docset
uv run dgml docset list-files <docset_id>
uv run dgml file list
uv run dgml file show <file_id>
```

### Convert a DocSet's PDFs into DGML XML

`dgml docset generate <docset_id>` runs the typed-block PDF→DGML
pipeline over every file in the docset: each window is transcribed into a
flat list of typed JSON blocks (`generation.model`), then ONE batch-wide
semantic-labeling call assigns concept tags across all of the docset's
documents at once (`generation.label_model`), and the result is rendered
deterministically into namespaced `dg:chunk` XML. The labeling vocabulary
(the "roster") is planned automatically from the documents, or pinned up
front with `--schema-path`, which uses that vocabulary and no other (see below). Unseeded runs are staged: the largest
documents label first (a pilot) and their observed evidence — verbatim
examples, kinds, hierarchy — confirms the vocabulary the rest of the batch
labels against. There is no separate transform pass. The pipeline is part of
the base `dgml` install and reuses the workspace's pre-rendered `page_images/`.

**Choose the models — config by default, overridable per run.** By default
`generate` reads its models solely from the `generation` section of
`<workspace>/config.toml`, so each is one explicit, visible choice per
workspace. Both are **required**: `model` (per-page transcription) and
`label_model` (the single batch-wide labeling call — a stronger model here is
cheap). Without a `generation` section, an un-overridden `generate` fails with
`GENERATION_CONFIG_MISSING`. See the `generation` config in
[storage-layout.md](../../../docs/storage-layout.md).

To run against an explicit model config **without editing `config.json`** (e.g.
a cheap smoke-test run, or an A/B), use the override flags — they mirror `dgml
cluster --config`. Precedence: `--model`/`--label-model` >
`--generation-config` > the workspace config. A flag's or profile's model takes
the `[models]` provider key for its provider (e.g. `anthropic_api_key_env`), else
LiteLLM's per-provider env var (e.g. `ANTHROPIC_API_KEY`); no other configured key
or `api_base` carries over. For a different key or a custom endpoint, put the model
and its credentials together in the `--generation-config` file or `[generation]`.

```bash
# Bundled profile (fast | balanced | quality) — replaces the generation
# section for this run; works even with no generation config present:
uv run dgml docset generate "$ds" --generation-config fast

# Or a checked-in standalone config file (same shape as the generation section):
uv run dgml docset generate "$ds" --generation-config ./configs/gen-quality.json

# Or override just one model string on top of the config:
uv run dgml docset generate "$ds" --label-model anthropic/claude-opus-4-8
```

Whatever the source, the run records the effective models in its JSON output's
`models` block (`{model, label_model, source}`) — so the choice stays visible,
never silent. `source` is `config`, `profile:<name>`, `file`, `override`, or a
combination (`profile:fast+override`).

Grounding runs in place as part of `generate`, adding `dg:origin` boxes and —
when observable in the source — `dg:style` (inline CSS for bold/italic/size/
color/uppercase). For `--text-mode digital`/`hybrid` the style facts come
deterministically from the PDF glyphs (free, no LLM). For `--text-mode ocr`
there are no font facts, so `dg:style` is empty unless the workspace opts
into the image-based path by setting `enabled = true` in the `style` section of
`config.toml` (`dgml init` writes `[style] enabled = false`; `model` is optional
and defaults to the `light` tier), which has that model read the page images to infer the same styles
**plus `text-align`** (off by default; honored only for OCR files). See
[storage-layout.md](../../../docs/storage-layout.md).

**Bulk-import a folder of PDFs then convert them.** The typical workflow
when the user has a directory of PDFs they want as DGML — set the model once
in config, add all files to one docset, then generate (no per-run flags):

```bash
DIR=/path/to/pdfs
created=$(uv run dgml workspace create --organization Acme)
wid=$(jq -r .workspace_id <<<"$created")

# To override the models for THIS workspace only, append to its own config.toml
# (it deep-merges over the user config). Take the path from the payload rather than
# constructing it: for a workspace addressed by id the config lives in the store, not
# under the workspace root — and `workspace_config_path` is null when the store keeps
# configs somewhere other than a file (`dgml status --workspace "$wid"` reports it too,
# for a workspace you did not just create).
cfg=$(jq -r .workspace_config_path <<<"$created")
if [ "$cfg" = "null" ]; then
  # This workspace's config is not a file — its store of workspaces keeps it elsewhere
  # (`config_location` says where). There is no per-workspace file to append to, so put
  # the section in the user config instead (these sections layer over it), or supply it
  # at create time with `--from-config`.
  echo "config is not a file; set the section in ~/.config/dgml/config.toml" >&2
  exit 1
fi
cat >> "$cfg" <<'EOF'

[generation]
model = "anthropic/claude-haiku-5-5"
label_model = "anthropic/claude-sonnet-5"
api_key_env = "ANTHROPIC_API_KEY"
EOF

ds=$(uv run dgml docset create --workspace "$wid" --name "Imported PDFs" | jq -r .id)

payload=$(uv run dgml file add --workspace "$wid" "$DIR" --on-conflict skip)
for fid in $(jq -r '.results[] | select(.file) | .file.id' <<<"$payload"); do
  uv run dgml docset add-file --workspace "$wid" "$fid" --docset "$ds"
done

# Models come from config.toml by default; override per run with
# --generation-config / --model / --label-model (see "Choose the models" above).
uv run dgml docset generate --workspace "$wid" "$ds"
```

**Pin the vocabulary (`--schema-path`) — all or nothing.** Labeling is
non-deterministic run-to-run; supplying a schema locks the concept vocabulary.
The planning pass is skipped and the generated DGML uses those tag names **and
no others**. Content whose role has no matching tag is not dropped — it renders
as `dg:chunk` with its text, structure, and `dg:origin` intact.

Two modes, for two situations. `--schema-path X` alone is **strict** — your tag
names and no others, for when the schema is the specification. Adding
`--extend-schema` makes it a **foundation**: your names are reused wherever one
fits, and a recurring role your schema doesn't cover may be coined, with every
coinage reported per file under `added_concepts` so you can fold it into the
next revision. Strict reports the mirror image as `unmatched_concepts` — what it
had to refuse. The mode is per-run; the schema is remembered, the flag is not.

How much output stays under the user's tags depends on **how much of the
document the schema covers**, not on tag count — the same schema can carry most
of a short regular document and a quarter of a long dense one. On rich
documents extend adds far more than it reuses and `added_concepts` gets long:
that is the mode working (real recurring roles the schema doesn't name), but
the output is then mostly not the user's vocabulary. To keep it dominant on a
dense corpus, grow the schema or use strict.

Use extend as a **step in a loop, not a standing setting**: the tags it coins
are unstable run-to-run, so run it, review `added_concepts`, fold what you want
into the schema, then run strict for output you intend to keep. Neither mode
improves extraction accuracy over a no-schema run — what a supplied schema buys
is vocabulary control.

Four input forms, detected by content:

- **a plain tag list** — one name per line, `#` comments and blanks ignored;
- **`{name: one-line description}` JSON** — recommended; the description is what
  the model matches content against;
- **`schema.json`** (Schema v1: a `tags` map of name → `{role, kind, examples,
  parent_role}`) — what `generate` exports;
- **`full-schema.rnc`** — the same, as commented RELAX NG Compact; the
  human-friendly editing surface, and it reverses losslessly.

Write `role` descriptions; skip `examples`. Testing found no benefit, and a
way they hurt: tags carrying examples get used less while tags without them
absorb that content — the example reads as a fence rather than a hint.

Tag names are taken **verbatim** — `Notes`, `Details` and `Line Items` all
survive; only XML-illegal characters become underscores (`Line Items` →
`Line_Items`, reported under `--verbose`). Matching ignores case and separators
(`customer_name` → `CustomerName`) but **not** word differences:
`NameOfCustomer` is rejected, not mapped. Each converted file's `results` entry
gains `unmatched_concepts` `{count, distinct, examples}` listing what was
refused — read it; it is the fastest way to find gaps in the schema. Note that
`ColumnHeader`, which the renderer emits for a table's printed column-title row,
is subject to the same rule: declare it if you want those cells tagged.

A supplied schema is stored at `docsets/<id>/authored-schema.json`, which the
derived `schema.json` never overwrites — so later runs re-seed from what you
wrote, not from `yours + everything coined`.

```bash
# Hand-written vocabulary — the recommended shape. ~30 tags with one-line
# roles beat both a bare name list and names-plus-example-values.
cat > /tmp/po-tags.json <<'JSON'
{ "CustomerName": "Legal name of the customer placing the order",
  "PurchaseOrderNumber": "Identifier the customer assigned to this order",
  "OrderDate": "Date the order was placed",
  "PaymentTerms": "Terms governing when payment is due" }
JSON
uv run dgml docset generate --workspace "$wid" "$ds" --schema-path /tmp/po-tags.json

# Or: generate once, curate the export, feed it back. --schema-path needs a
# local file, so take the workspace root from `status` rather than assuming one —
# this step is local-store only: on a remote blob backend the export has no path.
uv run dgml docset generate --workspace "$wid" "$ds"
root=$(uv run dgml status --workspace "$wid" | jq -r .workspace)
uv run dgml docset generate --workspace "$wid" "$ds" \
  --schema-path "$root/docsets/$ds/full-schema.rnc"
```

Output always goes to the docset directory in the workspace — there is
no output-directory flag. Each file's DGML lands at
`<workspace>/docsets/<docset-id>/files/<file-id>/<stem>.dgml.xml` (the
per-(docset, file) directory). This deterministic placement is what file
attestation keys on. Read the per-file output path from each `results[].output`
in the JSON payload rather than reconstructing it.

**`--debug` keeps debug artifacts and logs LLM usage.** A generate run always
writes the small functional `cache/` files the next run reloads
(`*_blocks.json`, `label_*_cNN_raw.json`, `concept_roster.json`). By default it
skips the debug-only cache artifacts (raw LLM responses,
`*.concept.xml`/`*.semantic.xml` renders, prompt listings) and
`coverage_report.json`, so the workspace stays clean — and it writes **no**
`usage.jsonl` cost/token rows. Pass the global `--debug` flag
(`uv run dgml --debug docset generate "$ds"`) to retain those artifacts and to
record per-operation cost telemetry to `<workspace>/usage.jsonl` (this gating
applies to every LLM command — classify, cluster, generate, extraction
extract). `--debug` also writes a value extraction's per-file
`extraction_stats.json` (phase timings, cost, match counts) from `docset
add-file`, auto-classifying `file add`, `cluster`, and `extraction extract`.
Coverage summaries still print on stderr under `--verbose` regardless.

**`--time-limit` bounds a whole command.** When the command runs under an outer
limit (a container function, a CI step, your own tool timeout), pass a global
`--time-limit` a little below it — `uv run dgml --time-limit 13m extraction
extract "$ds" --all` under a 15-minute limit. Every model call then gets only
the time left, and once it runs out the command stops with
`TIME_LIMIT_EXCEEDED` (exit 1) rather than being killed mid-request with the
provider still billing. Files finished before it keep what they wrote
(`cluster --skip-existing` picks up from there), and a `--batch` job stopped
this way resumes with `dgml batch resume`.

**Parallelism.** `--max-parallel-calls` transcribes that many documents
concurrently (windows *within* a document stay serial, since each window
sees the previous window's tail). The calls are network-bound, so threads
overlap the latency. Raise it on high-RPM paid tiers; set `1` to serialize
if you hit 429s.

**Batch mode (half price, slow).** For offline or bulk runs where nobody is
waiting on the result, add `--batch`. It sends transcription, roster
planning, concept descriptions, OCR image style (when `[style]` is enabled)
and the semantic-link pass through the provider's batch API at half the token
price; results can take up to 24 hours per wave, and a long document needs
one wave per window. Labeling batches too: under a closed `--schema-path`
vocabulary every document at once; under an open or `--extend-schema`
vocabulary one document at a time, in the synchronous order, because each
document is labeled against the tags the documents before it coined. That
costs about one queue round trip per document, so pair a bulk open-vocabulary
run with `--no-wait` (below). The output is the same as a synchronous run.
Add `--no-batch-label` (or `batch_label = false` under `[generation]`) to
label with ordinary synchronous calls when latency matters more than the
labeling half of the bill; the payload's `batch.stages.label.mode` says which
ran (`all-at-once`, `per-document` or `sync`). Only `anthropic/`, `gemini/`
and `openai/` models have a batch backend; any other model, and an OpenAI
model litellm serves through the Responses API (`gpt-5-pro`, `o3-pro`,
`codex`; gpt-5.4+ for schema generation and extraction; gpt-5.6+ for
classification too), fails fast with
`BATCH_UNAVAILABLE`, naming the stage, before spending anything. The
payload's `batch.stages` block reports what each stage did,
including `cost_usd`, `standard_cost_usd` and `saved_usd`, so you can report
the saving without `--debug`.

```bash
uv run dgml docset generate "$ds" --batch --schema-path ./po-tags.json | jq .batch
```

Never use `--batch` on an interactive request: use it for nightly or bulk
ingestion.

**Don't hold a process open for a day: use job mode.** Add `--no-wait` to any
`--batch` command (`docset generate`, `docset run`, `extraction extract`,
`extraction generate-schema`, `file add <dir>`): it submits the wave and exits 0 with a
`batch_job` payload. Check with `dgml batch status <job_id>` (read-only) and
run `dgml batch resume <job_id>` only when it says `ready`; each resume
replays what came back at no cost, collects open batches (never resubmits)
and pauses on the next wave, until the command's normal payload comes back.
A blocking `--batch` run that crashed is resumable the same way (`dgml batch
list` shows its job). Stop resuming once status is `completed`.

```bash
job=$(uv run dgml docset generate "$ds" --batch --no-wait | jq -r .batch_job.job_id)
uv run dgml batch status "$job" | jq -r .status   # pending | ready | completed | failed
uv run dgml batch resume "$job"                   # when ready
uv run dgml batch prune                           # drop finished jobs
```

`BATCH_JOB_BUSY` means another process holds the job (after a crash,
`dgml batch unlock <job_id>` once `batch status` shows `lease.stale: true`).
`BATCH_JOB_NONDETERMINISTIC` means the inputs changed under an open batch:
`dgml batch cancel <job_id>` then resume.

**Bound the wait with `--batch-deadline`.** A wave usually ends within an
hour but can take many hours. When the user needs results by a certain time,
add `--batch-deadline <duration>` (`90m`, `6h`, `1d`, at most `30d`; with
`--batch`, on any batch command). Once it passes, open batches are canceled, results already
produced are kept at batch price, and the rest of the run finishes
synchronously at standard price, so the saving shrinks but the run ends. The
deadline belongs to the job: set it on the first run; every `batch resume`
honors it (a resume after it finishes the job instead of pausing), and passing
a different duration on a resume is `BATCH_JOB_INVALID`. The payload's
`.batch.deadline` reports `at`, `expired`, `canceled_batches`,
`collected_after_cancel`, `sync_after_deadline` and `possibly_double_billed`;
`dgml batch status` shows `deadline: {at, expired}`, and so does a paused
run's `batch_job` block. Canceling can take minutes: the run waits a
per-provider time for each cancel to settle (Anthropic 450 s, Gemini 60 s,
OpenAI 660 s; a `--no-wait` run checks once and does not wait). A batch still
canceling after that wait has its requests run synchronously; a provider that
keeps processing while canceling (OpenAI does) may bill those twice.
`possibly_double_billed` counts them and a WARNING names the batch. The job
keeps such a batch as `settling`; once it ends, the next resume, `batch
cancel` or `batch prune` records its real extra cost in `late_billed` /
`late_billed_usd` (real spend is `cost_usd + late_billed_usd`), and `batch
prune` keeps the job until then (listed in `settling`). While one is settling,
`.batch.deadline.job_id` names that job, and `batch delete` refuses it without
`--force` (the late cost would be lost).

```bash
job=$(uv run dgml docset generate "$ds" --batch --no-wait --batch-deadline 6h | jq -r .batch_job.job_id)
```

**A whole docset, overnight, in one command.** `dgml docset run` chains the
extraction schema (only when the docset has none, from `--schema-from`
samples), `docset generate`, and `extraction extract --all`, each exactly as
the standalone command runs, with the step payloads nested under `.steps`.
Under `--batch --no-wait` the entire pipeline is **one** job: each
`batch resume` continues whichever step is waiting (or pauses again if its
batch is still running), finished steps replay free, and `batch status`
reports `.step` (`schema`, `generate`, `extract`, or `completed`). Pass-through
options (`--window-size`, `--thinking`, `--model`, …) are checked for every
step before the first one runs, so a bad value fails at once with
`INVALID_ARGUMENT` instead of after the schema step has paid. `--no-batch-label`
passes through to `docset generate`, and `--batch-deadline` is one deadline for
the whole run, not one per step. Prefer it to
chaining the three commands yourself for an unattended run: one job id to
track, one cron entry.

```bash
job=$(uv run dgml docset run "$ds" --schema-from "$sample_fid" --batch --no-wait \
  | jq -r .batch_job.job_id)
# cron every 15-30 min (one resume at a time per job); remove the entry once
# status is `completed` — resuming a completed job fails with BATCH_JOB_INVALID:
[ "$(uv run dgml batch status "$job" | jq -r .status)" = ready ] || exit 0
out=$(uv run dgml batch resume "$job")
echo "$out" | jq -e .batch_job >/dev/null \
  || echo "$out" | jq '{schema: .steps.schema.skipped, generate: .steps.generate.summary, extract: .steps.extract.summary, waves: .batch.waves}'
```

A step that fails as a whole (for example `EMPTY_DOCSET`) fails the run with
that step's error code (`INTERNAL_ERROR` for an unexpected error) and
`error.details.step` (with `completed_steps` / `skipped_steps`, in run order);
per-file failures stay per file in the step's payload. A step that fails on
EVERY file ends the run with its payload on stdout and exit 2 (later steps
`skipped`), as a multi-file `extraction extract` does.
Under `--batch`, a step that ran no batch shows `.batch.steps.<step>.skipped`
as a string reason. With no schema and no `--schema-from`, extraction
is skipped (`.steps.extract.skipped`), never guessed. In `docset run`,
`BATCH_JOB_NONDETERMINISTIC` stops the run at that step (`error.details.step`):
no later step runs.

**Grounding is built in.** As the last step, generation grounds each
`<stem>.dgml.xml` *in place* against the file's `page_text/` OCR — adding
a `dg:origin` bounding-box attribute (`<page> <x1> <y1> <x2> <y2>`,
space-separated, in integer image pixels, matching `page_images/page_N.{png,jpg}`) to
every element whose subtree grounded: elements with text content get one
box per visual line, and pure containers (sections, lists, tables, rows,
the document root) get one union box per page. It's deterministic (no LLM, no config),
so there's no separate ground step or `.grounded.xml` file — the
canonical `<stem>.dgml.xml` already carries page positions. A file with
no `page_text/` is written but left ungrounded (the `outputs[]` entry has
`grounded: false` with a `grounding_error`); files that ground report
`grounded: true` with `matched_token_pct` and `elements_annotated`
(a count that includes annotated containers). Pass
`--debug` to also write a per-file `<stem>.dgml.grounding_stats.json`
sidecar (match rates, largest ungrounded snippets) — `matched_token_pct`
below the high 90s usually means generation dropped or paraphrased text.

**Labeling failures are visible without `--verbose`.** A misconfigured
`generation.label_model` is caught two ways. Before any transcription spend, a
pre-flight check fails the whole run fast — `AUTH_ERROR` if the model's provider
key is absent (unless `api_base` is set), `GENERATION_CONFIG_INVALID` for a
malformed model string. A failure that slips past it at runtime (transient
network error, or a well-formed but nonexistent model id) doesn't discard the
transcription: the file still converts (`status: converted`, exit 0, unlabeled)
and its `results[]` entry carries a `label_error: {code:
"LABEL_MODEL_UNREACHABLE", message}`. So after a `generate`, check for it rather
than assuming labeled output:

```bash
uv run dgml docset generate "$ds" \
  | jq '.results[] | select(.label_error) | {source, label_error}'
```

**Resume on rerun.** If a file's per-(docset, file) `<stem>.dgml.xml`
already holds a generated document tree, that file is skipped — re-invoking
the same command after a crash only re-processes unfinished documents. When
*every* file is already converted the command exits 0 with no LLM call made.
An extraction-only file (extract ran before generate) is NOT skipped:
generate builds its tree and carries the existing `dg:extraction` over
(`full-extraction`); re-renders preserve it too.

**Growing a docset (add docs later, stay consistent).** Because existing files
are skipped, adding a document and re-running generates only the new one — and
by default it's labeled seeded with the docset's own `authored-schema.json` if a
previous `--schema-path` run supplied one, else its derived `schema.json` (full
fidelity: descriptions, observed examples, kind, hierarchy), else the flat
`cache/concept_roster.json`, so its tags stay consistent with the rest (no
`--schema-path` needed). A remembered **authored** schema closes the vocabulary
the same way `--schema-path` does; a schema the pipeline **derived** only seeds,
so an ordinary incremental run still coins for roles it doesn't cover and is
unaffected by this feature. Every concept is emitted in the `docset:` vocabulary
namespace (`dg:` is framework-only), so growing the docset never flips a tag's
prefix; an already-generated file is still re-rendered deterministically when
its output otherwise changes as the docset's schema/roster grows (reported under
`rerendered` / `summary.rerendered`; no re-LLM). Pass `--no-roster` to label the
new docs in isolation instead.

```bash
uv run dgml docset add-file "$ds" "$new_fid"
uv run dgml docset generate "$ds"   # only the new file; reuses the docset schema
```

**Output.** Like every other `dgml` command, `docset generate` emits a
single JSON object on stdout — pipe it straight to `jq`. Pass 1/2/4
progress lines go to stderr and only under `--verbose`. The payload is the
shared batch envelope: a `summary` count block (`{total, converted, skipped,
failed}`), a `models` block recording the effective models and their `source`
(`{model, label_model, source}`), plus a per-item `results` array, each entry
carrying a `status` (`converted` / `skipped` / `failed`). A top-level `rerendered` lists
already-generated files re-rendered because the docset namespacing shifted. A file whose source has gone
missing is a `failed` entry (with an `error` object) rather than a run-level
abort — the batch finishes and exits 0, so check `summary.failed` and surface
any `failed` results. Each `failed` entry's `error.message` carries a short,
single-line cause — including a transcription failure from an LLM/provider
error that survived retries — so you can report *why* without re-running under
`--verbose` (the full error still goes to stderr there). The all-skipped resume case emits the same shape with
`summary.converted == 0`. See the
[cli-reference.md](../../../docs/cli-reference.md) entry under
`dgml docset generate` for the full payload shape and flag table.

### Grounding (bounding boxes) — built into `generate`

There is **no** separate `dgml docset ground` command. Generation grounds
each `<stem>.dgml.xml` in place with `dg:origin` boxes (see "Grounding is
built in" above), so a single `dgml docset generate "$ds"` produces
grounded DGML. Inspect grounding quality straight from its payload:

```bash
uv run dgml docset generate "$ds" \
  | jq '.results[] | {source, status, grounded, matched_token_pct}'
```

To re-run *just* the grounding pass on already-generated XML without
paying to regenerate (e.g. after a grounding change), use the
maintenance script — it grounds in place and is not part of the public
CLI (pass `--debug` to also write the per-file
`<stem>.dgml.grounding_stats.json` sidecar):

```bash
uv run python scripts/ground.py --docset "$ds" [--file "$fid"] [--debug]
```

### Extract structured values (schema-driven)

Where `docset generate` transcribes a *whole* document, **extraction** pulls a
defined set of fields and grounds each value to the page. It needs a `grounded`
section in `<workspace>/config.toml` (`schema_model`, `values_model`, optional
API-key env vars) — the LLM is configurable like every other model-using
command, with per-call `--schema-model` / `--values-model` overrides.

The schema is **RELAX NG Compact** (`extraction-schema.rnc`) at rest, matching the DGML
spec; extracted values are written as a **`dg:extraction` element inside the
file's core `<stem>.dgml.xml`** (spec §13) — there is no separate values file.
The workflow is generate-schema → extract → get-values:

```bash
# 1) Propose a schema from sample PDFs (stored as extraction-schema.rnc). --from-file is
#    repeatable; omit it to sample every file in the docset. The model picks an
#    XSD datatype per leaf, so the generated RNC has typed leaves natively
#    (xsd:date, xsd:decimal, xsd:integer, …) — dates/amounts/counts come back as
#    typed dg:value at extraction, not bare text.
uv run dgml extraction generate-schema "$ds" --from-file "$fid"
#    Same request at about half price through the provider's batch API when
#    nobody is waiting on it: one batch round trip (minutes, at most 24h), the
#    same schema stored, plus a `batch` block in the payload.
uv run dgml extraction generate-schema "$ds" --batch | jq '{model, batch}'

#    …or set one yourself. set-schema accepts RNC *or* a JSON Schema and
#    converts JSON to RNC on the way in (RNC is the only on-disk form).
#    A hand-written .rnc may carry `## Prompt:` lines telling the LLM where to
#    find each field, and a field's content model may be a value enumeration
#    (`( "electric" | "water" | … )`) — extraction then returns the verbatim
#    page text plus the classifying token as a normalized dg:value.
uv run dgml extraction set-schema "$ds" --schema-file schema.rnc

#    Optional: docset-level guidance — free-form markdown with domain rules
#    that span fields (classification decision rules, consistency rules).
#    Stored as extraction-guidance.md and injected into every extract's
#    phase-1 prompt for this docset. Use `## Prompt:` for one field,
#    guidance for the document kind.
uv run dgml extraction set-guidance "$ds" --guidance-file guidance.md
uv run dgml extraction get-guidance "$ds" | jq -r .guidance

# 2) Extract values for a file → writes a dg:extraction element into the file's
#    <stem>.dgml.xml. `mode` is full-extraction if a generated tree already
#    exists, else extraction. Order doesn't matter: a later `docset generate`
#    builds the tree and carries the dg:extraction over (full-extraction).
#    NOTE: once the schema is set, assigning a file (docset add-file /
#    --auto-classify / cluster into an existing docset) auto-extracts it —
#    check the payload's `extraction` block (`error` on a soft failure;
#    `usage.cost_usd` is the run's cost, reported even without --debug and
#    even when the extraction failed); run `extract` manually only for
#    files assigned before the schema existed or to re-extract. The file must
#    already be assigned to the docset (FILE_NOT_FOUND otherwise).
uv run dgml docset add-file "$fid" --docset "$ds" | jq '.extraction | {error, cost: .usage.cost_usd}'
uv run dgml extraction extract "$ds" "$fid" | jq '{mode, tool_calls, field_count, xml_key}'

#    A docset bound to a custom extractor (a class defined as
#    [extractors.<name>] in config.toml, see docs/custom-extractors.md) is
#    extracted with that class instead of dgml's own pipeline. Bind it by name
#    (the docset id grammar, with no double underscore and no underscore at
#    the end), and unbind with --clear-extractor:
uv run dgml docset update "$ds" --extractor contract | jq .extractor
#    The extract payload then has `extractor`: the name of the extractor whose
#    values were written, or null when it failed and the file went through
#    dgml's own pipeline (the default). Pass --no-extractor-fallback to fail
#    such a file instead. EXTRACTOR_NOT_CONFIGURED means the docset names an
#    extractor this workspace's config does not define: add the table or
#    unbind the docset; do not retry.

#    Many files at once: name several ids or pass --all. Each file gets its own
#    `results` entry and a failed file never aborts the others — check
#    `.summary.failed` and each entry's `status`/`error`. Exit is 0 even on a
#    partial failure; it is 2 (payload still on stdout) only when EVERY file
#    failed.
#    Add --batch when nobody is waiting on the answer (a backfill, a nightly
#    re-extract): both LLM phases go through the provider's batch API at about
#    half price, but results take minutes to hours (up to 24h; 48h on Gemini).
#    Only Anthropic, Gemini and OpenAI chat-mode models can batch (gpt-5.4+
#    is refused here: litellm sends its extraction calls to the Responses
#    API); anything else fails fast
#    with BATCH_UNAVAILABLE and nothing is sent. One file id with --batch keeps the single-file payload
#    above (plus a `batch` block), not `summary`/`results`. Every `batch` block
#    reports `cost_usd`, `standard_cost_usd` and `saved_usd`.
uv run dgml extraction extract "$ds" --all --batch \
  | jq '{summary, failed: [.results[] | select(.status == "failed")], batch}'

# 3) Read them back. Default is values-shape JSON (projected from dg:extraction);
#    --as xml returns the whole core DGML document.
uv run dgml extraction get-values "$ds" "$fid" \
  | jq '.values | to_entries[] | {tag: .key, text: .value.text, value: .value.value}'
uv run dgml extraction get-values "$ds" "$fid" --as xml | jq -r .xml
```

Inspect or convert the stored schema with `get-schema` (`--schema-format rnc`
default, or `json` for the engine's extracted-value projection). Typed values
carry a normalized `dg:value`/`xsi:type` (dates, amounts, integers), enum
fields carry the schema token as `dg:value` (no `xsi:type`), and every
grounded value carries a `dg:origin` box back to `page_images/page_N.{png,jpg}`.

A schema field's `## Prompt:` may describe a **derivation rule** instead of a
place on the page ("Compute as sum of Quantity × UnitPrice for each LineItem").
Provenance follows DGML 0.71. In values JSON a leaf carries `locations` (where
its own text is printed), `inputs` (dotted paths of the values it used), and,
when the page doesn't print it, `method`: `calculated`, `inferred`, or
`defaulted` (no inputs). The XML carries the same as `dg:origin` (boxes only),
`dg:inputs` (`#id; #id`, with the targets given `xml:id`s) and `dg:method`. A
`calculated` value may also carry `calculation` (`dg:calculation`, DGML 0.72):
the XPath 3.1 expression it was computed with. Only a custom extractor
supplies it, and dgml writes it as returned without evaluating it. A
value printed only in part, like a "3/1" period start whose year comes from
the commencement date, keeps its boxes **and** names its `inputs`. A box whose
words on the page's text layer don't read as its value moves to the nearest exact
match on its line (`matching.snapped_boxes`) or is stripped
(`matching.rejected_boxes`), and a printed value left with no box is dropped
rather than written without `dg:origin` (`matching.dropped_unboxed_values`),
a custom extractor's included. With `grounded.keep_unboxed_values = true` it is
written instead as plain printed text, without `dg:origin`, `inputs` or
`evidence`, and listed in `matching.kept_unboxed`; the page it names may be one
the file does not have, so a kept value is no evidence it is on the page. Printed
text a value used that no schema field extracts comes back as `evidence`
(`[{text, locations}]`) and is written as an anonymous `dg:chunk` next to the
field. When writing a derivation `## Prompt:`, prefer making every input it
mentions an extracted field of its own. The model cites the text it read with
each input, and extraction re-points a miscounted array index at the matching
entry (`matching.repaired_inputs`). Unresolvable or unmatched inputs, and
evidence that couldn't be boxed, are counted as `matching.dropped_inputs` in
`extraction_stats.json`. Values with nothing to verify them by (no box, no
default, nothing they used) are not written, counted as
`matching.unsupported_values`. `dgml check` reports `method_misplaced`,
`inputs_dangling` and `inputs_cycle`, and `value_unsupported` for a 0.7
computed element with no `dg:href`. 0.7 files (`dg:origin="computed"` +
`dg:href`) still read, with the href targets as inputs. Errors are the
usual envelope: `SCHEMA_NOT_FOUND` (no schema set), `GUIDANCE_NOT_FOUND`
(no guidance set), `NO_FILES` (empty docset, no `--from-file`),
`DGML_NOT_FOUND` (from `get-values`: nothing generated or extracted yet),
`VALUES_NOT_FOUND` (from `get-values`: generated but extract not run yet),
`FILE_NOT_FOUND` (from `get-values`:
the file isn't assigned to that DocSet), `GROUNDED_CONFIG_MISSING` (no
`grounded` config). See
[cli-reference.md](../../../docs/cli-reference.md) for full payloads.

### Semantic links — built into `generate`

The final step of `generate` adds semantic **links** — relationships the tree's
nesting can't capture — to each grounded `<stem>.dgml.xml`, in place. It writes
`dg:itemprop` (predicate) + `dg:href` (`#id`, or space-separated `#id`s) on the
subject and assigns `xml:id`s to both ends. Covers references (`references`,
`incorporates`, `signatoryOf`, …), relative dates (`relativeTo`/`effectiveOn`
with an ISO-8601 offset in `dg:value`), and derived values (`greaterOf`/
`lesserOf` formulas, `escalates`, `valueFrom`). The model proposes links on the
labeling model (`generation.label_model`), then a skeptical pass verifies them.
Each converted file's `results` entry carries a `links` count.

The link pass is content-addressed on (grounded XML, labeling model, link
prompts), so re-running a docset replays cached results instead of paying for
the model again; `--no-semlink-cache` forces a fresh call.

```bash
uv run dgml docset generate "$ds" | jq '.results[] | {source, links}'
uv run dgml docset generate "$ds" --no-semlinks       # skip the link step
uv run dgml docset generate "$ds" --no-semlink-cache  # re-link, ignoring the cache
uv run dgml docset generate "$ds" --no-semlink-verify # one call instead of two; more links, less filtered
```

### Cluster the unassigned files

`dgml cluster` is the bulk counterpart to `dgml file add --auto-classify`:
it groups every currently-unassigned file into a cluster and assigns each
file to a DocSet — either an existing one whose name matches the cluster
label, or a freshly-created DocSet whose name and description come from
the vision LLM. **It has side effects on the workspace** (creates DocSets,
adds file assignments).

Requires `pip install dgml[clustering]` (pulls in the `dgml-clustering`
ML stack). Without it the command exits 1 with `MISSING_EXTRA`. The same
setup as `--auto-classify` is needed whenever any cluster requires a new
DocSet: a `classification` section in `<workspace>/config.toml` and
`pip install dgml[classification]`. **Partial success is the contract** —
once the command runs, exit code is always 0; per-cluster failures
(missing config, LLM error) land in `failed_file_ids`. Always check that
field before reporting success to the user.

Pass `--skip-existing` to make a resume/re-run cheap: if every file is
already assigned to a DocSet, the clusterer never runs and the payload
comes back with `skipped: true`. On any real run (or when at least one file
is still unassigned) `skipped` is `false`. The field is always present.

```bash
payload=$(uv run dgml cluster --skip-existing)
if [ "$(jq -r .skipped <<<"$payload")" = "true" ]; then
  echo "nothing to cluster — every file is already assigned"
fi
failed=$(jq -r '.failed_file_ids | length' <<<"$payload")
if [ "$failed" -gt 0 ]; then
  echo "$failed file(s) couldn't be auto-clustered — see .failed_file_ids" >&2
fi
```

Algorithm settings (encoders, fusion, manifold, training, scenario) default
to the bundled config. To tune them, either add a `clustering` section to
`<workspace>/config.toml` (persistent, applies to every run) or pass a
one-off file with `--config PATH`. The `--config` file uses the same field
schema and **replaces** the workspace section for that run — reach for it to
A/B configs or drive a GPU encoder on a single run without editing
`config.toml`. A bad path exits 1 with `CLUSTERING_CONFIG_INVALID`.

```bash
# Try a GPU-encoder config on one run without touching config.toml
uv run dgml cluster --config ./clustering_gpu.json
```

`--method` selects *how* documents are grouped, orthogonal to `--mode`
(default `auto`). For a **very small corpus** — a handful of documents, where
tf-idf/neighbor statistics have too little signal and clusters collapse into one
bucket — the engine is `llm`: it sends every document's first pages to the vision
LLM in one call and lets it partition *and* name the groups (no embedding step,
`--config` ignored). It needs the same `classification` config as
`--auto-classify` and caps one call at 24 files. `auto` routes a **fresh** run of
≤ `--small-corpus-threshold` files (default 8) to that path and everything else —
larger fresh corpora, and every incremental run whatever its batch size — to the
embedding pipeline; it falls back to embeddings when the LLM path is not usable.
The `method` field in the result reports the engine that ran, or `null` if none
did. Pin `--method embedding` / `--method llm` to override the routing — pinned
`llm` with no `classification` config is an error, not a fallback.

```bash
# Force the statistical pipeline regardless of corpus size
uv run dgml cluster --method embedding
```

Sample payload:

```json
{
  "clusters": {"k7q3xb91pmrf": "Contracts"},
  "failed_file_ids": [],
  "skipped": false
}
```

`clusters` is a `{file_id: docset_name}` map. The value is the actual
DocSet name the file ended up in — either an existing DocSet's name
(when the algorithm matched it to one) or the LLM-proposed name for a
newly-created DocSet (when the algorithm couldn't match, the LLM was
asked to name a new one, bundling multiple files per cluster into a
single call). The only time a placeholder like `"unknown_0"` shows up
here is for a file that also appears in `failed_file_ids`.

`failed_file_ids` covers two distinct cases: files whose `page_1.{png,jpg}` is
missing (page render failed at ingest — can't be embedded) and files
whose cluster needed LLM naming but that call failed. Both surface in
the same channel.

### Recover from issues

```bash
uv run dgml check                  # report inconsistencies (exit 2 if any)
uv run dgml check --retry-errors   # clear permanent-error markers and retry
```

`check` covers: missing/corrupt metadata, missing PDFs, hash mismatches, unreadable PDFs, page-count mismatches, render failures, and dangling DocSet → File references. Permanent errors (e.g. corrupt PDF, ghostscript failure) are recorded so they don't get retried on every run; `--retry-errors` clears that.

### Export a file as a DGMLX bundle

A **DGMLX bundle** is the Merkle-attested, portable export of everything
DGML knows about a file: the artifacts (source → page images → page text →
optionally a DocSet's `full-schema.rnc` / `extraction-schema.rnc` and the
file's `<stem>.dgml.xml`), a
single `META-INF/dgml-attestation.xml`, and the OPC parts
(`[Content_Types].xml` + `_rels/.rels`), all zipped into a portable
`<stem>.dgmlx` archive. The two output modes are mutually exclusive: **by
default `dgml dgmlx export` writes only that `.dgmlx` archive** to
`--output-dir` (payload field `dgmlx`); **`--unpacked` writes only the loose
bundle tree there and no archive** (payload field `attestation`).

The attestation file is both the manifest and the provenance record: it
carries the Merkle root, the `<artifacts>` inventory (relative paths +
per-page `number` attributes), the workspace identity (`file-id`, plus
`docset-id` when `--docset` was given), and the rendering provenance from
`file.json` (`page-image-dpi`, `page-image-renderer`, and `pdf-converter`
for a converted non-PDF source). The bundle is **filename-independent**:
ordering comes from the `number` attributes, not the on-disk names. The
attestation file is *not* itself a leaf of the root; its loose path is in
the payload's `attestation` field **only with `--unpacked`**. `_rels/.rels`
names the `source/` original as the main document, the `<stem>.dgml.xml` as
dgml-xml when present, and the attestation file as the attestation.

`dgml dgmlx verify` takes either the `.dgmlx` archive or an unpacked
directory, re-hashes the artifacts in inventory order, and compares against
the recorded root.

```bash
# Export the docset-scoped DGMLX bundle (include schema + dgml.xml).
# Drop --docset to export only the file-side artifacts (PDF/images/text).
payload=$(uv run dgml dgmlx export "$fid" --output-dir ./bundle --docset "$ds")
root=$(jq -r .root <<<"$payload")
pkg=$(jq -r .dgmlx <<<"$payload")   # ./bundle/<stem>.dgmlx (the only output by default)
echo "exported $fid → $root ($pkg)"

# Re-verify anywhere (no workspace needed) — pass the .dgmlx directly.
uv run dgml dgmlx verify "$pkg" | jq '{valid, expected_root, computed_root}'

# Want the loose tree instead of the archive? --unpacked writes the loose
# files into ./loose (and no .dgmlx); verify reads the directory.
uv run dgml dgmlx export "$fid" --output-dir ./loose --docset "$ds" --unpacked
uv run dgml dgmlx verify ./loose | jq '{valid, expected_root, computed_root}'
```

Exit codes on `verify` mirror `check`: `0` when the bundle verifies,
`2` when it verifies-but-fails (a tampered artifact → `valid: false`,
roots differ — surface this, don't just trust exit 0), and `1`
(`ATTESTATION_INVALID`) when the bundle is structurally broken (missing or
malformed `META-INF/dgml-attestation.xml`, a referenced artifact missing
from disk, a bad/duplicate page `number`). Full payload shapes and the
attestation-file format are in
[cli-reference.md](../../../docs/cli-reference.md) under "DGMLX commands".

### Attest a single DGML XML element (node-level)

Where DGMLX attests a file's whole artifact set, `dgml node export`
attests one element of the generated DGML XML: it emits the node's
hash, the document tree's Merkle root, the RFC 6962 inclusion proof
connecting them, the element's canonical XPath, and the node's
canonical XML. `--docset` is required (the XML is docset-scoped);
select the element with exactly one of `--leaf <n>` (0-based pre-order
Merkle leaf index), `--xpath <expr>` (must match exactly one element —
the UX tree view's "Copy XPath" gives a canonical one), or
`--child-path <path>` (slash-separated 0-based child-element indices
from the root, e.g. `1/1` — useful when a caller only has a DOM
position, such as a browser tree view's `Element.children` path, and
no ready-made XPath or leaf index).

```bash
# Export the attestation payload for one element.
uv run dgml node export "$fid" --docset "$ds" \
  --xpath '/dg:chunk/docset:Entry[2]/docset:Amount' > node-proof.json
jq '{node_hash, root_hash, leaf_index}' node-proof.json

# Equivalent, addressed by DOM child-index path instead of XPath.
uv run dgml node export "$fid" --docset "$ds" --child-path '1/1' | jq .xpath

# Later: does the current workspace XML still contain exactly this node?
uv run dgml node prove "$fid" --docset "$ds" --proof node-proof.json | jq .valid
```

`prove` exit codes mirror `dgmlx verify`: `0` proven, `2` the proof no
longer holds (`valid: false` — compare `computed_node_hash` vs
`expected_node_hash` to tell "node changed" from "tree changed"), `1`
structural errors (no generated XML, malformed proof payload). Payload
shapes: cli-reference.md under "Node commands".

### Remove things

```bash
uv run dgml docset remove-file <file_id> --docset <docset_id>   # unassign only
uv run dgml docset delete <docset_id>                  # delete docset; Files untouched
uv run dgml file delete <file_id>                      # delete File; clears all docset assignments
```

## Conflict policies on `file add`

| `--on-conflict` | When useful |
|---|---|
| `error` (default) | Strict imports where any duplicate should halt the run. |
| `skip` | Idempotent re-runs of a bulk import (recommended for loops). |
| `replace` | The source path is authoritative and changed content should overwrite. Drops the old File and any DocSet assignments it had. |
| `duplicate` | You explicitly want two records for the same bytes (rare). |

Check the response payload's `conflict_kind` (`"hash"` or `"path"`), `created`, and `note` fields to understand what actually happened.

`file add --id <id>` fails with `CONFLICT` if another File holds that id with different content (under every policy, except `--on-conflict replace` re-ingesting a revised document under its own id). It fails with `INVALID_ARGUMENT` if the id is malformed, the path is a directory, or the policy would return an existing record carrying a different id — it never silently hands back an id you didn't ask for. `--id` is not allowed when the path is a directory.

`docset create --id <id>` likewise fails with `CONFLICT` if a DocSet already holds that id (the existing DocSet is untouched) and with `INVALID_ARGUMENT` if the id is malformed.

## Things to remember

- Ghostscript is the default PDF engine and must be installed system-wide (`brew install ghostscript` / `apt-get install ghostscript`) unless you switch engines. Without it, page rendering fails and `dgml check` will flag it. To avoid it entirely, set `[pdf] provider = "pypdfium2"` in the config (`pip install dgml[pdfium]`): PDFium then handles **both** page-image rendering and the page slicing `docset generate` needs, so no system binary is required.
- A `docset delete` does **not** delete the underlying Files — they may belong to other DocSets. Use `file delete` to remove a File entirely.
- Generated IDs are 12-char base-36 strings. Don't try to derive them; always pull them from JSON output. A File or DocSet ID can also be **set** at creation with `file add --id <id>` or `docset create --id <id>` (3 to 40 characters using only lowercase letters, digits, hyphens and underscores, starting with a letter or digit — a UUID qualifies) — do that when the id is decided elsewhere and must match, not to guess an existing one.
- The JSON output schema is part of the public API. If a command's output shape looks wrong, the implementation is probably the source of truth — read [packages/dgml/src/dgml/cli.py](../../../packages/dgml/src/dgml/cli.py).

## Discover XML element subtrees and stake them on chain

`dgml discover` inspects a file's generated DGML XML, groups element types by
structural role, and returns representative samples.  The `depth_first` field
in each sample is the exact leaf index `dgml node export --leaf <n>` accepts —
making the discover → pick → stake workflow a straight pipeline.

**Full workflow: discover valuable fields, export attestation, stake on chain**

```bash
# 1. Generate DGML for a file in a docset (if not done yet).
dgml docset generate "$ds" --files "$fid"

# 2. Discover which element types look like extractable values.
payload=$(uv run dgml discover "$fid" --docset "$ds" --filter Values)

# 3. Inspect what was found.
jq '.tags[] | {tag: .tag, role: .role, count: .count}' <<<"$payload"

# 4. Pick a tag you want to attest; grab the depth_first index of its first sample.
df=$(jq -r '.tags[] | select(.tag=="LiabilityCap") | .samples[0].depth_first' <<<"$payload")

# 5. Export the node attestation payload (hash + Merkle proof).
node_payload=$(uv run dgml node export "$fid" --docset "$ds" --leaf "$df")
echo "node hash: $(jq -r .node_hash <<<"$node_payload")"

# 6. Stake the node on chain (requires dgml[chain] and a configured registry).
uv run dgml stake node "$fid" --docset "$ds" --leaf "$df" \
  --registry "$registry_addr" --chain nvnm-testnet
```

**Pagination pattern** — if you want samples for every tag, iterate:

```bash
uv run dgml discover "$fid" --docset "$ds" --filter All --samples 3 |
  jq -r '.tags[] | "\(.tag)\t\(.samples[0].depth_first)\t\(.role)"'
```

**Key contract points**

- `--filter All` (default) returns every non-root tag type.  Use a more
  specific filter (`Values`, `Sections`, `Density`, `Patterns`) to narrow
  down before staking.
- Semantic filters (`Who`, `When`, `Amounts`, `Definitions`, `Rules`) call
  the generation LLM configured in `<workspace>/config.toml`.  If config is
  absent or the call fails, the command warns on stderr and falls back to
  `All` — it does **not** hard-fail.
- `depth_first` in each sample maps to `dgml node export --leaf <n>` and
  `dgml stake node --leaf <n>`.  The XPath in `samples[].xpath` is also
  accepted by `node export --xpath`.
- `samples[].page` is the page number from the element's `dg:origin`
  attribute; `null` for ungrounded XML.
- Framework (`dg:`) elements are excluded by default; pass
  `--include-structural` to see them.
- Default output includes `tag`, `count`, and samples with `xpath` + `xml`
  (attributes stripped).
  Pass `--full` to also get `role`, `filters`, `depth_first`, and `page`.
- `--search <term>` filters results to tags whose name contains the term
  (case-insensitive). Useful for browsing by keyword, e.g. `--search date`.
- `--search-content <term>` filters to tags whose sample XML contains the
  term — finds tags by what they hold, not what they're called.
