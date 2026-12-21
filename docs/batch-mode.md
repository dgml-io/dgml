# Batch mode

`--batch` sends DGML's model calls through a provider's **batch API** instead of
one call at a time. Batch APIs bill every token at **half the standard price**,
including prompt-cache reads and writes, in exchange for asynchronous delivery:
results usually arrive within an hour and are guaranteed within 24 hours (48
on Gemini).

Batch mode is an **offline mode**. It trades wall-clock time for cost, so it
suits bulk ingestion, backfills and evaluation runs, not a person waiting at a
terminal. It is opt-in and off by default. Without `--batch`, every command
behaves and prints exactly as it always has.

`dgml docset generate`, `dgml extraction extract`, `dgml extraction
generate-schema` and `dgml file add <dir> --auto-classify` take `--batch`. This
page explains what batches, what does not, and why. For flags and payload
fields, see the [CLI reference](cli-reference.md).

## Providers

| Provider | Batch backend | Model prefix |
|---|---|---|
| Anthropic (first-party API) | Message Batches | `anthropic/…` |
| Google Gemini (Developer API) | Batch API (`batchGenerateContent`) | `gemini/…` |
| OpenAI | Batch API | `openai/…`, bare `gpt-…` |

**Gemini.** The key comes from the stage's credentials, else `GOOGLE_API_KEY`
or `GEMINI_API_KEY` (litellm's order, so batches and their synchronous
fallbacks bill the same key), and `GEMINI_API_BASE` overrides the endpoint as
it does for synchronous calls. A batch travels inline when its body is at most 20 MB,
otherwise as a JSONL file uploaded through the File API. The uploaded file and
the finished batch are deleted once their results are read. A Gemini batch may
wait up to 48 hours before it expires, so its polling deadline is 49 hours.
Cost is litellm's standard price for the reply times 0.5, cached and thinking
tokens included.

On an `anthropic_google` workspace (`[models] family`) the light tier is
Gemini. `file add --batch` classification and the OCR style pass now batch
there too; the first batch release (RFC #222) rejected them with
`BATCH_UNAVAILABLE`.

Any other route has no batch backend and is **rejected before any work starts**
with `BATCH_UNAVAILABLE`, naming the stage and model. That includes Amazon
Bedrock, Vertex AI (`vertex_ai/…`, including Gemini models served there), Azure AI and aggregators such as OpenRouter, even when they
host a Claude or GPT model. The provider is decided by how litellm resolves the model
string, so `openrouter/anthropic/claude-…` is an OpenRouter model, not an
Anthropic one.

OpenAI batches encode only Chat Completions requests (`/v1/chat/completions`).
A request litellm serves through the **Responses API** (`/v1/responses`)
instead cannot batch, so it is `BATCH_UNAVAILABLE` too, checked with the other
models before any step runs (the same rule applies again when a request is
built). That covers the Responses-only models (`gpt-5-pro`, `o3-pro`, the
`codex` models, any `responses/…` or `openai/responses/…` model, or every model when
`litellm.route_all_chat_openai_to_responses` is set), and gpt-5.4 and later
for schema generation and value extraction, which send tools together with a
reasoning effort (a combination litellm routes to the Responses API; the same
model can still batch transcription, labeling and links). The extraction check
uses the configured `grounded.values_reasoning_effort` (or `--values-effort`)
for the value-extraction request; `default` sends no effort there, but location
grounding always sends its own, so gpt-5.4+ extraction is refused either way
(the error then names stage `extraction.locations`, or `extract.locations` under
`docset run`).

From gpt-5.6 on, every request that carries tools goes to the Responses API,
with or without a reasoning effort: dgml sends it there itself, because Chat
Completions rejects it. So classification (`file add --batch`), schema
generation and value extraction cannot batch on gpt-5.6 or later, whatever
`grounded.values_reasoning_effort` says. Transcription, labeling and links
carry no tools and can still batch on those models.

Use a chat-mode model
for those stages, or run without `--batch`. For example:

```text
BATCH_UNAVAILABLE: stage 'schema' (model 'openai/gpt-5.4'): batch mode is not
available for requests to 'openai/gpt-5.4' with tools and reasoning_effort (this
stage sends both): litellm serves it through the OpenAI Responses API
(/v1/responses), not Chat Completions, and batch mode encodes only
/v1/chat/completions requests. Use a chat-mode model, or run without --batch
```

**Canceling an OpenAI batch is slow, and the work goes on.** OpenAI settles a
cancel on sweeps of about five minutes (measured at about 5 and 10 minutes, and
up to about 25 minutes in a larger run), and it *keeps processing* the batch
while it is `cancelling`: in one measured batch, 2 of 20 requests were done at
cancel and 19 of 20 by the time it ended, all of them billed. Under
`--batch-deadline` the run waits 660 s (two sweeps) for the cancel to settle
and collects what the batch produced; a cancel still unsettled after that keeps
its batch record as `settling`, its requests run synchronously and count in
`possibly_double_billed` (see [`--batch-deadline`](#batch-deadline)). Until the
cancel settles, `dgml batch status` reports the batch's cleanup as `pending`.

Batch mode **never falls back to a full-price synchronous run** because a
provider is unsupported. You get an error naming the stage and model instead,
and can rerun without `--batch`.

The batch backend reuses litellm to build and decode requests, so a batch
request is byte-for-byte the request the synchronous path would send. That
relies on litellm internals, so batch mode checks the installed litellm version
against the range the backend is verified on
(`packages/dgml-core/src/dgml_core/batch/compat.py`). An installed litellm
outside that range is also `BATCH_UNAVAILABLE`, with a message naming both
versions. Runs without `--batch` are unaffected by this check.

## `dgml docset generate <docset_id> --batch`

| Call | Batches? | Stage | Round trips | Why / why not |
|---|---|---|---|---|
| Transcription (Pass A) | Yes | `transcribe` | one per page window of the longest document | Documents are independent; windows of one document are chained. |
| Roster planning (draft, then refine) | Yes | `plan` | 2 | One request chain per docset, as a one-unit stage. Unseeded runs only. |
| Gap planning (`--extend-schema`) | Yes | `plan_gaps` | 1 | One request per docset, as a one-unit stage. |
| Labeling (Pass B), closed vocabulary | Yes (unless `--no-batch-label`) | `label` | 1 (+1 for a section retry or a split chunk) | No document can change the roster the others see, so every chunk of every document shares one wave. |
| Labeling (Pass B), open or extending vocabulary | Yes (unless `--no-batch-label`), one document at a time | `label` | about one per document (+1 for a section retry or a split chunk) | Each document is labeled against the roster the previous ones grew; see below. |
| Concept descriptions | Yes | `describe` | 1 | One request per docset, after labeling. Skipped when no concept was coined (always under a closed vocabulary). |
| Image style for OCR files (`[style]` enabled) | Yes | `style` | 1 | Pages are independent: every document's pages in one wave, after grounding and before links. |
| Semantic links (propose, verify) | Yes | `links` | 2 | Each document's link plan is independent. |

**Planning and descriptions.** Roster planning, `--extend-schema`'s gap
planning and the descriptions of concepts coined during labeling are each one
request chain per docset, so nothing can share their waves. They still bill at
half price as one-unit stages over the labeling model. The requests are the
synchronous ones, and so are their results and cache files. When labeling
stays synchronous (`--no-batch-label`), the labeling pass's usage row splits into a `batch` part
(planning, descriptions) and a `standard` part (labeling), marked
`context.tier_split: true`.

**Image style.** With the workspace's `style` section enabled, grounding an
OCR file sends one vision request per page. Under `--batch` grounding prepares
those requests instead, and every document's pages go out as one `style`
wave once all documents are grounded, before the link pass (which reads the
styled tree, as it does without `--batch`). The styled DGML is the same as the
synchronous run's.

**Labeling batches one document at a time under an open vocabulary.** Without
a supplied schema, the docset's tag list, the *roster*, grows while documents
are labeled. Each document is labeled against the roster as the previous
documents left it: it reuses the names they coined, instead of inventing a
synonym for the same field. That document-to-document hand-off is how DGML
keeps tags consistent across a docset. A single batch would send every
document's request at once, so no document would see what the others coined;
that was measured to lower cross-document tag consistency, so batch mode never
does it. Instead each document is its own batch stage, in the synchronous
order (pilot stage included): its chunks go out together in one wave, a
section retry or a split chunk in the next, and the roster is updated once the
document is done. Every request, label and roster is byte-identical to the
synchronous run, at half price. `--extend-schema` keeps the vocabulary open,
so it labels this way too.

The price is latency: about one queue round trip per document (two when a
section retry or a split fires). For more than a handful of documents, run
with `--no-wait` and resume from cron or an agent (see [Job mode](#job-mode)).
`--no-batch-label` (or `[generation] batch_label = false`) labels with
ordinary synchronous calls instead, exactly as before batch labeling, when
latency matters more than the labeling half of the bill.

Labeling batches every document at once when the vocabulary is **closed**: a
schema you supplied with `--schema-path` (or one a previous `--schema-path`
run left on the docset), without `--extend-schema`. Then no document can
change the roster, so every document's labeling requests go out together, and
the result is the one labeling them one by one gives.

The transcription, labeling, link and (when enabled) style models are checked
for a batch backend before any work starts. The labeling model is checked
under every vocabulary, because planning, descriptions and links batch over it
even when labeling itself stays synchronous.

## `dgml extraction extract <docset_id> <file_id>... | --all --batch`

| Call | Batches? | Stage | Round trips | Why |
|---|---|---|---|---|
| Value extraction (phase 1), location (phase 3) | Yes | `extraction phase 1` / `3` | 2 | Files and pages are independent; phase 3 needs phase 1's values. |

Both LLM phases of grounded extraction batch across every file: phase 1 (value
extraction) for all files in one wave, the deterministic phase-2 matching
locally, then phase 3 (locating unresolved values on page images) for every
file and page in one wave. A file whose phase 1 takes extra turns (the chunked
protocol, a truncation retry, the permissive-schema fallback) rides extra
waves. One file id keeps the single-file payload (plus the `batch` block).

For DocSets bound to a custom extractor ([custom-extractors.md](custom-extractors.md))
the extractor's work is not sent to the model's batch API: dgml calls each
extractor's `extract_many` once with every file of the run whose DocSet is
bound to it, before the first wave, and batches only the phases of the files
that fell back to dgml's own pipeline (and of DocSets bound to none). A run the
extractors handled entirely submits nothing and reports zero `requests`. When
every DocSet of the run is bound to an extractor with `fallback = false` (or
`--no-extractor-fallback` is passed) the values model never runs, so it is not
checked for a batch backend or a key, and the `batch` block is all zeros with
`"provider": null`. A resume reads each DocSet's binding again and
extracts with the extractor the DocSet is bound to by then. This applies to `extraction extract`,
`docset run` and the auto-extraction of `file add`. The call blocks (under `--no-wait` the command exits only after it returns),
and in job mode each validated output is recorded under the job, so a resume
never calls the extractor for that file again. Memory is lighter than the
default path: dgml reads a file's PDF only when that file falls back.

## `dgml extraction generate-schema <docset_id> --batch`

Schema generation is one request per docset (the configured `schema_model`,
Opus on the default profile), so batch mode is a single round trip. The stored
schema, the payload and the usage row are the same as a synchronous run's,
apart from the `batch` block and `tier: "batch"`. On a small docset this call
can be the largest single line of a run's cost, which is why it batches.

## `dgml file add <dir> --auto-classify [existing] --batch`

| Call | Batches? | Stage | Round trips | Why |
|---|---|---|---|---|
| Classification, `--auto-classify existing` | Yes | `classification` | 1 | No file can add a DocSet, so every request is built from the same list. |
| Classification, default mode (`existing-or-new`) | Yes, in order | `classification` | one per file | Any reply may create a DocSet that the next file's request lists (by id); see below. |
| Auto-extraction of assigned files | Yes | `extraction` | 2 | As `extraction extract`, across every DocSet the files landed in. |
| Hybrid text merge (`--text-mode hybrid` with a `[text_extraction]` model) | No | — | — | Runs inside ingest, page by page; see below. |

Ingests every file, classifies them, then runs the auto-extraction of the
assigned files as one batched extraction across all their docsets.

- **`--auto-classify existing`** (and `existing-forced`) classifies every file
  in one wave: no file can create a docset, so each request depends only on the
  docsets the run started with.
- **The default mode** classifies the files in order, **one wave per file**.
  A file's request lists every docset that exists when it is built, by id, in
  its prompt and in its tool schema, and any reply may create a new docset.
  So the request for file *k*+1 cannot be built until file *k*'s reply is in
  and applied, exactly as in the synchronous file-by-file loop. Grouping
  consecutive files would be exact only if none of them could create a
  docset, which nothing guarantees. A directory of *N* files therefore takes
  *N* classification round trips (a file that makes no request, such as one
  with no rendered page, takes none). Prefer `existing` mode for large curated
  ingests where that latency matters.

`--batch` needs `--auto-classify`; without it, a directory add is rejected
before any file is added. A single-file add rejects `--batch` too.

The values model's batch setup is decided before any file is added, from the
DocSets' extractor bindings at that time. If none of them may call the values
model, the run sets up no batch for it. A DocSet whose binding changes during
the run so that it may call the values model has its files extracted
synchronously, at standard price.

**Why the hybrid text merge stays synchronous.** `--text-mode hybrid` with a
`[text_extraction]` model asks that model to merge each page's digital and
OCR words while the file is ingested. Those calls run inside ingest, page by
page, with a heuristic fallback per request, and the merge model is typically
a local one with no batch API. It runs at standard price.

## `dgml docset run <docset_id> --batch`: a whole docset in one command

`dgml docset run` chains the three batchable steps (extraction schema, DGML
generation, value extraction), each exactly as its standalone command runs:

```bash
dgml docset run <docset_id> --schema-from <sample_file_id> --batch
```

- The schema step runs only when the docset has no extraction schema yet, from
  the `--schema-from` samples (one round trip). Without a schema and without
  samples, extraction is skipped and the payload says why.
- `docset generate` takes the waves listed above.
- Extraction is one phase-1 wave for every file, then one phase-3 wave.

Round trips for the whole run are the sum of the steps'. The docset's size
changes how large the batches are, not how many there are.

The whole run is **one batch job**, so an overnight run is:

```bash
dgml docset run <docset_id> --schema-from <sample_file_id> --batch --no-wait   # prints a job id
# then, from cron every 15–30 minutes: check first, resume only when it will progress
dgml batch status <job_id>    # status (ready / pending / completed / failed) and step
dgml batch resume <job_id>    # only when status is `ready`
```

`batch status` reports the step the job is on. Steps that already finished
replay their responses from the job at no cost, so every response is billed
once. A preflight checks every model the planned steps will batch before any
work and names the stage whose model has no batch backend; the steps'
pass-through options (`--window-size`, `--thinking`, …) are validated up front
too, so a bad value fails at once with `INVALID_ARGUMENT` rather than after a
step has paid. `--no-batch-label` passes through to `docset generate`; the job
pins the labeling choice it resolved, as `docset generate` does.
`--batch-deadline` is one deadline for the whole run, not one per step: once it
passes, the step waiting on a batch cancels and collects it, and every later
step runs synchronously.

If a resume finds that a step's inputs were rebuilt differently from the run
that submitted its open batches, it stops with `BATCH_JOB_NONDETERMINISTIC`
before submitting anything, and the run ends there: no later step runs, no
success payload is printed, and the job stays `failed` with its in-flight
batches kept (see the [CLI reference](cli-reference.md#batch-jobs---no-wait-and-dgml-batch)).

## How ordering works

Providers process a batch's requests concurrently and return results in any
order. DGML does not rely on that order. It enforces order itself: a request is
only created once every response it depends on has arrived.

1. The pipeline collects the next pending request from every document.
2. It submits them together as one **wave** and waits until the whole wave has
   ended. Requests in one wave never depend on each other.
3. It matches each result to its document by request id, never by position.
4. Each document then decides its next request, if any.

Stage boundaries are the same as without `--batch`: labeling starts only after
every document is transcribed, and results are applied in input order, so the
output is deterministic whichever result arrived first.

## Latency

A run takes as many batch round trips as its longest chain of dependent
requests: the transcription windows of its longest document, then two for
roster planning (unseeded runs), the labeling waves (about one per document
under an open vocabulary; about one under a closed one; none under
`--no-batch-label`), one for descriptions when labeling coined a concept, one for image style, and up to
two for links (none when every link plan is already cached). The docset's size
changes how large the batches are, not how many there are.

Each round trip waits in the provider's queue, usually minutes, sometimes
hours, at most 24 hours (48 on Gemini). A 100-page document with 10-page windows needs at
least ten transcription round trips. That is why batch mode is for work nobody
is waiting on. Leave it off for interactive runs and for a handful of
documents, where the savings are cents.

Memory follows the same shape. The synchronous path holds at most
`--max-parallel-calls` documents at a time; batch mode loads every document's
PDF before the first wave and keeps it until its last window is transcribed,
because every document's next window goes out together. For a docset of many
large PDFs, split it into several DocSets or runs.

## Job mode

For runs too long to keep a process waiting, add `--no-wait`: the command
submits its wave and exits with a `batch_job` payload naming a job.
`dgml batch resume <job_id>` continues it; responses already received are
replayed at no cost and batches still open are collected, never resubmitted.

```bash
dgml extraction extract <docset_id> --all --batch --no-wait   # prints a job id
# then, from cron every 15–30 minutes:
dgml batch status <job_id>    # read-only: ready / pending / completed / failed
dgml batch resume <job_id>    # when status is ready
```

A plain blocking `--batch` run keeps a job too, silently, so a run that
crashes mid-wave can be resumed instead of paying again. See
[Batch jobs](cli-reference.md#batch-jobs---no-wait-and-dgml-batch) for every
`dgml batch` subcommand and payload.

A resume runs the command again against the workspace as it is then: the
config, the docset's files and its extractor binding are read again. What
stays fixed is the command line the job was started with, its deadline, and
the inputs listed under "Inputs are pinned" in
[Batch jobs](cli-reference.md#batch-jobs---no-wait-and-dgml-batch). Avoid
changing the workspace while a job is paused. A change that alters a request
makes the resume send it again and pay for it again, or stop with
`BATCH_JOB_NONDETERMINISTIC` if a provider batch for it is still open.

## Batch deadline

A provider batch usually ends within an hour, but live runs have seen waves
take up to 4 hours and a single-request batch sit unfinished for 14 hours;
without a bound, one slow wave holds the run until the provider's own
lifetime runs out. `--batch-deadline <duration>` (`90m`, `6h`, `1d`, or plain
seconds; every command that takes `--batch`) sets that bound for the whole
run. Once it passes, every open batch is canceled, the results the provider
already produced are collected and kept at batch price, and everything else,
now and in every later wave, runs synchronously at standard price, four
requests at a time, as the synchronous pipeline runs them. A job stores its
deadline as an absolute UTC time on its first run and every resume honors it.
Default: none, and the behavior is exactly as without the flag. Payload and
job details are in the
[CLI reference](cli-reference.md#batch-deadline---batch-deadline).

```bash
dgml docset generate <docset_id> --batch --batch-deadline 6h
```

**The settle wait is per provider.** A canceled batch does not end at once.
Providers settle cancels on sweep cycles of several minutes, so after
canceling, the run waits for each batch to reach a terminal state before it
collects what the batch already produced. Each backend declares that wait
(`cancel_settle_s`); one that declares none gets 180 s. The run polls a
settling cancel every 10 s. A `--no-wait` run does not wait at all: it checks
each canceled batch once, and keeps one still canceling as `settling`. Live measurements (2026-09-30):

| provider | measured cancel → ended |
|---|---|
| Anthropic (wait 450 s) | bimodal: ≤ 50 s, or 280–385 s; no work done while `canceling` |
| OpenAI (wait 660 s) | ~306 s or ~606 s (one or two ~5-minute sweeps); up to ~25 min in a later scale run |
| Gemini (wait 60 s) | 3–7 s |

**The wait is not an upper bound.** An OpenAI cancel took up to about 25
minutes to settle in one run. The run does not wait that long. A cancel still
unsettled when the wait ends keeps its batch record as `settling`, and a
later run or `dgml batch` command reconciles it once the provider ends it,
recording what it billed (`late_billed`, `late_billed_usd`).

**Double billing exposure.** OpenAI *keeps processing* a batch while it is
`cancelling`: in one measured batch, 2 of 20 requests were done at cancel and
19 of 20 by the time it ended. When a cancel has not settled at the end of the
wait, the run runs that batch's requests synchronously, so the provider may
bill some of them a second time. Each such request counts in the payload's
`batch.deadline.possibly_double_billed`, and a `WARNING` names the batch. The
count is an upper bound: Anthropic did no work while canceling. The batch's
late results are never used, so the output is exactly what the synchronous
calls produced. A library caller running a `BatchExecutor` without a job can
only warn and count; its late cost is never reconciled.

## What the run reports

Without `--batch`, output and JSON payloads are byte-identical to a synchronous
run. With `--batch`, the generated DGML and cache files are the same as a
synchronous run would produce from the same model replies. Batch mode adds two
things.

**A `batch` block in the JSON payload**, one entry per stage, or the reason it
stayed synchronous:

```jsonc
"batch": {
  "enabled": true,
  "stages": {
    "transcribe": {"waves": 3, "batches": 3, "requests": 5, "batch_ok": 5,
                   "sync_fallbacks": 0, "resubmitted": 0, "failed": 0,
                   "batch_ids": ["msgbatch_…", "…"],
                   "cost_usd": 0.021, "standard_cost_usd": 0.042, "saved_usd": 0.021},
    "plan": {"waves": 2, "batches": 2, "requests": 2, "batch_ok": 2, …},
    "label": {"mode": "per-document", "documents": 3, "waves": 3, "requests": 5,
              "batch_ok": 5, …},
    "links": {"waves": 2, "batches": 2, "requests": 4, "batch_ok": 4, …}
  }
}
```

`waves` is the number of round trips, which is what drives wall time.
`cost_usd` is what was billed, at the tier actually used; `standard_cost_usd`
is what the same responses would have cost synchronously; `saved_usd` is the
difference. For a stage served entirely by the batch they differ by exactly
2x; a request that fell back to a synchronous call counts in `sync_fallbacks`
and narrows the gap. The three are `null` when a response had no price.

The `label` entry carries `"mode"`:

- `"all-at-once"`: closed vocabulary, the usual counters.
- `"per-document"`: open or extending vocabulary, the usual counters (summed
  over every document's stage) plus `documents`, how many were labeled.
- `"sync"`: `--no-batch-label`; the entry is
  `{"skipped": "batch labeling is off (batch_label = false)", "mode": "sync"}`.
 A stage can also
report `{"skipped": "--no-semlinks"}` or
`{"skipped": "every link plan was cached"}`. `plan`, `plan_gaps`, `describe`
and `style` appear only when that call ran (`style` reports
`{"skipped": "no OCR document with a page to style"}` when it is enabled but
nothing needed it).

`extraction extract` and `extraction generate-schema` report one block for the
run, the same counters and cost fields plus `provider` (no `stages`):

```jsonc
"batch": {"provider": "anthropic", "waves": 2, "batches": 2, "requests": 5,
          "batch_ok": 5, "sync_fallbacks": 0, "resubmitted": 0, "failed": 0,
          "batch_ids": ["msgbatch_…", "msgbatch_…"],
          "cost_usd": 0.041, "standard_cost_usd": 0.082, "saved_usd": 0.041}
```

`file add <dir>` reports one such block per stage that ran, keyed
`classification` and `extraction` (the latter with the `docset_ids` it
covered).

**`"tier": "batch"` on usage rows.** Rows in `usage.jsonl` (written under
`--debug`) record which pricing tier was billed, and `cost_usd` on a batch row
is already the batch price. A batch row's `duration_s` includes the time the
request spent waiting in the provider's queue. A scope whose responses span
tiers (some served by the batch, some by synchronous calls) writes one row per
tier, marked `context.tier_split: true`.

## When things fail

- **One request fails inside a batch.** A retryable failure, such as an expired
  request, is resubmitted once in a follow-up wave. If it still fails, or the
  error isn't retryable, that request alone runs synchronously at the standard
  price, and counts in the stage's `sync_fallbacks`.
- **One document or file fails.** It fails the way it would without
  `--batch`, with the same error, and the others carry on: a document whose
  transcription fails is dropped and reported failed; a file whose extraction
  or classification fails gets its error in its result entry.
- **The provider rejects a batch as a whole** (too large, over a queue limit).
  The batch is split in half and each half resubmitted, down to single
  requests; only a single request still rejected runs synchronously. The
  stage's `bisections` counts the splits.
- **A batch create's outcome is unknown** (a timeout or server error after the
  request was sent), or the create is refused at the account's rate limit or
  quota: nothing is resubmitted or run at full price. The wave's other open
  batches are cancelled and the stage fails with `BATCH_EXECUTION_FAILED`.
- **A stage fails as a whole** (every batch refused, polling failed, or a
  batch still unfinished at the polling deadline, the provider's expiry (24
  hours, 48 on Gemini) plus an hour; unlike `--batch-deadline`, passing it is
  a failure). Open batches are cancelled. Documents that had already finished
  keep their results; one still transcribing is dropped, one still labeling is
  written with a `label_error` (under per-document labeling, so is every later
  document; the resume relabels from the failed one onward), and a failed link stage gives each document a
  `link_error` and still writes it. In `extraction extract` and `file add`, a
  file still in flight gets `BATCH_EXECUTION_FAILED` as its entry. Batch mode
  does not silently rerun the whole wave at full price. The run's job ends
  `failed` with every response it received kept, and the payload's `batch`
  block names it (`"job": {"job_id", "status": "failed", "resume"}`):
  `dgml batch resume <job_id>` picks the work up once the provider is back.
- **The process dies mid-wave** (a crash, `kill -9`, a reboot). Its batches
  stay open at the provider. `dgml batch status <job_id>` shows them and the
  dead process's lease (`stale` once it expires, 10 minutes after its last
  renewal; `dgml batch unlock` clears it at once), and `dgml batch resume`
  collects them without submitting anything twice.

## Configuration

| Setting | Effect |
|---|---|
| `--batch` | Turn batch mode on for this run. |
| `--no-batch` (`docset generate`, `docset run`) | Force synchronous, overriding the config. |
| `[generation] batch = true` | Make batch mode the default for `docset generate` and `docset run` in this workspace. Anything but a boolean is `GENERATION_CONFIG_INVALID`. |
| `DGML_GENERATION__BATCH=true` | The same, from the environment (`true`/`false`, `1`/`0`, `yes`/`no`). |
| `--no-batch-label` (`docset generate`) | Label with ordinary synchronous calls under `--batch` (everything else still batches). `--batch-label` forces batch labeling over a `false` config. Needs `--batch`. |
| `[generation] batch_label = false` | Make synchronous labeling the default under batch mode (default `true`; `DGML_GENERATION__BATCH_LABEL`). Anything but a boolean is `GENERATION_CONFIG_INVALID`. |
| `--batch-poll-interval SECONDS` | Seconds between batch status checks (default 30). |
| `--no-wait` | Submit the wave and exit; continue with `dgml batch resume <job_id>`. |
| `--job JOB_ID` | Continue an existing job (what `dgml batch resume` passes). |

## Measuring before and after

To compare a synchronous and a batch run on the same documents, run each with
`--debug`, then total cost by `tier` and `operation`:

```bash
jq -s 'group_by([.tier // "standard", .operation])
       | map({tier: (.[0].tier // "standard"), operation: .[0].operation,
              rows: length, cost_usd: (map(.cost_usd // 0) | add)})' \
   <workspace>/usage.jsonl
```

The payload's `batch` block reports the batched stages' cost without
`--debug`; synchronous stages are in `usage.jsonl`.
