# Custom extractors

`dgml extraction extract` runs three phases: a model reads the values and
their page numbers, code matches each value to the page's words, and a model
boxes what code could not. A **custom extractor** replaces all three for the
docsets bound to it: an `[extractors.<name>]` table names a class, a docset
names the extractor it uses, dgml hands the class one file at a time (or the
whole run under `--batch`), and it returns the values with their boxes. dgml
then runs what it runs after its own phases: provenance normalization, box
verification against the text layer, the drop of values no box supports, the
`dg:extraction` write, and the usage row and stats.

There is no bundled extractor. dgml's own pipeline is what runs for a docset
bound to none, and what a run falls back to when the docset's extractor fails.

## Configuring an extractor

Each extractor is a table under `[extractors]`, keyed by a name you choose:

```toml
[extractors.contract]
provider = "acme.extractors:ContractExtractor"     # module.path:ClassName
fallback = true                                   # default; false fails the file instead
max_concurrency = 5                               # default; files in flight under --batch
model = "my-model"                                # the class's own options follow

[extractors.contract_eu]
provider = "acme.extractors:ContractExtractor"     # the same class, other options
model = "my-eu-model"
```

`provider`, `fallback` and `max_concurrency` are dgml's keys. Every other key
reaches the class's `parse_config` as `config.options`; the class lists the
keys it accepts in `config_fields`, and any other is refused with
`EXTRACTOR_CONFIG_INVALID`. The config layers merge each table key by key, so
a workspace can override one key of an extractor defined in the user config,
and `DGML_EXTRACTORS__CONTRACT__MODEL` overrides `model` of `contract` from the
environment.

In a library, the same tables come from `Configuration.build`:

```python
from dgml_core.configuration import Configuration, Extractor

cfg = Configuration.build(
    identity=..., storage=..., models=...,
    extractors={
        "contract": Extractor(
            provider="acme.extractors:ContractExtractor",
            fallback=False,
            options={"model": "my-model"},
        ),
    },
)
```

### Extractor names

The name is a label for the table, not the provider's package or class: it is
what a docset is bound to, so the class can move or be renamed without
touching any docset, and one class can run under several names with different
options.

A name follows the same rule as a File or DocSet id: 3 to 40 characters using
only lowercase letters, digits, hyphens and underscores, and starting with a
letter or digit (`contract`, `acme_contract`, `acme-contract`, `2024_contract`).
It also has no double underscore and no underscore at the end.
A name that breaks the rule is refused with `EXTRACTOR_CONFIG_INVALID` in the
config and `INVALID_ARGUMENT` when a docset is bound to it; the message
suggests a fixed name where one exists (`try 'acme-contract'`).

A `.` is not allowed because TOML reads it as nesting. Uppercase is not
allowed because the `DGML_EXTRACTORS__<NAME>__<KEY>` environment override
ignores case. A name with `-` can be overridden from the environment only
when a process sets the variable (`env`, a container's environment,
`os.environ`): a shell cannot `export` a variable whose name has `-`. A
double underscore and an underscore at the end are not allowed because `__`
separates the levels of the variable's name.

### Binding a docset

A docset's `extractor` field holds the name of the extractor its files are
extracted with, or `null` for dgml's own pipeline:

```bash
dgml docset create --name Contracts --extractor contract
dgml docset update <docset_id> --extractor contract_eu
dgml docset update <docset_id> --clear-extractor
```

```python
store = DocSetStore(ws)
ds = store.create("Contracts", extractor="contract")
store.update(ds.id, extractor="contract_eu")
store.clear_extractor(ds.id)
```

Binding does not check the name against the config, since machines that share
a docstore can configure different extractors; a name this workspace's config
does not define is bound with a WARNING. Extracting from a docset bound to a
name the config does not define fails with `EXTRACTOR_NOT_CONFIGURED` before
the file is read, and never falls back.

The binding is the only way to choose a docset's extractor. Every extraction
reads it again, so setting `GroundedConfig.extractor` yourself has no effect:
define the extractor under `extractors` and bind the docset to its name. To
turn the fallback off for one call, pass `extractor_fallback=False` to
`extract_file` or `extraction_config`.

### When the tables are checked

The checks happen in two stages.

- **At config load**, by every command that extracts (`extraction extract` and
  the auto-extraction of `docset add-file`, `file add --auto-classify`,
  `cluster` and `docset run`), dgml checks what it owns in every table: the
  name, `provider` being set, `fallback` and `max_concurrency`. A table no
  docset uses is checked too, so a malformed one fails every value
  extraction in the workspace. Schema generation does not read
  `[extractors]`, so it is not affected.
- **When a docset bound to the extractor is extracted**, dgml imports the
  class, runs its `parse_config` and reads the `[models]` keys its
  `api_key_providers` asks for. A module that fails to import, whatever it
  raises, or options the class rejects fail only the docsets bound to that
  extractor. A table no docset uses is never imported.

`--values-model` and `--values-effort` override the values model, which only
dgml's own pipeline uses, so for a docset bound to an extractor they affect
the fallback alone. An extractor's model is its own option in the table.

## Writing your own extractor

1. `pip install dgml-core` (or `pip install dgml`, which pulls it in).
2. Subclass `ValueExtractor`:

   ```python
   from typing import ClassVar

   from dgml_core import ExtractionRequest, ExtractorConfig, ExtractorOutput, ValueExtractor
   from dgml_core.errors import ExtractorConfigInvalid, ExtractorFailed


   class ContractExtractor(ValueExtractor):
       name: ClassVar[str] = "contract"
       config_fields: ClassVar[frozenset[str]] = frozenset({"model"})

       @classmethod
       def parse_config(cls, config: ExtractorConfig) -> ExtractorConfig:
           if not isinstance(config.options.get("model"), str):
               raise ExtractorConfigInvalid("extractor.model is required")
           return config  # must return it

       def __init__(self, config: ExtractorConfig) -> None:
           self.model = config.options["model"]  # lazy-import any SDK here

       def extract(self, request: ExtractionRequest) -> ExtractorOutput:
           pdf = request.pdf()
           words = request.page_words(1)["words"]
           ...
           return ExtractorOutput(values=values, model=self.model)
   ```

3. Make the class importable by the interpreter running `dgml`.
4. Define it under a name (`[extractors.contract] provider = "…"`) and bind the
   docsets that use it to that name.

A dotted `provider` path runs code from your config, as you, the same trust
model as `[ocr]`, `[conversion]` and `[storage]`.

### API keys

An extractor that calls a model provider can use the key already configured
for dgml's own models instead of taking its own. List the providers in
`api_key_providers`, and read each key in `__init__` with `config.api_key`:

```python
from dgml_core import Provider


class ContractExtractor(ValueExtractor):
    api_key_providers: ClassVar[frozenset[Provider]] = frozenset({Provider.ANTHROPIC})

    def __init__(self, config: ExtractorConfig) -> None:
        self.client = anthropic.Anthropic(api_key=config.api_key(Provider.ANTHROPIC))
```

The keys come from the `[models]` provider keys, `anthropic_api_key`,
`google_api_key` and `openai_api_key`, or their `_api_key_env` forms
(`Models(anthropic_api_key=...)` in a `Configuration.build`):

- dgml passes only the providers the class lists. A provider outside
  `anthropic`, `google` and `openai` is refused with
  `EXTRACTOR_CONFIG_INVALID` when the config is loaded.
- dgml reads only the keys of the providers some defined extractor lists. A
  malformed key of one of them (empty, or both forms set) fails the config
  load with `MODELS_CONFIG_INVALID`; other providers' keys are not checked
  here.
- An `_api_key_env` form is read from the environment when the extractor is
  built. A variable that is not set passes no key and logs a WARNING, once
  per process for each extractor name.
- A provider with no key configured is left out, and `config.api_key`
  returns `None`. Passing `None` to the provider's SDK makes it read its own
  environment variable. An extractor that cannot run without a key raises
  `ExtractorFailed`.
- `parse_config` never sees a key; `config.api_keys` is empty there.
- Keys never appear in the config's `repr`, the stats file, the usage rows,
  the DGML or a batch job's records.

A key goes only to its provider's own API. Send it nowhere else, and take a
key for any other service as one of the class's own options.

### The request

An `ExtractionRequest` is one file against one docset:

| Field or method | What it is |
| --- | --- |
| `docset_id` | The docset the file is extracted against. |
| `file_id`, `original_filename`, `page_count` | The file. |
| `schema_rnc` | The docset schema as stored (RELAX NG compact). |
| `schema` | The same schema as JSON Schema, the shape the values tree follows. |
| `vocab` | The parsed schema dgml validates the output against. |
| `guidance` | The docset's extraction guidance, or `None`. |
| `pdf()` | The stored PDF bytes. |
| `page_words(page)` | The page's words with boxes in page-image pixels, as the `get_page_words` tool returns them; empty `words` when the page has no text layer. |
| `page_image(page)` | `(key, bytes)` of the rendered page image, or `None`. |
| `page_size(page)` | `(width, height)` in pixels of that image, the space every box is in; `None` when unknown. |

The accessors read the workspace on each call and cache nothing. They are the
whole content contract: there is no `Workspace` on the request, and nothing
on it writes.

### The output

`ExtractorOutput(values=None, model=None, usage=None, stats=None, tool_calls=0, *, xml=None)`.

An output sets exactly one of `values` and `xml`. Nothing is declared up
front: dgml reads the form from each output, so one extractor can return a
tree for one file and XML for the next.

`values` is the values tree, the shape `dgml extraction get-values` prints
and `dgml_core.extraction_xml.dgml_xml_to_values` reads back. A field is a
leaf dict, a container a dict, a collection a list of entries. Every leaf is:

```json
{
  "text": "$1,234.56",
  "value": "1234.56",
  "locations": [{"page_number": 2, "bounding_box": [412, 1088, 530, 1112]}]
}
```

- `text` is the span as printed. `value` is optional, the normalized form (an
  enum token, an ISO date, a plain number), written as `dg:value` when it fits
  the field's declared type.
- `locations` lists where the text is printed: a 1-based `page_number` and a
  `bounding_box` of four integers `[left, top, right, bottom]` in the pixel
  space of `page_size(page)`. Every printed value must be boxed; dgml never
  boxes a value from a page number alone.
- A value the page does not print has no `locations` and a `method`:
  `calculated` or `inferred` with `inputs` naming the values used
  (`"LineItems[2].Amount=$27.05"`) or `evidence` listing printed text used
  (`{"text": ..., "locations": [...]}`), or `defaulted` with nothing else.
  A value printed in part carries both `locations` and `inputs`.
- A `calculated` value may carry `calculation`: the XPath 3.1 expression that
  computes its `value` from what it used, written as `dg:calculation`
  (DGML 0.72).
  - `$in` is the sequence of what the value used, in `dg:inputs` order: its
    `inputs` in the order returned, then its `evidence` items in the order
    returned. Refer to them as `$in[1]`, `$in[2]`, and so on.
  - dgml writes the expression as returned. It does not evaluate or parse it.
  - Return only inputs that resolve. dgml cannot tell which inputs the
    expression reads, so when it drops one (an input that names nothing, a
    value it dropped, an `evidence` item with no box) it leaves
    `dg:calculation` out for that value. The value, its other inputs and
    `dg:method="calculated"` are still written, and the drop is counted in
    `dropped_inputs`. An input dgml re-points keeps the expression.
  - The expression reads each input's typed value, not its text. A field
    gets its type from the schema. An `evidence` item read as a number or a
    date carries `type` (`"decimal"`, an XSD type name with no prefix), and
    `value` (`"118.92"`) when its text is not already that value (`$118.92`).
    Both are written as the chunk's `xsi:type` and `dg:value` exactly as
    returned. Without `type` the item is read as a double in arithmetic.
  - It is written only with `dg:method="calculated"`. A value with
    `locations` is printed, and is written with neither.

`usage` is the extractor's cost and token totals in the `usage.jsonl` keys
(`cost_usd`, `prompt_tokens`, `completion_tokens`, `total_tokens`,
`cache_read_tokens`, `cache_creation_tokens`), merged into the run's totals
even after a fallback. `stats` is free-form JSON carried as
`extractor.details` in the stats file. Neither can fail the file: a malformed
block is dropped with one WARNING.

### Returning DGML XML

An extractor that already renders DGML returns it as `xml` (keyword-only)
and needs nothing from dgml-core beyond the contract types:

```python
return ExtractorOutput(xml=xml_bytes, model=self.model)
```

dgml converts the document to the values tree, as `dgml_xml_to_values` does
with the docset's vocabulary, then checks and writes that tree exactly as it
does one returned as `values`. The DGML dgml writes is its own rendering of
the tree, not the document you returned. Provide:

- A well-formed document whose root has a `dg:extraction` child, or is one.
  The rest of the document is ignored. A document with no `dg:extraction` is
  refused, not read as "nothing found".
- The `dg` prefix bound to `http://dgml.io/ns/dg#`. Field elements are
  matched to the schema by local name, whatever their namespace.
- No DOCTYPE.
- `bytes`, or `str` with no encoding declaration.
- `dg:origin` boxes as `page left top right bottom`, whole pixels of
  `page_size(page)`, several boxes separated by `;`. dgml does not rescale. A
  box that is not five whole numbers is refused.
- Each value's text directly in its element, with no child elements (refused).
  Comments and processing instructions are ignored.
- Evidence as `dg:chunk` elements with an `xml:id`, holding text only (a
  child element is refused), each named by the `dg:inputs` of the value that
  uses it. They go inside `dg:extraction`, outside any value's element. A
  chunk elsewhere in the document is not read as evidence, and a reference to
  it stays as written. A chunk a `dg:calculation` reads as a number or a date
  carries `xsi:type`, and `dg:value` whenever its text is not already the
  value (DGML 0.72, §13 rule 7).
- Every `xml:id` unique and a valid XML name, so not one that starts with a
  digit. Another is refused as not well formed.

| In your XML | In the DGML dgml writes |
| --- | --- |
| Text, `dg:value`, `dg:origin`, `dg:method` | Kept, after the checks below. |
| `dg:inputs` | Kept: a reference to a field becomes its path, one to a `dg:chunk` becomes `evidence`, and both are written again, fields first and then chunks. A reference to an id the document lacks stays as written. |
| `dg:calculation` | Kept as written, on a value with `dg:method="calculated"` and no `dg:origin`, while every input it was written against is kept (see below). On any other value the output is refused. |
| `xsi:type` on a field | Not read. dgml writes the type the docset's schema declares for the field, or the one it detects in the text. |
| `dg:value` and `xsi:type` on a `dg:chunk` | Kept as written: no schema declares a chunk's type. The type is written with no prefix, so `xs:decimal` becomes `decimal` when `xs` is bound to XML Schema. A type under any other prefix is left out. |
| `xml:id` | Not kept. dgml gives the elements a `dg:inputs` names ids it derives from their paths. |

A value with `dg:calculation` is the exception to the `dg:inputs` and `xml:id`
rows. Its expression counts on the order of `dg:inputs` (`$in[1]`) and on the
ids of its inputs (`$<xml:id>`), so dgml writes both as you gave them:

- Its `dg:inputs` keeps your order, with fields and chunks in any order.
- The fields and chunks it names keep your `xml:id`.
- This holds while dgml writes every one of its inputs. When dgml drops one (a
  reference that names nothing in the document, or a value or chunk that is
  dropped), it writes the rest fields first and with its own ids, and leaves
  `dg:calculation` out: `$in[2]` and `$<xml:id>` would no longer name what
  they did. The value keeps `dg:method="calculated"`.
- An id is unique in the file dgml writes. An input whose id the file's
  generated document tree already holds gets dgml's id, and the value's
  `dg:calculation` is left out for the same reason.
- An id of yours that is kept always names the input you gave it to. Where it
  is also the id dgml derives for another element, that element's id gets a
  suffix (`vendor--2`).
- A chunk that two values with `dg:calculation` name is written once, under
  your id, and both `dg:inputs` reference it. A value without
  `dg:calculation` that names the same chunk gets its own copy, under dgml's
  id.

Beyond the refusals above, dgml reads from `dg:extraction` only what the
conversion recognises: the schema's elements, their text and the attributes in
the table above. Anything else is ignored with no error, where the values form would
refuse it, so check the values written and `dropped_unboxed` while you develop
an extractor. In particular:

- Only the first `dg:extraction` is read.
- A nested element the schema does not declare is left out. A top-level one
  is refused, as is a top-level `dg:chunk` that no `dg:inputs` names.
- A `dg:method` that is not one of the three is not read. The value then
  reads as `inferred` when it has `dg:inputs` and no box, and as having no
  method otherwise. A value with no box and no method reads as printed with
  no box, and is dropped as unsupported.
- Where an element repeats and the schema declares one, the last is taken.
- A `dg:inputs` reference that names nothing (an id the document lacks, or a
  chunk outside `dg:extraction`) is not an error. A value with no box and no
  reference that resolves is dropped as unsupported.

### What dgml checks

The output is validated before anything else touches it; a failure is
`EXTRACTOR_OUTPUT_INVALID`, listing up to ten problems with their paths:

1. It is an `ExtractorOutput` that sets one of `values`, a JSON-serializable
   dict, and `xml`, a document dgml can read (see "Returning DGML XML"). An
   `xml` output is converted here, and rules 2 to 4 apply to its tree, with
   the same paths.
2. The tree follows the vocabulary strictly: root keys are schema roots, a
   field is a dict, a container a dict, a collection a list of dicts, a
   choice one of its alternatives, and an unknown key is an error. An empty
   tree, or roots set to `null`, is a legal "nothing found".
3. Each leaf: `text` is a string; `value`, if present, a string; `method` one
   of `calculated`, `inferred`, `defaulted`; `inputs` a non-empty list of
   non-empty strings; `evidence` a list of `{text, locations}`, where an
   item's `value`, if present, is a string and its `type` an XSD type name
   with no prefix; `calculation`, if present, a non-empty string on a leaf
   whose `method` is `calculated`.
4. Each location: `page_number` in `1..page_count`; `bounding_box` four
   integers with `left < right` and `top < bottom`, inside the page's pixel
   size when it is known.

The tree then gets the normalization dgml's own phase-1 output gets, and the
box verification: where the page has a text layer, the words under each box
must read as the leaf's `text` (letters and digits, case-insensitive); a box
that does not is moved to the one exact match on its line or rejected, and a
printed value left with no box is dropped, as dgml's own are (listed in
`dropped_unboxed`). `grounded.keep_unboxed_values` does not keep it: that
setting keeps values grounding never boxed, not values the page's own text
contradicted. The stats count `snapped_boxes`, `rejected_boxes` and
`dropped_unboxed_values`. A rejected box is the only
way a printed value of yours reaches that step with no box: one returned
without a box fails rule 4, and `locations: []` names no page, so the value
reads as bare and is dropped as unsupported. An extractor that checks its
own boxes, and may return a normalized `text` the page does not print, sets
`verifies_boxes: ClassVar[bool] = True`: dgml then runs the check on a copy,
keeps the counts, and writes the boxes as returned (`boxes_verified:
applied | reported` in the stats).

### `extract_many` and `--batch`

Under `--batch` dgml calls `extract_many(requests, max_concurrency=...)` once
per extractor, with every file of the run whose docset is bound to it, and
batches only the model requests it still makes itself, phase 1 and 3 for the
files that fell back and the files of docsets bound to no extractor. The default `extract_many`
runs `extract` on a thread pool of `max_concurrency` workers, so `extract`
must be thread-safe. Override it to submit the run to your own provider's
batch API, returning one outcome per request in request order: an output, or
the exception that request failed with. The call blocks; under `--no-wait`
the command exits only after it returns.

When every docset of the run is bound to an extractor with `fallback = false`,
dgml makes no model request of its own, so `--batch` does not need the values
model to have a batch backend or a key, and the `batch` block is all zeros
with `"provider": null`.

In job mode each accepted output is recorded under the job
(`inputs/extractor/<docset>/<file>.json`, with the extractor's name), so a
resumed run replays it and never calls the extractor for that file again. The
record holds the values tree, converted from an `xml` output, never the XML. A
failed or rejected output is not recorded: the resume calls the extractor
again, and takes its tree if it succeeds or replays the fallback's phase 1 if
not.

A resume reads the docset's binding again, as it reads the config again, and
extracts with the extractor the docset is bound to by then. A record that
names another extractor is not replayed, so after a docset is rebound mid-job
the resume calls the new extractor for every file of that docset, including
the files the earlier extractor already handled.

### Failure and fallback

- A config error (`EXTRACTOR_CONFIG_INVALID`): a bad name, a bad dotted path,
  a class that is not a `ValueExtractor` or is abstract, `parse_config` raising
  or returning `None`, an unknown option key. A malformed table or name is
  raised at config load, for any table, used or not. A class or option problem
  is raised when a docset bound to the extractor is extracted, for that
  docset's files only. Never falls back, and neither does a malformed
  `[models]` key pair of a provider the class asks for (`MODELS_CONFIG_INVALID`).
  The message starts with the table (`'extractors.contract': …`).
- A docset bound to a name the config does not define
  (`EXTRACTOR_NOT_CONFIGURED`). Raised before the file is read. Never falls
  back.
- The extractor raising (`EXTRACTOR_FAILED`), from `__init__` or `extract`,
  whatever the exception. Raise `ExtractorFailed` for a failure you detect.
- Invalid output (`EXTRACTOR_OUTPUT_INVALID`).

With `fallback = true` (the default) the last two run the file through dgml's
own pipeline instead, logged as a WARNING naming the extractor and the files
(`--verbose` names every file). With `fallback = false`, or
`--no-extractor-fallback` on `extraction extract`, the file fails with
`extractor <name> failed: <detail>`, where the detail is the
`ExtractorFailed` or `ExtractorOutputInvalid` message, or the type and
message of any other exception; the error carries the run's usage and stats.
An interrupt never falls back.

With `fallback = true` the values model's key is resolved before the extractor
runs, so an `_api_key_env` naming an unset variable, whether `values_api_key_env`
or the `[models]` key of the values model's provider, fails every file with
`AUTH_ERROR` before the extractor is called, even the files it would have
handled: a run whose fallback cannot work never pays for the extractor. With
`fallback = false` the key is not read.

### What the result says

- `extractor`, on the CLI payloads, the `extraction` block of the assignment
  commands, the usage row's `context` and `ExtractionResult.extractor`, is the
  name of the extractor whose values were written, `null` after a fallback.
  The key is present only when the docset is bound to an extractor.
- `model` is what produced the values: the extractor's reported model (or its
  provider path), or the values model after a fallback. On a failed run, in
  the stats file, the usage row, a failed multi-file entry or auto-extraction
  block and the error's `stats`, it is what ran: the values model when the
  fallback ran, whatever its outcome, and `null` when the extractor failed and
  no fallback ran. A multi-file run's top-level `model` is the values model.
- The `dg:extraction` element does not name the extractor. Each value's
  provenance (`dg:origin`, `dg:inputs`, `dg:method`) says how it is supported
  whoever produced it, and which extractor ran is in the result, the usage row
  and the stats file.
- The stats file (`--debug`) gains an `extractor` block: `name`, `provider`, `model`,
  `outcome` (`ok`, `failed`, `invalid`), `error`, `fell_back`, `duration_s`,
  `tool_calls`, `locations`, `boxes_verified`, `usage` and `details`. When the
  extractor's values were taken, `phases.phase1` holds the extractor's time
  and usage, the phase-3 counters are zero, and `locations` counts the boxes
  in its tree rather than phase-1 value-page entries, so the count is not
  comparable with dgml's own runs.

### Logging

Log through `self.log()`, the `dgml_core.extractor.<name>` logger the CLI
routes to stderr (WARNING by default, INFO under `--verbose`). A logger under
your own module's name is not shown. Never write to stdout, which is the CLI's
JSON surface, and never configure handlers or levels.

## Troubleshooting

| Message | Cause |
| --- | --- |
| `extractor name … is not well formed: it must be 3 to 40 characters …` | The table name or the `--extractor` value breaks the naming rule; use the suggested name. |
| `docset … is bound to extractor '…', which this workspace's config does not define` | Add an `[extractors.<name>]` table, or unbind the docset with `dgml docset update <docset_id> --clear-extractor`. |
| `extractor provider must be a dotted path` | `provider` has no `:`. Use `module.path:ClassName`. |
| `could not import extractor module …` | The module is not importable by the interpreter running `dgml`. |
| `… is not a ValueExtractor subclass` | The path resolved to something else. |
| `… resolved to abstract class …` | The class misses `parse_config`, `__init__` or `extract`. |
| `….parse_config must return an ExtractorConfig` | Your `parse_config` validated but did not `return config`. |
| `….parse_config raised <Type>: …` | Your `parse_config` raised that exception. |
| `'extractors.<name>': unknown fields in 'extractors' for provider …` | An option not in `config_fields`. |
| `extractor … failed: extractor output is invalid (N problems): …` | See "What dgml checks"; each problem names its path. |
| `extractor … failed: ExtractorOutput.xml …` | The XML is not well formed (an `xml:id` that is not a unique XML name included), has a DOCTYPE, is `str` with an encoding declaration, or has no `dg:extraction` element, which is also what a `dg` prefix bound to another namespace gives. See "Returning DGML XML". |
| `extractor … failed: ExtractorOutput sets both values and xml` (or `neither`) | Set exactly one. |
| `chunk: unknown key` for an `xml` output | A top-level `dg:chunk` is named by no `dg:inputs`. |
| `extractor … failed: <Type>: …` | The extractor raised that exception, with no fallback. |
| `extractor … failed … extracted with dgml's own pipeline instead` | A fallback. The error is in the message and in the stats block. |
