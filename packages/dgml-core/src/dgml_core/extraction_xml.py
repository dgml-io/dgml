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

"""Serialize extracted values into a ``dg:extraction`` element and back.

The grounded-extraction engine produces a values tree that mirrors the docset
schema: a leaf is ``{"text": ..., "value"?: ..., "locations": [{"page_number",
"bounding_box"}]}`` (``value`` is the model's normalized form — for enum fields
the schema token, validated against the enum before it becomes ``dg:value``),
a container is a dict of child fields, and a collection is a list of such dicts.

Provenance follows DGML 0.71 (see :mod:`dgml_core.dg_refs`). A leaf may name
the other values it used — ``"inputs": [dotted paths]`` — and, when the page
doesn't print it, say how it was produced — ``"method": "calculated" |
"inferred" | "defaulted"``. That gives four cases:

* ``locations`` only — read from its printed text;
* ``locations`` + ``inputs`` — printed in part ("3/1"), completed from the
  inputs (the commencement year);
* ``inputs`` + ``method`` (``calculated`` or ``inferred``) — not printed,
  derived from the inputs;
* ``method: "defaulted"`` — a producer default, with no inputs.

``locations`` serialize as ``dg:origin`` boxes, ``inputs`` as ``dg:inputs``
(``"#id; #id"``), ``method`` as ``dg:method``, and an unprinted leaf always
carries ``dg:value``. A ``calculated`` leaf may also carry ``"calculation"``,
the XPath 3.1 expression it was computed with (DGML 0.72), which serializes as
``dg:calculation`` exactly as given, or not at all once an input it was
written against is not written. Each referenced element gets a stable ``xml:id`` derived
from its path so the ``dg:inputs`` targets resolve within the file. (The tree
of an extractor's XML output instead keeps the ``dg:inputs`` order and the ids
that XML had, for a leaf with ``calculation``: see ``SUPPLIED_INPUTS_KEY``.) The 0.7
form (``dg:origin="computed"`` + ``dg:itemprop="computedFrom"``/``dg:href``)
is never written, and is read as its 0.71 equivalent.

Per spec §13, extracted values live inside the **core DGML file** as a
``<dg:extraction>`` element — a direct child of the root ``dg:chunk`` — holding
the schema's fields as ``docset:`` elements, each with its text content, a
``dg:origin`` built from the grounded locations, and (where the text normalizes)
an ``xsi:type`` + ``dg:value``. Two cases:

* **full-extraction** — the file already has a generated document tree;
  :func:`embed_extraction_into` adds/replaces the ``dg:extraction`` sibling.
* **extraction** — no document tree yet; :func:`standalone_extraction_doc`
  writes a minimal ``dg:chunk`` holding only the ``dg:extraction`` element.

:func:`dgml_xml_to_values` re-derives the values-shape JSON the CLI returns when
a caller asks for ``--format json``.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Any, NamedTuple, TypeVar

from lxml import etree  # type: ignore[import-untyped]

from .dg_refs import (
    CALCULATION_ATTR,
    INPUTS_ATTR,
    METHOD_ATTR,
    METHODS,
    ORIGIN_ATTR,
    SUPPLIED_INPUTS_KEY,
    ValueMethod,
    effective_inputs,
    effective_method,
    effective_origin,
    format_refs,
    is_legacy_computed,
    parse_ref,
)
from .extraction_schema import Tag, Vocabulary, parse_invariant, resolve_invariant_path
from .generation.semantic_transform import _detect_value_type
from .matching import (
    REJECTED_KEY,
    LeafPath,
    get_at_path,
    is_unprinted_leaf,
    parse_path,
    path_to_str,
    walk_all_leaves,
    walk_input_leaves,
)

DG_NS = "http://dgml.io/ns/dg#"
XSI_NS = "http://www.w3.org/2001/XMLSchema-instance"
XSD_NS = "http://www.w3.org/2001/XMLSchema"
XML_NS = "http://www.w3.org/XML/1998/namespace"

_NSMAP_BASE = {"dg": DG_NS, "xsi": XSI_NS}
EXTRACTION_TAG = f"{{{DG_NS}}}extraction"
CHUNK_TAG = f"{{{DG_NS}}}chunk"


# ── values tree → DGML XML ───────────────────────────────────────────────────


def _origin_from_locations(locations: Any) -> str | None:
    """Build a ``dg:origin`` value from a grounded_field ``locations`` array.

    ``"<page> <x1> <y1> <x2> <y2>"`` per box, ``;``-joined for multi-box spans —
    the same format :mod:`dgml_core.xml_grounding` emits. Returns ``None`` when
    no usable box is present.
    """
    if not isinstance(locations, list):
        return None
    boxes: list[str] = []
    for loc in locations:
        if not isinstance(loc, dict):
            continue
        page = loc.get("page_number")
        box = loc.get("bounding_box")
        if not isinstance(page, int) or not isinstance(box, list) or len(box) != 4:
            continue
        try:
            coords = " ".join(str(int(c)) for c in box)
        except (TypeError, ValueError):
            continue
        boxes.append(f"{page} {coords}")
    return "; ".join(boxes) if boxes else None


def _typed_value(text: str, value_type: str) -> tuple[str | None, str | None]:
    """Normalize *text* to (xsi_type, dg_value) for a schema-declared datatype.

    The schema's declared type wins over heuristic detection, so
    ``xsd:integer`` on "181 CREDITS" yields ``dg:value="181"``.
    """
    if value_type == "integer":
        # Strip thousands separators first so "8,500" → "8500", not "8"
        # (mirrors the decimal branch below).
        m = re.search(r"-?\d+", text.replace(",", ""))
        return ("integer", m.group()) if m else (None, None)
    if value_type == "decimal":
        m = re.search(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
        return ("decimal", m.group()) if m else (None, None)
    # Dates/booleans/etc.: reuse the detector's normalization, keep declared type.
    _, dg_value, _ = _detect_value_type(text, extra_formats=False)
    return (value_type, dg_value if dg_value is not None else text.strip())


# ── value provenance: inputs and method (DGML 0.71) ──────────────────────────

_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def _id_for_path(path: LeafPath) -> str:
    """A stable ``xml:id`` for a values-tree path: ``("LineItems", 0,
    "Quantity")`` → ``"line-items-0-quantity"``. Paths are unique within a
    tree, so the ids are too."""
    parts = [
        str(seg) if isinstance(seg, int) else _CAMEL_SPLIT_RE.sub("-", seg).lower() for seg in path
    ]
    ncname = "-".join(parts)
    if not ncname or not (ncname[0].isalpha() or ncname[0] == "_"):
        ncname = f"v-{ncname}"
    return ncname


class _SuppliedRef(NamedTuple):
    """One entry of a leaf's ``SUPPLIED_INPUTS_KEY``."""

    xml_id: str
    evidence: bool


@dataclass(frozen=True)
class _RefIds:
    """The ``xml:id``\\s one write assigns. ``elements`` has one for every
    path some leaf names as an input. ``chunks`` has one for every evidence
    chunk, by ``(leaf path, n)`` for the leaf's n-th boxed item. ``shared``
    holds the chunks another leaf's chunk stands for: they name its id in
    ``dg:inputs`` and emit no ``dg:chunk`` of their own."""

    elements: dict[LeafPath, str] = field(default_factory=dict)
    chunks: dict[tuple[LeafPath, int], str] = field(default_factory=dict)
    shared: frozenset[tuple[LeafPath, int]] = frozenset()


# What gets an id: ``(path, None)`` for the element at a path, ``(leaf path,
# n)`` for the chunk of that leaf's n-th boxed evidence item.
_IdTarget = tuple[LeafPath, int | None]

# A supplied id dgml writes back: letters, digits, ``_``, ``-`` and ``.``, not
# starting with a digit, ``-`` or ``.``. That is an NCName, so it is a valid
# ``dg:inputs`` reference and a valid variable name. An evidence chunk's
# ``xsi:type`` is held to the same form: a type name with no prefix.
_NCNAME_RE = re.compile(r"[^\W\d][\w.\-]*")

# What two evidence chunks must share to be one chunk: text, ``dg:origin``,
# ``xsi:type`` and ``dg:value``.
_ChunkContent = tuple[str, str, str | None, str | None]

_T = TypeVar("_T")


def _generated_id(target: _IdTarget) -> str:
    """The id dgml gives *target* when it keeps no supplied one."""
    path, n = target
    base = _id_for_path(path)
    return base if n is None else f"{base}--in-{n}"


def _writes_calculation(value: dict[str, Any]) -> bool:
    """True for a leaf whose ``calculation`` is written as ``dg:calculation``
    (when its inputs resolve): unprinted, ``calculated``, and a non-blank
    string."""
    calculation = value.get("calculation")
    return (
        is_unprinted_leaf(value)
        and value.get("method") == ValueMethod.CALCULATED
        and isinstance(calculation, str)
        and bool(calculation.strip())
    )


def _boxed_evidence(value: dict[str, Any]) -> list[tuple[dict[str, Any], str]]:
    """Each ``evidence`` item of *value* that emits a ``dg:chunk``, with its
    ``dg:origin``: an item with a box, on a value that is not ``defaulted``."""
    evidence = value.get("evidence")
    if not isinstance(evidence, list) or value.get("method") == ValueMethod.DEFAULTED:
        return []
    return [
        (item, origin)
        for item in evidence
        if isinstance(item, dict)
        and (origin := _origin_from_locations(item.get("locations"))) is not None
    ]


def evidence_type(item: dict[str, Any]) -> str | None:
    """The ``xsi:type`` an evidence item's chunk carries: its ``type`` when
    that is an XSD type name with no prefix (``decimal``). dgml binds no
    prefix for XML Schema in the file it writes, so another form names no
    type there and is not written."""
    xsi_type = item.get("type")
    return xsi_type if isinstance(xsi_type, str) and _NCNAME_RE.fullmatch(xsi_type) else None


def _evidence_value(item: dict[str, Any]) -> str | None:
    """The ``dg:value`` an evidence item's chunk carries: its ``value``, as
    given. A ``dg:calculation`` reads it in place of the chunk's text."""
    dg_value = item.get("value")
    return dg_value if isinstance(dg_value, str) else None


def _chunk_content(item: dict[str, Any], origin: str) -> _ChunkContent:
    return (str(item.get("text", "")), origin, evidence_type(item), _evidence_value(item))


def _kept_supplied_inputs(
    value: dict[str, Any], fields: int, chunks: int
) -> list[_SuppliedRef] | None:
    """*value*'s ``SUPPLIED_INPUTS_KEY`` entries, when the writer keeps them.

    It keeps them when ``dg:calculation`` is written and every input the list
    names is still there: *fields* of the leaf's ``inputs`` resolve, *chunks*
    of its ``evidence`` items have a box, and those are all of both lists and
    as many as the entries name. ``None`` otherwise, and for a malformed
    list: dgml then writes its own order and ids, as for a leaf with no such
    key. An input dgml dropped has already made the expression stale, so
    there is nothing left to keep it true to, and ``dg:calculation`` is not
    written (:func:`_calculation_reads_what_is_written`)."""
    if not _writes_calculation(value):
        return None
    raw = value.get(SUPPLIED_INPUTS_KEY)
    if not isinstance(raw, list):
        return None
    kept: list[_SuppliedRef] = []
    for entry in raw:
        if not isinstance(entry, dict):
            return None
        xml_id, evidence = entry.get("id"), entry.get("evidence")
        if not isinstance(xml_id, str) or not isinstance(evidence, bool):
            return None
        kept.append(_SuppliedRef(xml_id, evidence))
    named_chunks = sum(1 for ref in kept if ref.evidence)
    held = tuple(
        len(entries) if isinstance(entries := value.get(key), list) else 0
        for key in ("inputs", "evidence")
    )
    if not held == (fields, chunks) == (len(kept) - named_chunks, named_chunks):
        return None
    return kept


def _calculation_reads_what_is_written(
    value: dict[str, Any], written: Sequence[str], kept: Sequence[_SuppliedRef] | None
) -> bool:
    """True when *value*'s expression still reads the inputs it was written
    against, given *written*, the ``#id`` references its ``dg:inputs`` gets.

    The expression names its inputs by position (``$in[n]``) and by id
    (``$<xml:id>``), and dgml does not parse it, so anything that changed
    either leaves it out of the file rather than write one that may be stale:

    * a leaf with ``SUPPLIED_INPUTS_KEY`` (an XML output): its list is not
      *kept* (:func:`_kept_supplied_inputs`), or an input is written under
      another id than the one the list gives it (:func:`_collect_ref_ids`);
    * a leaf without it (the values form): an ``inputs`` entry or an
      ``evidence`` item is not written."""
    if SUPPLIED_INPUTS_KEY in value:
        return kept is not None and list(written) == [f"#{ref.xml_id}" for ref in kept]
    held = sum(
        len(entries)
        for key in ("inputs", "evidence")
        if isinstance(entries := value.get(key), list)
    )
    return held == len(written)


def _forget_calculation(leaf: dict[str, Any]) -> None:
    """Remove *leaf*'s ``calculation``, in place: an entry was just taken out
    of its ``inputs``. The entries left all resolve, so the writer could no
    longer tell (:func:`_calculation_reads_what_is_written`) that ``$in[n]``
    now counts other inputs than the expression was written against."""
    leaf.pop("calculation", None)


def _in_supplied_order(
    fields: Sequence[_T], chunks: Sequence[_T], kept: Sequence[_SuppliedRef]
) -> list[_T]:
    """*fields* and *chunks* merged into the order *kept* lists them, which
    :func:`_kept_supplied_inputs` has checked names that many of each."""
    field_iter, chunk_iter = iter(fields), iter(chunks)
    return [next(chunk_iter if ref.evidence else field_iter) for ref in kept]


def _collect_ref_ids(values: dict[str, Any], reserved: Collection[str] = ()) -> _RefIds:
    """Assign an ``xml:id`` to every values-tree path some leaf's ``inputs``
    references. Malformed or dangling paths get no id — the corresponding
    ``dg:inputs`` entry is dropped at emission.

    The id is dgml's own (:func:`_generated_id`), except for the inputs of a
    leaf that keeps its supplied list (:func:`_kept_supplied_inputs`): those
    elements and evidence chunks keep the ``xml:id`` the extractor's XML gave
    them, so a ``$<xml:id>`` variable in its expression still names its input.

    A supplied id is not kept when it is not an NCName, is in *reserved* (the
    ids the rest of the file holds), or was already kept for another element.
    That input gets dgml's id. A variable naming the supplied one would no
    longer resolve, so the leaf's ``dg:calculation`` is not written
    (:func:`_calculation_reads_what_is_written`).

    The exception is a chunk two leaves name: evidence is held per leaf, so
    the extractor's one ``dg:chunk`` arrives as an item on each. Where a
    supplied id was already kept for a chunk with the same text, box, type
    and value, the later item is that chunk: it gets the same id and is
    listed in ``shared``, so the chunk is written once and each leaf's
    variable for it still resolves.

    A supplied id that is kept is never given to another element: where
    dgml's own id for one is a kept supplied id, dgml's gets a ``--<n>``
    suffix. No expression names an id dgml made, so that one can change, and
    a variable never comes to name an input other than the one it was
    written for."""
    targets: dict[_IdTarget, None] = {}
    supplied: dict[_IdTarget, str] = {}
    taken: set[str] = set()
    kept_chunks: dict[str, _ChunkContent] = {}
    shared: set[tuple[LeafPath, int]] = set()
    for leaf_path, leaf in walk_input_leaves(values):
        refs = leaf.get("inputs")
        fields: list[_IdTarget] = [
            (path, None)
            for raw in (refs if isinstance(refs, list) else [])
            if (path := _resolvable_input(values, raw)) is not None
        ]
        boxed = _boxed_evidence(leaf)
        chunks: list[_IdTarget] = [(leaf_path, n) for n in range(len(boxed))]
        targets.update(dict.fromkeys([*fields, *chunks]))
        kept = _kept_supplied_inputs(leaf, len(fields), len(chunks))
        if kept is None:
            continue
        for target, ref in zip(_in_supplied_order(fields, chunks, kept), kept, strict=True):
            if target in supplied:
                continue
            # A chunk target is this leaf's own n-th boxed item.
            n = target[1]
            content = None if n is None else _chunk_content(*boxed[n])
            if n is not None and kept_chunks.get(ref.xml_id) == content:
                supplied[target] = ref.xml_id
                shared.add((leaf_path, n))
            elif (
                _NCNAME_RE.fullmatch(ref.xml_id)
                and ref.xml_id not in reserved
                and ref.xml_id not in taken
            ):
                supplied[target] = ref.xml_id
                taken.add(ref.xml_id)
                if content is not None:
                    kept_chunks[ref.xml_id] = content
    own = {target: _generated_id(target) for target in targets if target not in supplied}
    used = taken.union(own.values(), reserved)
    for target, base in own.items():
        if base not in taken:
            continue
        n = 2
        while (xml_id := f"{base}--{n}") in used:
            n += 1
        used.add(xml_id)
        own[target] = xml_id
    assigned = {**own, **supplied}
    return _RefIds(
        elements={path: xml_id for (path, n), xml_id in assigned.items() if n is None},
        chunks={(path, n): xml_id for (path, n), xml_id in assigned.items() if n is not None},
        shared=frozenset(shared),
    )


def _resolvable_input(values: dict[str, Any], raw: Any) -> LeafPath | None:
    """The path an ``inputs`` entry names, when it will emit a ``dg:inputs``
    target: a well-formed dotted path to a field, container or collection in
    *values* — something the serializer emits as an element that can carry
    the ``xml:id``. ``None`` for a non-string, malformed or dangling entry,
    and for a path into a leaf's own keys (``Total.value``,
    ``EndDate.evidence[0]``), which no element answers to; all are dropped."""
    if not isinstance(raw, str):
        return None
    path = parse_path(raw)
    if path is None or not isinstance(get_at_path(values, path), (dict, list)):
        return None
    if any(_is_leaf(get_at_path(values, path[:i])) for i in range(1, len(path))):
        return None
    return path


def _is_leaf(node: Any) -> bool:
    """True for a values-tree leaf (a dict with a ``text`` key — tag names are
    PascalCase, so no field is called that)."""
    return isinstance(node, dict) and "text" in node


def _evidence_boxed(item: Any) -> bool:
    """True for an ``evidence`` item with a bounding box, which emits a
    ``dg:chunk``; one without is dropped."""
    return isinstance(item, dict) and _origin_from_locations(item.get("locations")) is not None


def count_dropped_inputs(values: dict[str, Any], *, evidence: bool = True) -> int:
    """Number of ``inputs`` entries across all leaves that will NOT emit a
    ``dg:inputs`` target — malformed path, non-string entry, or a path that
    dangles in *values* — plus ``evidence`` items with no bounding box, which
    emit no ``dg:chunk``. Mirrors the drop logic in
    :func:`_collect_ref_ids`/:func:`_resolved_inputs`/:func:`_add_evidence`;
    surfaced in ``extraction_stats.json`` so incomplete provenance is visible
    instead of silently shrinking the inputs list.

    ``evidence=False`` skips the evidence items: before phases 2/3 none has a
    box yet."""
    dropped = 0
    for _path, leaf in walk_input_leaves(values):
        items = leaf.get("evidence") if evidence else None
        if isinstance(items, list):
            dropped += sum(1 for item in items if not _evidence_boxed(item))
        refs = leaf.get("inputs")
        if isinstance(refs, list):
            dropped += sum(1 for raw in refs if _resolvable_input(values, raw) is None)
    return dropped


# ── input citations: verify, repair or drop positional input paths ───────────

_CITE_SEP = "="
_CITE_NORM_RE = re.compile(r"[^0-9a-z.\-]+")


class CitationResult(NamedTuple):
    """What :func:`verify_input_citations` did: inputs re-pointed (a
    miscounted index, or a path written relative to the citing value), and
    cited inputs dropped because nothing — or more than one thing — matched."""

    repaired: int
    dropped: int


def _cite_norm(text: Any) -> str:
    """Text as compared for a citation: lowercase, with only letters, digits,
    ``.`` and ``-`` kept — so "$1,234.50" and "1234.50" agree."""
    return _CITE_NORM_RE.sub("", str(text).lower())


# A plain decimal: no exponent ("1e3"), NaN or Infinity, which Decimal would
# also parse (and a signalling NaN raises when compared).
_CITE_NUMBER_RE = re.compile(r"-?(?:\d+\.?\d*|\.\d+)")


def _cite_number(norm: str) -> Decimal | None:
    if not _CITE_NUMBER_RE.fullmatch(norm):
        return None
    try:
        return Decimal(norm)
    except InvalidOperation:
        return None


def _cited_text_matches(node: Any, cited: str) -> bool:
    """True when leaf *node* reads as *cited*: its verbatim ``text`` or its
    normalized ``value`` equals the citation, ignoring case, spacing and
    punctuation — or, when both are numbers, has the same numeric value
    (".45" cites "0.45", "1,234.50" cites "1234.5")."""
    if not _is_leaf(node):
        return False
    want = _cite_norm(cited)
    if not want:
        # Nothing but punctuation ("$", "%"): compare the bare text instead.
        bare = " ".join(cited.split()).lower()
        return bool(bare) and any(
            " ".join(str(node[key]).split()).lower() == bare
            for key in ("text", "value")
            if node.get(key) is not None
        )
    want_number = _cite_number(want)
    for key in ("text", "value"):
        if node.get(key) is None:
            continue
        have = _cite_norm(node[key])
        if have == want:
            return True
        if want_number is not None and (have_number := _cite_number(have)) is not None:
            if have_number == want_number:
                return True
    return False


def _repair_index(values: dict[str, Any], path: LeafPath, cited: str) -> LeafPath | None:
    """The one path that differs from *path* only in its last array index and
    whose leaf matches *cited*, or ``None`` when no sibling does or several do
    (two rows with the same amount can't be told apart)."""
    last = max((i for i, seg in enumerate(path) if isinstance(seg, int)), default=None)
    if last is None:
        return None
    siblings = get_at_path(values, path[:last])
    if not isinstance(siblings, list):
        return None
    found = [
        candidate
        for j in range(len(siblings))
        if _cited_text_matches(
            get_at_path(values, candidate := path[:last] + (j,) + path[last + 1 :]), cited
        )
    ]
    return found[0] if len(found) == 1 else None


def _anchorings(leaf_path: LeafPath, path: LeafPath) -> list[LeafPath]:
    """Where *path* may point: from the root first, then — for a path written
    relative to the citing value ("LineItemName" for a line item's own name,
    "ChargeLineItems[6].Amount" from inside its meter reading) — under each of
    the value's ancestors, nearest first."""
    out = [path]
    for k in range(len(leaf_path) - 1, 0, -1):
        candidate = leaf_path[:k] + path
        if candidate not in out:
            out.append(candidate)
    return out


def _resolve_input(
    values: dict[str, Any], leaf_path: LeafPath, path: LeafPath, cited: str | None
) -> tuple[LeafPath | None, bool]:
    """``(target path, re-pointed?)`` for one input, or ``(None, False)`` when
    nothing can be trusted.

    With a citation, the first anchoring whose leaf reads as the cited text
    wins; failing that, the first one with exactly one matching sibling at its
    last array index (a miscounted index). A target that isn't a leaf (a whole
    row) can't be compared, so the first anchoring that resolves stands.
    Without a citation, the first anchoring that resolves stands."""
    anchorings = _anchorings(leaf_path, path)
    resolving = [(c, t) for c in anchorings if (t := get_at_path(values, c)) is not None]
    if cited is None or (resolving and not _is_leaf(resolving[0][1])):
        if not resolving:
            return None, False
        return resolving[0][0], resolving[0][0] != path
    for candidate, target in resolving:
        if _cited_text_matches(target, cited):
            return candidate, candidate != path
    for candidate in anchorings:
        if (fixed := _repair_index(values, candidate, cited)) is not None:
            return fixed, True
    return None, False


def verify_input_citations(values: dict[str, Any]) -> CitationResult:
    """Check every input against the text it cites, in place.

    The model writes an input as ``"<dotted path>=<the text it read there>"``
    (``"MeterReadings[0].ChargeLineItems[6].Amount=58.20"``). Two slips are
    common and both name a real but wrong (or no) element — one ``dgml check``
    can't catch when the target exists:

    * a miscounted array index, e.g. after two identical rows;
    * a path written relative to the citing value instead of from the root.

    The cited text makes both fixable: an input is kept when its target reads
    as the citation, re-pointed (counted as repaired) when the citation
    matches under one of the value's ancestors or at exactly one sibling
    index, and dropped (counted) otherwise — never left pointing at the wrong
    element. See :func:`_resolve_input`.

    Every entry is rewritten to its bare root path, which is what the
    serializer and the values JSON carry. An uncited entry is anchored the
    same way but can't be checked; one that resolves nowhere is left for the
    serializer to drop and :func:`count_dropped_inputs` to count.
    """
    repaired = dropped = 0
    for leaf_path, leaf in walk_all_leaves(values):
        refs = leaf.get("inputs")
        if not isinstance(refs, list):
            continue
        kept: list[Any] = []
        for raw in refs:
            if not isinstance(raw, str):
                kept.append(raw)
                continue
            path_text, sep, cited_text = raw.partition(_CITE_SEP)
            path_text = path_text.strip()
            path = parse_path(path_text)
            if path is None:
                if path_text:
                    kept.append(path_text)  # malformed; counted downstream
                else:
                    # No path at all ("=58.20"): nothing downstream would
                    # see it to count, so count the drop here.
                    dropped += 1
                continue
            # An empty citation ("Total=") checks nothing: treat it as uncited
            # rather than dropping a path that may well be right.
            cited = cited_text if sep and cited_text.strip() else None
            target, moved = _resolve_input(values, leaf_path, path, cited)
            if target == leaf_path:
                # A value can't be its own input (a relative path anchored
                # back onto the citing value): that is a dg:inputs cycle.
                dropped += 1
                continue
            if target is None:
                if cited is None:
                    kept.append(path_text)  # dangles; counted downstream
                else:
                    dropped += 1
                continue
            kept.append(path_to_str(target))
            repaired += moved
        if len(kept) < len(refs):
            _forget_calculation(leaf)
        if kept:
            leaf["inputs"] = kept
        else:
            del leaf["inputs"]
    return CitationResult(repaired, dropped)


# ── printed values grounding couldn't box are dropped (or kept, by setting) ──


class UnverifiableReason(StrEnum):
    """Why a value can't be verified (:func:`_unverifiable`), and so why
    :func:`drop_unboxed_values` removes it: ``UNBOXED`` a printed value
    grounding found no box for (kept instead with ``keep_unboxed``, unless
    the text layer rejected its box), ``UNSUPPORTED`` a value with no box, no
    default and nothing it used. An unsupported value is listed in
    ``dropped_unboxed`` as ``"path=text (unsupported)"``."""

    UNBOXED = "unboxed"
    UNSUPPORTED = "unsupported"


class UnboxedResult(NamedTuple):
    """What :func:`drop_unboxed_values` removed: printed values with no box
    (``values``), unprinted values with nothing to verify them by
    (``unsupported``), inputs that named a removed value plus the inputs and
    evidence items a value kept with no box lost (``inputs``), and each
    removed value as ``"path=text"`` (``paths``)."""

    values: int
    inputs: int
    paths: list[str]
    unsupported: int = 0


def _unverifiable(leaf: dict[str, Any], values: dict[str, Any]) -> UnverifiableReason | None:
    """Why *leaf* can't be written, or ``None`` when it can: ``UNBOXED``
    for a printed value no box was found for, ``UNSUPPORTED`` for a value
    with no box, no default, and nothing it used (no resolvable input and no
    boxed evidence) — the model returned it bare, or claimed a calculation
    or inference and named nothing."""
    if "locations" in leaf:
        return UnverifiableReason.UNBOXED if _is_unboxed(leaf) else None
    method = leaf.get("method")
    if method == ValueMethod.DEFAULTED:
        return None
    if method in (ValueMethod.CALCULATED, ValueMethod.INFERRED):
        refs = leaf.get("inputs")
        items = leaf.get("evidence")
        if (
            isinstance(refs, list) and any(_resolvable_input(values, r) is not None for r in refs)
        ) or (isinstance(items, list) and any(_evidence_boxed(i) for i in items)):
            return None
    return UnverifiableReason.UNSUPPORTED


def drop_unboxed_values(values: dict[str, Any], *, keep_unboxed: bool = False) -> UnboxedResult:
    """Remove every value that can't be verified, in place.

    Every value written must be checkable: a printed value (one with
    ``locations``) by its box, an unprinted one by its ``method`` and what it
    used. So two kinds are not written (see :func:`_unverifiable`):

    * a printed value grounding found no box for — written without
      ``dg:origin`` it would read as unsupported, or, with ``inputs``, as an
      inferred judgment;
    * a value with no box, no default and nothing it used.

    A row or section emptied by the removals goes too. Removing a list entry
    shifts the ones after it, so every remaining ``inputs`` path is
    re-indexed; an input naming a removed value is dropped. That can leave
    another value with nothing it used, so this repeats until nothing more is
    removed.

    With *keep_unboxed*, a printed value with no box stays and is written
    without ``dg:origin`` (:func:`unboxed_value_paths` lists them); only
    unsupported values are removed, and a value whose box the page's text
    layer rejected (a location marked ``REJECTED_KEY`` by
    :func:`~dgml_core.matching.verify_boxes`): the page contradicted it, so
    it is dropped as without the setting. A kept value loses its ``inputs``
    and its ``evidence``, counted in ``inputs`` like any other dropped input:
    with ``dg:inputs`` (naming an input, or the ``dg:chunk`` of a boxed
    evidence item) and neither ``dg:origin`` nor ``dg:method``, a value
    printed in part would read as an inferred judgment. If it had either, its
    normalized ``value`` goes too, since what completed it may have supplied
    it (a year the page didn't print): ``dg:value`` is then normalized from
    the printed text alone. So it is written as a plain printed value, with
    no provenance.

    The ``REJECTED_KEY`` marker is removed from every location that
    remains."""
    unboxed = unsupported = dropped_inputs = 0
    dropped_paths: list[str] = []
    if keep_unboxed:
        dropped_inputs += _strip_unboxed_provenance(values)
    while True:
        marks = {
            path: reason
            for path, leaf in walk_all_leaves(values)
            if (reason := _unverifiable(leaf, values)) is not None
            and not (
                keep_unboxed and reason == UnverifiableReason.UNBOXED and not _box_rejected(leaf)
            )
        }
        if not marks:
            break
        pruned = _prune_marked(values, marks)
        for path_text, reason in pruned.dropped:
            if reason == UnverifiableReason.UNBOXED:
                unboxed += 1
                dropped_paths.append(path_text)
            else:
                unsupported += 1
                dropped_paths.append(f"{path_text} ({UnverifiableReason.UNSUPPORTED})")
        dropped_inputs += _remap_inputs(values, pruned.removed, pruned.removed_index)
    _clear_rejected_marks(values)
    return UnboxedResult(unboxed, dropped_inputs, dropped_paths, unsupported)


def unboxed_value_paths(values: dict[str, Any]) -> list[str]:
    """Each printed value in *values* with no box, as ``"path=text"``: what
    :func:`drop_unboxed_values` kept with ``keep_unboxed`` (none after a drop
    without it)."""
    return [
        f"{path_to_str(path)}={leaf.get('text')}"
        for path, leaf in walk_all_leaves(values)
        if _is_unboxed(leaf)
    ]


def _is_unboxed(leaf: dict[str, Any]) -> bool:
    """True for a printed value (one with ``locations``) with no usable box."""
    return "locations" in leaf and _origin_from_locations(leaf["locations"]) is None


def _box_rejected(leaf: dict[str, Any]) -> bool:
    """True when a location of *leaf* lost its box to the text-layer check."""
    locations = leaf.get("locations")
    return isinstance(locations, list) and any(
        isinstance(loc, dict) and loc.get(REJECTED_KEY) for loc in locations
    )


def _clear_rejected_marks(values: dict[str, Any]) -> None:
    """Remove the ``REJECTED_KEY`` marker from every location, in place."""
    for _path, leaf in walk_all_leaves(values):
        locations = leaf.get("locations")
        if isinstance(locations, list):
            for loc in locations:
                if isinstance(loc, dict):
                    loc.pop(REJECTED_KEY, None)


def clear_supplied_inputs(values: dict[str, Any]) -> None:
    """Remove ``SUPPLIED_INPUTS_KEY`` from every leaf, in place: once the XML
    is written, before the tree is returned. The key is the writer's, and the
    file read back (:func:`dgml_xml_to_values`) does not carry it."""
    for _path, leaf in walk_all_leaves(values):
        leaf.pop(SUPPLIED_INPUTS_KEY, None)


def _strip_unboxed_provenance(values: dict[str, Any]) -> int:
    """Remove ``inputs`` and ``evidence`` from every printed value with no
    box (and, when it had either, its normalized ``value``), in place, and
    return how many inputs and evidence items went: what a value
    :func:`drop_unboxed_values` keeps with no box gives up. A value whose box
    the text layer rejected is left alone: it is dropped, not kept."""
    stripped = 0
    for _path, leaf in walk_all_leaves(values):
        if not _is_unboxed(leaf) or _box_rejected(leaf):
            continue
        completed = False
        for key in ("inputs", "evidence"):
            if key in leaf:
                completed = True
                entries = leaf.pop(key)
                if isinstance(entries, list):
                    stripped += len(entries)
        if completed:
            leaf.pop("value", None)
    return stripped


class _Pruned(NamedTuple):
    removed: set[LeafPath]
    removed_index: dict[LeafPath, list[int]]
    dropped: list[tuple[str, UnverifiableReason]]  # ("path=text", reason) per removed leaf


def _prune_marked(values: dict[str, Any], marks: dict[LeafPath, UnverifiableReason]) -> _Pruned:
    """Remove the leaves at the *marks* paths, and any row or section that
    leaves empty, in place. Returns what was removed (in pre-removal paths),
    the removed indices of each list, and each removed leaf with its reason."""
    removed: set[LeafPath] = set()
    removed_index: dict[LeafPath, list[int]] = {}
    dropped: list[tuple[str, UnverifiableReason]] = []

    def prune(node: Any, path: LeafPath) -> bool:
        if isinstance(node, dict):
            if _is_leaf(node):
                reason = marks.get(path)
                if reason is None:
                    return False
                dropped.append((f"{path_to_str(path)}={node.get('text')}", reason))
                removed.add(path)
                return True
            had = bool(node)
            for key in list(node):
                if prune(node[key], path + (key,)):
                    del node[key]
            if had and not node:
                removed.add(path)
                return True
            return False
        if isinstance(node, list):
            had = bool(node)
            kept = []
            for i, entry in enumerate(node):
                if prune(entry, path + (i,)):
                    removed_index.setdefault(path, []).append(i)
                else:
                    kept.append(entry)
            node[:] = kept
            if had and not node:
                removed.add(path)
                return True
        return False

    prune(values, ())
    return _Pruned(removed, removed_index, dropped)


def _remap_inputs(
    values: dict[str, Any], removed: set[LeafPath], removed_index: dict[LeafPath, list[int]]
) -> int:
    """Re-index every ``inputs`` path past removed list entries, in place;
    drop (and count) inputs that named a removed value."""

    def remap(path: LeafPath) -> LeafPath | None:
        if any(path[:k] in removed for k in range(1, len(path) + 1)):
            return None
        out: list[Any] = []
        for k, seg in enumerate(path):
            if isinstance(seg, int):
                seg -= sum(1 for r in removed_index.get(path[:k], ()) if r < seg)
            out.append(seg)
        return tuple(out)

    dropped = 0
    for _path, leaf in walk_all_leaves(values):
        refs = leaf.get("inputs")
        if not isinstance(refs, list):
            continue
        kept_refs: list[Any] = []
        for raw in refs:
            parsed = parse_path(raw) if isinstance(raw, str) else None
            if parsed is None:
                kept_refs.append(raw)  # malformed; counted downstream
                continue
            moved = remap(parsed)
            if moved is None:
                dropped += 1
            else:
                kept_refs.append(path_to_str(moved))
        if len(kept_refs) < len(refs):
            _forget_calculation(leaf)
        if kept_refs:
            leaf["inputs"] = kept_refs
        else:
            del leaf["inputs"]
    return dropped


_DERIVATION_TOLERANCE = Decimal("0.05")


def _leaf_number(leaf: Any) -> Decimal | None:
    """A leaf's numeric reading — its normalized ``value`` if numeric, else its
    ``text`` with common money formatting stripped. ``None`` when not numeric."""
    if not isinstance(leaf, dict):
        return None
    for raw in (leaf.get("value"), leaf.get("text")):
        if raw is None:
            continue
        cleaned = str(raw).replace(",", "").replace("$", "").strip()
        try:
            return Decimal(cleaned)
        except InvalidOperation:
            continue
    return None


def check_derivations(values: dict[str, Any]) -> tuple[int, int]:
    """Recompute checkable calculated leaves; return ``(checked, mismatched)``.

    Report-only quality signal (surfaced in ``extraction_stats.json``): for
    each ``method: "calculated"`` leaf whose ``inputs`` paths all resolve to
    leaves with numeric readings, the leaf is *checked*; it counts as
    *mismatched* when its own numeric value matches neither the SUM of the
    inputs, the COUNT of the inputs, nor any single input (a
    passthrough/min/max style derivation) within a $0.05 tolerance.
    ``inferred`` values are judgments, not calculations — a verifier checks
    only that their inputs exist — and non-numeric calculations are skipped,
    not counted.
    """
    checked = 0
    mismatched = 0
    for _path, leaf in walk_input_leaves(values):
        if leaf.get("method") != ValueMethod.CALCULATED or leaf.get("evidence"):
            # Evidence is printed text, not a number to add up.
            continue
        refs = leaf.get("inputs")
        if not isinstance(refs, list) or not refs:
            continue
        inputs: list[Decimal] = []
        resolvable = True
        for raw in refs:
            path = parse_path(raw) if isinstance(raw, str) else None
            source = get_at_path(values, path) if path is not None else None
            number = _leaf_number(source)
            if number is None:
                resolvable = False
                break
            inputs.append(number)
        if not resolvable:
            continue
        result = _leaf_number(leaf)
        if result is None:
            continue
        checked += 1
        candidates = [sum(inputs, Decimal(0)), Decimal(len(inputs)), *inputs]
        if not any(abs(result - c) <= _DERIVATION_TOLERANCE for c in candidates):
            mismatched += 1
    return checked, mismatched


def _resolve_collection(values: dict[str, Any], path: str) -> list[Any] | None:
    """Walk a dotted tag path to a collection, or ``None`` if it isn't one.

    Only dict hops are followed: an invariant naming a path that runs through a
    repeated entry is unresolvable rather than ambiguously "the first one".
    """
    node: Any = values
    for segment in path.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(segment)
    return node if isinstance(node, list) else None


def check_invariants(values: dict[str, Any], vocab: Vocabulary) -> tuple[int, list[str]]:
    """Evaluate the schema's ``## Invariant:`` annotations against *values*.

    Returns ``(checked, violations)`` where each violation is a human-readable
    one-liner naming the field, the expectation and what was found. Report-only
    by design (spec §13: extraction never adjusts values to force consistency)
    — the caller surfaces the counts in ``extraction_stats.json`` and
    ``dgml check``.

    An invariant whose field or collection is absent from *values* is **not**
    counted: extraction schemas are nullable throughout, so "not extracted" is
    a legal outcome and must not read as a violation. Only a field that has a
    value, with a resolvable collection to compare against, is checked.

    The two forms differ on an empty collection, deliberately. ``count`` is
    about cardinality, which is known as soon as the collection resolves, so
    an empty one is checked against zero. ``sum`` is about leaf values, so it
    is skipped unless at least one entry yielded a number — otherwise a total
    whose per-entry amounts simply weren't extracted would report as a
    violation.
    """
    checked = 0
    violations: list[str] = []

    def visit(tag: Tag, value: Any) -> None:
        nonlocal checked
        if value is None:
            return
        if tag.kind == "field":
            if tag.invariant and isinstance(value, dict):
                _check_one(tag, value)
            return
        if tag.kind == "collection":
            if not isinstance(value, list):
                return
            item = tag.item
            for entry in value:
                if item is not None and item.kind == "field":
                    visit(item, entry)
                elif isinstance(entry, dict):
                    for child in tag.children:
                        visit(child, entry.get(child.name))
            return
        if isinstance(value, dict):
            for child in tag.children:
                visit(child, value.get(child.name))

    def _check_one(tag: Tag, leaf: dict[str, Any]) -> None:
        nonlocal checked
        assert tag.invariant is not None
        parsed = parse_invariant(tag.invariant)
        if parsed is None:  # pragma: no cover - schema load rejects these
            return
        kind, path, leaf_name = parsed
        actual = _leaf_number(leaf)
        if actual is None:
            return  # field present but not numeric — nothing to compare
        # Invariants are evaluated against the whole submission, so a path is
        # resolved from the root regardless of where the annotated field sits;
        # an unqualified path is read under the schema's one root, as at load.
        collection = _resolve_collection(values, resolve_invariant_path(vocab, path) or path)
        if collection is None:
            return
        if kind == "count":
            checked += 1
            expected = Decimal(len(collection))
            if actual != expected:
                violations.append(f"{tag.name}: expected count({path}) = {expected}, got {actual}")
            return
        # sum(<collection>[].<leaf>)
        assert leaf_name is not None
        addends = [
            number
            for entry in collection
            if isinstance(entry, dict)
            for number in (_leaf_number(entry.get(leaf_name)),)
            if number is not None
        ]
        if not addends:
            return
        checked += 1
        expected = sum(addends, Decimal(0))
        if abs(actual - expected) > _DERIVATION_TOLERANCE:
            violations.append(
                f"{tag.name}: expected sum({path}[].{leaf_name}) = {expected}, got {actual}"
            )

    for root in vocab.roots:
        visit(root, values.get(root.name))
    return checked, violations


def count_unnormalized_enum_values(values: dict[str, Any], vocab: Vocabulary) -> int:
    """Number of enum-field leaves whose ``value`` is missing or not one of the
    schema's enum tokens. Those leaves serialize text-only (no ``dg:value``),
    so the misses are surfaced in ``extraction_stats.json`` instead of
    vanishing silently."""
    count = 0

    def visit(tag: Tag, value: Any) -> None:
        nonlocal count
        if value is None:
            return
        if tag.kind == "field":
            if tag.enum_values is not None and isinstance(value, dict):
                raw = value.get("value")
                token = str(raw).strip() if raw is not None else None
                if token not in tag.enum_values:
                    count += 1
            return
        if tag.kind == "collection":
            if not isinstance(value, list):
                return
            item = tag.item
            for entry in value:
                if item is not None and item.kind == "field":
                    visit(item, entry)
                elif isinstance(entry, dict):
                    for child in tag.children:
                        visit(child, entry.get(child.name))
            return
        # container / choice-with-children: descend by child name.
        if isinstance(value, dict):
            for child in tag.children:
                visit(child, value.get(child.name))

    for root in vocab.roots:
        visit(root, values.get(root.name))
    return count


def provenance_issues(xml: str | bytes) -> list[tuple[str, str, str]]:
    """Check every ``dg:value`` element's provenance against DGML 0.71.

    Returns ``(kind, local_name, detail)`` triples, used by the workspace
    consistency check:

    * ``value_unsupported`` — a 0.7 ``dg:origin="computed"`` element with no
      ``dg:href``: a value that claims to be derived and names nothing it
      used. (In 0.71 a bare value — no boxes, inputs or method — is
      indistinguishable from one grounding couldn't box, so the XML alone
      can't call it unsupported; extraction counts those itself, as
      ``unsupported_values`` in ``extraction_stats.json``.)
    * ``method_misplaced`` — ``dg:method`` on a boxed element, an unknown
      method, ``defaulted`` with inputs, or ``calculated``/``inferred``
      without them.
    * ``inputs_dangling`` — a same-file ``dg:inputs`` target with no element.
    * ``inputs_cycle`` — an element that is its own input, directly or
      through other inputs.

    A 0.7 ``dg:origin="computed"`` element is read as its 0.71 equivalent
    (its ``dg:href`` targets as inputs), so old files check cleanly.
    Cross-file (``fileid#id``) inputs can't be resolved against one file and
    are not checked.
    """
    root = etree.fromstring(xml.encode("utf-8") if isinstance(xml, str) else xml)
    elements = [el for el in root.iter() if isinstance(el.tag, str)]
    by_id = {xid: el for el in elements if (xid := el.get(f"{{{XML_NS}}}id"))}
    out: list[tuple[str, str, str]] = []
    edges: dict[str, list[str]] = {}
    for el in elements:
        name = _local_name(el)
        tokens = effective_inputs(el)
        method = el.get(METHOD_ATTR)
        boxed = effective_origin(el) is not None
        if method is not None:
            if method not in METHODS:
                out.append(("method_misplaced", name, f"unknown dg:method {method!r}"))
            elif boxed:
                out.append(("method_misplaced", name, "dg:method on an element with dg:origin"))
            elif method == ValueMethod.DEFAULTED and tokens:
                out.append(("method_misplaced", name, "defaulted value with dg:inputs"))
            elif method != ValueMethod.DEFAULTED and not tokens:
                out.append(("method_misplaced", name, f"{method} value with no dg:inputs"))
        if is_legacy_computed(el) and not tokens:
            out.append(("value_unsupported", name, 'dg:origin="computed" with no dg:href'))
        local: list[str] = []
        for token in tokens:
            ref = parse_ref(token)
            if ref is None or not ref.local:
                continue
            if ref.xml_id not in by_id:
                out.append(("inputs_dangling", name, token))
            else:
                local.append(ref.xml_id)
        own_id = el.get(f"{{{XML_NS}}}id")
        if own_id and local:
            edges[own_id] = local
    for xid in _ids_on_cycles(edges):
        out.append(("inputs_cycle", _local_name(by_id[xid]), f"#{xid}"))
    return out


def _ids_on_cycles(edges: dict[str, list[str]]) -> list[str]:
    """The ids that reach themselves through ``dg:inputs`` edges, in document
    order of first discovery. Iterative DFS; graphs here are small."""
    on_cycle: list[str] = []
    seen: set[str] = set()
    for start in edges:
        stack = list(edges[start])
        visited: set[str] = set()
        while stack:
            node = stack.pop()
            if node == start:
                if start not in seen:
                    seen.add(start)
                    on_cycle.append(start)
                break
            if node in visited:
                continue
            visited.add(node)
            stack.extend(edges.get(node, ()))
    return on_cycle


def _maybe_set_id(el: etree._Element, path: LeafPath, ids: _RefIds) -> None:
    if path in ids.elements:
        el.set(f"{{{XML_NS}}}id", ids.elements[path])


def _resolved_inputs(value: dict[str, Any], ids: _RefIds) -> list[str]:
    """The ``#id`` targets of *value*'s ``inputs`` that resolve in this file."""
    refs = value.get("inputs")
    out: list[str] = []
    if isinstance(refs, list):
        for raw in refs:
            if not isinstance(raw, str):
                continue
            path = parse_path(raw)
            if path is not None and path in ids.elements:
                out.append(f"#{ids.elements[path]}")
    return out


def _add_evidence(
    parent: etree._Element, value: dict[str, Any], path: LeafPath, ids: _RefIds
) -> list[str]:
    """Emit each grounded ``evidence`` item of *value* as an anonymous
    ``<dg:chunk xml:id dg:origin>text</dg:chunk>`` under *parent* (so, ahead
    of the field element that uses it) and return their ``#id`` references.

    ``dg:chunk`` already means "this boundary is real, the name is not": the
    text is printed and a verifier can crop it, but the schema has no field
    for it. Ids are the field's path id plus ``--in-<n>``; a double hyphen
    never comes out of :func:`_id_for_path`, so they can't collide with a
    field's. ``ids.chunks`` has the id where a write assigned one: a supplied
    id the chunk keeps, or dgml's (:func:`_collect_ref_ids`). Items without a
    box are dropped (and counted by :func:`count_dropped_inputs`).

    An item's ``type`` and ``value`` are written as the chunk's ``xsi:type``
    and ``dg:value``, as given: a ``dg:calculation`` reads an input's typed
    value, not its text (DGML 0.72, §13 rules 7 and 8). An item in
    ``ids.shared`` is a chunk another leaf already emits: only its reference
    is returned."""
    refs: list[str] = []
    for n, (item, origin) in enumerate(_boxed_evidence(value)):
        chunk_id = ids.chunks.get((path, n)) or _generated_id((path, n))
        refs.append(f"#{chunk_id}")
        if (path, n) in ids.shared:
            continue
        chunk = etree.SubElement(parent, CHUNK_TAG)
        chunk.set(f"{{{XML_NS}}}id", chunk_id)
        xsi_type, dg_value = evidence_type(item), _evidence_value(item)
        if xsi_type is not None:
            chunk.set(f"{{{XSI_NS}}}type", xsi_type)
        if dg_value is not None:
            chunk.set(f"{{{DG_NS}}}value", dg_value)
        chunk.set(ORIGIN_ATTR, origin)
        chunk.text = str(item.get("text", ""))
    return refs


def _set_unprinted_attrs(
    el: etree._Element,
    value: dict[str, Any],
    value_type: str | None,
    ids: _RefIds,
    enum_values: list[str] | None = None,
    evidence_refs: list[str] | None = None,
) -> None:
    """Emit the attribute set of a value the page doesn't print (DGML 0.71):
    a mandatory ``dg:value`` (the model's canonical ``value``, normalized),
    ``dg:inputs`` listing the resolvable inputs, and ``dg:method``. No
    ``dg:origin`` — there is nothing printed to box.

    ``calculated``/``inferred`` require inputs: when none resolve, the method
    is dropped rather than letting the claim stand. (Extraction drops such a
    value before it gets here — see :func:`drop_unboxed_values` — so this only
    guards direct callers.) ``defaulted`` never carries inputs.

    A leaf's ``calculation`` is written as ``dg:calculation`` (DGML 0.72),
    exactly as given, only when ``dg:method="calculated"`` is written: the
    attribute is not allowed without it. It is left out when an input it was
    written against is not written, or is written under another id
    (:func:`_calculation_reads_what_is_written`).

    ``dg:inputs`` lists the resolved ``inputs``, then the evidence chunks. A
    leaf that keeps its supplied list (:func:`_kept_supplied_inputs`) lists
    them in that list's order instead, the order its expression counts
    ``$in[n]`` in."""

    text_str = el.text or ""
    raw_value = value.get("value")
    canonical = str(raw_value).strip() if raw_value is not None else None
    if enum_values is not None:
        # Enum fields carry the schema token as dg:value, no xsi:type (the
        # tokens aren't XSD types). An unnormalizable value falls back to the
        # display text so the mandatory dg:value is still present.
        xsi_type: str | None = None
        dg_value = canonical if canonical in enum_values else None
    elif value_type == "string":
        # Explicitly string-typed: keep dg:value (mandatory when unprinted) but
        # verbatim, with no xsi:type and no numeric coercion (see _add_field).
        xsi_type = None
        dg_value = canonical if canonical is not None else text_str.strip()
    elif value_type is not None:
        xsi_type = value_type
        dg_value = canonical
        if dg_value is None:
            xsi_type, dg_value = _typed_value(text_str, value_type)
    else:
        xsi_type, dg_value, _ = _detect_value_type(canonical or text_str, extra_formats=False)
        if canonical is not None and dg_value is None:
            dg_value = canonical
    if dg_value is None:
        dg_value = text_str.strip()
    if xsi_type:
        el.set(f"{{{XSI_NS}}}type", xsi_type)
    el.set(f"{{{DG_NS}}}value", dg_value)

    method = value.get("method")
    inputs: list[str] = []
    kept: list[_SuppliedRef] | None = None
    if method != ValueMethod.DEFAULTED:
        fields, chunks = _resolved_inputs(value, ids), evidence_refs or []
        kept = _kept_supplied_inputs(value, len(fields), len(chunks))
        inputs = fields + chunks if kept is None else _in_supplied_order(fields, chunks, kept)
    if inputs:
        el.set(INPUTS_ATTR, format_refs(inputs))
    if method == ValueMethod.DEFAULTED or (method in METHODS and inputs):
        el.set(METHOD_ATTR, method)
    if (
        inputs
        and _writes_calculation(value)
        and _calculation_reads_what_is_written(value, inputs, kept)
    ):
        el.set(CALCULATION_ATTR, value["calculation"])


def _add_field(
    parent: etree._Element,
    docset_ns: str,
    tag_name: str,
    value: dict[str, Any],
    value_type: str | None = None,
    *,
    enum_values: list[str] | None = None,
    path: LeafPath = (),
    ids: _RefIds | None = None,
) -> None:
    ids = ids if ids is not None else _RefIds()
    evidence_refs = _add_evidence(parent, value, path, ids)
    el = etree.SubElement(parent, f"{{{docset_ns}}}{tag_name}")
    _maybe_set_id(el, path, ids)
    text = value.get("text")
    text_str = "" if text is None else str(text)
    if text_str:
        el.text = text_str
    if is_unprinted_leaf(value):
        _set_unprinted_attrs(el, value, value_type, ids, enum_values, evidence_refs)
        return
    # Grounded leaf: the model-returned normalized `value` wins when it
    # validates (an enum token from the schema's closed set, or a value the
    # declared datatype accepts); otherwise fall back to normalizing the
    # verbatim text. An enum leaf with no valid token stays text-only —
    # counted upstream as unnormalized, never guessed.
    raw_value = value.get("value")
    canonical = str(raw_value).strip() if raw_value is not None else None
    xsi_type: str | None = None
    dg_value: str | None = None
    if enum_values is not None:
        if canonical in enum_values:
            dg_value = canonical
    elif value_type == "string":
        # An explicitly string-typed field (e.g. an account/invoice identifier):
        # keep the text verbatim with no xsi:type and no dg:value, suppressing the
        # numeric/date heuristic so all-digit ids aren't coerced to integers (which
        # would drop leading zeros and assert a numeric meaning the id doesn't have).
        pass
    elif text_str or canonical:
        if value_type is not None:
            if canonical:
                xsi_type, dg_value = _typed_value(canonical, value_type)
            if dg_value is None and text_str:
                xsi_type, dg_value = _typed_value(text_str, value_type)
        else:
            xsi_type, dg_value, _ = _detect_value_type(canonical or text_str, extra_formats=False)
            if canonical and dg_value is None:
                dg_value = canonical
    if dg_value is not None:
        if xsi_type:
            el.set(f"{{{XSI_NS}}}type", xsi_type)
        el.set(f"{{{DG_NS}}}value", dg_value)
    origin = _origin_from_locations(value.get("locations"))
    if origin:
        el.set(ORIGIN_ATTR, origin)
    # Printed in part: the boxes say where the printed text is, dg:inputs
    # what completed it. A boxed value never carries dg:method.
    inputs = _resolved_inputs(value, ids) + evidence_refs
    if inputs:
        el.set(INPUTS_ATTR, format_refs(inputs))


def _add_tag(
    parent: etree._Element,
    docset_ns: str,
    tag: Tag,
    value: Any,
    *,
    path: LeafPath,
    ids: _RefIds,
) -> None:
    if value is None:
        return  # field not extracted — omit the element entirely
    if tag.kind == "field":
        if isinstance(value, dict):
            _add_field(
                parent,
                docset_ns,
                tag.name,
                value,
                tag.value_type,
                enum_values=tag.enum_values,
                path=path,
                ids=ids,
            )
        return
    if tag.kind == "container":
        if not isinstance(value, dict):
            return
        el = etree.SubElement(parent, f"{{{docset_ns}}}{tag.name}")
        _maybe_set_id(el, path, ids)
        _add_children(el, docset_ns, tag.children, value, path=path, ids=ids)
        return
    if tag.kind == "choice":
        # Either the typed scalar (a {text, locations} value) or the group of
        # children — decided by whether any child key is present.
        if not isinstance(value, dict):
            return
        child_names = {c.name for c in tag.children}
        if any(k in value for k in child_names):
            el = etree.SubElement(parent, f"{{{docset_ns}}}{tag.name}")
            _maybe_set_id(el, path, ids)
            _add_children(el, docset_ns, tag.children, value, path=path, ids=ids)
        else:
            _add_field(parent, docset_ns, tag.name, value, tag.value_type, path=path, ids=ids)
        return
    if tag.kind == "collection":
        if not isinstance(value, list):
            return
        el = etree.SubElement(parent, f"{{{docset_ns}}}{tag.name}")
        _maybe_set_id(el, path, ids)
        item = tag.item
        item_name = (item.name if item else None) or tag.item_name or tag.name
        item_is_leaf = item is not None and item.kind == "field"
        item_type = item.value_type if item is not None else None
        item_enum = item.enum_values if item is not None else None
        for i, entry in enumerate(value):
            if not isinstance(entry, dict):
                continue
            item_path = path + (i,)
            if item_is_leaf:
                # list of grounded text values — each entry is a leaf field.
                _add_field(
                    el,
                    docset_ns,
                    item_name,
                    entry,
                    item_type,
                    enum_values=item_enum,
                    path=item_path,
                    ids=ids,
                )
            else:
                item_el = etree.SubElement(el, f"{{{docset_ns}}}{item_name}")
                _maybe_set_id(item_el, item_path, ids)
                _add_children(item_el, docset_ns, tag.children, entry, path=item_path, ids=ids)
        return


def _add_children(
    parent: etree._Element,
    docset_ns: str,
    children: list[Tag],
    value: dict[str, Any],
    *,
    path: LeafPath = (),
    ids: _RefIds | None = None,
) -> None:
    ids = ids if ids is not None else _RefIds()
    for child in children:
        if child.name in value:
            _add_tag(
                parent, docset_ns, child, value[child.name], path=path + (child.name,), ids=ids
            )


def _serialize(root: etree._Element) -> str:
    xml = etree.tostring(root, pretty_print=True, xml_declaration=True, encoding="utf-8")
    return xml.decode("utf-8")  # type: ignore[no-any-return]


def _build_extraction(
    parent: etree._Element,
    docset_ns: str,
    vocab: Vocabulary,
    values: dict[str, Any],
    reserved: Collection[str] = (),
) -> etree._Element:
    """Append a ``<dg:extraction>`` element (with the field tree) under *parent*.

    Pass 1 (:func:`_collect_ref_ids`) assigns an ``xml:id`` to every path some
    leaf names as an input; pass 2 emits the tree, stamping those ids on the
    input elements and ``dg:inputs`` on the leaves that use them. *reserved*
    is the ids the file already holds, which no supplied id may repeat."""
    ext = etree.SubElement(parent, EXTRACTION_TAG)
    _add_children(ext, docset_ns, vocab.roots, values, ids=_collect_ref_ids(values, reserved))
    return ext


def standalone_extraction_doc(values: dict[str, Any], *, vocab: Vocabulary) -> str:
    """A minimal core DGML file (spec mode ``extraction``): a root ``dg:chunk``
    holding only the ``dg:extraction`` element. Used when no document tree
    (``docset generate``) exists yet for the file."""
    docset_ns = vocab.namespace_uri
    nsmap = {**_NSMAP_BASE, "docset": docset_ns}
    root = etree.Element(CHUNK_TAG, nsmap=nsmap)
    _build_extraction(root, docset_ns, vocab, values)
    return _serialize(root)


def embed_extraction_into(core_xml: str, values: dict[str, Any], *, vocab: Vocabulary) -> str:
    """Add (or replace) the ``dg:extraction`` element in an existing core DGML
    file (spec mode ``full-extraction``). The document tree is left untouched;
    any prior ``dg:extraction`` child of the root is replaced."""
    root = etree.fromstring(core_xml.encode("utf-8"))
    if root.tag != CHUNK_TAG:
        raise ValueError("core DGML file root is not dg:chunk")
    for child in list(root):
        if child.tag == EXTRACTION_TAG:
            root.remove(child)
    # The document tree's ids: an id an extractor's XML supplied is not
    # written when the tree already has it.
    reserved = {xml_id for el in root.iter() if (xml_id := el.get(f"{{{XML_NS}}}id"))}
    _build_extraction(root, vocab.namespace_uri, vocab, values, reserved)
    return _serialize(root)


def carry_extraction_over(prior_xml: str, new_xml: str) -> str:
    """Copy the ``dg:extraction`` element from *prior_xml* into *new_xml*.

    Used by ``docset generate`` when it (re)writes a ``<stem>.dgml.xml`` that
    already carried extracted values — a fresh document-tree render must not
    lose them (spec mode ``full-extraction``). The element is moved verbatim
    (values, origins, inputs, xml:ids all preserved), replacing any
    ``dg:extraction`` already present in *new_xml*. Returns *new_xml*
    unchanged when *prior_xml* has none."""
    prior_root = etree.fromstring(prior_xml.encode("utf-8"))
    ext = next((c for c in prior_root if c.tag == EXTRACTION_TAG), None)
    if ext is None:
        return new_xml
    root = etree.fromstring(new_xml.encode("utf-8"))
    if root.tag != CHUNK_TAG:
        raise ValueError("core DGML file root is not dg:chunk")
    for child in list(root):
        if child.tag == EXTRACTION_TAG:
            root.remove(child)
    root.append(ext)  # moving it re-homes namespace declarations as needed
    return _serialize(root)


# ── DGML XML → values tree ───────────────────────────────────────────────────


def _locations_from_origin(
    origin: str | None, malformed: list[str] | None = None
) -> list[dict[str, Any]]:
    """*origin*'s boxes. One that is not five ints is left out, and appended
    to *malformed* when given."""
    if not origin:
        return []
    out: list[dict[str, Any]] = []
    for box in origin.split(";"):
        parts = box.split()
        if not parts:
            continue
        try:
            page, x1, y1, x2, y2 = (int(p) for p in parts)
        except ValueError:  # also a part count other than five
            if malformed is not None:
                malformed.append(" ".join(parts))
            continue
        out.append({"page_number": page, "bounding_box": [x1, y1, x2, y2]})
    return out


def _local_name(el: etree._Element) -> str:
    tag = el.tag
    if isinstance(tag, str) and "}" in tag:
        return tag.split("}", 1)[1]
    return str(tag)


def _unprefixed_xsd_type(el: etree._Element) -> str | None:
    """*el*'s ``xsi:type`` as dgml writes one, a type name with no prefix:
    ``decimal`` as is, and ``xs:decimal`` as ``decimal`` when the prefix is
    bound to XML Schema there, which names the same type (DGML 0.72, §13 rule
    8). ``None`` for an element with none, and for a name under any other
    prefix, which the file dgml writes could not resolve."""
    raw = el.get(f"{{{XSI_NS}}}type")
    if raw is None:
        return None
    prefix, sep, local = raw.strip().rpartition(":")
    if sep and el.nsmap.get(prefix) != XSD_NS:
        return None
    return local if _NCNAME_RE.fullmatch(local) else None


class _ParseAcc:
    """Per-parse collector for ``dg:inputs`` resolution.

    ``id_paths`` maps every ``xml:id`` seen to its values-tree path;
    ``chunks`` maps each evidence ``dg:chunk`` id to its ``{text,
    locations}``, with the ``value`` and ``type`` of a chunk that carries
    ``dg:value`` or ``xsi:type``; ``with_inputs`` holds the leaves whose ``inputs`` still
    carry raw ``#id`` references. :meth:`resolve` rewrites those once the
    whole tree has been walked: a chunk reference moves to the leaf's
    ``evidence``, a field reference becomes its dotted path.

    ``problems``, when a list, collects what the conversion would otherwise
    lose silently: a malformed ``dg:origin`` box, a child element in a leaf
    or an evidence chunk.

    With ``keep_supplied_inputs``, a leaf that carries ``calculation`` also
    gets ``SUPPLIED_INPUTS_KEY``: its ``dg:inputs`` as written, which the two
    lists above cannot hold (they lose the order of a chunk listed before a
    field, and every ``xml:id``)."""

    def __init__(
        self, problems: list[str] | None = None, *, keep_supplied_inputs: bool = False
    ) -> None:
        self.id_paths: dict[str, LeafPath] = {}
        self.chunks: dict[str, dict[str, Any]] = {}
        self.with_inputs: list[dict[str, Any]] = []
        self.problems = problems
        self.keep_supplied_inputs = keep_supplied_inputs

    def locations(self, origin: str | None, where: str) -> list[dict[str, Any]]:
        """*origin*'s boxes; a malformed one is a problem at *where*."""
        malformed: list[str] = []
        out = _locations_from_origin(origin, malformed)
        if self.problems is not None:
            self.problems.extend(
                f"{where}: dg:origin box {box!r} is not five whole numbers" for box in malformed
            )
        return out

    def check_text_only(self, el: etree._Element, where: str, what: str) -> None:
        """*el* is read as ``el.text``: a child element would cut it short."""
        if self.problems is None:
            return
        child = next((c for c in el if isinstance(c.tag, str)), None)
        if child is not None:
            self.problems.append(
                f"{where}: holds a <{_local_name(child)}> element; {what} holds text only"
            )

    def record_chunks(self, container: etree._Element) -> None:
        """Collect the evidence chunks: ``dg:chunk``\\s some ``dg:inputs``
        under *container* names. Structural chunks of a document tree are
        not evidence and stay where they are."""
        referenced = {
            ref.xml_id
            for el in container.iter()
            if isinstance(el.tag, str)
            for token in effective_inputs(el)
            if (ref := parse_ref(token)) is not None and ref.local
        }
        for chunk in container.iter(CHUNK_TAG):
            xml_id = chunk.get(f"{{{XML_NS}}}id")
            if chunk is container or xml_id not in referenced:
                continue
            where = f"dg:chunk #{xml_id}"
            self.check_text_only(chunk, where, "an evidence chunk")
            item: dict[str, Any] = {
                "text": (chunk.text or "").strip(),
                "locations": self.locations(chunk.get(ORIGIN_ATTR), where),
            }
            # A dg:calculation reads a chunk's typed value, not its text, so
            # the two attributes that give it are part of the evidence.
            dg_value = chunk.get(f"{{{DG_NS}}}value")
            if dg_value is not None:
                item["value"] = dg_value
            xsi_type = _unprefixed_xsd_type(chunk)
            if xsi_type is not None:
                item["type"] = xsi_type
            self.chunks[xml_id] = item

    def record(self, el: etree._Element, path: LeafPath) -> None:
        xml_id = el.get(f"{{{XML_NS}}}id")
        if xml_id:
            self.id_paths[xml_id] = path

    def resolve(self) -> None:
        for leaf in self.with_inputs:
            inputs: list[str] = []
            evidence: list[dict[str, Any]] = []
            # None once a reference names nothing in this file: the writer
            # drops that input, so there is no list to keep.
            supplied: list[dict[str, Any]] | None = (
                [] if self.keep_supplied_inputs and "calculation" in leaf else None
            )
            for raw in leaf["inputs"]:
                local = raw[1:] if raw.startswith("#") else None
                if local is not None and local in self.chunks:
                    evidence.append(dict(self.chunks[local]))
                elif local is not None and local in self.id_paths:
                    inputs.append(path_to_str(self.id_paths[local]))
                else:
                    inputs.append(raw)
                    supplied = None
                    continue
                if supplied is not None:
                    supplied.append({"id": local, "evidence": local in self.chunks})
            if inputs:
                leaf["inputs"] = inputs
            else:
                del leaf["inputs"]
            if evidence:
                leaf["evidence"] = evidence
            if supplied:
                leaf[SUPPLIED_INPUTS_KEY] = supplied


def _leaf_value(
    el: etree._Element, path: LeafPath = (), acc: _ParseAcc | None = None
) -> dict[str, Any]:
    if acc is not None:
        acc.record(el, path)
        acc.check_text_only(el, path_to_str(path), "a value's element")
    leaf: dict[str, Any] = {"text": (el.text or "").strip()}
    dg_value = el.get(f"{{{DG_NS}}}value")
    if dg_value is not None:
        leaf["value"] = dg_value
    # Read through dg_refs so a 0.7 dg:origin="computed" element comes back
    # in its 0.71 form: no boxes, its dg:href targets as inputs.
    origin = effective_origin(el)
    inputs = effective_inputs(el)
    method = effective_method(el)
    # A 0.7 computed element with no sources has no boxes either: it reads
    # as a bare value (no locations), not as a printed one.
    if origin is not None or (method is None and not is_legacy_computed(el)):
        leaf["locations"] = (
            acc.locations(origin, path_to_str(path))
            if acc is not None
            else _locations_from_origin(origin)
        )
    if inputs:
        leaf["inputs"] = inputs
        if acc is not None:
            acc.with_inputs.append(leaf)
    if method is not None:
        leaf["method"] = str(method)
    calculation = el.get(CALCULATION_ATTR)
    if calculation:
        leaf["calculation"] = calculation
    return leaf


def _element_to_value_vocab(
    el: etree._Element, tag: Tag, path: LeafPath = (), acc: _ParseAcc | None = None
) -> Any:
    """Project *el* using the schema tag *tag* to classify it precisely.

    Unlike the inference path, this distinguishes a one-item collection from a
    container, since the kind comes from the schema rather than the child count.
    """
    if tag.kind == "field":
        return _leaf_value(el, path, acc)
    if tag.kind == "choice":
        # Structured if any child element is present; else a scalar leaf.
        child_names = {c.name for c in tag.children}
        if any(isinstance(c.tag, str) and _local_name(c) in child_names for c in el):
            return _container_to_value(el, tag.children, path, acc)
        return _leaf_value(el, path, acc)
    if tag.kind == "collection":
        if acc is not None:
            acc.record(el, path)
        item_name = (tag.item.name if tag.item else None) or tag.item_name or tag.name
        items = [c for c in _value_children(el, acc) if _local_name(c) == item_name]
        if tag.item is not None and tag.item.kind == "field":
            return [_leaf_value(c, path + (i,), acc) for i, c in enumerate(items)]
        return [
            _container_to_value(item, tag.children, path + (i,), acc)
            for i, item in enumerate(items)
        ]
    return _container_to_value(el, tag.children, path, acc)


def _container_to_value(
    el: etree._Element, children: list[Tag], path: LeafPath = (), acc: _ParseAcc | None = None
) -> dict[str, Any]:
    if acc is not None:
        acc.record(el, path)
    by_name = {_local_name(c): c for c in _value_children(el, acc)}
    out: dict[str, Any] = {}
    for child in children:
        match = by_name.get(child.name)
        if match is not None:
            out[child.name] = _element_to_value_vocab(match, child, path + (child.name,), acc)
    return out


def _value_children(el: etree._Element, acc: _ParseAcc | None) -> list[etree._Element]:
    """*el*'s element children, minus the evidence ``dg:chunk``\\s, which
    belong to the field that names them in ``dg:inputs``, not the tree."""
    chunks = acc.chunks if acc is not None else {}
    return [
        c
        for c in el
        if isinstance(c.tag, str)
        and not (c.tag == CHUNK_TAG and c.get(f"{{{XML_NS}}}id") in chunks)
    ]


def _element_to_value(el: etree._Element, path: LeafPath = (), acc: _ParseAcc | None = None) -> Any:
    children = _value_children(el, acc)
    if not children:
        return _leaf_value(el, path, acc)
    if acc is not None:
        acc.record(el, path)
    child_names = [_local_name(c) for c in children]
    # A collection emits repeated identical item tags; a container holds
    # distinct child tags. (When the same name repeats, it is a collection.)
    if len(child_names) > 1 and len(set(child_names)) == 1:
        return [_element_to_value(c, path + (i,), acc) for i, c in enumerate(children)]
    out: dict[str, Any] = {}
    for child in children:
        name = _local_name(child)
        out[name] = _element_to_value(child, path + (name,), acc)
    return out


def has_extraction(xml: str | bytes) -> bool:
    """True if the core DGML file carries a ``dg:extraction`` element — i.e. the
    file has extracted values, not merely a generated document tree."""
    root = etree.fromstring(xml.encode("utf-8") if isinstance(xml, str) else xml)
    return any(c.tag == EXTRACTION_TAG for c in root)


def has_document_tree(xml: str | bytes) -> bool:
    """True if the core DGML file has generated document-tree content — any root
    child other than ``dg:extraction``. Distinguishes a real ``full-extraction``
    target from an extraction-only file left by a prior ``extract`` run."""
    root = etree.fromstring(xml.encode("utf-8") if isinstance(xml, str) else xml)
    return any(isinstance(c.tag, str) and c.tag != EXTRACTION_TAG for c in root)


def dgml_xml_to_values(xml: str | bytes, *, vocab: Vocabulary | None = None) -> dict[str, Any]:
    """Project a core DGML file's ``dg:extraction`` element to values-shape JSON.

    ``{tag: {text, value?, locations, inputs?}}`` for printed leaves (in full,
    or in part with ``inputs``), ``{text, value?, inputs?, method,
    calculation?}`` for unprinted ones (``dg:inputs`` mapped back to dotted
    paths where they resolve in-file; cross-file or unknown targets stay raw;
    ``dg:calculation`` as written; a 0.7
    ``dg:origin="computed"`` element reads as its 0.71 equivalent),
    nested dicts for containers, lists for collections. When *vocab* is given,
    the schema classifies each element (so a single-item collection stays a
    list); otherwise the structure is inferred from the XML alone. Looks for
    the ``dg:extraction`` element under the root; if absent, falls back to the
    root's own children.
    """
    root = etree.fromstring(xml.encode("utf-8") if isinstance(xml, str) else xml)
    return root_to_values(root, vocab=vocab)


def root_to_values(
    root: etree._Element,
    *,
    vocab: Vocabulary | None = None,
    problems: list[str] | None = None,
    keep_supplied_inputs: bool = False,
) -> dict[str, Any]:
    """:func:`dgml_xml_to_values` over an already parsed document.

    With *problems*, what the conversion reads past is appended to it as
    ``"<where>: <why>"`` lines: a ``dg:origin`` box that is not five whole
    numbers, and a child element in a value's element or an evidence chunk
    (only its leading text is read).

    With *keep_supplied_inputs*, for a tree dgml writes back as XML: a leaf
    with ``calculation`` also carries ``SUPPLIED_INPUTS_KEY``, so the writer
    keeps the ``dg:inputs`` order and the ``xml:id``\\s its expression was
    written against. Remove it with :func:`clear_supplied_inputs` before the
    tree is returned to a caller."""
    container = next((c for c in root if c.tag == EXTRACTION_TAG), root)
    out: dict[str, Any] = {}
    acc = _ParseAcc(problems, keep_supplied_inputs=keep_supplied_inputs)
    acc.record_chunks(container)
    by_name = {t.name: t for t in vocab.roots} if vocab is not None else {}
    # Where a name repeats the last is taken, and only it is converted: an
    # id in a discarded one must not resolve to the same path in the kept.
    last = {_local_name(c): c for c in _value_children(container, acc)}
    for name, child in last.items():
        tag = by_name.get(name)
        out[name] = (
            _element_to_value_vocab(child, tag, (name,), acc)
            if tag
            else _element_to_value(child, (name,), acc)
        )
    acc.resolve()
    return out


def parse_supplied_xml(xml: str | bytes) -> etree._Element:
    """Parse XML dgml did not write: no entity expansion, DTD load or network.

    Raises ``ValueError``, worded to follow the name of what was parsed, for:

    - XML that is not well formed.
    - Any DOCTYPE. Entities are not expanded, and an unexpanded one cuts the
      element's text short (``pre &a; post`` reads as ``pre``), silently.
    - Text with an encoding declaration. Text is already decoded, so the
      declaration can only be wrong: encoded as UTF-8 and parsed under it,
      non-ASCII text comes back garbled, silently.

    Comments and processing instructions are dropped: left in, one inside an
    element splits its text, and ``el.text`` is only what precedes it.
    """
    parser = etree.XMLParser(
        resolve_entities=False,
        no_network=True,
        load_dtd=False,
        remove_comments=True,
        remove_pis=True,
    )
    try:
        # Passed as text, not encoded first, so lxml refuses the declaration.
        root = etree.fromstring(xml, parser=parser)
    except etree.XMLSyntaxError as exc:
        raise ValueError(f"is not well-formed XML: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"cannot be parsed as text: {exc}") from exc
    if root.getroottree().docinfo.internalDTD is not None:
        raise ValueError("has a DOCTYPE, which is not accepted")
    return root
