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

import re
from typing import Any

import pytest
from dgml_core.dg_refs import SUPPLIED_INPUTS_KEY, ValueMethod
from dgml_core.extraction_schema import Tag, Vocabulary, json_schema_to_rnc, parse_rnc
from dgml_core.extraction_xml import (
    carry_extraction_over,
    clear_supplied_inputs,
    count_dropped_inputs,
    dgml_xml_to_values,
    drop_unboxed_values,
    embed_extraction_into,
    has_extraction,
    provenance_issues,
    root_to_values,
    standalone_extraction_doc,
    unboxed_value_paths,
    verify_input_citations,
)
from lxml import etree  # type: ignore[import-untyped]

_SCHEMA = {
    "definitions": {"grounded_field": {"type": "object"}},
    "properties": {
        "vendor_name": {"$ref": "#/definitions/grounded_field"},
        "liability_cap": {"$ref": "#/definitions/grounded_field"},
        "indemnification": {
            "type": "object",
            "properties": {"indemnifying_party": {"$ref": "#/definitions/grounded_field"}},
        },
        "line_items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "product_name": {"$ref": "#/definitions/grounded_field"},
                    "unit_price": {"$ref": "#/definitions/grounded_field"},
                },
            },
        },
    },
}


def _vocab() -> object:
    return parse_rnc(json_schema_to_rnc(_SCHEMA, workspace="acme", docset_name="MSA"))


def test_standalone_doc_wraps_fields_in_dg_extraction() -> None:
    vocab = _vocab()
    values = {
        "LiabilityCap": {
            "text": "$500,000",
            "locations": [{"page_number": 2, "bounding_box": [460, 310, 1800, 355]}],
        }
    }
    xml = standalone_extraction_doc(values, vocab=vocab)  # type: ignore[arg-type]
    # extracted values live inside dg:extraction under the root dg:chunk
    assert "<dg:extraction>" in xml
    assert "<dg:chunk" in xml
    assert has_extraction(xml)
    # typed value: decimal normalization + dg:value, plus dg:origin
    assert 'xsi:type="decimal"' in xml
    assert 'dg:value="500000"' in xml
    assert 'dg:origin="2 460 310 1800 355"' in xml
    assert "<docset:LiabilityCap" in xml


def test_multibox_origin_joined_with_semicolons() -> None:
    vocab = _vocab()
    values = {
        "VendorName": {
            "text": "Acme",
            "locations": [
                {"page_number": 1, "bounding_box": [1, 2, 3, 4]},
                {"page_number": 1, "bounding_box": [5, 6, 7, 8]},
            ],
        }
    }
    xml = standalone_extraction_doc(values, vocab=vocab)  # type: ignore[arg-type]
    assert 'dg:origin="1 1 2 3 4; 1 5 6 7 8"' in xml


def test_roundtrip_values_xml_values() -> None:
    vocab = _vocab()
    values = {
        "VendorName": {
            "text": "Acme",
            "locations": [{"page_number": 1, "bounding_box": [1, 2, 3, 4]}],
        },
        "Indemnification": {
            "IndemnifyingParty": {
                "text": "Vendor",
                "locations": [{"page_number": 3, "bounding_box": [180, 450, 900, 490]}],
            }
        },
        "LineItems": [
            {
                "ProductName": {"text": "Widget", "locations": []},
                "UnitPrice": {"text": "9", "locations": []},
            }
        ],
    }
    xml = standalone_extraction_doc(values, vocab=vocab)  # type: ignore[arg-type]
    back = dgml_xml_to_values(xml, vocab=vocab)  # type: ignore[arg-type]

    # Leaf + container survive exactly (no dg:value for non-normalizable text).
    assert back["VendorName"] == values["VendorName"]
    assert back["Indemnification"] == values["Indemnification"]
    # Single-item collection stays a list thanks to the vocab-guided projection.
    assert isinstance(back["LineItems"], list)
    assert len(back["LineItems"]) == 1
    # "9" normalizes to an integer, so the projection gains a value field.
    assert back["LineItems"][0]["UnitPrice"]["value"] == "9"


def test_embed_into_existing_document_tree() -> None:
    """full-extraction: dg:extraction is added as a sibling of the doc tree,
    and re-embedding replaces the prior dg:extraction (no duplicate)."""
    vocab = _vocab()
    core = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<dg:chunk xmlns:dg="http://dgml.io/ns/dg#"\n'
        '          xmlns:docset="http://www.dgml.io/acme/MSA"\n'
        '          xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">\n'
        "  <docset:Body>the whole document tree</docset:Body>\n"
        "</dg:chunk>\n"
    )
    values = {"VendorName": {"text": "Acme", "locations": []}}
    out = embed_extraction_into(core, values, vocab=vocab)  # type: ignore[arg-type]
    assert "the whole document tree" in out  # doc tree preserved
    assert out.count("<dg:extraction>") == 1
    # Re-embedding replaces rather than appends.
    out2 = embed_extraction_into(out, values, vocab=vocab)  # type: ignore[arg-type]
    assert out2.count("<dg:extraction>") == 1
    assert has_extraction(out2)


def test_collection_of_text_leaves_roundtrip() -> None:
    """A list of grounded text values serializes as repeated leaf item elements
    (each with text + dg:origin) and projects back to a list of leaf dicts."""
    schema = {
        "definitions": {"grounded_field": {"type": "object"}},
        "properties": {
            "learning_outcomes": {
                "type": "array",
                "items": {"$ref": "#/definitions/grounded_field"},
            }
        },
    }
    vocab = parse_rnc(json_schema_to_rnc(schema, workspace="ws", docset_name="d"))
    values = {
        "LearningOutcomes": [
            {
                "text": "Analyze data",
                "locations": [{"page_number": 1, "bounding_box": [1, 2, 3, 4]}],
            },
            {"text": "Communicate findings", "locations": []},
        ]
    }
    xml = standalone_extraction_doc(values, vocab=vocab)
    assert xml.count("<docset:LearningOutcome ") + xml.count("<docset:LearningOutcome>") == 2
    assert "Analyze data" in xml
    back = dgml_xml_to_values(xml, vocab=vocab)
    assert back["LearningOutcomes"] == values["LearningOutcomes"]


_CHOICE_RNC = """\
namespace docset = "http://www.dgml.io/acme/programs#"

TotalCredits =
  element docset:TotalCredits {
    ( xsd:integer | ( MinTotalCredits, MaxTotalCredits ) )
  }

MinTotalCredits =
  element docset:MinTotalCredits {
    xsd:integer
  }

MaxTotalCredits =
  element docset:MaxTotalCredits {
    xsd:integer
  }
"""


def test_choice_scalar_branch() -> None:
    """The scalar alternative: TotalCredits carries an integer directly, typed
    from the schema (xsd:integer wins over heuristics on '181 CREDITS')."""
    vocab = parse_rnc(_CHOICE_RNC)
    values = {"TotalCredits": {"text": "181 CREDITS", "locations": []}}
    xml = standalone_extraction_doc(values, vocab=vocab)
    assert '<docset:TotalCredits xsi:type="integer" dg:value="181"' in xml
    assert "MinTotalCredits" not in xml
    assert dgml_xml_to_values(xml, vocab=vocab)["TotalCredits"]["value"] == "181"


def test_integer_strips_thousands_separator() -> None:
    """An xsd:integer with a grouped source like '8,500' normalizes to '8500',
    not '8' (regression: the integer branch used to match \\d+ before the comma)."""
    vocab = parse_rnc(_CHOICE_RNC)
    values = {"TotalCredits": {"text": "8,500", "locations": []}}
    xml = standalone_extraction_doc(values, vocab=vocab)
    assert '<docset:TotalCredits xsi:type="integer" dg:value="8500"' in xml
    assert dgml_xml_to_values(xml, vocab=vocab)["TotalCredits"]["value"] == "8500"


def _string_id_vocab() -> Vocabulary:
    """A vocab with one explicitly string-typed id field and one untyped field."""
    return Vocabulary(
        namespace_uri="http://acme.example/ns#",
        roots=[
            Tag(name="PremiseId", kind="field", value_type="string"),
            Tag(name="Note", kind="field"),  # untyped → heuristic detection
        ],
    )


def test_string_type_emits_verbatim_id_without_coercion() -> None:
    """An explicitly string-typed field emits its text verbatim — no xsi:type, no
    dg:value — so an all-digit id keeps its leading zero instead of being coerced
    to an integer. An untyped sibling with the same text still detects as integer."""
    vocab = _string_id_vocab()
    values = {
        "PremiseId": {
            "text": "0819510000",
            "locations": [{"page_number": 1, "bounding_box": [280, 898, 488, 935]}],
        },
        "Note": {"text": "0819510000", "locations": []},
    }
    xml = standalone_extraction_doc(values, vocab=vocab)
    assert '<docset:PremiseId dg:origin="1 280 898 488 935">0819510000</docset:PremiseId>' in xml
    assert "xsi:type" not in xml.split("<docset:Note")[0]  # PremiseId carries no type
    # Contrast: the untyped sibling still heuristically types as integer — the
    # semantic the string type exists to avoid on ids.
    assert '<docset:Note xsi:type="integer" dg:value="0819510000"' in xml
    # Round-trips as plain text (no value projection for the string id).
    back = dgml_xml_to_values(xml, vocab=vocab)
    assert back["PremiseId"]["text"] == "0819510000"
    assert "value" not in back["PremiseId"]


def test_string_type_unprinted_keeps_value_without_type() -> None:
    """An unprinted string-typed field keeps its mandatory dg:value (verbatim)
    but still carries no xsi:type."""
    vocab = _string_id_vocab()
    values = {
        "PremiseId": {
            "text": "0819510000",
            "value": "0819510000",
            "method": "defaulted",
        },
    }
    xml = standalone_extraction_doc(values, vocab=vocab)
    assert 'dg:method="defaulted"' in xml
    assert "dg:origin" not in xml and "dg:inputs" not in xml
    assert 'dg:value="0819510000"' in xml
    assert "xsi:type" not in xml


def test_choice_range_branch() -> None:
    """The group alternative: a MinTotalCredits/MaxTotalCredits pair of integers."""
    vocab = parse_rnc(_CHOICE_RNC)
    values = {
        "TotalCredits": {
            "MinTotalCredits": {"text": "180", "locations": []},
            "MaxTotalCredits": {"text": "182", "locations": []},
        }
    }
    xml = standalone_extraction_doc(values, vocab=vocab)
    assert '<docset:MinTotalCredits xsi:type="integer" dg:value="180"' in xml
    assert '<docset:MaxTotalCredits xsi:type="integer" dg:value="182"' in xml
    back = dgml_xml_to_values(xml, vocab=vocab)["TotalCredits"]
    assert back["MinTotalCredits"]["value"] == "180"
    assert back["MaxTotalCredits"]["value"] == "182"


def test_has_extraction_false_for_generate_only_file() -> None:
    core = (
        '<dg:chunk xmlns:dg="http://dgml.io/ns/dg#" '
        'xmlns:docset="http://www.dgml.io/acme/MSA">'
        "<docset:Body>tree</docset:Body></dg:chunk>"
    )
    assert has_extraction(core) is False
    assert has_extraction(core.encode("utf-8")) is False  # stored bytes, no decode needed


def test_single_item_collection_inferred_as_container_without_vocab() -> None:
    """The schema-less inference path cannot tell a one-item collection from a
    container — the vocab-guided path (used by the CLI) is what disambiguates."""
    vocab = _vocab()
    values = {"LineItems": [{"ProductName": {"text": "W", "locations": []}}]}
    xml = standalone_extraction_doc(values, vocab=vocab)  # type: ignore[arg-type]
    inferred = dgml_xml_to_values(xml)  # no vocab
    assert isinstance(inferred["LineItems"], dict)  # mis-inferred as container
    guided = dgml_xml_to_values(xml, vocab=vocab)  # type: ignore[arg-type]
    assert isinstance(guided["LineItems"], list)  # correct with the schema


def test_missing_field_is_omitted() -> None:
    vocab = _vocab()
    xml = standalone_extraction_doc({"VendorName": {"text": "Acme", "locations": []}}, vocab=vocab)  # type: ignore[arg-type]
    assert "LiabilityCap" not in xml  # not extracted ⇒ not emitted


# ── values the page doesn't print: inputs + method (DGML 0.71) ────────────────

# The spec's §13 invoice: line items are read off the page; InvoiceTotal is
# derived from them (`## Prompt:` carries the rule).
_INVOICE_RNC = """\
namespace docset = "http://www.dgml.io/acme/invoices#"

Invoice =
  element docset:Invoice {
    (text | VendorName | LineItems | InvoiceTotal)*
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

## Prompt: Compute as sum of Quantity times UnitPrice for each LineItem
InvoiceTotal =
  element docset:InvoiceTotal {
    xsd:decimal
  }
"""


def _invoice_values() -> dict[str, object]:
    return {
        "Invoice": {
            "VendorName": {
                "text": "MagicSoft, Inc.",
                "locations": [{"page_number": 1, "bounding_box": [220, 150, 680, 200]}],
            },
            "LineItems": [
                {
                    "Quantity": {
                        "text": "3",
                        "locations": [{"page_number": 2, "bounding_box": [900, 400, 1100, 440]}],
                    },
                    "UnitPrice": {
                        "text": "$49.95",
                        "locations": [{"page_number": 2, "bounding_box": [1100, 400, 1400, 440]}],
                    },
                },
                {
                    "Quantity": {
                        "text": "1",
                        "locations": [{"page_number": 2, "bounding_box": [900, 450, 1100, 490]}],
                    },
                    "UnitPrice": {
                        "text": "$200.00",
                        "locations": [{"page_number": 2, "bounding_box": [1100, 450, 1400, 490]}],
                    },
                },
            ],
            "InvoiceTotal": {
                "text": "$349.85",
                "value": "349.85",
                "inputs": [
                    "Invoice.LineItems[0].Quantity",
                    "Invoice.LineItems[0].UnitPrice",
                    "Invoice.LineItems[1].Quantity",
                    "Invoice.LineItems[1].UnitPrice",
                ],
                "method": "calculated",
            },
        }
    }


def test_calculated_field_emits_inputs_and_method() -> None:
    """A calculated leaf carries a mandatory dg:value, dg:inputs naming the
    elements it used and dg:method; each input element gains an xml:id
    derived from its path. No dg:origin — the page doesn't print it — and
    none of the retired 0.7 attributes."""
    vocab = parse_rnc(_INVOICE_RNC)
    xml = standalone_extraction_doc(_invoice_values(), vocab=vocab)
    assert 'dg:method="calculated"' in xml
    assert (
        'dg:inputs="#invoice-line-items-0-quantity; #invoice-line-items-0-unit-price; '
        '#invoice-line-items-1-quantity; #invoice-line-items-1-unit-price"' in xml
    )
    assert "computed" not in xml
    assert "dg:itemprop" not in xml and "dg:href" not in xml
    assert "<docset:InvoiceTotal dg:origin" not in xml
    # Schema-declared xsd:decimal + the model's canonical value.
    assert 'xsi:type="decimal" dg:value="349.85"' in xml
    assert ">$349.85</docset:InvoiceTotal>" in xml
    # Sources carry the referenced ids; unreferenced elements carry none.
    assert 'xml:id="invoice-line-items-0-quantity"' in xml
    assert 'xml:id="invoice-line-items-1-unit-price"' in xml
    assert "VendorName xml:id" not in xml


def test_calculated_field_roundtrip() -> None:
    """XML → values reconstructs the calculated leaf, mapping #id inputs back
    to dotted paths; grounded leaves are untouched."""
    vocab = parse_rnc(_INVOICE_RNC)
    values = _invoice_values()
    back = dgml_xml_to_values(standalone_extraction_doc(values, vocab=vocab), vocab=vocab)
    invoice = values["Invoice"]
    assert isinstance(invoice, dict)
    assert back["Invoice"]["InvoiceTotal"] == invoice["InvoiceTotal"]
    assert back["Invoice"]["VendorName"] == invoice["VendorName"]
    # Grounded line-item leaves gain their normalized dg:value on the way back.
    assert back["Invoice"]["LineItems"][0]["UnitPrice"]["value"] == "49.95"


def test_method_member_writes_the_same_xml_and_reads_back_plain() -> None:
    """``dg:method`` is a :class:`ValueMethod` value: a member in the values
    writes byte-identical XML to the bare string, and reading the XML back
    yields the bare string in the (JSON-shaped) values."""
    vocab = parse_rnc(_INVOICE_RNC)
    values = _invoice_values()
    invoice = values["Invoice"]
    assert isinstance(invoice, dict)
    assert invoice["InvoiceTotal"]["method"] == "calculated"
    plain_xml = standalone_extraction_doc(values, vocab=vocab)
    invoice["InvoiceTotal"]["method"] = ValueMethod.CALCULATED
    assert standalone_extraction_doc(values, vocab=vocab) == plain_xml
    back = dgml_xml_to_values(plain_xml, vocab=vocab)
    method = back["Invoice"]["InvoiceTotal"]["method"]
    assert method == ValueMethod.CALCULATED and type(method) is str


def test_calculation_is_written_as_given_and_reads_back() -> None:
    """A calculated leaf's ``calculation`` is written as ``dg:calculation``
    (DGML 0.72) after ``dg:method``, and reading the XML returns the same
    expression, whatever characters it holds."""
    vocab = parse_rnc(_INVOICE_RNC)
    values = _invoice_values()
    invoice = values["Invoice"]
    assert isinstance(invoice, dict)
    expression = "$in[1] * $in[2] + $in[3] * $in[4]"
    invoice["InvoiceTotal"]["calculation"] = expression
    xml = standalone_extraction_doc(values, vocab=vocab)
    assert f'dg:method="calculated" dg:calculation="{expression}"' in xml
    assert (
        dgml_xml_to_values(xml, vocab=vocab)["Invoice"]["InvoiceTotal"] == (invoice["InvoiceTotal"])
    )

    quoted = """if ($in[1] < 2) then "a" else 'b'"""
    invoice["InvoiceTotal"]["calculation"] = quoted
    back = dgml_xml_to_values(standalone_extraction_doc(values, vocab=vocab), vocab=vocab)
    assert back["Invoice"]["InvoiceTotal"]["calculation"] == quoted


def test_calculation_in_existing_xml_reads_back() -> None:
    """A file that already carries ``dg:calculation`` returns it in the values
    JSON, with or without a schema to read the file by."""
    xml = _ext(
        '<docset:Qty xml:id="qty" dg:origin="1 1 1 2 2">3</docset:Qty>'
        '<docset:Price xml:id="price" dg:origin="1 3 1 4 2">2</docset:Price>'
        '<docset:Total dg:value="6" dg:inputs="#qty; #price" dg:method="calculated" '
        'dg:calculation="$qty * $price">6</docset:Total>'
    )
    total = dgml_xml_to_values(xml)["Total"]
    assert total["calculation"] == "$qty * $price"
    assert (total["method"], total["inputs"]) == ("calculated", ["Qty", "Price"])
    assert "calculation" not in dgml_xml_to_values(xml)["Qty"]


def test_calculation_is_written_only_with_the_calculated_method() -> None:
    """``dg:calculation`` is allowed only beside ``dg:method="calculated"``.
    It is not written on an inferred value, on a printed one, or when no
    input resolves and the method is not written either."""
    vocab = parse_rnc(_INVOICE_RNC)

    def xml_with(change: dict[str, Any], leaf: str = "InvoiceTotal") -> str:
        values = _invoice_values()
        invoice = values["Invoice"]
        assert isinstance(invoice, dict)
        invoice[leaf].update({"calculation": "sum($in)", **change})
        return standalone_extraction_doc(values, vocab=vocab)

    assert 'dg:calculation="sum($in)"' in xml_with({})
    assert "dg:calculation" not in xml_with({"method": "inferred"})
    assert "dg:calculation" not in xml_with({}, leaf="VendorName")
    dangling = xml_with({"inputs": ["Invoice.Bogus"]})
    assert "dg:method" not in dangling and "dg:calculation" not in dangling
    assert "dg:calculation" not in xml_with({"calculation": "  "})


def test_calculation_is_not_written_once_an_input_is_not() -> None:
    """The values form: the expression is written while every ``inputs``
    entry and every ``evidence`` item is. With one left out, ``$in[n]`` would
    count other inputs than the expression was written against, and dgml does
    not parse it to see whether that matters."""
    vocab = parse_rnc(_INVOICE_RNC)
    boxed = {"text": "5", "locations": [{"page_number": 1, "bounding_box": [1, 1, 2, 2]}]}

    def total_line(change: Any) -> str:
        values = _invoice_values()
        invoice = values["Invoice"]
        assert isinstance(invoice, dict)
        invoice["InvoiceTotal"]["calculation"] = "sum($in)"
        change(invoice["InvoiceTotal"])
        xml = standalone_extraction_doc(values, vocab=vocab)
        return next(line for line in xml.splitlines() if "<docset:InvoiceTotal" in line)

    assert 'dg:calculation="sum($in)"' in total_line(lambda total: None)
    assert 'dg:calculation="sum($in)"' in total_line(lambda t: t.__setitem__("evidence", [boxed]))
    for change in (
        lambda t: t["inputs"].append("Invoice.Bogus"),  # names nothing
        lambda t: t["inputs"].append(3),  # not a path
        lambda t: t.__setitem__("evidence", [boxed, {"text": "5"}]),  # an item with no box
    ):
        line = total_line(change)
        assert 'dg:method="calculated"' in line and "dg:calculation" not in line


# ── the dg:inputs an extractor's XML supplied (order and xml:ids) ────────────

_TOTAL_RNC = """\
namespace dg = "http://dgml.io/ns/dg#"
namespace docset = "http://www.dgml.io/acme/invoices#"

start =
  element dg:chunk {
    (text | Qty | Price | Total | Tax)*
  }

Qty =
  element docset:Qty {
    xsd:integer
  }

Price =
  element docset:Price {
    xsd:integer
  }

Total =
  element docset:Total {
    xsd:integer
  }

Tax =
  element docset:Tax {
    xsd:integer
  }
"""

#: A total whose ``dg:inputs`` names an evidence chunk before its two fields,
#: with ids that are not the ones dgml derives from the paths.
_SUPPLIED_XML = (
    '<dg:chunk xmlns:dg="http://dgml.io/ns/dg#" '
    'xmlns:docset="http://www.dgml.io/acme/invoices#"><dg:extraction>'
    '<docset:Qty xml:id="q1" dg:value="3" dg:origin="1 1 1 2 2">3</docset:Qty>'
    '<docset:Price xml:id="p1" dg:value="2" dg:origin="1 3 1 4 2">2</docset:Price>'
    '<dg:chunk xml:id="n1" dg:origin="1 5 1 6 2">10</dg:chunk>'
    '<docset:Total dg:value="16" dg:inputs="#n1; #q1; #p1" dg:method="calculated" '
    'dg:calculation="$in[1] + $q1 * $p1">16</docset:Total>'
    "</dg:extraction></dg:chunk>"
)
_SUPPLIED = [
    {"id": "n1", "evidence": True},
    {"id": "q1", "evidence": False},
    {"id": "p1", "evidence": False},
]


def _supplied_tree(xml: str = _SUPPLIED_XML) -> dict[str, Any]:
    """*xml* as the tree of an extractor's XML output."""
    return root_to_values(
        etree.fromstring(xml), vocab=parse_rnc(_TOTAL_RNC), keep_supplied_inputs=True
    )


def _total_line(xml: str) -> str:
    return next(line.strip() for line in xml.splitlines() if "<docset:Total" in line)


def test_supplied_inputs_are_kept_only_when_asked_and_only_with_a_calculation() -> None:
    """The key is the writer's: a file read (``dgml_xml_to_values``) never
    returns it. It is set on a leaf with ``dg:calculation`` whose every
    reference names something in the file."""
    vocab = parse_rnc(_TOTAL_RNC)
    assert SUPPLIED_INPUTS_KEY not in dgml_xml_to_values(_SUPPLIED_XML, vocab=vocab)["Total"]

    total = _supplied_tree()["Total"]
    assert total[SUPPLIED_INPUTS_KEY] == _SUPPLIED
    assert total["inputs"] == ["Qty", "Price"]
    assert [item["text"] for item in total["evidence"]] == ["10"]

    no_expression = _SUPPLIED_XML.replace(' dg:calculation="$in[1] + $q1 * $p1"', "")
    assert SUPPLIED_INPUTS_KEY not in _supplied_tree(no_expression)["Total"]
    # A reference to nothing in the file is not written back, so no list is kept.
    dangling = _SUPPLIED_XML.replace("#n1; #q1; #p1", "#n1; #q1; #gone")
    assert SUPPLIED_INPUTS_KEY not in _supplied_tree(dangling)["Total"]
    # The expression was written against all three, so it is not written either.
    written = _total_line(standalone_extraction_doc(_supplied_tree(dangling), vocab=vocab))
    assert 'dg:method="calculated"' in written and "dg:calculation" not in written


def test_a_kept_list_writes_the_supplied_order_and_ids() -> None:
    """An expression counts on the order of ``dg:inputs`` (``$in[n]``) and on
    the ids of its inputs (``$<xml:id>``), so both are written as supplied."""
    vocab = parse_rnc(_TOTAL_RNC)
    tree = _supplied_tree()
    xml = standalone_extraction_doc(tree, vocab=vocab)
    assert (
        'dg:inputs="#n1; #q1; #p1" dg:method="calculated" dg:calculation="$in[1] + $q1 * $p1"'
    ) in _total_line(xml)
    assert '<docset:Qty xml:id="q1"' in xml and '<docset:Price xml:id="p1"' in xml
    assert '<dg:chunk xml:id="n1" dg:origin="1 5 1 6 2">10</dg:chunk>' in xml
    assert provenance_issues(xml) == []

    # The file reads back as the tree without the writer's key.
    clear_supplied_inputs(tree)
    assert SUPPLIED_INPUTS_KEY not in tree["Total"]
    assert dgml_xml_to_values(xml, vocab=vocab) == tree
    # Without the key (the values form) dgml writes fields, then chunks, with its ids.
    assert 'dg:inputs="#qty; #price; #total--in-0"' in _total_line(
        standalone_extraction_doc(tree, vocab=vocab)
    )


@pytest.mark.parametrize(
    "change",
    [
        lambda total: total["inputs"].pop(),  # an input dgml dropped
        lambda total: total["inputs"].__setitem__(1, "Gone"),  # one that no longer resolves
        lambda total: total["evidence"][0].__setitem__("locations", []),  # a chunk lost its box
        lambda total: total[SUPPLIED_INPUTS_KEY].pop(),  # a list that names fewer
        lambda total: total[SUPPLIED_INPUTS_KEY].__setitem__(0, {"id": "n1"}),  # malformed
        lambda total: total.__setitem__(SUPPLIED_INPUTS_KEY, "n1"),
    ],
)
def test_a_supplied_list_is_not_kept_once_it_no_longer_matches_the_inputs(change: Any) -> None:
    """With an input gone the expression is stale whatever dgml writes, and
    the entries no longer line up with what is left: dgml writes its own
    order and ids, as for a leaf with no list, and leaves the expression out."""
    vocab = parse_rnc(_TOTAL_RNC)
    tree = _supplied_tree()
    change(tree["Total"])
    with_list = standalone_extraction_doc(tree, vocab=vocab)
    assert "dg:calculation" not in with_list and "q1" not in with_list
    assert 'xml:id="qty"' in with_list and 'dg:method="calculated"' in _total_line(with_list)
    assert provenance_issues(with_list) == []
    # Otherwise the file is the one a leaf with no list gets.
    clear_supplied_inputs(tree)
    without = standalone_extraction_doc(tree, vocab=vocab)
    assert with_list == without.replace(' dg:calculation="$in[1] + $q1 * $p1"', "")


def test_a_supplied_list_is_not_kept_when_the_calculation_is_not_written() -> None:
    vocab = parse_rnc(_TOTAL_RNC)
    tree = _supplied_tree()
    tree["Total"]["method"] = "inferred"
    xml = standalone_extraction_doc(tree, vocab=vocab)
    assert 'dg:inputs="#qty; #price; #total--in-0" dg:method="inferred"' in _total_line(xml)
    assert "dg:calculation" not in xml


def test_a_supplied_id_is_not_kept_where_it_would_repeat_or_is_not_a_name() -> None:
    """Every ``xml:id`` in the file stays unique and referenceable. An input
    whose supplied id cannot be written gets dgml's; the others keep theirs.
    The expression may name the id that was lost, so it is not written."""
    vocab = parse_rnc(_TOTAL_RNC)

    def written(qty_id: str, price_id: str = "p1") -> str:
        """The total written with those supplied ids for Qty and Price."""
        tree = _supplied_tree()
        supplied = tree["Total"][SUPPLIED_INPUTS_KEY]
        supplied[1]["id"], supplied[2]["id"] = qty_id, price_id
        xml = standalone_extraction_doc(tree, vocab=vocab)
        assert provenance_issues(xml) == []
        return _total_line(xml)

    # Not an NCName: it could be neither a reference nor a variable name.
    assert 'dg:inputs="#n1; #qty; #p1" dg:method="calculated">' in written("1 q")
    # One id supplied for two inputs: the first keeps it.
    assert 'dg:inputs="#n1; #q1; #price" dg:method="calculated">' in written("q1", "q1")
    # Each other's dgml id: still unique, so both are kept, and so is the expression.
    assert 'dg:inputs="#n1; #price; #qty" dg:method="calculated" dg:calculation=' in written(
        "price", "qty"
    )


def test_a_kept_supplied_id_is_never_given_to_another_element() -> None:
    """Where dgml's own id for an element is a supplied id that is kept,
    dgml's is the one that changes: ``$tax`` in the expression must go on
    naming the input it was written for."""
    vocab = parse_rnc(_TOTAL_RNC)
    tree = _supplied_tree()
    # Qty was supplied as "tax", and names a printed Tax, whose own id is "tax".
    tree["Total"][SUPPLIED_INPUTS_KEY][1]["id"] = "tax"
    tree["Tax"] = {"text": "1", "locations": tree["Price"]["locations"]}
    tree["Qty"]["inputs"] = ["Tax"]
    xml = standalone_extraction_doc(tree, vocab=vocab)
    assert 'dg:inputs="#n1; #tax; #p1"' in _total_line(xml)
    assert '<docset:Qty xml:id="tax"' in xml and 'dg:inputs="#tax--2"' in xml
    assert '<docset:Tax xml:id="tax--2"' in xml
    assert provenance_issues(xml) == []

    # The suffix steps past an id that is itself in use.
    tree["Total"][SUPPLIED_INPUTS_KEY][2]["id"] = "tax--2"
    xml = standalone_extraction_doc(tree, vocab=vocab)
    assert 'dg:inputs="#n1; #tax; #tax--2"' in _total_line(xml)
    assert '<docset:Tax xml:id="tax--3"' in xml
    assert provenance_issues(xml) == []


def test_an_input_that_loses_its_id_does_not_take_another_inputs() -> None:
    """full-extraction: the tree holds Price's supplied id, so Price gets
    dgml's, "price". Qty was supplied as "price" and keeps it, and Price is
    written under a suffixed id: ``$price`` could never come to name Price.
    With Price's own id gone the expression is not written."""
    vocab = parse_rnc(_TOTAL_RNC)
    tree = _supplied_tree()
    tree["Total"][SUPPLIED_INPUTS_KEY][1]["id"] = "price"
    core = (
        '<dg:chunk xmlns:dg="http://dgml.io/ns/dg#" '
        'xmlns:docset="http://www.dgml.io/acme/invoices#">'
        '<docset:Body xml:id="p1">the document tree</docset:Body></dg:chunk>'
    )
    xml = embed_extraction_into(core, tree, vocab=vocab)
    assert 'dg:inputs="#n1; #price; #price--2" dg:method="calculated">' in _total_line(xml)
    qty, price = (
        next(line for line in xml.splitlines() if f"<docset:{name}" in line)
        for name in ("Qty", "Price")
    )
    assert 'xml:id="price"' in qty and 'xml:id="price--2"' in price
    assert xml.count('xml:id="p1"') == 1


#: A second calculated value that names the total's chunk by its id.
_TAX_XML = (
    '<docset:Tax dg:value="1" dg:inputs="#n1" dg:method="calculated" '
    'dg:calculation="$n1 div 10">1</docset:Tax>'
)


def _two_values_one_chunk() -> dict[str, Any]:
    return _supplied_tree(_SUPPLIED_XML.replace("</dg:extraction>", _TAX_XML + "</dg:extraction>"))


def test_a_chunk_two_calculations_name_is_written_once() -> None:
    """Evidence is held per value, so the one chunk two values name arrives
    as an item on each. Both expressions may name it by its id (``$n1``), so
    it is written once, under that id, and both ``dg:inputs`` reference it."""
    vocab = parse_rnc(_TOTAL_RNC)
    tree = _two_values_one_chunk()
    xml = standalone_extraction_doc(tree, vocab=vocab)
    assert 'dg:inputs="#n1; #q1; #p1"' in _total_line(xml)
    assert 'dg:inputs="#n1" dg:method="calculated" dg:calculation="$n1 div 10"' in xml
    assert xml.count("<dg:chunk xml:id=") == 1 and xml.count('xml:id="n1"') == 1
    assert provenance_issues(xml) == []

    # Each value reads the chunk back as its own evidence.
    clear_supplied_inputs(tree)
    assert dgml_xml_to_values(xml, vocab=vocab) == tree


def test_a_chunk_one_value_names_twice_is_written_once() -> None:
    """``$in`` has one item for each reference, so both stay in ``dg:inputs``."""
    twice = _SUPPLIED_XML.replace("#n1; #q1; #p1", "#n1; #q1; #n1")
    xml = standalone_extraction_doc(_supplied_tree(twice), vocab=parse_rnc(_TOTAL_RNC))
    assert 'dg:inputs="#n1; #q1; #n1"' in _total_line(xml)
    assert xml.count("<dg:chunk xml:id=") == 1
    assert provenance_issues(xml) == []


@pytest.mark.parametrize(
    "change",
    [
        # Another text, box, type or value under the same id: not that chunk.
        lambda tax: tax["evidence"][0].__setitem__("text", "11"),
        lambda tax: tax["evidence"][0].__setitem__(
            "locations", [{"page_number": 2, "bounding_box": [5, 1, 6, 2]}]
        ),
        lambda tax: tax["evidence"][0].__setitem__("type", "integer"),
        lambda tax: tax["evidence"][0].__setitem__("value", "10.0"),
        # A value whose list is not kept is written with dgml's ids throughout.
        lambda tax: tax.__setitem__("method", "inferred"),
    ],
)
def test_a_chunk_is_shared_only_where_it_is_the_same_chunk(change: Any) -> None:
    tree = _two_values_one_chunk()
    change(tree["Tax"])
    xml = standalone_extraction_doc(tree, vocab=parse_rnc(_TOTAL_RNC))
    assert 'dg:inputs="#n1; #q1; #p1"' in _total_line(xml)
    assert xml.count('xml:id="n1"') == 1
    assert '<dg:chunk xml:id="tax--in-0"' in xml and 'dg:inputs="#tax--in-0"' in xml
    # ``$n1`` would read the total's chunk, not this one: the expression is left out.
    assert "$n1 div 10" not in xml and "dg:calculation" in _total_line(xml)
    assert provenance_issues(xml) == []


def test_a_chunks_type_and_value_are_read_and_written_back() -> None:
    """A ``dg:calculation`` reads an input's typed value: its ``dg:value``
    cast to its ``xsi:type``, and its text only without them (DGML 0.72, §13
    rule 8). A chunk printed as "$10.50" computes only with both."""
    vocab = parse_rnc(_TOTAL_RNC)
    typed = _SUPPLIED_XML.replace(
        '<dg:chunk xml:id="n1" dg:origin="1 5 1 6 2">10</dg:chunk>',
        '<dg:chunk xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xml:id="n1" '
        'xsi:type="decimal" dg:value="10.50" dg:origin="1 5 1 6 2">$10.50</dg:chunk>',
    )
    tree = _supplied_tree(typed)
    assert tree["Total"]["evidence"] == [
        {
            "text": "$10.50",
            "locations": [{"page_number": 1, "bounding_box": [5, 1, 6, 2]}],
            "value": "10.50",
            "type": "decimal",
        }
    ]
    xml = standalone_extraction_doc(tree, vocab=vocab)
    assert (
        '<dg:chunk xml:id="n1" xsi:type="decimal" dg:value="10.50" '
        'dg:origin="1 5 1 6 2">$10.50</dg:chunk>'
    ) in xml
    clear_supplied_inputs(tree)
    assert dgml_xml_to_values(xml, vocab=vocab) == tree

    # Either attribute alone is kept as it is.
    for attr in (' xsi:type="decimal"', ' dg:value="10.50"'):
        written = standalone_extraction_doc(_supplied_tree(typed.replace(attr, "")), vocab=vocab)
        assert attr not in written and typed.count(attr) == 1
        other = ' dg:value="10.50"' if "type" in attr else ' xsi:type="decimal"'
        assert f'<dg:chunk xml:id="n1"{other} dg:origin=' in written


def test_a_chunks_type_is_written_with_no_prefix() -> None:
    """dgml binds no prefix for XML Schema in the file it writes. A name
    under a prefix bound to it is the same type; any other names none."""
    xsi = 'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"'

    def chunk_type(attrs: str) -> Any:
        xml = _SUPPLIED_XML.replace('<dg:chunk xml:id="n1"', f'<dg:chunk {xsi} {attrs} xml:id="n1"')
        return _supplied_tree(xml)["Total"]["evidence"][0].get("type")

    assert chunk_type('xmlns:xs="http://www.w3.org/2001/XMLSchema" xsi:type="xs:decimal"') == (
        "decimal"
    )
    assert chunk_type('xmlns:acme="http://example.com/types" xsi:type="acme:money"') is None
    assert chunk_type('xsi:type="xs:decimal"') is None  # a prefix bound to nothing
    assert chunk_type('xsi:type="not a name"') is None

    # A values tree's own item: a type the file could not resolve is not written.
    tree = _supplied_tree()
    tree["Total"]["evidence"][0]["type"] = "xs:decimal"
    assert "xsi:type" not in standalone_extraction_doc(tree, vocab=parse_rnc(_TOTAL_RNC)).replace(
        'xsi:type="integer"', ""
    )


def test_a_supplied_id_the_document_tree_holds_is_not_kept() -> None:
    """full-extraction: the generated tree's ids are taken already. ``$q1``
    would name an element of that tree, so the expression is not written."""
    vocab = parse_rnc(_TOTAL_RNC)
    core = (
        '<dg:chunk xmlns:dg="http://dgml.io/ns/dg#" '
        'xmlns:docset="http://www.dgml.io/acme/invoices#">'
        '<docset:Body xml:id="q1">the document tree</docset:Body></dg:chunk>'
    )
    xml = embed_extraction_into(core, _supplied_tree(), vocab=vocab)
    assert 'dg:inputs="#n1; #qty; #p1" dg:method="calculated">' in _total_line(xml)
    assert xml.count('xml:id="q1"') == 1 and xml.count('xml:id="qty"') == 1


def test_dangling_inputs_dropped() -> None:
    """Malformed or dangling inputs entries are dropped; when none survive, a
    calculated value can't keep its method (calculated requires inputs), so
    the element is left with only its dg:value — an unsupported value the
    consistency check reports."""
    vocab = parse_rnc(_INVOICE_RNC)
    values = _invoice_values()
    invoice = values["Invoice"]
    assert isinstance(invoice, dict)
    invoice["InvoiceTotal"]["inputs"] = [
        "Invoice.LineItems[9].Quantity",  # index out of range
        "Invoice.NoSuchField",  # unknown key
        "not a [valid path",  # unparseable
    ]
    xml = standalone_extraction_doc(values, vocab=vocab)
    assert 'dg:value="349.85"' in xml
    assert "dg:inputs" not in xml
    assert "dg:method" not in xml
    assert "xml:id" not in xml


def test_partial_dangling_inputs_keep_resolvable_refs() -> None:
    vocab = parse_rnc(_INVOICE_RNC)
    values = _invoice_values()
    invoice = values["Invoice"]
    assert isinstance(invoice, dict)
    invoice["InvoiceTotal"]["inputs"] = [
        "Invoice.LineItems[0].Quantity",
        "Invoice.Bogus",
    ]
    xml = standalone_extraction_doc(values, vocab=vocab)
    assert 'dg:inputs="#invoice-line-items-0-quantity" dg:method="calculated"' in xml


def test_unprinted_without_canonical_value_falls_back_to_text() -> None:
    """No model-provided ``value``: dg:value comes from the schema-typed
    normalization of the display text (an unprinted value always carries
    dg:value)."""
    vocab = parse_rnc(_INVOICE_RNC)
    values = _invoice_values()
    invoice = values["Invoice"]
    assert isinstance(invoice, dict)
    del invoice["InvoiceTotal"]["value"]
    xml = standalone_extraction_doc(values, vocab=vocab)
    assert 'xsi:type="decimal" dg:value="349.85"' in xml  # normalized from "$349.85"


def test_count_dropped_inputs() -> None:
    values = _invoice_values()
    assert count_dropped_inputs(values) == 0
    invoice = values["Invoice"]
    assert isinstance(invoice, dict)
    invoice["InvoiceTotal"]["inputs"] = [
        "Invoice.LineItems[0].Quantity",  # resolves
        "Invoice.LineItems[9].Quantity",  # dangles
        "not a [valid path",  # malformed
        42,  # non-string
    ]
    assert count_dropped_inputs(values) == 3


def test_inputs_into_a_leafs_own_keys_are_dropped() -> None:
    """``Total.value`` or ``X.evidence[0]`` resolve in the values tree but name
    no element, so they'd be stamped as a dg:inputs target no xml:id answers;
    they are dropped (and counted) instead."""
    vocab = parse_rnc(_INVOICE_RNC)
    values = _invoice_values()
    invoice = values["Invoice"]
    assert isinstance(invoice, dict)
    invoice["InvoiceTotal"]["inputs"] = [
        "Invoice.LineItems[0].Quantity",  # resolves
        "Invoice.LineItems[0].Quantity.value",  # inside a leaf
        "Invoice.LineItems[0].Quantity.locations[0]",  # inside a leaf
    ]
    assert count_dropped_inputs(values) == 2
    xml = standalone_extraction_doc(values, vocab=vocab)
    assert provenance_issues(xml) == []


def test_bare_value_is_not_flagged_by_the_xml_check() -> None:
    """A calculated value whose inputs all dangle is written bare by the
    serializer (no dg:method — calculated requires inputs). In the XML that
    looks the same as any other bare value, so provenance_issues leaves it
    alone; extraction drops such values before writing (drop_unboxed_values)."""
    vocab = parse_rnc(_INVOICE_RNC)
    values = _invoice_values()
    invoice = values["Invoice"]
    assert isinstance(invoice, dict)
    invoice["InvoiceTotal"]["inputs"] = ["Invoice.Bogus"]  # all inputs dangle
    xml = standalone_extraction_doc(values, vocab=vocab)
    assert provenance_issues(xml) == []
    result = drop_unboxed_values(values)
    assert result.unsupported == 1 and "InvoiceTotal" not in invoice


def _ext(body: str) -> str:
    return (
        '<dg:chunk xmlns:dg="http://dgml.io/ns/dg#" '
        'xmlns:docset="http://www.dgml.io/acme/invoices#">'
        f"<dg:extraction>{body}</dg:extraction></dg:chunk>"
    )


@pytest.mark.parametrize(
    ("element", "detail"),
    [
        (
            '<docset:A dg:origin="1 1 1 2 2" dg:method="inferred" dg:value="x">x</docset:A>',
            "dg:method on an element with dg:origin",
        ),
        (
            '<docset:A xml:id="b">b</docset:A>'
            '<docset:A dg:method="defaulted" dg:inputs="#b" dg:value="x">x</docset:A>',
            "defaulted value with dg:inputs",
        ),
        (
            '<docset:A dg:method="calculated" dg:value="x">x</docset:A>',
            "calculated value with no dg:inputs",
        ),
        ('<docset:A dg:method="guessed" dg:value="x">x</docset:A>', "unknown dg:method 'guessed'"),
    ],
)
def test_provenance_issues_flags_misplaced_method(element: str, detail: str) -> None:
    found = provenance_issues(_ext(element))
    assert ("method_misplaced", "A", detail) in found


def test_provenance_issues_flags_dangling_and_cyclic_inputs() -> None:
    xml = _ext(
        '<docset:A xml:id="a" dg:value="1" dg:inputs="#b" dg:method="calculated">1</docset:A>'
        '<docset:B xml:id="b" dg:value="2" dg:inputs="#a" dg:method="calculated">2</docset:B>'
        '<docset:C xml:id="c" dg:value="3" dg:inputs="#c" dg:method="inferred">3</docset:C>'
        '<docset:D dg:value="4" dg:inputs="#gone; f1#elsewhere" dg:method="inferred">4</docset:D>'
    )
    found = provenance_issues(xml)
    assert ("inputs_dangling", "D", "#gone") in found
    assert not any(detail == "f1#elsewhere" for _, _, detail in found)  # cross-file: unchecked
    cycles = {tag for kind, tag, _ in found if kind == "inputs_cycle"}
    assert cycles == {"A", "B", "C"}


def test_provenance_issues_reads_legacy_computed() -> None:
    """A 0.7 computed element with sources checks cleanly; one without reads
    as unsupported (it was computed_field_unattributed before)."""
    ok = _ext(
        '<docset:P xml:id="p1" dg:origin="1 1 1 2 2">5</docset:P>'
        '<docset:Total dg:origin="computed" dg:value="10" '
        'dg:itemprop="computedFrom" dg:href="#p1">10</docset:Total>'
    )
    assert provenance_issues(ok) == []
    bare = _ext('<docset:Total dg:origin="computed" dg:value="10">10</docset:Total>')
    assert [k for k, _, _ in provenance_issues(bare)] == ["value_unsupported"]


def test_legacy_computed_crossfile_href_reads_as_inputs() -> None:
    """A 0.7 dg:origin="computed" element reads in its 0.71 form: no boxes,
    its dg:href targets as inputs. A target outside this file (fileid#id)
    can't be mapped to a values path, so it survives as the raw reference."""
    xml = _ext(
        '<docset:InvoiceTotal dg:origin="computed" dg:value="10" '
        'dg:itemprop="computedFrom" dg:href="5kqt9r5fowno#notice-1; #unknown-local">'
        "$10</docset:InvoiceTotal>"
    )
    back = dgml_xml_to_values(xml)
    total = back["InvoiceTotal"]
    assert total["inputs"] == ["5kqt9r5fowno#notice-1", "#unknown-local"]
    assert total["method"] == "inferred"  # no dg:method stated: the safe reading
    assert "locations" not in total and "computed" not in total


def test_partly_printed_value_keeps_boxes_and_inputs() -> None:
    """The lease "3/1" case: one element holds the printed text's boxes, the
    completed date as dg:value, and dg:inputs naming what supplied the year.
    No dg:method — the boxes already say it was read."""
    vocab = Vocabulary(
        namespace_uri="http://www.dgml.io/acme/leases#",
        roots=[
            Tag(name="CommencementDate", kind="field", value_type="date"),
            Tag(name="PeriodStart", kind="field", value_type="date"),
        ],
    )
    values = {
        "CommencementDate": {
            "text": "March 1, 2026",
            "value": "2026-03-01",
            "locations": [{"page_number": 1, "bounding_box": [100, 200, 300, 230]}],
        },
        "PeriodStart": {
            "text": "3/1",
            "value": "2026-03-01",
            "locations": [{"page_number": 2, "bounding_box": [410, 980, 520, 1025]}],
            "inputs": ["CommencementDate"],
        },
    }
    xml = standalone_extraction_doc(values, vocab=vocab)
    assert (
        '<docset:PeriodStart xsi:type="date" dg:value="2026-03-01" '
        'dg:origin="2 410 980 520 1025" dg:inputs="#commencement-date">3/1</docset:PeriodStart>'
    ) in xml
    assert 'xml:id="commencement-date"' in xml
    assert "dg:method" not in xml
    assert provenance_issues(xml) == []
    back = dgml_xml_to_values(xml, vocab=vocab)
    assert back["PeriodStart"]["inputs"] == ["CommencementDate"]
    assert back["PeriodStart"]["locations"] == values["PeriodStart"]["locations"]
    assert "method" not in back["PeriodStart"]


def test_currency_symbol_boxed_twice_with_an_input() -> None:
    """Several boxes mean the same text printed more than once."""
    vocab = Vocabulary(
        namespace_uri="http://www.dgml.io/acme/leases#",
        roots=[Tag(name="PremisesAddress", kind="field"), Tag(name="Currency", kind="field")],
    )
    values = {
        "PremisesAddress": {
            "text": "100 King St W, Toronto",
            "locations": [{"page_number": 1, "bounding_box": [1, 2, 3, 4]}],
        },
        "Currency": {
            "text": "$",
            "value": "CAD",
            "locations": [
                {"page_number": 2, "bounding_box": [1510, 880, 1528, 915]},
                {"page_number": 2, "bounding_box": [1510, 1240, 1528, 1275]},
            ],
            "inputs": ["PremisesAddress"],
        },
    }
    xml = standalone_extraction_doc(values, vocab=vocab)
    assert 'dg:origin="2 1510 880 1528 915; 2 1510 1240 1528 1275"' in xml
    assert 'dg:inputs="#premises-address"' in xml


def test_defaulted_value_never_carries_inputs() -> None:
    vocab = Vocabulary(
        namespace_uri="http://www.dgml.io/acme/leases#",
        roots=[
            Tag(name="Notes", kind="field"),
            Tag(name="LateFeeGraceDays", kind="field", value_type="integer"),
        ],
    )
    values = {
        "Notes": {"text": "n", "locations": [{"page_number": 1, "bounding_box": [1, 2, 3, 4]}]},
        "LateFeeGraceDays": {
            "text": "0",
            "value": "0",
            "method": "defaulted",
            "inputs": ["Notes"],  # a sloppy producer: defaulted forbids inputs
        },
    }
    xml = standalone_extraction_doc(values, vocab=vocab)
    assert '<docset:LateFeeGraceDays xsi:type="integer" dg:value="0" dg:method="defaulted">' in xml
    assert "dg:inputs" not in xml
    back = dgml_xml_to_values(xml, vocab=vocab)
    assert back["LateFeeGraceDays"] == {"text": "0", "value": "0", "method": "defaulted"}


# ── evidence: inputs that aren't schema fields become dg:chunk (rule 7) ──────


# ── input citations ──────────────────────────────────────────────────────────


def _bill() -> dict[str, Any]:
    return {
        "Items": [
            {"Name": {"text": "Customer Charge"}, "Amount": {"text": "$12.75", "value": "12.75"}},
            {"Name": {"text": "Gas Delivery"}, "Amount": {"text": "$318.40"}},
            {"Name": {"text": "Gas Delivery"}, "Amount": {"text": "$27.05"}},
            {"Name": {"text": "City Utility Tax"}, "Amount": {"text": "$58.20"}},
        ],
        "Tax": {"text": "58.20", "method": "calculated", "inputs": []},
    }


def _verify(inputs: list[Any]) -> tuple[Any, tuple[int, int]]:
    values = _bill()
    values["Tax"]["inputs"] = inputs
    result = verify_input_citations(values)
    return values["Tax"].get("inputs"), (result.repaired, result.dropped)


def test_citation_that_matches_is_kept_bare() -> None:
    """Money formatting doesn't matter: "58.20" cites "$58.20"."""
    assert _verify(["Items[3].Amount=58.20"]) == (["Items[3].Amount"], (0, 0))


def test_citation_matches_the_normalized_value_too() -> None:
    assert _verify(["Items[0].Amount=12.75"]) == (["Items[0].Amount"], (0, 0))


def test_numeric_citation_matches_by_value() -> None:
    """A leading-zero or thousands-separator difference is the same number."""
    values = _bill()
    values["Items"][3]["Amount"] = {"text": "$0.45", "value": "0.45"}
    values["Tax"]["inputs"] = ["Items[3].Amount=.45"]
    assert verify_input_citations(values).dropped == 0
    assert values["Tax"]["inputs"] == ["Items[3].Amount"]


def test_punctuation_only_citation_compares_bare_text() -> None:
    """A currency printed only as "$": the citation normalizes to nothing,
    so it is compared as written rather than dropped."""
    values: dict[str, Any] = {
        "Currency": {"text": "$", "value": "USD", "method": "inferred", "inputs": ["Hq"]},
        "MeterCurrency": {"text": "$", "method": "inferred", "inputs": ["Currency=$"]},
        "Hq": {"text": "Springfield"},
    }
    assert verify_input_citations(values).dropped == 0
    assert values["MeterCurrency"]["inputs"] == ["Currency"]
    values["MeterCurrency"]["inputs"] = ["Currency=€"]
    assert verify_input_citations(values).dropped == 1


def test_miscounted_index_is_repaired_to_the_one_matching_sibling() -> None:
    assert _verify(["Items[2].Amount=$58.20"]) == (["Items[3].Amount"], (1, 0))


def test_out_of_range_index_is_repaired_too() -> None:
    assert _verify(["Items[9].Amount=58.20"]) == (["Items[3].Amount"], (1, 0))


def test_ambiguous_citation_is_dropped_not_guessed() -> None:
    """Two rows print "Gas Delivery"; a wrong index citing that name
    can't be re-pointed with confidence."""
    assert _verify(["Items[0].Name=Gas Delivery"]) == (None, (0, 1))


def test_citation_matching_nothing_is_dropped() -> None:
    inputs, counts = _verify(["Items[3].Amount=99.99", "Items[3].Amount=58.20"])
    assert inputs == ["Items[3].Amount"] and counts == (0, 1)


def test_a_dropped_citation_takes_the_calculation_with_it() -> None:
    """``$in[n]`` counts the inputs as the extractor listed them. A repaired
    input is the one that was meant, so the expression stays."""
    values = _bill()
    values["Tax"].update(inputs=["Items[2].Amount=$58.20"], calculation="$in[1]")
    assert verify_input_citations(values) == (1, 0)
    assert values["Tax"]["calculation"] == "$in[1]"

    values["Tax"]["inputs"] = ["Items[3].Amount=99.99", "Items[3].Amount=58.20"]
    assert verify_input_citations(values) == (0, 1)
    assert "calculation" not in values["Tax"] and values["Tax"]["inputs"] == ["Items[3].Amount"]


def test_uncited_and_non_leaf_inputs_are_kept() -> None:
    """No citation: nothing to check. A whole row can't be compared to text,
    so it is kept with the citation stripped."""
    assert _verify(["Items[3].Amount", "Items[3]=City Utility Tax"]) == (
        ["Items[3].Amount", "Items[3]"],
        (0, 0),
    )


def _meter() -> dict[str, Any]:
    """A bill's shape: line items and their summary nested in a meter reading."""
    bill = _bill()
    item = bill["Items"][3]
    item["Category"] = {"text": "tax", "method": "inferred", "inputs": ["Name=City Utility Tax"]}
    return {"Meters": [bill]}


def test_path_relative_to_the_value_is_anchored_by_its_citation() -> None:
    """The model wrote "Items[3].Amount" from inside Meters[0] — a path that
    resolves nowhere from the root. The citation finds it under the value's
    own meter reading, and it is rewritten as a root path."""
    values = _meter()
    values["Meters"][0]["Tax"]["inputs"] = ["Items[3].Amount=58.20"]
    result = verify_input_citations(values)
    assert values["Meters"][0]["Tax"]["inputs"] == ["Meters[0].Items[3].Amount"]
    assert values["Meters"][0]["Items"][3]["Category"]["inputs"] == ["Meters[0].Items[3].Name"]
    assert (result.repaired, result.dropped) == (2, 0)


def test_relative_path_with_a_miscounted_index_is_repaired() -> None:
    values = _meter()
    values["Meters"][0]["Tax"]["inputs"] = ["Items[2].Amount=58.20"]
    verify_input_citations(values)
    assert values["Meters"][0]["Tax"]["inputs"] == ["Meters[0].Items[3].Amount"]


def test_relative_path_whose_citation_matches_nothing_is_dropped() -> None:
    values = _meter()
    values["Meters"][0]["Tax"]["inputs"] = ["Items[3].Amount=99.99"]
    result = verify_input_citations(values)
    assert "inputs" not in values["Meters"][0]["Tax"]
    assert result.dropped == 1


def test_uncited_relative_path_is_anchored_too() -> None:
    values = _meter()
    values["Meters"][0]["Tax"]["inputs"] = ["Items[3].Amount"]
    assert verify_input_citations(values).repaired == 2  # Tax's input and Category's
    assert values["Meters"][0]["Tax"]["inputs"] == ["Meters[0].Items[3].Amount"]


# ── printed values grounding couldn't box ─────────────────────────────────────

_BOX = [{"page_number": 1, "bounding_box": [1, 2, 3, 4]}]
_NO_BOX = [{"page_number": 1}]


def test_unboxed_printed_value_is_dropped_and_later_inputs_reindexed() -> None:
    values: dict[str, Any] = {
        "Items": [
            {"Amount": {"text": "1.00", "locations": _BOX}},
            {"Amount": {"text": "2.00", "locations": _NO_BOX}},  # row empties: gone
            {"Amount": {"text": "3.00", "locations": _BOX}},
        ],
        "Total": {
            "text": "4.00",
            "method": "calculated",
            "inputs": ["Items[0].Amount", "Items[1].Amount", "Items[2].Amount"],
        },
    }
    result = drop_unboxed_values(values)
    assert (result.values, result.inputs) == (1, 1)
    assert result.paths == ["Items[1].Amount=2.00"]
    assert [i["Amount"]["text"] for i in values["Items"]] == ["1.00", "3.00"]
    # Items[2] is now Items[1]; the input naming the dropped row is gone.
    assert values["Total"]["inputs"] == ["Items[0].Amount", "Items[1].Amount"]


def test_a_value_that_loses_an_input_loses_its_calculation() -> None:
    """The inputs left all resolve, so the writer could not tell that
    ``$in[2]`` now counts another input: the expression goes with the input.
    Re-indexing alone changes no input, and keeps it."""
    values: dict[str, Any] = {
        "Items": [
            {"Amount": {"text": "1.00", "locations": _BOX}},
            {"Amount": {"text": "2.00", "locations": _NO_BOX}},
            {"Amount": {"text": "3.00", "locations": _BOX}},
        ],
        "Total": {
            "text": "6.00",
            "method": "calculated",
            "inputs": ["Items[0].Amount", "Items[1].Amount", "Items[2].Amount"],
            "calculation": "$in[1] + $in[2] + $in[3]",
        },
        "Last": {
            "text": "3.00",
            "method": "calculated",
            "inputs": ["Items[2].Amount"],
            "calculation": "$in[1]",
        },
    }
    assert drop_unboxed_values(values).inputs == 1
    assert "calculation" not in values["Total"] and len(values["Total"]["inputs"]) == 2
    assert values["Last"] == {
        "text": "3.00",
        "method": "calculated",
        "inputs": ["Items[1].Amount"],
        "calculation": "$in[1]",
    }


def test_unboxed_partly_printed_value_is_dropped_not_read_as_inferred() -> None:
    values: dict[str, Any] = {
        "CommencementDate": {"text": "March 1, 2026", "locations": _BOX},
        "PeriodStart": {
            "text": "3/1",
            "value": "2026-03-01",
            "locations": _NO_BOX,
            "inputs": ["CommencementDate"],
        },
    }
    assert drop_unboxed_values(values).values == 1
    assert "PeriodStart" not in values


def _unboxed_and_unsupported() -> dict[str, Any]:
    return {
        "Name": {"text": "Acme", "locations": _BOX},
        "Total": {"text": "4.00", "locations": _NO_BOX},
        "Region": {"text": "EMEA", "method": "inferred"},  # names nothing it used
    }


def test_keep_unboxed_writes_a_printed_value_with_no_box_and_lists_it() -> None:
    """With keep_unboxed, a printed value grounding found no box for stays
    (written without dg:origin) and is listed; an unsupported value still
    goes."""
    values = _unboxed_and_unsupported()
    assert drop_unboxed_values(values, keep_unboxed=True) == (
        0,
        0,
        ["Region=EMEA (unsupported)"],
        1,
    )
    assert values["Total"] == {"text": "4.00", "locations": _NO_BOX}
    assert "Region" not in values
    assert unboxed_value_paths(values) == ["Total=4.00"]


def test_without_keep_unboxed_a_printed_value_with_no_box_is_dropped() -> None:
    values = _unboxed_and_unsupported()
    result = drop_unboxed_values(values)
    assert (result.values, result.unsupported) == (1, 1)
    assert result.paths == ["Total=4.00", "Region=EMEA (unsupported)"]
    assert set(values) == {"Name"}
    assert unboxed_value_paths(values) == []


def _term_vocab() -> Vocabulary:
    return Vocabulary(
        namespace_uri="http://www.dgml.io/acme/contracts#",
        roots=[Tag(name="Term", kind="field"), Tag(name="PeriodStart", kind="field")],
    )


def _period_start_tag(xml: str) -> str:
    """The opening ``docset:PeriodStart`` tag in *xml*, attributes and all."""
    found = re.search(r"<docset:PeriodStart\b[^>]*>", xml)
    assert found is not None
    return found.group(0)


def test_keep_unboxed_writes_a_partly_printed_value_as_printed_text() -> None:
    """Phase 1 read "2024" on page 1, completed from Term, and grounding
    found no box. Kept, it loses its inputs (counted): with dg:inputs and
    neither dg:origin nor dg:method it would read as an inferred judgment,
    not as printed text."""
    values: dict[str, Any] = {
        "Term": {"text": "twelve months", "locations": _BOX},
        "PeriodStart": {"text": "2024", "locations": _NO_BOX, "inputs": ["Term"]},
    }
    assert drop_unboxed_values(values, keep_unboxed=True) == (0, 1, [], 0)
    assert values["PeriodStart"] == {"text": "2024", "locations": _NO_BOX}
    assert unboxed_value_paths(values) == ["PeriodStart=2024"]
    xml = standalone_extraction_doc(values, vocab=_term_vocab())
    tag = _period_start_tag(xml)
    assert f"{tag}2024</docset:PeriodStart>" in xml
    for attr in ("dg:inputs", "dg:origin", "dg:method"):
        assert attr not in tag


def test_keep_unboxed_drops_a_kept_values_evidence() -> None:
    """A boxed evidence item is written as a dg:chunk the value names in
    dg:inputs: the same inferred reading. Kept, the value loses its evidence
    (counted), and no chunk is written."""
    values: dict[str, Any] = {
        "PeriodStart": {
            "text": "2024",
            "locations": _NO_BOX,
            "evidence": [{"text": "the 2024 term", "locations": _BOX}],
        },
    }
    assert drop_unboxed_values(values, keep_unboxed=True) == (0, 1, [], 0)
    assert values["PeriodStart"] == {"text": "2024", "locations": _NO_BOX}
    xml = standalone_extraction_doc(values, vocab=_term_vocab())
    assert "the 2024 term" not in xml
    tag = _period_start_tag(xml)
    for attr in ("dg:inputs", "dg:origin", "dg:method"):
        assert attr not in tag


_REJECTED = [{"page_number": 1, "rejected": True}]


@pytest.mark.parametrize("keep", [False, True])
def test_a_value_whose_box_the_text_layer_rejected_is_dropped_even_with_keep_unboxed(
    keep: bool,
) -> None:
    """Phase 1 read 4,100; the page prints 4,000 and verify_boxes rejected the
    box drawn on it. The page contradicted the value, so keep_unboxed (for
    values grounding never boxed) does not keep it; a never-boxed value
    beside it is kept."""
    values: dict[str, Any] = {
        "Total": {"text": "4,100", "locations": [dict(loc) for loc in _REJECTED]},
        "Scanned": {"text": "Acme", "locations": _NO_BOX},
    }
    result = drop_unboxed_values(values, keep_unboxed=keep)
    if keep:
        assert result == (1, 0, ["Total=4,100"], 0)
        assert values == {"Scanned": {"text": "Acme", "locations": _NO_BOX}}
        assert unboxed_value_paths(values) == ["Scanned=Acme"]
    else:
        assert result == (2, 0, ["Total=4,100", "Scanned=Acme"], 0)
        assert values == {}


def test_a_rejected_value_keeps_its_inputs_for_the_drop_count() -> None:
    """A rejected value isn't stripped like a kept one (it is dropped, and its
    own inputs go with it, uncounted): ``inputs`` counts only what kept
    values lost."""
    values: dict[str, Any] = {
        "Term": {"text": "twelve months", "locations": _BOX},
        "PeriodStart": {
            "text": "2024",
            "locations": [dict(loc) for loc in _REJECTED],
            "inputs": ["Term"],
        },
    }
    assert drop_unboxed_values(values, keep_unboxed=True) == (1, 0, ["PeriodStart=2024"], 0)
    assert set(values) == {"Term"}


@pytest.mark.parametrize("keep", [False, True])
def test_the_rejected_marker_is_cleared_from_a_value_that_stays(keep: bool) -> None:
    """A value with one box rejected and another kept is still boxed and is
    written; the marker on its page-only location does not survive."""
    values: dict[str, Any] = {
        "Name": {"text": "Acme", "locations": _BOX + [dict(loc) for loc in _REJECTED]},
    }
    assert drop_unboxed_values(values, keep_unboxed=keep) == (0, 0, [], 0)
    assert values["Name"]["locations"] == _BOX + _NO_BOX


def test_keep_unboxed_drops_the_normalized_value_of_a_partly_printed_value() -> None:
    """The page prints "3/1"; the year came from Term. Kept with no box, the
    value loses its inputs and the model's normalized 2024-03-01 with them:
    dg:value must not state a year nothing printed and nothing cites."""
    values: dict[str, Any] = {
        "Term": {"text": "twelve months", "locations": _BOX},
        "PeriodStart": {
            "text": "3/1",
            "value": "2024-03-01",
            "locations": _NO_BOX,
            "inputs": ["Term"],
        },
    }
    assert drop_unboxed_values(values, keep_unboxed=True) == (0, 1, [], 0)
    assert values["PeriodStart"] == {"text": "3/1", "locations": _NO_BOX}
    xml = standalone_extraction_doc(values, vocab=_term_vocab())
    tag = _period_start_tag(xml)
    assert "2024" not in tag
    for attr in ("dg:inputs", "dg:origin", "dg:method"):
        assert attr not in tag


def test_keep_unboxed_keeps_the_normalized_value_of_a_value_with_nothing_it_used() -> None:
    """A kept value that had no inputs or evidence was printed whole: its
    normalized value is the model's reading of that text, and stays."""
    values: dict[str, Any] = {
        "Term": {"text": "twelve months", "locations": _BOX},
        "PeriodStart": {"text": "March 1, 2024", "value": "2024-03-01", "locations": _NO_BOX},
    }
    assert drop_unboxed_values(values, keep_unboxed=True) == (0, 0, [], 0)
    assert values["PeriodStart"]["value"] == "2024-03-01"
    tag = _period_start_tag(standalone_extraction_doc(values, vocab=_term_vocab()))
    assert 'dg:value="2024-03-01"' in tag


def test_unprinted_and_partly_boxed_values_are_kept() -> None:
    values: dict[str, Any] = {
        "Name": {"text": "Acme", "locations": _BOX},
        # One of two printed spots boxed: still tied to the page.
        "Currency": {"text": "$", "locations": _BOX + _NO_BOX, "inputs": ["Name"]},
        "Region": {"text": "EMEA", "method": "inferred", "inputs": ["Name"]},
        "Grace": {"text": "0", "method": "defaulted"},
    }
    before = {k: dict(v) for k, v in values.items()}
    assert drop_unboxed_values(values) == (0, 0, [], 0)
    assert values == before


def test_value_whose_inputs_were_all_dropped_is_dropped_too() -> None:
    """Dropping Hq leaves Region inferred from nothing, so it goes as well."""
    values: dict[str, Any] = {
        "Hq": {"text": "Berlin", "locations": _NO_BOX},
        "Region": {"text": "EMEA", "method": "inferred", "inputs": ["Hq"]},
    }
    result = drop_unboxed_values(values)
    assert (result.values, result.unsupported, result.inputs) == (1, 1, 1)
    assert result.paths == ["Hq=Berlin", "Region=EMEA (unsupported)"]
    assert values == {}


def test_value_with_no_box_and_no_method_is_dropped() -> None:
    """The model returned it bare, or claimed a calculation naming nothing."""
    values: dict[str, Any] = {
        "Name": {"text": "Acme", "locations": _BOX},
        "Bare": {"text": "ACME"},
        "Months": {"text": "12", "method": "calculated", "inputs": ["Nowhere"]},
        "Grace": {"text": "0", "method": "defaulted"},
    }
    result = drop_unboxed_values(values)
    assert (result.values, result.unsupported) == (0, 2)
    assert set(values) == {"Name", "Grace"}


def _end_date_vocab() -> Vocabulary:
    return Vocabulary(
        namespace_uri="http://www.dgml.io/acme/contracts#",
        roots=[
            Tag(name="Party", kind="field"),
            Tag(name="EndDate", kind="field", value_type="date"),
        ],
    )


def _end_date_values() -> dict[str, object]:
    return {
        "Party": {
            "text": "Acme",
            "locations": [{"page_number": 1, "bounding_box": [10, 10, 90, 40]}],
        },
        "EndDate": {
            "text": "2028-01-14",
            "value": "2028-01-14",
            "method": "calculated",
            "evidence": [
                {
                    "text": "January 15, 2026",
                    "locations": [{"page_number": 1, "bounding_box": [300, 410, 620, 450]}],
                },
                {
                    "text": "a term of twenty-four (24) months",
                    "locations": [{"page_number": 1, "bounding_box": [300, 520, 980, 560]}],
                },
            ],
        },
    }


def test_evidence_emits_anonymous_chunks_named_in_inputs() -> None:
    """The spec's EndDate example: a calculated value whose inputs are
    printed text the schema doesn't extract. Each becomes a dg:chunk with an
    xml:id, its boxes and its text, ahead of the field that names it."""
    xml = standalone_extraction_doc(_end_date_values(), vocab=_end_date_vocab())
    assert (
        '<dg:chunk xml:id="end-date--in-0" dg:origin="1 300 410 620 450">'
        "January 15, 2026</dg:chunk>"
    ) in xml
    assert (
        '<dg:chunk xml:id="end-date--in-1" dg:origin="1 300 520 980 560">'
        "a term of twenty-four (24) months</dg:chunk>"
    ) in xml
    assert (
        '<docset:EndDate xsi:type="date" dg:value="2028-01-14" '
        'dg:inputs="#end-date--in-0; #end-date--in-1" dg:method="calculated">'
    ) in xml
    assert xml.index("end-date--in-1") < xml.index("<docset:EndDate")
    assert provenance_issues(xml) == []


def test_evidence_round_trips() -> None:
    vocab = _end_date_vocab()
    values = _end_date_values()
    back = dgml_xml_to_values(standalone_extraction_doc(values, vocab=vocab), vocab=vocab)
    assert back == values
    # Inferred from the XML alone, too: the chunks are not mistaken for fields.
    assert dgml_xml_to_values(standalone_extraction_doc(values, vocab=vocab)) == back


def test_evidence_mixes_with_field_inputs() -> None:
    vocab = _end_date_vocab()
    values = _end_date_values()
    end = values["EndDate"]
    assert isinstance(end, dict)
    end["inputs"] = ["Party"]
    xml = standalone_extraction_doc(values, vocab=vocab)
    assert 'dg:inputs="#party; #end-date--in-0; #end-date--in-1"' in xml
    back = dgml_xml_to_values(xml, vocab=vocab)
    assert back["EndDate"]["inputs"] == ["Party"]
    assert [e["text"] for e in back["EndDate"]["evidence"]] == [
        "January 15, 2026",
        "a term of twenty-four (24) months",
    ]


def test_evidence_without_a_box_is_dropped_and_counted() -> None:
    """Evidence phases 2/3 couldn't box has nothing to crop: no chunk. With
    no evidence left the value can't keep its method."""
    vocab = _end_date_vocab()
    values = _end_date_values()
    end = values["EndDate"]
    assert isinstance(end, dict)
    for item in end["evidence"]:
        item["locations"] = [{"page_number": 1}]
    assert count_dropped_inputs(values) == 2
    xml = standalone_extraction_doc(values, vocab=vocab)
    assert "<dg:chunk xml:id" not in xml
    assert "dg:inputs" not in xml and "dg:method" not in xml


def test_structural_chunks_are_not_read_as_evidence() -> None:
    """A document tree's own dg:chunks (unnamed scaffolding) stay out of the
    projection's evidence; only chunks named in dg:inputs are evidence."""
    vocab = _end_date_vocab()
    core = (
        '<dg:chunk xmlns:dg="http://dgml.io/ns/dg#">'
        '<dg:chunk xml:id="c1" dg:origin="1 1 1 2 2">a heading</dg:chunk>'
        "</dg:chunk>"
    )
    xml = embed_extraction_into(core, _end_date_values(), vocab=vocab)
    back = dgml_xml_to_values(xml, vocab=vocab)
    assert back == _end_date_values()


def test_carry_extraction_over_moves_element_verbatim() -> None:
    """The dg:extraction element (values, origins, hrefs, xml:ids) survives a
    fresh tree render byte-identically in content."""
    vocab = parse_rnc(_INVOICE_RNC)
    prior = standalone_extraction_doc(_invoice_values(), vocab=vocab)
    fresh_tree = (
        '<dg:chunk xmlns:dg="http://dgml.io/ns/dg#">'
        '<docset2:Body xmlns:docset2="http://other/ns">the generated tree</docset2:Body>'
        "</dg:chunk>"
    )
    merged = carry_extraction_over(prior, fresh_tree)
    assert "the generated tree" in merged
    back = dgml_xml_to_values(merged, vocab=vocab)
    values = _invoice_values()
    invoice = values["Invoice"]
    assert isinstance(invoice, dict)
    assert back["Invoice"]["InvoiceTotal"] == invoice["InvoiceTotal"]
    assert back["Invoice"]["VendorName"]["text"] == "MagicSoft, Inc."


def test_carry_extraction_over_replaces_existing_extraction() -> None:
    vocab = parse_rnc(_INVOICE_RNC)
    prior = standalone_extraction_doc(_invoice_values(), vocab=vocab)
    target_with_stale = (
        '<dg:chunk xmlns:dg="http://dgml.io/ns/dg#" xmlns:docset="http://www.dgml.io/acme/invoices#">'
        "<a>tree</a>"
        "<dg:extraction><docset:VendorName>Stale Corp</docset:VendorName></dg:extraction>"
        "</dg:chunk>"
    )
    merged = carry_extraction_over(prior, target_with_stale)
    assert "Stale Corp" not in merged
    assert "MagicSoft, Inc." in merged
    assert merged.count("<dg:extraction") == 1


def test_carry_extraction_over_noop_without_prior_extraction() -> None:
    prior = '<dg:chunk xmlns:dg="http://dgml.io/ns/dg#"><a>only a tree</a></dg:chunk>'
    fresh = '<dg:chunk xmlns:dg="http://dgml.io/ns/dg#"><b>new tree</b></dg:chunk>'
    assert carry_extraction_over(prior, fresh) == fresh


# ── Enum fields and model-returned normalized values ─────────────────────────

_ENUM_RNC = """\
namespace docset = "http://dgml.io/acme/utility-bills"

MeterType =
  element docset:MeterType {
    ( "electric" | "natural_gas" | "water" )
  }

TotalUsage =
  element docset:TotalUsage {
    xsd:decimal
  }

Notes =
  element docset:Notes {
    text
  }
"""


def _enum_vocab() -> object:
    return parse_rnc(_ENUM_RNC)


def test_enum_field_valid_token_becomes_dg_value() -> None:
    values = {
        "MeterType": {
            "text": "Electric Service",
            "value": "electric",
            "locations": [{"page_number": 1, "bounding_box": [1, 2, 3, 4]}],
        }
    }
    xml = standalone_extraction_doc(values, vocab=_enum_vocab())  # type: ignore[arg-type]
    assert 'dg:value="electric"' in xml
    assert ">Electric Service</docset:MeterType>" in xml
    # Enum tokens aren't XSD types — no xsi:type on the element.
    assert "xsi:type" not in xml


def test_enum_field_invalid_token_stays_text_only() -> None:
    values = {
        "MeterType": {
            "text": "Mystery Commodity",
            "value": "plasma",  # not in the enum — never guessed into dg:value
            "locations": [{"page_number": 1, "bounding_box": [1, 2, 3, 4]}],
        }
    }
    xml = standalone_extraction_doc(values, vocab=_enum_vocab())  # type: ignore[arg-type]
    assert "dg:value" not in xml
    assert ">Mystery Commodity</docset:MeterType>" in xml


def test_enum_field_missing_value_stays_text_only() -> None:
    values = {
        "MeterType": {
            "text": "Electric Service",
            "locations": [{"page_number": 1, "bounding_box": [1, 2, 3, 4]}],
        }
    }
    xml = standalone_extraction_doc(values, vocab=_enum_vocab())  # type: ignore[arg-type]
    assert "dg:value" not in xml


def test_enum_dg_value_round_trips_to_values_json() -> None:
    vocab = _enum_vocab()
    values = {
        "MeterType": {
            "text": "Electric Service",
            "value": "electric",
            "locations": [{"page_number": 1, "bounding_box": [1, 2, 3, 4]}],
        }
    }
    xml = standalone_extraction_doc(values, vocab=vocab)  # type: ignore[arg-type]
    assert dgml_xml_to_values(xml, vocab=vocab) == values  # type: ignore[arg-type]


def test_typed_field_model_value_wins_when_it_validates() -> None:
    values = {
        "TotalUsage": {
            "text": "18,808.674 kWh",
            "value": "18808.674",
            "locations": [{"page_number": 1, "bounding_box": [1, 2, 3, 4]}],
        }
    }
    xml = standalone_extraction_doc(values, vocab=_enum_vocab())  # type: ignore[arg-type]
    assert 'xsi:type="decimal"' in xml
    assert 'dg:value="18808.674"' in xml


def test_typed_field_bad_model_value_falls_back_to_text_heuristics() -> None:
    values = {
        "TotalUsage": {
            "text": "18,808.674 kWh",
            "value": "lots",  # garbage — the verbatim text still normalizes
            "locations": [{"page_number": 1, "bounding_box": [1, 2, 3, 4]}],
        }
    }
    xml = standalone_extraction_doc(values, vocab=_enum_vocab())  # type: ignore[arg-type]
    assert 'dg:value="18808.674"' in xml


def test_untyped_field_model_value_kept_without_xsi_type() -> None:
    values = {
        "Notes": {
            "text": "See rider B",
            "value": "rider-b",
            "locations": [{"page_number": 1, "bounding_box": [1, 2, 3, 4]}],
        }
    }
    xml = standalone_extraction_doc(values, vocab=_enum_vocab())  # type: ignore[arg-type]
    assert 'dg:value="rider-b"' in xml
    assert "xsi:type" not in xml


def test_inferred_enum_field_uses_valid_token() -> None:
    values = {
        "Notes": {
            "text": "electric bill",
            "locations": [{"page_number": 1, "bounding_box": [1, 2, 3, 4]}],
        },
        "MeterType": {
            "text": "Electric",
            "value": "electric",
            "inputs": ["Notes"],
            "method": "inferred",
        },
    }
    xml = standalone_extraction_doc(values, vocab=_enum_vocab())  # type: ignore[arg-type]
    assert 'dg:inputs="#notes" dg:method="inferred"' in xml
    assert 'dg:value="electric"' in xml


def test_count_unnormalized_enum_values() -> None:
    from dgml_core.extraction_xml import count_unnormalized_enum_values

    vocab = _enum_vocab()
    values = {
        "MeterType": {
            "text": "Mystery",
            "value": "plasma",
            "locations": [{"page_number": 1}],
        },
        "TotalUsage": {"text": "5", "locations": [{"page_number": 1}]},
    }
    assert count_unnormalized_enum_values(values, vocab) == 1  # type: ignore[arg-type]
    values["MeterType"]["value"] = "electric"
    assert count_unnormalized_enum_values(values, vocab) == 0  # type: ignore[arg-type]


# ── Derivation recompute (report-only) ────────────────────────────────────────


def test_check_derivations_sum_match_and_mismatch() -> None:
    from dgml_core.extraction_xml import check_derivations

    def bill(total: str) -> dict[str, object]:
        return {
            "Items": [
                {"Amount": {"text": "$2.00", "locations": [{"page_number": 1}]}},
                {"Amount": {"text": "$3.01", "locations": [{"page_number": 1}]}},
            ],
            "Total": {
                "text": f"${total}",
                "value": total,
                "inputs": ["Items[0].Amount", "Items[1].Amount"],
                "method": "calculated",
            },
        }

    assert check_derivations(bill("5.01")) == (1, 0)  # exact
    assert check_derivations(bill("5.05")) == (1, 0)  # within $0.05
    assert check_derivations(bill("6.50")) == (1, 1)  # off


def test_check_derivations_count_and_passthrough_accepted() -> None:
    from dgml_core.extraction_xml import check_derivations

    values = {
        "MeterIds": [
            {"text": "1010016194", "locations": [{"page_number": 1}]},
            {"text": "2020032388", "locations": [{"page_number": 1}]},
        ],
        # A count derivation: value equals len(inputs), not their sum.
        "NMeters": {
            "text": "2",
            "value": "2",
            "inputs": ["MeterIds[0]", "MeterIds[1]"],
            "method": "calculated",
        },
        # A passthrough/max-style derivation: value equals one input.
        "LargestCharge": {
            "text": "$9.00",
            "value": "9.00",
            "inputs": ["Charges[0]", "Charges[1]"],
            "method": "calculated",
        },
        "Charges": [
            {"text": "$4.00", "locations": [{"page_number": 1}]},
            {"text": "$9.00", "locations": [{"page_number": 1}]},
        ],
    }
    assert check_derivations(values) == (2, 0)


def test_check_derivations_skips_non_numeric_and_dangling() -> None:
    from dgml_core.extraction_xml import check_derivations

    values = {
        "UtilityProvider": {"text": "PECO Energy", "locations": [{"page_number": 1}]},
        # Inferred currency: a judgment, never recomputed.
        "Currency": {
            "text": "USD",
            "value": "USD",
            "inputs": ["UtilityProvider"],
            "method": "inferred",
        },
        # Calculated but not numeric → skipped, not counted.
        "Region": {
            "text": "EMEA",
            "value": "EMEA",
            "inputs": ["UtilityProvider"],
            "method": "calculated",
        },
        # Dangling ref → skipped.
        "Total": {
            "text": "$5",
            "value": "5",
            "inputs": ["Missing.Path"],
            "method": "calculated",
        },
    }
    assert check_derivations(values) == (0, 0)


# ── Schema-declared invariants (## Invariant:) ───────────────────────────────

_INVARIANT_RNC = """\
namespace docset = "http://dgml.io/acme/bills"

## Number of distinct meters
## Invariant: count(MeterReadings)
NMeters =
  element docset:NMeters {
    xsd:integer
  }

## Invariant: sum(MeterReadings[].TotalCost)
TotalNewCharges =
  element docset:TotalNewCharges {
    xsd:decimal
  }

MeterReadings =
  element docset:MeterReadings {
    MeterReading*
  }

MeterReading =
  element docset:MeterReading {
    (text | TotalCost)*
  }

TotalCost =
  element docset:TotalCost {
    xsd:decimal
  }
"""


def _inv_vocab() -> object:
    return parse_rnc(_INVARIANT_RNC)


def _readings(*costs: str) -> list[dict[str, object]]:
    return [{"TotalCost": {"text": f"${c}", "value": c}} for c in costs]


def test_count_invariant_catches_disagreement() -> None:
    """The bug this exists for: a count field that disagrees with the
    collection it counts, where the derivation itself is self-consistent."""
    from dgml_core.extraction_xml import check_invariants

    vocab = _inv_vocab()
    ok = {"NMeters": {"text": "2", "value": "2"}, "MeterReadings": _readings("1", "2")}
    assert check_invariants(ok, vocab) == (1, [])  # type: ignore[arg-type]

    bad = {"NMeters": {"text": "1", "value": "1"}, "MeterReadings": _readings("1", "2")}
    checked, violations = check_invariants(bad, vocab)  # type: ignore[arg-type]
    assert checked == 1
    assert len(violations) == 1
    assert "NMeters" in violations[0] and "count(MeterReadings)" in violations[0]


def test_sum_invariant_uses_money_tolerance() -> None:
    from dgml_core.extraction_xml import check_invariants

    vocab = _inv_vocab()
    for total, expect_violation in (("3.00", False), ("3.05", False), ("3.50", True)):
        values = {
            "TotalNewCharges": {"text": f"${total}", "value": total},
            "MeterReadings": _readings("1.00", "2.00"),
        }
        _, violations = check_invariants(values, vocab)  # type: ignore[arg-type]
        assert bool(violations) is expect_violation, (total, violations)


def test_invariants_skip_absent_and_non_numeric_fields() -> None:
    """Every field is nullable, so 'not extracted' must never read as a
    violation — and a non-numeric value has nothing to compare."""
    from dgml_core.extraction_xml import check_invariants

    vocab = _inv_vocab()
    # Field absent entirely.
    assert check_invariants({"MeterReadings": _readings("1")}, vocab) == (0, [])  # type: ignore[arg-type]
    # Collection absent.
    assert check_invariants({"NMeters": {"text": "1", "value": "1"}}, vocab) == (0, [])  # type: ignore[arg-type]
    # Field present but non-numeric.
    values = {"NMeters": {"text": "several"}, "MeterReadings": _readings("1")}
    assert check_invariants(values, vocab) == (0, [])  # type: ignore[arg-type]


def test_unsupported_invariant_form_is_a_schema_error() -> None:
    from dgml_core.errors import SchemaInvalid

    bad = _INVARIANT_RNC.replace("## Invariant: count(MeterReadings)", "## Invariant: nMeters > 0")
    with pytest.raises(SchemaInvalid, match="Invariant"):
        parse_rnc(bad)


_INVOICE_INVARIANT_RNC = """\
namespace docset = "http://www.dgml.io/acme/invoices#"

## Total invoice amount
## Invariant: sum(LineItems[].Amount)
InvoiceTotal =
  element docset:InvoiceTotal {
    xsd:decimal
  }

LineItems =
  element docset:LineItems {
    LineItem*
  }

LineItem =
  element docset:LineItem {
    (text | Amount)*
  }

Amount =
  element docset:Amount {
    xsd:decimal
  }
"""


def test_sum_invariant_covers_the_spec_invoice_case() -> None:
    """The DGML spec's own §13 example — an invoice total composed of its line
    items — is a single root-level collection, which the sum form expresses."""
    from dgml_core.extraction_xml import check_invariants

    vocab = parse_rnc(_INVOICE_INVARIANT_RNC)
    items = [
        {"Amount": {"text": "$149.85", "value": "149.85"}},
        {"Amount": {"text": "$200.00", "value": "200.00"}},
    ]
    ok = {"InvoiceTotal": {"text": "$349.85", "value": "349.85"}, "LineItems": items}
    assert check_invariants(ok, vocab) == (1, [])

    bad = {"InvoiceTotal": {"text": "$349.85", "value": "500.00"}, "LineItems": items}
    _, violations = check_invariants(bad, vocab)
    assert len(violations) == 1 and "sum(LineItems[].Amount)" in violations[0]


def test_invariant_cannot_reach_a_sibling_collection_inside_an_entry() -> None:
    """Documented limit: paths resolve from the root through dict hops, so a
    field inside a collection entry cannot reference a collection alongside it.
    Such an invariant is skipped (not counted, not violated) rather than
    resolving to an arbitrary entry."""
    from dgml_core.extraction_xml import check_invariants

    rnc = _INVOICE_INVARIANT_RNC.replace(
        "## Invariant: sum(LineItems[].Amount)",
        "## Invariant: sum(LineItems.Nested[].Amount)",
    )
    vocab = parse_rnc(rnc)
    values = {
        "InvoiceTotal": {"text": "$1", "value": "1"},
        "LineItems": [{"Amount": {"text": "$1", "value": "1"}}],
    }
    assert check_invariants(values, vocab) == (0, [])


_SINGLE_ROOT_INVOICE_RNC = """\
namespace docset = "http://www.dgml.io/acme/invoices#"

CommercialInvoice =
  element docset:CommercialInvoice {
    (text | DocumentTotal | LineItems)*
  }

## Total of the invoice
## Invariant: sum(LineItems[].LineAmount)
DocumentTotal =
  element docset:DocumentTotal {
    xsd:decimal
  }

LineItems =
  element docset:LineItems {
    LineItem*
  }

LineItem =
  element docset:LineItem {
    (text | LineAmount)*
  }

LineAmount =
  element docset:LineAmount {
    xsd:decimal
  }
"""


def test_invariant_under_a_single_root_is_checked_unqualified() -> None:
    """The schema's one root is ``CommercialInvoice`` and the invariant says
    ``LineItems``, not ``CommercialInvoice.LineItems``. That path never
    resolved from the submission root, so every run reported
    ``invariants_checked: 0``; it is now read under the root."""
    from dgml_core.extraction_xml import check_invariants

    vocab = parse_rnc(_SINGLE_ROOT_INVOICE_RNC)
    items = [
        {"LineAmount": {"text": "$149.85", "value": "149.85"}},
        {"LineAmount": {"text": "$200.00", "value": "200.00"}},
    ]
    ok = {
        "CommercialInvoice": {
            "DocumentTotal": {"text": "$349.85", "value": "349.85"},
            "LineItems": items,
        }
    }
    assert check_invariants(ok, vocab) == (1, [])
    bad = {
        "CommercialInvoice": {
            "DocumentTotal": {"text": "$500.00", "value": "500.00"},
            "LineItems": items,
        }
    }
    checked, violations = check_invariants(bad, vocab)
    assert checked == 1
    assert violations == [
        "DocumentTotal: expected sum(LineItems[].LineAmount) = 349.85, got 500.00"
    ]


def test_input_that_resolves_to_the_citing_value_is_dropped() -> None:
    """A relative path anchored back onto the citing value would make it its
    own input — a dg:inputs cycle."""
    values: dict[str, Any] = {
        "Rows": [{"Start": {"text": "3/1", "locations": [], "inputs": ["Start=3/1"]}}]
    }
    assert verify_input_citations(values).dropped == 1
    assert "inputs" not in values["Rows"][0]["Start"]


def test_citation_numbers_are_plain_decimals() -> None:
    """An exponent or NaN spelling is text, not a number: "1e3" doesn't cite
    "1000", and a signalling NaN doesn't raise."""
    values: dict[str, Any] = {
        "A": {"text": "1000"},
        "B": {"text": "sNaN"},
        "T": {"text": "x", "method": "inferred", "inputs": ["A=1e3", "B=snan"]},
    }
    assert verify_input_citations(values).dropped == 1
    assert values["T"]["inputs"] == ["B"]


def test_legacy_computed_without_sources_reads_as_a_bare_value() -> None:
    """A 0.7 computed element with no dg:href has no boxes: it reads with no
    locations, not as a printed value with an empty box list."""
    back = dgml_xml_to_values(
        _ext('<docset:Total dg:origin="computed" dg:value="10">10</docset:Total>')
    )
    assert back["Total"] == {"text": "10", "value": "10"}
