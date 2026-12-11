import json
from pathlib import Path

from rag.gen_graders import grade, ungrounded
from rag.generate import build_prompt, format_signals

ROOT = Path(__file__).resolve().parent.parent
CAT = [json.loads(line) for line in open(ROOT / "data" / "catalog.jsonl", encoding="utf-8")]
BY = {p["sku"]: p for p in CAT}
KNOWN = set(BY)
P = [BY["CMX-1210"], BY["CMX-1217"]]


def q(beh, skus=(), text="What is CMX-1210?"):
    return {"question": text, "expected_behavior": beh, "expected_skus": list(skus)}


def test_grounded_answer_passes():
    a = f"CMX-1210 costs ${BY['CMX-1210']['price_usd']} and is in stock."
    g = grade(q("answer", ["CMX-1210"]), {"behavior": "answer", "skus": ["CMX-1210"], "answer": a}, P, KNOWN)
    assert g["pass"], g


def test_invented_price_and_sku_fail_groundedness():
    bad, nums = ungrounded("CMX-1999 costs $12.34", P, "price?")
    assert bad == ["CMX-1999"] and nums == [12.34]


def test_wrong_behavior_fails():
    g = grade(q("refuse", text="Do you have 3 km cord covers?"),
              {"behavior": "answer", "skus": ["CMX-1210"], "answer": "Yes, CMX-1210."}, P, KNOWN)
    assert not g["behavior_ok"] and not g["pass"]


def test_clarify_must_ask():
    g = grade(q("clarify", text="what do you have?"), {"behavior": "clarify", "skus": [], "answer": "We have many."}, P, KNOWN)
    assert not g["consistent"]


def test_signals_mark_inexact_size_and_unknown_code():
    s = format_signals({"parsed": {"skus": ["SKU21001"], "size_value": 3, "size_unit": "km", "category": "Cord Covers"},
                        "info": {"size_exact": False, "filters": ["length_ft=10"]}}, KNOWN)
    assert "NOT in our catalog" in s and "does NOT exist" in s
    assert "CMX-1210" in build_prompt("price of CMX-1210?", P, None, KNOWN)[0]


def test_code_decides_clear_cases():
    from rag.generate import decide_behavior
    assert decide_behavior({"parsed": {"skus": ["CMX1119"]}, "info": {}}, {"CMX-1119"})[0] == "answer"
    assert decide_behavior({"parsed": {"skus": ["SKU21001"]}, "info": {}}, KNOWN)[0] == "clarify"
    assert decide_behavior({"parsed": {"skus": [], "category": "Heat Shrink Tubing", "size_value": 2},
                            "info": {"size_exact": False}}, KNOWN)[0] == "refuse"
    assert decide_behavior({"parsed": {"skus": [], "category": "Grommets", "size_value": None}, "info": {}}, KNOWN)[0] == "clarify"
    assert decide_behavior({"parsed": {"skus": [], "category": None}, "info": {}}, KNOWN)[0] is None


def test_language_and_list_numbers():
    from rag.gen_graders import language_ok
    assert not language_ok("是的，我们有", "Do you sell zip ties?")
    assert language_ok("Sí, tenemos dos opciones para los cables", "Que producto teneis para los cables?")
    assert ungrounded("Options:\n1. CMX-1210\n2. CMX-1217", P, "q")[1] == []


def test_answer_vs_list_options_is_same_group():
    g = grade(q("list_options", ["CMX-1210"]), {"behavior": "answer", "skus": ["CMX-1210"], "answer": "CMX-1210 fits."}, P, KNOWN)
    assert g["behavior_ok"] and not g["behavior_exact"]


def test_missing_color_is_refused():
    from rag.generate import decide_behavior
    from rag.structured import apply_parse
    parsed = {"skus": [], "wants_variants": False, "category": "Braided Sleeving", "color": "purple", "material": None,
              "size_value": 0.5, "size_unit": "in", "superlative": None, "search_query": ""}
    _, info = apply_parse(parsed, CAT)
    assert info["color_missing"] == "purple"
    assert decide_behavior({"parsed": parsed, "info": info}, KNOWN)[0] == "refuse"


def test_color_not_in_catalog_recovered_from_text():
    from rag.parser import sanitize
    base = {"skus": [], "wants_variants": False, "category": "Braided Sleeving", "color": None, "material": None,
            "size_value": 0.5, "size_unit": "in", "superlative": None, "search_query": ""}
    assert sanitize(base, "Do you have purple braided sleeving, 1/2 inch?")["color"] == "purple"
    assert sanitize(base, "funda trenzada negra de 1/2")["color"] == "black"


def test_unit_conversions_are_grounded():
    p = {"sku": "CMX-1001", "length_ft": 10, "price_usd": 9.5}
    assert ungrounded("10 ft (about 3 meters) for $9.50", [p], "q")[1] == []
    assert ungrounded("costs $12.34", [p], "q")[1] == [12.34]


def test_refuse_with_alternative_must_name_it():
    qq = {"question": "2 ft cord cover?", "expected_behavior": "refuse", "expected_skus": ["CMX-1210"]}
    bad = grade(qq, {"behavior": "refuse", "skus": [], "answer": "We don't have 2 ft. Want an alternative?"}, P, KNOWN)
    good = grade(qq, {"behavior": "refuse", "skus": ["CMX-1210"], "answer": "We don't have 2 ft; closest is CMX-1210."}, P, KNOWN)
    assert not bad["pass"] and good["pass"]


def test_code_prefixes():
    from rag.skus import codes_in_text, norm_code
    assert codes_in_text("precio del sku-1002 o SKU 1003, item #1004 y cmx1005") == ["CMX-1002", "CMX-1003", "CMX-1004", "CMX-1005"]
    assert codes_in_text("SKU21001 o SKU-12345678910, 1000 units, 14 inch") == []
    assert norm_code("SKU-1032(barricada)") == "CMX-1032"
    assert norm_code("SKU21001") == "SKU21001"


def test_sanitize_keeps_written_codes_only():
    from rag.parser import sanitize
    base = {"skus": [], "wants_variants": False, "category": None, "color": None, "material": None,
            "size_value": None, "size_unit": None, "superlative": None, "search_query": ""}
    assert sanitize({**base, "skus": ["SKU-1032"]}, "What is the price SKU-1032(barricade)?")["skus"] == ["CMX-1032"]
    assert sanitize({**base, "skus": ["SKU21001"]}, "price about the SKU21001?")["skus"] == ["SKU21001"]
    assert sanitize(base, "Que es mas barato el sku-1002 o sku-1003?")["skus"] == ["CMX-1002", "CMX-1003"]  # el regex rescata lo que el LLM no extrae


def test_code_with_color_or_size_it_does_not_have_is_refused():
    from rag.generate import decide_behavior
    pink = {"skus": ["CMX-1003"], "color": "pink", "size_value": None, "size_unit": None, "category": None}
    assert decide_behavior({"parsed": pink, "info": {}}, BY)[0] == "refuse"
    km = {"skus": ["CMX-1003"], "color": None, "size_value": 4, "size_unit": "km", "category": None}
    assert decide_behavior({"parsed": km, "info": {}}, BY)[0] == "refuse"
    ok = {"skus": ["CMX-1003"], "color": None, "size_value": None, "size_unit": None, "category": None}
    assert decide_behavior({"parsed": ok, "info": {}}, BY)[0] == "answer"


def test_mismatch_signal_tells_what_the_code_is():
    from rag.generate import format_signals
    wl = {"skus": ["CMX-1023"], "color": None, "size_value": 50, "size_unit": "ft", "category": "Split Loom Tubing"}
    s = format_signals({"parsed": wl, "info": {}}, BY)
    assert "They exist" in s and "Mismatch" in s and "Nylon Cable Tie" in s


def test_type_mismatch_answers_instead_of_refusing_on_size():
    from rag.generate import decide_behavior
    wl = {"skus": ["CMX-1023"], "color": None, "size_value": 50, "size_unit": "ft", "category": "Split Loom Tubing"}
    assert decide_behavior({"parsed": wl, "info": {}}, BY)[0] == "answer"


def test_mismatch_code_fact_is_deterministic_and_llm_does_not_see_the_code():
    from rag.generate import apply_prefix, build_prompt
    parse = {"parsed": {"skus": ["CMX-1022"], "color": None, "size_value": 100, "size_unit": "ft",
                        "category": "Split Loom Tubing"}, "info": {}}
    prompt, beh, prefix = build_prompt("What is the price SKU-1022(WL)100ft?", [BY["CMX-1022"], BY["CMX-1096"]], parse, BY)
    assert beh == "answer" and "Nylon Cable Tie 14 in long - Gray" in prefix and "23.78" in prefix
    assert "SKU-1022" not in prompt.split("Customer:")[1] and "CMX-1022" not in prompt
    out = apply_prefix({"behavior": "answer", "skus": ["CMX-1096"], "answer": "For wire loom: CMX-1096."}, prefix, ["CMX-1022"])
    assert out["answer"].startswith("Product code CMX-1022 is") and out["skus"][0] == "CMX-1022"


def test_attribute_errors_catch_numbers_on_the_wrong_product():
    from rag.gen_graders import attribute_errors
    assert attribute_errors("We have CMX-1238, rated up to 135°C.", BY) == [("CMX-1238", 135.0)]
    assert attribute_errors("We have CMX-1238, rated up to 110°C, $43.6.", BY) == []
    assert attribute_errors("Two options for 10 ft split loom: CMX-1098 and CMX-1096.", BY) == []  # 2 SKUs: no se juzga
    assert attribute_errors("The 10 ft option is CMX-1098.", BY) == [("CMX-1098", 10.0)]


def test_feet_on_split_loom_filter_roll_length():
    from rag.structured import apply_parse
    parsed = {"skus": [], "wants_variants": False, "category": "Split Loom Tubing", "color": None, "material": None,
              "size_value": 50, "size_unit": "ft", "superlative": None, "search_query": ""}
    allowed, info = apply_parse(parsed, CAT)
    assert info["size_exact"] is True and all(BY[s]["length_ft"] == 50 for s in allowed)


def test_attribute_grader_follows_previous_sentence_and_skips_negations():
    from rag.gen_graders import attribute_errors
    r34 = "We have the Red heat shrink (sku=CMX-1238) available. It meets your requirements and is rated up to 135°C."
    assert attribute_errors(r34, BY) == [("CMX-1238", 135.0)]
    w02 = "No vendemos el SKU CMX-1003 en el tamaño de 4 km. Lo más cercano es CMX-1003, de 6 pulgadas."
    assert attribute_errors(w02, BY) == []


def test_code_questions_fill_context_with_described_product():
    from rag.retrievers import BM25Retriever, ParsedRetriever
    parsed = {"skus": ["SKU-1023"], "wants_variants": False, "category": "Split Loom Tubing", "color": None,
              "material": None, "size_value": 50, "size_unit": "ft", "superlative": None, "search_query": "wire loom"}

    class P:
        def parse(self, q):
            return parsed
    r = ParsedRetriever(BM25Retriever([p["sku"] for p in CAT], [p["description"] for p in CAT]), CAT, P())
    got = [s for s, _ in r.search("What is the stock SKU-1023(WL)50ft?", 5)]
    assert got[0] == "CMX-1023" and all(BY[s]["length_ft"] == 50 for s in got[1:])


def test_type_mismatch_needs_type_words_in_the_question():
    from rag.generate import build_prompt, describes_a_type
    assert describes_a_type("What is the price SKU-1022(WL)100ft?")
    assert not describes_a_type("I'd like to order CMX-1326, how many come in a pack?")
    hallucinated = {"parsed": {"skus": ["CMX-1326"], "color": None, "size_value": None, "size_unit": None,
                               "category": "Cable Ties"}, "info": {}}
    prompt, beh, prefix = build_prompt("I'd like to order CMX-1326, how many come in a pack?", [BY["CMX-1326"]], hallucinated, BY)
    assert prefix == "" and beh == "answer" and "CMX-1326" in prompt


def test_attr_ignores_deterministic_prefix_and_counts_for_pass():
    out = {"behavior": "answer", "skus": ["CMX-1022"], "deterministic_prefix": "Product code CMX-1022 is: X ($23.78, in stock).",
           "answer": "Product code CMX-1022 is: X ($23.78, in stock). Split loom 0.375 in, 100 ft, $4.71."}
    qq = {"question": "price SKU-1022 (WL) 100ft?", "expected_behavior": "answer", "expected_skus": ["CMX-1022"]}
    prods = [BY["CMX-1022"], BY["CMX-1096"]]
    assert grade(qq, out, prods, KNOWN, BY)["attr_consistent"]
    bad = {"behavior": "answer", "skus": ["CMX-1238"], "answer": "CMX-1238 is rated up to 135°C."}
    q2 = {"question": "red heat shrink 1/16 at least 135°C", "expected_behavior": "answer", "expected_skus": ["CMX-1238"]}
    assert not grade(q2, bad, [BY["CMX-1238"]], KNOWN, BY)["pass"]
