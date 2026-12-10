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
    assert "CMX-1210" in build_prompt("price of CMX-1210?", P, None, KNOWN)
