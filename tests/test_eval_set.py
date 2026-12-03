import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CAT = {json.loads(line)["sku"]: json.loads(line) for line in open(ROOT / "data" / "catalog.jsonl", encoding="utf-8")}
EV = yaml.safe_load(open(ROOT / "evals" / "retrieval_v1.yaml", encoding="utf-8"))["questions"]
BEHAVIORS = {"answer", "list_options", "clarify", "refuse"}


def test_unique_ids_and_questions():
    assert len({q["id"] for q in EV}) == len(EV)
    assert len({q["question"] for q in EV}) == len(EV)


def test_expected_skus_exist():
    for q in EV:
        for s in q["expected_skus"]:
            assert s in CAT, (q["id"], s)


def test_relevance_matches_expected():
    for q in EV:
        assert q["expected_behavior"] in BEHAVIORS, q["id"]
        if q["relevance"] in ("sku", "set"):
            assert q["expected_skus"], q["id"]
        elif q["relevance"] == "category":
            assert not q["expected_skus"] and q["expected_category"] in {p["category"] for p in CAT.values()}, q["id"]
        else:
            assert q["relevance"] == "none" and not q["expected_skus"], q["id"]
            assert q["expected_behavior"] == "refuse", q["id"]


def test_single_match_is_answer_multi_is_options():
    for q in EV:
        if q["category"] in ("descriptive", "spec_filter", "typo") and q["relevance"] == "sku":
            want = "answer" if len(q["expected_skus"]) == 1 else "list_options"
            assert q["expected_behavior"] == want, q["id"]


def test_no_bare_sku_queries():
    # revisión de dominio: un cliente no escribe un SKU suelto sin pregunta
    for q in EV:
        assert len(q["question"].split()) >= 3, q["id"]


def test_catalog_has_near_duplicates():
    fams = {}
    for p in CAT.values():
        fams.setdefault(p["family_id"], []).append(p["sku"])
    assert sum(len(v) >= 2 for v in fams.values()) > 100
