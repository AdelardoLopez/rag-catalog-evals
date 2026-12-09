import json
from pathlib import Path

from rag.retrievers import BM25Retriever, ParsedRetriever
from rag.structured import apply_parse, nearest_size, to_field_unit

ROOT = Path(__file__).resolve().parent.parent
CAT = [json.loads(line) for line in open(ROOT / "data" / "catalog.jsonl", encoding="utf-8")]
EMPTY = {"skus": [], "wants_variants": False, "category": None, "color": None, "material": None,
         "size_value": None, "size_unit": None, "superlative": None, "search_query": ""}


class FakeParser:
    def __init__(self, out):
        self.out = {**EMPTY, **out}

    def parse(self, q):
        return self.out


def test_units():
    assert round(to_field_unit(1, "m", "length_ft"), 2) == 3.28
    assert to_field_unit(0.25, "in", "diameter_in") == 0.25
    assert round(to_field_unit(30, "cm", "length_in"), 1) == 11.8
    assert nearest_size(3.28, [3, 5, 6, 10]) == (3, True)
    assert nearest_size(2.0, [0.5, 0.75, 1.0])[1] is False  # 2" heat shrink no existe


def test_superlative_smallest_cord_cover():
    allowed, info = apply_parse({**EMPTY, "category": "Cord Covers", "superlative": "smallest"}, CAT)
    sizes = {p["length_ft"] for p in CAT if p["sku"] in allowed}
    assert sizes == {min(p["length_ft"] for p in CAT if p["category"] == "Cord Covers")}


def test_no_filters_returns_none():
    assert apply_parse(EMPTY, CAT)[0] is None


def test_parsed_retriever_variants_and_filters():
    skus, texts = [p["sku"] for p in CAT], [p["description"] for p in CAT]
    base = BM25Retriever(skus, texts)
    fam = next(p["family_id"] for p in CAT if p["sku"] == "CMX-1210")
    r = ParsedRetriever(base, CAT, FakeParser({"skus": ["cmx1210"], "wants_variants": True}))
    got = [s for s, _ in r.search("q", 10)]
    assert set(p["sku"] for p in CAT if p["family_id"] == fam) <= set(got)
    r = ParsedRetriever(base, CAT, FakeParser({"category": "Cord Covers", "color": "black", "search_query": "cover"}))
    top = [s for s, _ in r.search("q", 5)]
    by = {p["sku"]: p for p in CAT}
    assert all(by[s]["category"] == "Cord Covers" and by[s]["color"] == "black" for s in top)


def test_sanitize_drops_hallucinated_skus_and_text_nulls():
    from rag.parser import sanitize
    out = sanitize({**EMPTY, "skus": ["CMX-1210", "null"], "color": "null"}, "black cable protectors?")
    assert out["skus"] == [] and out["color"] is None
    out = sanitize({**EMPTY, "skus": ["CMX-1210"]}, "precio del cmx 1210")
    assert out["skus"] == ["CMX-1210"]


def test_sanitize_drops_sizes_not_written_by_the_customer():
    from rag.parser import sanitize
    out = sanitize({**EMPTY, "size_value": 1.5, "size_unit": "in", "skus": ["CMX-1400"]}, "Do you sell gray zip ties in 14 inch?")
    assert out["size_value"] is None and out["skus"] == []
    assert sanitize({**EMPTY, "size_value": 0.25, "size_unit": "in"}, "need heatshrink 1/4 red")["size_value"] == 0.25
    assert sanitize({**EMPTY, "size_value": 1.5, "size_unit": "in"}, "split loom 1-1/2 inch")["size_value"] == 1.5
    assert sanitize({**EMPTY, "size_value": 1, "size_unit": "m"}, "tapar 1 metro de cables")["size_value"] == 1


def test_km_is_never_an_exact_match():
    target = to_field_unit(3, "km", "length_ft")
    assert round(target) == 9843
    assert nearest_size(target, [3, 5, 6, 10]) == (10, False)


def test_tolerance_flags_13ft_request_against_10ft():
    assert nearest_size(to_field_unit(4, "m", "length_ft"), [3, 5, 6, 10]) == (10, False)


def test_longest_split_loom_uses_roll_length():
    allowed, _ = apply_parse({**EMPTY, "category": "Split Loom Tubing", "superlative": "longest"}, CAT)
    longest = max(p["length_ft"] for p in CAT if p["category"] == "Split Loom Tubing")
    assert allowed and all(p["length_ft"] == longest for p in CAT if p["sku"] in allowed)
