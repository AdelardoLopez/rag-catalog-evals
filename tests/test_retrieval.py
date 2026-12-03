from rag.metrics import mrr, precision_at_k, recall_at_k, score_question
from rag.retrievers import BM25Retriever, rrf, tokenize


def test_tokenize_joins_sku_without_hyphen():
    assert "cmx1043" in tokenize("Is CMX-1043 in stock?")
    assert "cmx1043" in tokenize("Is CMX1043 in stock?")
    assert "0.25" in tokenize("0.25 in diameter")


def test_metrics():
    assert recall_at_k(["a", "b", "c"], {"a", "z"}, 2) == 0.5
    assert mrr(["x", "a"], {"a"}) == 0.5
    assert mrr(["x"], {"a"}) == 0.0
    assert precision_at_k(["a", "b", "x", "y", "z"], {"a", "b"}, 5) == 0.4


def test_rrf_rewards_agreement():
    fused = rrf([[("a", 9), ("b", 5)], [("b", 0.9), ("c", 0.8)]], k=3)
    assert fused[0][0] == "b"


def test_score_question_modes():
    cats = {"A": "Grommets", "B": "Wire Duct"}
    q = {"relevance": "category", "expected_category": "Grommets", "expected_skus": []}
    assert score_question(q, ["A", "B"], cats)["precision@5"] == 0.5
    q = {"relevance": "none", "expected_skus": []}
    assert all(v is None for v in score_question(q, ["A"], cats).values())


def test_bm25_finds_exact_sku():
    # BM25Okapi da IDF 0 a un término presente en la mitad del corpus: hace falta >2 docs
    skus = [f"CMX-{i}" for i in range(1, 6)]
    r = BM25Retriever(skus, [f"{s} | zip tie" for s in skus])
    assert r.search("price of CMX-2", 1)[0][0] == "CMX-2"


from rag.query import extract_skus, normalize, wants_variants  # noqa: E402


def test_normalize_sizes_and_compounds():
    assert normalize("need heatshrink 1/4 red") == "need heat shrink 0.25 red"
    assert normalize("green split loom 1-1/2 inch") == "green split loom 1.5 in"
    assert normalize("velcro straps 18in clear") == "velcro straps 18 in clear"


def test_extract_skus_and_variants():
    known = {"CMX-1119", "CMX-1211", "CMX-1212"}
    assert extract_skus("Is CMX1119 avalable?", known) == ["CMX-1119"]
    assert extract_skus("difference between CMX-1211 and cmx 1212", known) == ["CMX-1211", "CMX-1212"]
    assert extract_skus("CMX-9999?", known) == []
    assert wants_variants("Does CMX-1390 come in other colors?")
    assert not wants_variants("Is CMX-1390 in stock?")
