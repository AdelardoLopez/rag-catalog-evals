import json
from pathlib import Path

from fastapi.testclient import TestClient

import api
from rag.pipeline import Pipeline
from rag.retrievers import BM25Retriever, ParsedRetriever

ROOT = Path(__file__).resolve().parent.parent
CAT = [json.loads(line) for line in open(ROOT / "data" / "catalog.jsonl", encoding="utf-8")]


class FakeParser:
    def parse(self, q):
        return {"skus": [], "wants_variants": False, "category": "Heat Shrink Tubing", "color": None, "material": None,
                "size_value": 2, "size_unit": "in", "superlative": None, "search_query": "heat shrink"}


class FakeGen:
    def generate(self, prompt, forced=None):
        return {"behavior": forced or "answer", "skus": [], "answer": "We don't have 2 in heat shrink."}


def test_api_end_to_end_with_fakes():
    retr = ParsedRetriever(BM25Retriever([p["sku"] for p in CAT], [p["description"] for p in CAT]), CAT, FakeParser())
    api._pipeline = Pipeline(catalog_path=ROOT / "data" / "catalog.jsonl", retriever=retr, generator=FakeGen())
    c = TestClient(api.app)
    assert c.get("/health").json()["loaded"]
    r = c.post("/ask", json={"question": "Do you have 2 inch heat shrink tubing?"}).json()
    assert r["behavior"] == "refuse" and r["behavior_source"] == "code" and len(r["products_shown"]) == 5
    assert c.post("/ask", json={"question": ""}).status_code == 422
