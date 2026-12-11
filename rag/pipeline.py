"""Pipeline completo para una pregunta: parser -> retrieval -> decisión -> generación -> hecho determinista.
Lo usan la API (api.py) y puede usarlo cualquier script. Es el mismo camino que evalúa run_generation.py.
"""
import os
import time

from rag.documents import load_catalog
from rag.generate import GEN_PROMPT_VERSION, OllamaGenerator, apply_prefix, build_prompt, norm_sku
from rag.parser import PROMPT_VERSION


class Pipeline:
    def __init__(self, catalog_path="data/catalog.jsonl", llm_model=None, embed_model=None, ollama_url=None,
                 k=5, retriever=None, generator=None):
        from run_retrieval import build
        self.catalog = load_catalog(catalog_path)
        self.by_sku = {p["sku"]: p for p in self.catalog}
        self.k = k
        llm_model = llm_model or os.getenv("LLM_MODEL", "qwen2.5:7b")
        embed_model = embed_model or os.getenv("EMBED_MODEL", "nomic-embed-text")
        ollama_url = ollama_url or os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
        self.retriever = retriever or build(["hybrid_p"], self.catalog, embed_model, ollama_url, llm_model)["hybrid_p"]
        self.generator = generator or OllamaGenerator(llm_model, ollama_url)
        self.versions = {"parser_prompt": PROMPT_VERSION, "gen_prompt": GEN_PROMPT_VERSION, "llm": llm_model,
                         "embeddings": embed_model}

    def ask(self, question):
        t0 = time.time()
        hits = self.retriever.search(question, self.k)
        parse = self.retriever.last
        products = [self.by_sku[s] for s, _ in hits if s in self.by_sku]
        t1 = time.time()
        prompt, forced, prefix = build_prompt(question, products, parse, self.by_sku)
        out = self.generator.generate(prompt, forced)
        codes = [c for c in (norm_sku(x) for x in (parse or {}).get("parsed", {}).get("skus") or []) if c in self.by_sku]
        out = apply_prefix(out, prefix, codes)
        t2 = time.time()
        return {
            "answer": out.get("answer", ""),
            "behavior": out.get("behavior"),
            "behavior_source": "code" if forced else "llm",
            "skus": out.get("skus") or [],
            "products_shown": [{"sku": p["sku"], "name": p["name"], "price_usd": p["price_usd"],
                                "in_stock": p["in_stock"]} for p in products],
            "parse": parse,
            "timing_s": {"retrieval": round(t1 - t0, 2), "generation": round(t2 - t1, 2)},
            "versions": self.versions,
        }
