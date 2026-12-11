"""Tres retrievers con la misma interfaz: search(query, k) -> [(sku, score), ...]

- BM25: léxico. Debería ganar en SKUs y erratas de SKU, y perder en sinónimos.
- Embeddings (Ollama, nomic-embed-text): semántico. Debería ganar en casos de uso
  e intención, y confundir SKUs vecinos (CMX-1042 vs CMX-1043 son "casi iguales").
- Híbrido RRF: fusiona rankings, no puntuaciones (BM25 y coseno no son comparables).
"""
import hashlib
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text):
    text = text.lower()
    toks = TOKEN.findall(text)
    # "CMX-1043" -> también "cmx1043", para que "CMX1043" (sin guion) case igual
    toks += [a + b for a, b in re.findall(r"\b([a-z]+)-(\d+)\b", text)]
    return toks


class BM25Retriever:
    name = "bm25"

    def __init__(self, skus, texts):
        self.skus = skus
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    def search(self, query, k=10):
        scores = self.bm25.get_scores(tokenize(query))
        idx = np.argsort(-scores)[:k]
        return [(self.skus[i], float(scores[i])) for i in idx]


class OllamaEmbedder:
    """nomic-embed-text necesita prefijos de tarea: sin ellos el retrieval empeora mucho."""

    def __init__(self, model="nomic-embed-text", url="http://127.0.0.1:11434", cache_dir="results/.emb_cache"):
        self.model, self.url = model, url.rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _post(self, texts):
        body = json.dumps({"model": self.model, "input": texts}).encode()
        req = urllib.request.Request(f"{self.url}/api/embed", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["embeddings"]

    def embed(self, texts, kind, batch=32):
        prefix = "search_document: " if kind == "doc" else "search_query: "
        texts = [prefix + t for t in texts]
        key = hashlib.sha256((self.model + "\n".join(texts)).encode()).hexdigest()[:16]
        cache = self.cache_dir / f"{kind}_{key}.npy"
        if cache.exists():
            return np.load(cache)
        out = []
        for i in range(0, len(texts), batch):
            out.extend(self._post(texts[i:i + batch]))
        arr = np.asarray(out, dtype=np.float32)
        arr /= np.linalg.norm(arr, axis=1, keepdims=True)
        np.save(cache, arr)
        return arr


class EmbeddingRetriever:
    name = "embed"

    def __init__(self, skus, texts, embedder):
        self.skus, self.embedder = skus, embedder
        self.doc_vecs = embedder.embed(texts, "doc")

    def search(self, query, k=10):
        q = self.embedder.embed([query], "query")[0]
        scores = self.doc_vecs @ q
        idx = np.argsort(-scores)[:k]
        return [(self.skus[i], float(scores[i])) for i in idx]


def rrf(rankings, k=10, c=60):
    """Reciprocal Rank Fusion: score(d) = sum 1 / (c + rank_d). c=60 es el valor del paper."""
    scores = {}
    for ranking in rankings:
        for rank, (sku, _) in enumerate(ranking, start=1):
            scores[sku] = scores.get(sku, 0.0) + 1.0 / (c + rank)
    return sorted(scores.items(), key=lambda x: -x[1])[:k]


class HybridRetriever:
    name = "hybrid"

    def __init__(self, retrievers, depth=50):
        self.retrievers, self.depth = retrievers, depth

    def search(self, query, k=10):
        depth = max(self.depth, k)
        return rrf([r.search(query, depth) for r in self.retrievers], k=k)


class RouterRetriever:
    """v2: SKU explícito -> búsqueda exacta (+ familia si pide variantes); resto -> retriever base
    con la consulta normalizada. Los huecos hasta k se rellenan con el retriever base."""

    def __init__(self, base, catalog):
        from rag import query as qmod
        self.q = qmod
        self.base = base
        self.name = base.name + "_r"
        self.known = {p["sku"] for p in catalog}
        self.family = {}
        self.fam_of = {}
        for p in catalog:
            self.family.setdefault(p["family_id"], []).append(p["sku"])
            self.fam_of[p["sku"]] = p["family_id"]

    def search(self, query, k=10):
        norm = self.q.normalize(query)
        skus = self.q.extract_skus(query, self.known)
        head = list(skus)
        if skus and self.q.wants_variants(query):
            for s in skus:
                head += [x for x in self.family[self.fam_of[s]] if x not in head]
        out = [(s, float("inf")) for s in head[:k]]
        if len(out) < k:
            seen = set(head)
            out += [(s, sc) for s, sc in self.base.search(norm, k + len(head)) if s not in seen][: k - len(out)]
        return out


class ParsedRetriever:
    """v3: SKUs (y familia) del parser -> lookup; filtros estructurados -> subconjunto del
    catálogo; el retriever base ordena dentro del subconjunto. Sin filtros -> base sobre todo."""

    def __init__(self, base, catalog, parser):
        from rag.structured import apply_parse
        self.apply_parse = apply_parse
        self.base, self.catalog, self.parser = base, catalog, parser
        self.name = base.name + "_p"
        self.known = {p["sku"] for p in catalog}
        self.family, self.fam_of = {}, {}
        for p in catalog:
            self.family.setdefault(p["family_id"], []).append(p["sku"])
            self.fam_of[p["sku"]] = p["family_id"]
        self.last = {}

    def search(self, query, k=10):
        parsed = self.parser.parse(query)
        from rag.skus import norm_code
        skus = [norm_code(s) for s in parsed.get("skus") or []]
        skus = [s for s in skus if s in self.known]
        head = list(skus)
        if skus and parsed.get("wants_variants"):
            for s in skus:
                head += [x for x in self.family[self.fam_of[s]] if x not in head]
        out = [(s, float("inf")) for s in head[:k]]
        text = parsed.get("search_query") or query
        if head:
            # Con código, el relleno del contexto sigue lo que el cliente DESCRIBE (W09: "SKU-1023 (WL)
            # 50ft" debe traer split loom de 50 ft). Solo si hay algo que filtrar además del código.
            desc = {**parsed, "skus": []}
            allowed, fill_info = (self.apply_parse(desc, self.catalog) if parsed.get("category") else (None, {}))
            info = {}  # las señales de talla/color de un código las calcula code_conflicts
            self.last = {"parsed": parsed, "info": info, "fill_info": fill_info}
        else:
            allowed, info = self.apply_parse(parsed, self.catalog)
            self.last = {"parsed": parsed, "info": info}
        if len(out) < k:
            seen = set(head)
            depth = len(self.catalog) if allowed is not None else k + len(head)
            ranked = [(s, sc) for s, sc in self.base.search(text, depth) if s not in seen]
            if allowed is not None and allowed:
                allow = set(allowed)
                inside = [x for x in ranked if x[0] in allow]
                ranked = inside + [x for x in ranked if x[0] not in allow]  # los filtrados primero
            out += ranked[: k - len(out)]
        return out
