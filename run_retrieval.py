"""Experimento 1: BM25 vs embeddings vs híbrido (RRF) sobre el eval set de retrieval.

Uso:
  python run_retrieval.py                       # los tres métodos (necesita Ollama + nomic-embed-text)
  python run_retrieval.py --methods bm25        # solo BM25, sin Ollama
  python run_retrieval.py --eval evals/retrieval_v1.yaml --k 10

Salida: tabla por categoría en consola y un JSON en results/retrieval/ con el top-k de
cada pregunta, para el análisis de errores.
"""
import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import yaml

from rag.documents import load_catalog, to_text
from rag.metrics import score_question
from rag.parser import OllamaParser
from rag.retrievers import (BM25Retriever, EmbeddingRetriever, HybridRetriever, OllamaEmbedder,
                            ParsedRetriever, RouterRetriever)

METRICS = ["recall@5", "recall@10", "mrr", "precision@5"]


def build(methods, catalog, embed_model, ollama_url, llm_model="qwen2.5:7b"):
    """Métodos: bm25, embed, hybrid. Sufijo _r: router regex v2. Sufijo _p: parser LLM v3."""
    skus = [p["sku"] for p in catalog]
    texts = [to_text(p) for p in catalog]
    bases = {m.removesuffix("_r").removesuffix("_p") for m in methods}
    if "hybrid" in bases:
        bases |= {"bm25", "embed"}
    out = {}
    if "bm25" in bases:
        out["bm25"] = BM25Retriever(skus, texts)
    if "embed" in bases:
        t = time.time()
        out["embed"] = EmbeddingRetriever(skus, texts, OllamaEmbedder(embed_model, ollama_url))
        print(f"índice de embeddings: {len(texts)} docs en {time.time() - t:.1f}s")
    if "hybrid" in bases:
        out["hybrid"] = HybridRetriever([out["bm25"], out["embed"]])
    parser = None
    for m in methods:
        if m.endswith("_r"):
            out[m] = RouterRetriever(out[m.removesuffix("_r")], catalog)
        elif m.endswith("_p"):
            parser = parser or OllamaParser(llm_model, ollama_url)
            out[m] = ParsedRetriever(out[m.removesuffix("_p")], catalog, parser)
    return {m: out[m] for m in methods}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 3) if xs else None


def fmt(v):
    return "  -  " if v is None else f"{v:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="evals/retrieval_v1.yaml")
    ap.add_argument("--catalog", default="data/catalog.jsonl")
    ap.add_argument("--methods", default="bm25,embed,hybrid,bm25_r,embed_r,hybrid_r")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--lang", default="en", help="en|es: campo question_<lang> en sets bilingües (held-out)")
    ap.add_argument("--embed-model", default="nomic-embed-text")
    ap.add_argument("--llm-model", default="qwen2.5:7b")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    args = ap.parse_args()

    catalog = load_catalog(args.catalog)
    sku_cat = {p["sku"]: p["category"] for p in catalog}
    questions = yaml.safe_load(open(args.eval, encoding="utf-8"))["questions"]
    for q in questions:
        q.setdefault("question", q.get(f"question_{args.lang}"))
    methods = args.methods.split(",")
    retrievers = build(methods, catalog, args.embed_model, args.ollama_url, args.llm_model)

    # Fase 1: todas las llamadas al LLM juntas. Si se intercalan con las de embeddings, Ollama
    # puede descargar y recargar qwen2.5 (~5 GB) en cada pregunta cuando no caben los dos modelos
    # en memoria: minutos por pregunta. Así el cambio de modelo ocurre una sola vez.
    parsers = {id(r.parser): r.parser for r in retrievers.values() if isinstance(r, ParsedRetriever)}
    for parser in parsers.values():
        t0 = time.time()
        for i, q in enumerate(questions, start=1):
            t = time.time()
            parser.parse(q["question"])
            print(f"  parse {i:>2}/{len(questions)} {q['id']} {time.time() - t:5.1f}s", flush=True)
        print(f"parser: {len(questions)} preguntas en {time.time() - t0:.0f}s (las cacheadas tardan 0s)")

    rows = []
    for q in questions:
        for name, r in retrievers.items():
            t = time.time()
            hits = r.search(q["question"], args.k)
            latency_ms = (time.time() - t) * 1000
            retrieved = [s for s, _ in hits]
            rows.append({"id": q["id"], "category": q["category"], "relevance": q["relevance"], "method": name,
                         "question": q["question"], "expected": q["expected_skus"],
                         "retrieved": retrieved, "scores": [round(s, 4) for _, s in hits],
                         "latency_ms": round(latency_ms, 1), **score_question(q, retrieved, sku_cat),
                         **({"parse": r.last} if getattr(r, "last", None) else {})})

    # Tabla: categoría x método, con la métrica principal de cada modo de relevancia
    cats = list(dict.fromkeys(q["category"] for q in questions))
    print(f"\n{'category':<15} {'n':>2}  " + "  ".join(f"{m:^27}" for m in methods))
    print(f"{'':<15} {'':>2}  " + "  ".join(f"{'R@5   R@10  MRR   P@5':^27}" for _ in methods))
    summary = defaultdict(dict)
    for c in cats + ["ALL"]:
        line = []
        for m in methods:
            sel = [x for x in rows if x["method"] == m and (c == "ALL" or x["category"] == c)]
            agg = {k: mean([x[k] for x in sel]) for k in METRICS}
            summary[m][c] = agg
            line.append("  ".join(fmt(agg[k]) for k in METRICS) + "  ")
        n = len([q for q in questions if c == "ALL" or q["category"] == c])
        print(f"{c:<15} {n:>2}  " + "  ".join(f"{s:^27}" for s in line))

    # Fuera de catálogo: no hay métrica de retrieval; guardamos la puntuación top-1 para
    # calibrar más adelante un umbral de "no lo tenemos" frente a preguntas que sí existen.
    print("\nTop-1 score (para calibrar un umbral de rechazo):")
    for m in methods:
        ooc = [x["scores"][0] for x in rows if x["method"] == m and x["relevance"] == "none"]
        inc = [x["scores"][0] for x in rows if x["method"] == m and x["relevance"] != "none"]
        if m in ("bm25", "embed"):
            if ooc and inc:
                print(f"  {m:<7} fuera de catálogo: media {statistics.mean(ooc):.3f} | en catálogo: media {statistics.mean(inc):.3f}")

    # Fallos para el análisis de errores
    print("\nFallos (R@10 = 0 o P@5 < 0.4):")
    for x in rows:
        bad = (x["recall@10"] == 0) or (x["precision@5"] is not None and x["precision@5"] < 0.4)
        if bad:
            print(f"  {x['method']:<7} {x['id']} [{x['category']}] {x['question'][:70]}")

    out_dir = Path("results/retrieval")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{Path(args.eval).stem}_{args.lang}_{'-'.join(methods)}.json"
    out.write_text(json.dumps({"eval": args.eval, "k": args.k, "embed_model": args.embed_model,
                               "llm_model": args.llm_model, "lang": args.lang,
                               "summary": summary, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nGuardado: {out}")


if __name__ == "__main__":
    main()
