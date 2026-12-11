"""Fase de generación: retrieval (hybrid + parser) -> top-5 -> qwen2.5 -> graders deterministas.

Uso:
  python run_generation.py                                   # dev v1
  python run_generation.py --eval evals/retrieval_holdout_v2.yaml
  python run_generation.py --eval evals/retrieval_holdout_v1.yaml --lang es

Tres fases separadas para que Ollama no alterne modelos en cada pregunta:
1) parser LLM (qwen) para todas, 2) retrieval (embeddings) para todas, 3) generación (qwen).
"""
import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from rag.documents import load_catalog
from rag.gen_graders import grade
from rag.generate import BEHAVIORS, GEN_PROMPT_VERSION, OllamaGenerator, apply_prefix, build_prompt, norm_sku
from rag.parser import PROMPT_VERSION
from run_retrieval import build


def rate(xs):
    xs = [x for x in xs if x is not None]
    return f"{sum(xs) / len(xs):.2f}" if xs else "  - "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="evals/retrieval_v1.yaml")
    ap.add_argument("--catalog", default="data/catalog.jsonl")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--llm-model", default="qwen2.5:7b")
    ap.add_argument("--embed-model", default="nomic-embed-text")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--only", help="IDs separados por comas, p. ej. R01,V08")
    args = ap.parse_args()

    catalog = load_catalog(args.catalog)
    by_sku = {p["sku"]: p for p in catalog}
    questions = yaml.safe_load(open(args.eval, encoding="utf-8"))["questions"]
    for q in questions:
        q.setdefault("question", q.get(f"question_{args.lang}"))
    if args.only:
        keep = set(args.only.split(","))
        questions = [q for q in questions if q["id"] in keep]

    retr = build(["hybrid_p"], catalog, args.embed_model, args.ollama_url, args.llm_model)["hybrid_p"]
    gen = OllamaGenerator(args.llm_model, args.ollama_url)

    print("1/3 parser")
    for i, q in enumerate(questions, 1):
        t = time.time()
        retr.parser.parse(q["question"])
        print(f"  {i:>2}/{len(questions)} {q['id']} {time.time() - t:5.1f}s", flush=True)

    print("2/3 retrieval")
    ctx = {}
    for q in questions:
        hits = retr.search(q["question"], args.k)
        ctx[q["id"]] = ([by_sku[s] for s, _ in hits if s in by_sku], retr.last)

    print("3/3 generación")
    rows = []
    for i, q in enumerate(questions, 1):
        products, parse = ctx[q["id"]]
        prompt, forced, prefix = build_prompt(q["question"], products, parse, by_sku)
        t = time.time()
        out = gen.generate(prompt, forced)
        codes = [c for c in (norm_sku(x) for x in (parse or {}).get("parsed", {}).get("skus") or []) if c in by_sku]
        out = apply_prefix(out, prefix, codes)
        secs = time.time() - t
        g = grade(q, out, products, set(by_sku), by_sku)
        rows.append({"id": q["id"], "category": q["category"], "question": q["question"],
                     "retrieved": [p["sku"] for p in products], "parse": parse, "output": out,
                     "latency_s": round(secs, 1), "behavior_source": "code" if forced else "llm", **g})
        mark = "PASS" if g["pass"] else "FAIL"
        if q.get("manual_check"):
            mark += " [revisar a mano]"
        print(f"  {i:>2}/{len(questions)} {q['id']} {secs:5.1f}s {mark} "
              f"{g['behavior']}/{g['expected_behavior']}", flush=True)

    # Resumen por categoría
    print(f"\n{'category':<15} {'n':>2}  pass  behav  lang  grounded  sku_hit  attr")
    cats = list(dict.fromkeys(r["category"] for r in rows))
    for c in cats + ["ALL"]:
        sel = [r for r in rows if c == "ALL" or r["category"] == c]
        print(f"{c:<15} {len(sel):>2}  {rate([r['pass'] for r in sel])}  {rate([r['behavior_ok'] for r in sel])}"
              f"  {rate([r['language_ok'] for r in sel])}   {rate([r['grounded'] for r in sel])}     "
              f"{rate([r['sku_hit'] for r in sel])}   {rate([r['attr_consistent'] for r in sel])}")
    src = Counter(r["behavior_source"] for r in rows)
    print(f"comportamiento decidido por código: {src['code']} | por el LLM: {src['llm']}")

    print("\nMatriz de comportamiento (filas = esperado, columnas = obtenido):")
    cm = Counter((r["expected_behavior"], r["behavior"]) for r in rows)
    print(" " * 14 + "".join(f"{b:>13}" for b in BEHAVIORS))
    for e in BEHAVIORS:
        print(f"{e:<14}" + "".join(f"{cm[(e, b)]:>13}" for b in BEHAVIORS))

    print("\nFallos:")
    for r in rows:
        if not r["pass"]:
            why = []
            if not r["behavior_ok"]:
                why.append(f"behavior {r['behavior']}≠{r['expected_behavior']}")
            if not r["grounded"]:
                why.append(f"inventa skus={r['invented_skus']} nums={r['ungrounded_numbers']}")
            if r["sku_hit"] is False:
                why.append("ningún SKU correcto")
            if not r["language_ok"]:
                why.append("idioma incorrecto")
            if r.get("attr_consistent") is False:
                why.append(f"número en el producto equivocado {r['attribute_errors']}")
            if not r.get("consistent", True):
                why.append("texto incoherente con el comportamiento")
            print(f"  {r['id']} [{r['category']}] {'; '.join(why)}\n     Q: {r['question'][:90]}\n"
                  f"     A: {r['output'].get('answer', '')[:160]}")

    attr = [r for r in rows if r.get("attribute_errors")]
    if attr:
        print("\nNúmeros atribuidos al producto equivocado (attr):")
        for r in attr:
            print(f"  {r['id']} {r['attribute_errors']}\n     A: {r['output'].get('answer', '')[:200]}")

    manual = [r for r in rows if any(q.get("manual_check") for q in questions if q["id"] == r["id"])]
    if manual:
        print("\nRevisión manual (los graders no pueden comprobar esto):")
        for r in manual:
            note = next(q.get("note", "") for q in questions if q["id"] == r["id"])
            print(f"  {r['id']} criterio: {note}\n     A: {r['output'].get('answer', '')}")

    lat = [r["latency_s"] for r in rows]
    print(f"\nLatencia de generación: mediana {statistics.median(lat):.1f}s, máx {max(lat):.1f}s")
    tim = [r["output"].get("_timing") or {} for r in rows]
    pre = [t["prompt_eval_duration"] / 1e9 for t in tim if t.get("prompt_eval_duration")]
    dec = [t["eval_duration"] / 1e9 for t in tim if t.get("eval_duration")]
    toks = [t["eval_count"] for t in tim if t.get("eval_count")]
    if pre and dec:
        print(f"  prefill (leer el prompt): mediana {statistics.median(pre):.1f}s | "
              f"decode (escribir): mediana {statistics.median(dec):.1f}s, {statistics.median(toks):.0f} tokens, "
              f"{statistics.median([c / d for c, d in zip(toks, dec)]):.1f} tok/s")
    out_dir = Path("results/generation")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{Path(args.eval).stem}_{args.lang}.json"
    out.write_text(json.dumps({"eval": args.eval, "lang": args.lang, "llm_model": args.llm_model,
                               "parser_prompt": PROMPT_VERSION, "gen_prompt": GEN_PROMPT_VERSION,
                               "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Guardado: {out}")


if __name__ == "__main__":
    main()
