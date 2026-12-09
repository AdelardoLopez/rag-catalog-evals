"""Muestra qué entendió el parser LLM en cada pregunta de un resultado (análisis de errores).

Uso: python scripts/show_parses.py [results/retrieval/<fichero>.json] [--regressions]
  --regressions: solo las preguntas en las que el método con parser (_p) puntúa peor que su
                 versión con router (_r) en el mismo fichero.
"""
import glob
import json
import os
import sys

args = [a for a in sys.argv[1:] if not a.startswith("--")]
only_reg = "--regressions" in sys.argv
path = args[0] if args else max(glob.glob("results/retrieval/*.json"), key=os.path.getmtime)
d = json.load(open(path, encoding="utf-8"))
print(path)


def metric(x):
    return x["precision@5"] if x["precision@5"] is not None else x["recall@10"]


ref = {(x["id"], x["method"]): metric(x) for x in d["rows"]}
for x in d["rows"]:
    if "parse" not in x:
        continue
    if only_reg:
        before = ref.get((x["id"], x["method"].replace("_p", "_r")))
        if before is None or metric(x) is None or metric(x) >= before:
            continue
    p = x["parse"]["parsed"]
    f = x["parse"]["info"].get("filters", [])
    m = x["precision@5"] if x["precision@5"] is not None else x["recall@10"]
    shown = "-" if m is None else f"{m:.2f}"
    keep = {k: v for k, v in p.items() if v not in (None, [], False, "")}
    print(f"{x['id']} [{x['category']}] score={shown}\n   Q: {x['question']}\n   parse: {keep}\n   filtros: {f}")
