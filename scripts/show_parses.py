"""Muestra qué entendió el parser LLM en cada pregunta de un resultado (análisis de errores).

Uso: python scripts/show_parses.py [results/retrieval/<fichero>.json]   (por defecto, el último)
"""
import glob
import json
import os
import sys

path = sys.argv[1] if len(sys.argv) > 1 else max(glob.glob("results/retrieval/*.json"), key=os.path.getmtime)
d = json.load(open(path, encoding="utf-8"))
print(path)
for x in d["rows"]:
    if "parse" not in x:
        continue
    p = x["parse"]["parsed"]
    f = x["parse"]["info"].get("filters", [])
    m = x["precision@5"] if x["precision@5"] is not None else x["recall@10"]
    shown = "-" if m is None else f"{m:.2f}"
    keep = {k: v for k, v in p.items() if v not in (None, [], False, "")}
    print(f"{x['id']} [{x['category']}] score={shown}\n   Q: {x['question']}\n   parse: {keep}\n   filtros: {f}")
