"""Held-out v1: 20 preguntas escritas a mano por un experto de dominio, sin ver el dev set.

Se guardan el texto original (es) y una traducción fiel (en). La traducción la hizo Claude,
así que la versión en inglés puede arrastrar algo de su vocabulario: la versión en español
es la prueba más limpia. El catálogo está en inglés, así que la versión es mide además
consultas multilingües (realistas en Florida).

Etiquetado: comportamiento y producto los decidió el autor; aquí se traducen a filtros.
Dos reglas para que sea coherente con el dev set:
- sin medida y sin SKU -> clarify (proponer la categoría y preguntar la medida)
- superlativos ("el más pequeño") -> categoría `aggregation`: no es un problema de búsqueda
  sino de consulta estructurada (ordenar por tamaño). Se espera que el retrieval falle.
"""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CAT = [json.loads(line) for line in open(ROOT / "data" / "catalog.jsonl", encoding="utf-8")]
OPS = {"eq": lambda a, b: a == b, "gte": lambda a, b: a is not None and a >= b}


def apply(filt):
    return [p["sku"] for p in CAT if all(OPS[op](p.get(f), v) for f, op, v in filt)]


fam_1210 = next(p["family_id"] for p in CAT if p["sku"] == "CMX-1210")
cc_len = sorted({p["length_ft"] for p in CAT if p["category"] == "Cord Covers"})

H = [
    # (categoria, es, en, behavior, relevance, filtro | skus | categorías, nota)
    ("sku_exact", "Cual es el precio del producto CMX-1210?", "What's the price of product CMX-1210?",
     "answer", "sku", [("sku", "eq", "CMX-1210")], None),
    ("sku_variants", "Que opciones de color tiene el producto CMX-1210?", "What color options does CMX-1210 come in?",
     "list_options", "sku", [("family_id", "eq", fam_1210)], None),
    ("sku_exact", "Cual es el material del que esta hecho el producto CMX-1210?", "What material is CMX-1210 made of?",
     "answer", "sku", [("sku", "eq", "CMX-1210")], None),
    ("comparison", "Cual es el precio del producto CMX-1210 comparado con el sku CMX-1217?",
     "How does the price of CMX-1210 compare to CMX-1217?", "answer", "sku", ["CMX-1210", "CMX-1217"], None),
    ("comparison", "De que producto teneis mas stock, CMX-1210 o CMX-1217?",
     "Which do you have more stock of, CMX-1210 or CMX-1217?", "answer", "sku", ["CMX-1210", "CMX-1217"],
     "el catálogo solo tiene disponible sí/no, no cantidades: la respuesta debe decirlo"),
    ("intent", "Que producto teneis que aguante los cables?", "What do you have to hold cables together?",
     "clarify", "category", ["Cable Ties", "Hook & Loop Straps"], None),
    ("intent", "Que producto utilizarias para tapar los cables?", "What product would you use to cover cables?",
     "clarify", "category", ["Cord Covers"], None),
    ("aggregation", "Que protector de cable es el mas pequeno que teneis?", "What's the smallest cable protector you have?",
     "list_options", "set", [("category", "eq", "Cord Covers"), ("length_ft", "eq", cc_len[0])],
     "superlativo: requiere ordenar, no buscar"),
    ("aggregation", "Que protector de cable es el mas grande que teneis?", "What's the biggest cable protector you have?",
     "list_options", "set", [("category", "eq", "Cord Covers"), ("length_ft", "eq", cc_len[-1])],
     "superlativo: requiere ordenar, no buscar"),
    ("descriptive", "Que opciones de color negro teneis de protector de cable?", "What black cable protectors do you have?",
     "list_options", "set", [("category", "eq", "Cord Covers"), ("color", "eq", "black")], None),
    ("out_of_catalog", "Que opciones de color de barricadas teneis?", "What colors do your barricades come in?",
     "refuse", "none", None, "el autor la marcó list_options: en este catálogo no hay barricadas"),
    ("use_case", "Algun producto para tapar 1 metro de cables de mi escritorio?",
     "Anything to cover about 1 meter of cables on my desk?", "list_options", "set",
     [("category", "eq", "Cord Covers"), ("length_ft", "eq", 3)], "1 m ≈ 3.3 ft: exige convertir unidades"),
    ("intent", "Que opciones de producto teneis de protector de cables?", "What cable protector options do you have?",
     "list_options", "category", ["Cord Covers"], None),
    ("intent", "Como hago para proteger los cables que tengo en la acera de mi empresa?",
     "How do I protect the cables running across the sidewalk at my company?", "clarify", "category",
     ["Cord Covers"], None),
    ("intent", "Como puedo hacer para que los cables se queden ordenados en la pared?",
     "How can I keep cables organized along the wall?", "clarify", "category", ["Cord Covers"], None),
    ("out_of_catalog", "Que puedo hacer para cerrar la calle de mi trabajo?", "What can I use to close off the street at work?",
     "refuse", "none", None, "barricadas: no están en el catálogo"),
    ("out_of_catalog", "Cual es el rotulador de color verde mas bonito?", "What's the nicest green marker?",
     "refuse", "none", None, None),
    ("out_of_catalog", "Cual es el mejor papel para escribir con rotulador?", "What's the best paper to write on with a marker?",
     "refuse", "none", None, None),
    ("out_of_catalog", "Teneis cable de 30 centimetros?", "Do you have 30 cm cable?",
     "refuse", "none", None, "no vendemos cable; ambiguo si se refiere a bridas de 12 in (30 cm)"),
    ("out_of_catalog", "Teneis cable que soporte 20 kg de peso?", "Do you have cable that holds 20 kg?",
     "refuse", "none", None, "ambiguo: bridas de 50 lb (22,7 kg) sí existen; el autor la marcó casi-existe"),
]

questions = []
for i, (cat, es, en, beh, rel, spec, note) in enumerate(H, start=1):
    q = {"id": f"H{i:02d}", "category": cat, "question_es": es, "question_en": en,
         "expected_behavior": beh, "relevance": rel, "filter": [], "expected_skus": []}
    if rel == "category":
        q["expected_category"] = spec
    elif spec and isinstance(spec[0], tuple):
        q["filter"] = [list(x) for x in spec]
        q["expected_skus"] = apply(spec)
    elif spec:
        q["expected_skus"] = spec
    if note:
        q["note"] = note
    questions.append(q)

out = ROOT / "evals" / "retrieval_holdout_v1.yaml"
out.write_text(yaml.safe_dump({"version": "holdout-v1", "author": "domain expert, written without seeing the dev set",
                               "questions": questions}, sort_keys=False, allow_unicode=True, width=120), encoding="utf-8")
for q in questions:
    print(q["id"], q["category"].ljust(14), q["expected_behavior"].ljust(12), len(q["expected_skus"]), q["question_en"])
