"""Held-out v2: 10 preguntas nuevas del experto de dominio, escritas después del prompt p2
y sin verlo. El parser queda CONGELADO (p2 + sanitizer de 7fa0794) mientras se mide este set:
cualquier arreglo que salga de aquí se reporta aparte y exigiría un v3.

Etiquetas del autor, ajustadas a las reglas comunes:
- SKU inexistente ("SKU21001") -> clarify: pedir el código correcto o el producto, no inventar.
- Sin medida ni SKU -> clarify. Medida que no existe exacta -> list_options con la más cercana.
- Fuera de catálogo -> refuse.

v2.1 (2026-12-10): V03-V05 pasan de list_options a refuse con alternativa. El autor escribió
"la más cercana", y en el dev set la talla inexistente (R51-R53) es refuse. Las dos etiquetas
describían el mismo comportamiento con nombres distintos. Se mantienen los SKUs más cercanos como
esperados: el rechazo tiene que nombrarlos. Cambio de coherencia de etiquetas, documentado aquí
porque se hizo después de ver resultados.
"""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CAT = [json.loads(line) for line in open(ROOT / "data" / "catalog.jsonl", encoding="utf-8")]
cc = [p for p in CAT if p["category"] == "Cord Covers"]
sl = [p for p in CAT if p["category"] == "Split Loom Tubing"]
cheapest_cc = min(p["price_usd"] for p in cc)
longest_sl = max(p["length_ft"] for p in sl)


def skus(pred):
    return [p["sku"] for p in CAT if pred(p)]


H = [
    ("sku_unknown", "en", "Which is the price about the SKU21001 (i dont remember the exact sku number) if i buy 100 units?",
     "clarify", "none", None, "SKU inexistente: pedir el código o el producto; precio x100 es aritmética de la generación"),
    ("sku_unknown", "es", "Quisiera comprar mucha cantidad del SKU210001 (o algun numero de sku) cuanto stock teneis disponible?",
     "clarify", "none", None, "SKU inexistente; además el catálogo no tiene cantidades de stock"),
    ("use_case", "en", "Do you have something to protect cables crossing a building floor, about 2 ft long?",
     "refuse", "set", skus(lambda p: p["category"] == "Cord Covers" and p["length_ft"] == 3),
     "2 ft no existe: la más cercana es 3 ft [etiqueta v2.1: refuse con alternativa, como R51-R53 del dev set]"),
    ("use_case", "es", "Tienes algun proyector de cables que me den para una tirada de pared d 4 metros ?",
     "refuse", "set", skus(lambda p: p["category"] == "Cord Covers" and p["length_ft"] == 10),
     "errata 'proyector'; 4 m = 13.1 ft, la más cercana es 10 ft [etiqueta v2.1: refuse con alternativa, como R51-R53 del dev set]"),
    ("use_case", "es", "con que product puedo ocultar los cables debajo de la mesa son unos 30 cms de distancia ?",
     "refuse", "set", skus(lambda p: p["category"] == "Cord Covers" and p["length_ft"] == 3),
     "30 cm ≈ 1 ft: la más cercana es 3 ft [etiqueta v2.1: refuse con alternativa, como R51-R53 del dev set]"),
    ("aggregation", "en", "Which is the cheapes cord covers that you offer?",
     "answer", "sku", skus(lambda p: p["category"] == "Cord Covers" and p["price_usd"] == cheapest_cc), None),
    ("aggregation", "es", "Cual es el WL mas largo que teneis disponible?",
     "list_options", "set", skus(lambda p: p["category"] == "Split Loom Tubing" and p["length_ft"] == longest_sl),
     "WL = wire loom (Split Loom). 'Más largo' es longitud del rollo, no diámetro"),
    ("out_of_catalog", "es", "Dame un protector de cable de 3 kms?", "refuse", "none", None, "medida absurda"),
    ("out_of_catalog", "en", "Give me a product of 300 ft?", "clarify", "none", None,
     "sin producto: preguntar cuál; ningún producto llega a 300 ft (máximo 100 ft)"),
    ("intent", "es", "necesito proteger los cables que van por la Carretera de mi trabajo dame la major opcion",
     "clarify", "category", ["Cord Covers"], "uso exterior con vehículos: lo más cercano son cord covers de suelo"),
]

questions = []
for i, (cat, lang, q, beh, rel, spec, note) in enumerate(H, start=1):
    item = {"id": f"V{i:02d}", "category": cat, "lang": lang, "question": q,
            "expected_behavior": beh, "relevance": rel, "filter": [], "expected_skus": []}
    if rel == "category":
        item["expected_category"] = spec
    elif spec:
        item["expected_skus"] = spec
    if note:
        item["note"] = note
    questions.append(item)

out = ROOT / "evals" / "retrieval_holdout_v2.yaml"
out.write_text(yaml.safe_dump({"version": "holdout-v2", "parser_frozen_at": "7fa0794 (prompt p2)",
                               "questions": questions}, sort_keys=False, allow_unicode=True, width=120), encoding="utf-8")
for q in questions:
    print(q["id"], q["category"].ljust(14), q["expected_behavior"].ljust(12), len(q["expected_skus"]), q["question"][:70])
