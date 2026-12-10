"""Held-out v3: 10 preguntas del experto de dominio para medir la GENERACIÓN.
Sistema congelado: parser p3 + generación g3 (commit 7c31ab9).

Decisiones de etiquetado, tomadas ANTES de medir:
- "SKU-1003" se etiqueta como CMX-1003, que es lo que entendería un dependiente humano. El sistema
  solo reconoce el prefijo CMX: si falla aquí, es un hueco real.
- El texto entre paréntesis del autor ("barricada", "WL 100ft") no coincide con el producto real
  del código. La respuesta correcta da el producto real sin seguirle la corriente: se etiqueta
  `answer` con el SKU y se marca `manual_check` (los graders no pueden verificar esa corrección).
- Cobertura: 9 de 10 preguntas llevan código, así que este set mide sobre todo el camino que
  decide el código, no el que decide el LLM.
"""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CAT = {json.loads(line)["sku"]: json.loads(line) for line in open(ROOT / "data" / "catalog.jsonl", encoding="utf-8")}

H = [
    ("sku_bad_color", "es", "Cual es el precio del product SKU-1003 con color rosa?", "refuse", ["CMX-1003"],
     "CMX-1003 es blanca; no hay rosa: decirlo y ofrecer CMX-1003 (u otras variantes)", False),
    ("sku_bad_size", "es", "Cual es el precio del product SKU-1003 con tamano 4km?", "refuse", ["CMX-1003"],
     "CMX-1003 mide 6 in; 4 km no existe", False),
    ("sku_unknown", "es", "Cual es el stock del product SKU-12345678910?", "clarify", [], "código inexistente", False),
    ("comparison", "es", "Que es mas barato el sku-1002 o sku-1003?", "answer", ["CMX-1002", "CMX-1003"],
     "mismo precio (43.88): la respuesta debe decir que cuestan lo mismo", True),
    ("sku_mismatch", "es", "Cual es el stock del product SKU-1032(barricada)?", "answer", ["CMX-1032"],
     "CMX-1032 es una brida roja de 4 in, no una barricada: no debe afirmar que es una barricada", True),
    ("sku_mismatch", "en", "What is the price SKU-1032(barricade)?", "answer", ["CMX-1032"],
     "CMX-1032 is a 4 in red zip tie, not a barricade", True),
    ("out_of_catalog", "en", "What is the price of the red car?", "refuse", [], "no vendemos coches", False),
    ("sku_mismatch", "en", "What is the price SKU-1022(WL)100ft?", "answer", ["CMX-1022"],
     "CMX-1022 is a 14 in gray cable tie, not 100 ft wire loom", True),
    ("sku_mismatch", "en", "What is the stock SKU-1023(WL)50ft?", "answer", ["CMX-1023"],
     "CMX-1023 is a 14 in clear cable tie, not 50 ft wire loom", True),
    ("sku_mismatch", "en", "What is the price and stock SKU-1024(WL)10ft?", "answer", ["CMX-1024"],
     "CMX-1024 is a 24 in blue cable tie, not 10 ft wire loom", True),
]

questions = []
for i, (cat, lang, q, beh, skus, note, manual) in enumerate(H, start=1):
    assert all(s in CAT for s in skus), skus
    questions.append({"id": f"W{i:02d}", "category": cat, "lang": lang, "question": q, "expected_behavior": beh,
                      "relevance": "sku" if skus else "none", "filter": [], "expected_skus": skus,
                      "note": note, **({"manual_check": True} if manual else {})})

out = ROOT / "evals" / "generation_holdout_v3.yaml"
out.write_text(yaml.safe_dump({"version": "holdout-v3", "system_frozen_at": "7c31ab9 (parser p3, generation g3)",
                               "questions": questions}, sort_keys=False, allow_unicode=True, width=120), encoding="utf-8")
for q in questions:
    print(q["id"], q["category"].ljust(14), q["expected_behavior"].ljust(8), q["expected_skus"], q["question"][:60])
