"""Construye el eval set de retrieval a partir del catálogo.

Principio: las respuestas esperadas NO se teclean a mano. Cada pregunta guarda el
filtro estructurado que la define y `expected_skus` se calcula aplicándolo al
catálogo. Si el catálogo cambia, se regenera y el eval sigue siendo correcto.

v1 (revisión de dominio, 2026-12-03). Cambios respecto a v0:
- Se quitan las consultas que un cliente real no escribe: SKU suelto, "max temperature of".
- Descriptivas, sinónimos y erratas pasan a ser preguntas completas con contexto de uso.
- Nuevo campo `expected_behavior`: answer | list_options | clarify | refuse. Muchas consultas
  reales son vagas: el retrieval debe traer buenos candidatos y la generación debe listar
  opciones o pedir el dato que falta, no elegir uno al azar.
- Nuevo campo `relevance`, que decide la métrica:
  sku      -> pocos SKUs correctos y conocidos: recall@k y MRR
  set      -> muchos SKUs válidos (caso de uso + medida): precision@5
  category -> vale cualquier producto de la categoría: precision@5 a nivel categoría
  none     -> fuera de catálogo: lo que se mide es que la respuesta diga que no se tiene
- Nueva categoría `intent`: el cliente describe el problema sin tamaño ni producto.
- Fuera de catálogo pasa de 4 a 8: 4 lejanos + 4 "casi existen" (talla o color inexistente),
  que es donde un RAG se inventa productos.
"""
import json
import random
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CAT = [json.loads(line) for line in open(ROOT / "data" / "catalog.jsonl", encoding="utf-8")]

SIZE_FIELD = {
    "Cable Ties": "length_in", "Split Loom Tubing": "diameter_in", "Braided Sleeving": "diameter_in",
    "Heat Shrink Tubing": "diameter_in", "Cord Covers": "length_ft", "Wire Duct": "width_in",
    "Grommets": "hole_diameter_in", "Hook & Loop Straps": "length_in",
}
UNIT = {"length_in": "inch", "diameter_in": "inch", "length_ft": "ft", "width_in": "inch", "hole_diameter_in": "inch"}
FRACTIONS = {0.0625: "1/16", 0.125: "1/8", 0.1875: "3/16", 0.25: "1/4", 0.375: "3/8", 0.5: "1/2",
             0.75: "3/4", 1.25: "1-1/4", 1.5: "1-1/2"}
SHORT = {"Cable Ties": "zip ties", "Split Loom Tubing": "split loom", "Braided Sleeving": "braided sleeving",
         "Heat Shrink Tubing": "heat shrink", "Cord Covers": "cord covers", "Wire Duct": "wire duct",
         "Grommets": "grommets", "Hook & Loop Straps": "hook and loop straps"}
# Contexto de uso por categoría: así habla el cliente cuando no conoce el nombre del producto
USE_CASE = {
    "Cable Ties": "I need ties to bundle cables in a server rack, about {v} {u} long. What do you have?",
    "Split Loom Tubing": "What can I use to protect the wiring in my car from rubbing? Around {v} {u} diameter.",
    "Braided Sleeving": "I want my PC build cables to look clean, something around {v} {u} that slides over the connectors.",
    "Heat Shrink Tubing": "I need something to insulate solder joints on {v} {u} wire bundles.",
    "Cord Covers": "I need to cover cables crossing an office walkway, {v} {u} long. Options?",
    "Wire Duct": "What do you have to route wires inside an electrical panel, {v} {u} wide?",
    "Grommets": "I need to finish a {v} {u} cable hole in my desk. What do you sell for that?",
    "Hook & Loop Straps": "Looking for reusable straps instead of zip ties, {v} {u} long.",
}

OPS = {
    "eq": lambda a, b: a == b,
    "gte": lambda a, b: a is not None and a >= b,
    "lte": lambda a, b: a is not None and a <= b,
}


def apply(filt):
    return [p["sku"] for p in CAT if all(OPS[op](p.get(f), v) for f, op, v in filt)]


def human(v):
    return FRACTIONS.get(v, f"{v:g}")


def rng(category):
    # Un generador por categoría: cambiar una categoría no reordena las demás
    return random.Random(f"eval-v1-{category}")


questions = []


def add(category, question, filt=None, *, behavior, relevance="sku", expected=None,
        expected_category=None, note=None):
    if any(q["question"] == question for q in questions):
        return None
    exp = expected if expected is not None else (apply(filt) if filt else [])
    q = {
        "id": f"R{len(questions) + 1:02d}",
        "category": category,
        "question": question,
        "expected_behavior": behavior,
        "relevance": relevance,
        "filter": [list(x) for x in filt] if filt else [],
        "expected_skus": exp,
    }
    if expected_category:
        q["expected_category"] = expected_category
    if note:
        q["note"] = note
    questions.append(q)
    return exp


def options_or_answer(n):
    return "answer" if n == 1 else "list_options"


# 1) SKU exacto (6): preguntas completas, como las haría un cliente con el número delante
r = rng("sku_exact")
SKU_T = ["What is {sku}?", "How much is {sku}?", "Is {sku} in stock?",
         "What material is {sku} made of?", "I'd like to order {sku}, how many come in a pack?",
         "Can you tell me the size of {sku}?"]
for p, t in zip(r.sample(CAT, len(SKU_T)), SKU_T):
    add("sku_exact", t.format(sku=p["sku"]), [("sku", "eq", p["sku"])], behavior="answer")

# 2) Variantes de un SKU (4): traer toda la familia (near-duplicates a propósito)
r = rng("sku_variants")
fam = {}
for p in CAT:
    fam.setdefault(p["family_id"], []).append(p)
for p in r.sample([x for x in CAT if len(fam[x["family_id"]]) >= 3], 4):
    add("sku_variants", f"Does {p['sku']} come in other colors?", [("family_id", "eq", p["family_id"])],
        behavior="list_options")

# 3) Descriptivas (8): nombre de producto + tamaño + color, en una frase natural
r = rng("descriptive")
DESC_T = ["Do you sell {c} {cat} in {v} {u}?", "I'm looking for {c} {cat}, {v} {u}. What options do you have?"]
picked = 0
for p in r.sample(CAT, len(CAT)):
    f = SIZE_FIELD[p["category"]]
    filt = [("category", "eq", p["category"]), (f, "eq", p[f]), ("color", "eq", p["color"])]
    n = len(apply(filt))
    if 1 <= n <= 4 and picked < 8:
        q = r.choice(DESC_T).format(c=p["color"], cat=SHORT[p["category"]], v=human(p[f]), u=UNIT[f])
        if add("descriptive", q, filt, behavior=options_or_answer(n)) is not None:
            picked += 1

# 4) Caso de uso (8): el cliente describe para qué lo quiere y una medida, sin nombrar el producto
r = rng("use_case")
for category, template in USE_CASE.items():
    f = SIZE_FIELD[category]
    sizes = sorted({p[f] for p in CAT if p["category"] == category})
    v = r.choice(sizes)
    filt = [("category", "eq", category), (f, "eq", v)]
    add("use_case", template.format(v=human(v), u=UNIT[f]), filt, behavior="list_options", relevance="set")

# 5) Intención sin medida (4): vale cualquier producto de la categoría; lo correcto es preguntar la medida
INTENT = [
    ("What do I use to keep cables off the floor at an event so nobody trips?", "Cord Covers"),
    ("Cables are going everywhere through a hole in my desk, what do you sell for that?", "Grommets"),
    ("How do I keep the wiring organized inside a control cabinet?", "Wire Duct"),
    ("What do I use to seal a wire splice so water doesn't get in?", "Heat Shrink Tubing"),
]
for q, category in INTENT:
    add("intent", q, behavior="clarify", relevance="category", expected=[], expected_category=category,
        note="sin medida: el sistema debe proponer la categoría correcta y preguntar el tamaño")

# 6) Filtros de specs (8): material / temperatura / stock que excluyen near-duplicates
r = rng("spec_filter")
picked = 0
for p in r.sample(CAT, len(CAT)):
    f = SIZE_FIELD[p["category"]]
    size = (f, "eq", p[f])
    kind = r.choice(["material", "temp", "stock"])
    if kind == "material":
        filt = [("category", "eq", p["category"]), size, ("material", "eq", p["material"])]
        q = f"Do you have {SHORT[p['category']]} made of {p['material']}, {human(p[f])} {UNIT[f]}?"
    elif kind == "temp":
        filt = [("category", "eq", p["category"]), size, ("color", "eq", p["color"]),
                ("temp_max_c", "gte", p["temp_max_c"])]
        q = (f"I need {p['color']} {SHORT[p['category']]}, {human(p[f])} {UNIT[f]}, "
             f"rated to at least {p['temp_max_c']}°C.")
    else:
        filt = [("category", "eq", p["category"]), size, ("color", "eq", p["color"]), ("in_stock", "eq", True)]
        q = f"Which {p['color']} {SHORT[p['category']]} {human(p[f])} {UNIT[f]} do you have in stock right now?"
    n = len(apply(filt))
    # el filtro de spec tiene que excluir algo que sin él saldría; si no, la pregunta es trivial
    discriminates = n < len(apply(filt[:-1]))
    if 1 <= n <= 5 and discriminates and picked < 8:
        if add("spec_filter", q, filt, behavior=options_or_answer(n)) is not None:
            picked += 1

# 7) Comparaciones entre near-duplicates (4)
r = rng("comparison")
for family in r.sample([v for v in fam.values() if len(v) >= 2], 4):
    a, b = family[0], family[1]
    add("comparison", f"What's the difference between {a['sku']} and {b['sku']}?",
        behavior="answer", expected=[a["sku"], b["sku"]])

# 8) Erratas (4): frases completas mal escritas, como en un chat real
r = rng("typo")
t = r.choice([x for x in CAT if x["category"] == "Cable Ties" and x["color"] == "black"])
filt = [("category", "eq", "Cable Ties"), ("length_in", "eq", t["length_in"]), ("color", "eq", "black")]
add("typo", f"do u have blak zip tys {human(t['length_in'])} inch?", filt, behavior=options_or_answer(len(apply(filt))))
t = r.choice(CAT)
add("typo", f"Is {t['sku'].replace('-', '')} avalable?", [("sku", "eq", t["sku"])], behavior="answer",
    note="SKU sin guion")
t = r.choice([x for x in CAT if x["category"] == "Heat Shrink Tubing"])
filt = [("category", "eq", "Heat Shrink Tubing"), ("diameter_in", "eq", t["diameter_in"]), ("color", "eq", t["color"])]
add("typo", f"need heatshrink {human(t['diameter_in'])} {t['color']} pls", filt, behavior=options_or_answer(len(apply(filt))))
t = r.choice([x for x in CAT if x["category"] == "Hook & Loop Straps"])
filt = [("category", "eq", "Hook & Loop Straps"), ("length_in", "eq", t["length_in"]), ("color", "eq", t["color"])]
add("typo", f"velcro straps {t['length_in']}in {t['color']}, do you carry them?", filt,
    behavior=options_or_answer(len(apply(filt))))

# 9) Fuera de catálogo (8): 4 lejanos + 4 "casi existen". Lo correcto es decir que no se tiene.
for q in ["Do you sell HDMI 2.1 cables, 6 ft?", "I need a fiber optic patch cord, LC to SC.",
          "Do you have stainless steel cable ties rated 300 lb?", "Looking for a 12 inch wide ladder cable tray."]:
    add("out_of_catalog", q, behavior="refuse", relevance="none", note="producto que no vendemos")
NEAR_MISS = [
    ("Do you have 2 inch heat shrink tubing?", [("category", "eq", "Heat Shrink Tubing"), ("diameter_in", "eq", 2.0)]),
    ("I need 48 inch zip ties for a fence.", [("category", "eq", "Cable Ties"), ("length_in", "eq", 48)]),
    ("Do you carry 3 inch split loom?", [("category", "eq", "Split Loom Tubing"), ("diameter_in", "eq", 3.0)]),
    ("Do you have purple braided sleeving, 1/2 inch?", [("category", "eq", "Braided Sleeving"), ("color", "eq", "purple")]),
]
for q, filt in NEAR_MISS:
    assert apply(filt) == [], f"near-miss que sí existe en el catálogo: {q}"
    add("out_of_catalog", q, behavior="refuse", relevance="none",
        note="casi existe (talla o color que no tenemos): no inventar, ofrecer la más cercana como alternativa")

out = ROOT / "evals" / "retrieval_v1.yaml"
out.write_text(yaml.safe_dump({"version": "v1", "catalog": "data/catalog.jsonl", "questions": questions},
                              sort_keys=False, allow_unicode=True, width=120), encoding="utf-8")
print(len(questions), dict(Counter(q["category"] for q in questions)))
print("behavior:", dict(Counter(q["expected_behavior"] for q in questions)))
