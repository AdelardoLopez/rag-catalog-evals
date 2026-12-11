"""Genera un catálogo SINTÉTICO de productos de cable management.

Ningún SKU, nombre ni precio procede de una empresa real: todo se construye con
plantillas y una semilla fija, así que el catálogo es reproducible y publicable.

Decisiones de diseño (pensadas para que el retrieval sea difícil de verdad):
- Familias de variantes: el mismo producto en varios colores/tamaños con SKUs
  consecutivos (CMX-1042 vs CMX-1043) -> near-duplicates que confunden a los
  embeddings y obligan a usar filtros o BM25 sobre el SKU.
- Specs numéricas en texto y en columnas (diámetro, longitud, temperatura),
  para poder evaluar preguntas con filtros.
- Descripciones con sinónimos ("split loom" / "corrugated tubing") para que BM25
  puro falle donde la semántica acierta.
"""
import csv
import json
import random
from pathlib import Path

SEED = 42
OUT = Path(__file__).resolve().parent.parent / "data"

COLORS = ["black", "white", "red", "blue", "gray", "yellow", "green", "orange", "clear"]

# (categoria, prefijo nombre, sinónimos, material(es), tamaños, unidad, campos)
FAMILIES = [
    {
        "category": "Cable Ties",
        "names": ["Nylon Cable Tie", "Heavy-Duty Zip Tie", "UV-Resistant Cable Tie"],
        "synonyms": ["zip tie", "tie wrap", "cable strap"],
        "materials": ["nylon 6/6", "UV-stabilized nylon 6/6"],
        "sizes": [4, 6, 8, 11, 14, 24, 36],  # longitud en pulgadas
        "size_field": "length_in",
        "extra": lambda r: {"tensile_lb": r.choice([18, 40, 50, 75, 120, 175])},
        "pack": [100, 500, 1000],
        "temp": (-40, 85),
        "price": (3.5, 45),
    },
    {
        "category": "Split Loom Tubing",
        "names": ["Split Loom Tubing", "Corrugated Split Tubing"],
        "synonyms": ["split loom", "corrugated tubing", "wire loom", "slit conduit"],
        "materials": ["polyethylene", "polypropylene", "nylon"],
        "sizes": [0.25, 0.375, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0],  # diámetro pulgadas
        "size_field": "diameter_in",
        "extra": lambda r: {"length_ft": r.choice([10, 25, 50, 100])},
        "pack": [1],
        "temp": (-40, 105),
        "price": (4, 60),
    },
    {
        "category": "Braided Sleeving",
        "names": ["Expandable Braided Sleeving", "Self-Wrapping Braided Sleeve"],
        "synonyms": ["braided sleeve", "mesh sleeving", "expandable sleeve", "techflex-style sleeve"],
        "materials": ["PET", "fiberglass", "nylon monofilament"],
        "sizes": [0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
        "size_field": "diameter_in",
        "extra": lambda r: {"length_ft": r.choice([10, 25, 50, 100])},
        "pack": [1],
        "temp": (-70, 150),
        "price": (5, 80),
    },
    {
        "category": "Heat Shrink Tubing",
        "names": ["Heat Shrink Tubing 2:1", "Adhesive-Lined Heat Shrink 3:1", "Heat Shrink Tubing 4:1"],
        "synonyms": ["heat shrink", "shrink tube", "shrink sleeve"],
        "materials": ["polyolefin", "adhesive-lined polyolefin"],
        "sizes": [0.0625, 0.125, 0.1875, 0.25, 0.375, 0.5, 0.75, 1.0],
        "size_field": "diameter_in",
        "extra": lambda r: {"length_ft": r.choice([4, 25, 100])},
        "pack": [1, 10],
        "temp": (-55, 125),
        "price": (2.5, 70),
    },
    {
        "category": "Cord Covers",
        "names": ["Floor Cord Cover", "Wall Cord Raceway", "Adhesive Cord Channel"],
        "synonyms": ["cord protector", "cable raceway", "cord hider", "floor cable cover"],
        "materials": ["PVC", "rubber", "aluminum"],
        "sizes": [3, 5, 6, 10],  # longitud en pies
        "size_field": "length_ft",
        "extra": lambda r: {"channels": r.choice([1, 2, 3, 5])},
        "pack": [1, 4],
        "temp": (-20, 60),
        "price": (9, 140),
    },
    {
        "category": "Wire Duct",
        "names": ["Slotted Wire Duct", "Solid Wall Wire Duct"],
        "synonyms": ["panel duct", "wiring duct", "slotted raceway"],
        "materials": ["rigid PVC", "halogen-free PC/ABS"],
        "sizes": [1, 1.5, 2, 3, 4],  # ancho pulgadas
        "size_field": "width_in",
        "extra": lambda r: {"length_ft": 6.56},
        "pack": [1, 10],
        "temp": (-10, 60),
        "price": (8, 95),
    },
    {
        "category": "Grommets",
        "names": ["Desk Cable Grommet", "Rubber Panel Grommet", "Brush Grommet Plate"],
        "synonyms": ["desk grommet", "cable pass-through", "grommet hole cover"],
        "materials": ["ABS", "rubber", "zinc alloy", "nylon brush"],
        "sizes": [1.5, 2, 2.5, 3],  # diámetro de hueco
        "size_field": "hole_diameter_in",
        "extra": lambda r: {},
        "pack": [1, 2, 10],
        "temp": (-20, 70),
        "price": (2, 35),
    },
    {
        "category": "Hook & Loop Straps",
        "names": ["Hook and Loop Cable Strap", "Reusable Velcro-Style Tie", "Hook and Loop Roll"],
        "synonyms": ["velcro strap", "reusable tie", "hook-and-loop wrap"],
        "materials": ["nylon/polyester"],
        "sizes": [6, 8, 12, 18],  # longitud pulgadas
        "size_field": "length_in",
        "extra": lambda r: {"width_in": r.choice([0.5, 0.75, 1.0])},
        "pack": [10, 50, 100],
        "temp": (-30, 90),
        "price": (4, 30),
    },
]

TEMPLATES = [
    "{name} made of {material}. {use}. Also known as {syn}. Rated from {tmin}°C to {tmax}°C.",
    "{color_cap} {syn} in {material}, {size_txt}. {use}. Operating temperature {tmin}°C to {tmax}°C.",
    "Professional {syn} ({material}) sold in packs of {pack}. {use}. {size_txt}.",
]

USES = {
    "Cable Ties": ["Bundles cables in server racks and control panels", "Secures wiring harnesses in automotive projects", "Fastens cables outdoors to fences and poles"],
    "Split Loom Tubing": ["Protects automotive wiring from abrasion", "Organizes cables under desks and in RVs", "Slit design lets you add wires after installation"],
    "Braided Sleeving": ["Expands to slide over connectors", "Gives a clean look to PC builds and home theaters", "Protects hoses and harnesses from abrasion"],
    "Heat Shrink Tubing": ["Insulates solder joints and splices", "Seals connections against moisture", "Provides strain relief at terminals"],
    "Cord Covers": ["Prevents trip hazards in offices and events", "Hides TV and monitor cables along walls", "Protects cables crossing walkways"],
    "Wire Duct": ["Routes wiring inside electrical enclosures", "Keeps control panel wiring organized", "Removable fingers allow easy wire exits"],
    "Grommets": ["Finishes cable holes in desks and countertops", "Protects cables passing through sheet metal", "Brush insert blocks dust and airflow"],
    "Hook & Loop Straps": ["Reusable alternative to zip ties", "Bundles cables at workstations", "Cut-to-length for custom bundles"],
}


# La temperatura depende del material (no solo de la categoría), para que las
# preguntas con filtro de temperatura discriminen de verdad entre variantes.
MATERIAL_TEMP = {
    "nylon 6/6": (-40, 85), "UV-stabilized nylon 6/6": (-40, 105),
    "polyethylene": (-40, 85), "polypropylene": (-20, 95), "nylon": (-40, 125),
    "PET": (-70, 150), "fiberglass": (-50, 540), "nylon monofilament": (-70, 125),
    "polyolefin": (-55, 135), "adhesive-lined polyolefin": (-55, 110),
    "PVC": (-20, 60), "rubber": (-40, 90), "aluminum": (-40, 120),
    "rigid PVC": (-10, 60), "halogen-free PC/ABS": (-25, 85),
    "ABS": (-20, 70), "zinc alloy": (-40, 120), "nylon brush": (-30, 80),
    "nylon/polyester": (-30, 90),
}


def size_text(field, v):
    unit = {"length_in": "in long", "diameter_in": "in diameter", "length_ft": "ft long",
            "width_in": "in wide", "hole_diameter_in": "in hole"}[field]
    return f"{v:g} {unit}"


def main():
    r = random.Random(SEED)
    rows = []
    sku_num = 1000
    for fam in FAMILIES:
        for name in fam["names"]:
            # Cada nombre genera varias "familias de variantes": tamaño fijo x colores
            # Todos los tamaños; algunos además en un segundo material -> más near-duplicates
            combos = [(s, r.choice(fam["materials"])) for s in fam["sizes"]]
            combos += [(s, m) for s in fam["sizes"] for m in fam["materials"]
                       if len(fam["materials"]) > 1 and r.random() < 0.15 and (s, m) not in combos]
            for size, material in sorted(combos, key=lambda c: (c[0], c[1])):
                colors = r.sample(COLORS, k=r.randint(2, 5))
                base_price = round(r.uniform(*fam["price"]), 2)
                tmin, tmax = MATERIAL_TEMP.get(material, fam["temp"])
                extra = fam["extra"](r)
                pack = r.choice(fam["pack"])
                family_id = f"F{sku_num}"
                for color in colors:
                    sku = f"CMX-{sku_num}"
                    sku_num += 1
                    syn = r.choice(fam["synonyms"])
                    use = r.choice(USES[fam["category"]])
                    desc = r.choice(TEMPLATES).format(
                        name=name, material=material, use=use, syn=syn,
                        tmin=tmin, tmax=tmax, pack=pack, color_cap=color.capitalize(),
                        size_txt=size_text(fam["size_field"], size),
                    )
                    row = {
                        "sku": sku,
                        "family_id": family_id,
                        "name": f"{name} {size_text(fam['size_field'], size)} - {color.capitalize()}",
                        "category": fam["category"],
                        "material": material,
                        "color": color,
                        fam["size_field"]: size,
                        "pack_qty": pack,
                        "temp_min_c": tmin,
                        "temp_max_c": tmax,
                        "price_usd": round(base_price * (1.08 if color == "clear" else 1.0), 2),
                        "in_stock": r.random() > 0.12,
                        "description": desc,
                        **extra,
                    }
                    rows.append(row)
    OUT.mkdir(exist_ok=True)
    (OUT / "catalog.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")
    cols = sorted({k for x in rows for k in x}, key=lambda k: (k not in ("sku", "family_id", "name", "category"), k))
    with open(OUT / "catalog.csv", "w", newline="", encoding="utf-8-sig") as f:  # BOM: Excel lo abre bien
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} productos, {len({x['family_id'] for x in rows})} familias, "
          f"{len({x['category'] for x in rows})} categorías")


if __name__ == "__main__":
    main()
