"""Cómo se convierte un producto del catálogo en un documento indexable.

Decisión: un documento por SKU (no por familia). Así el retrieval puede distinguir
variantes; el precio es que los near-duplicates compiten entre sí en el ranking.
"""
import json
from pathlib import Path

SIZE_LABEL = {"length_in": "in long", "diameter_in": "in diameter", "length_ft": "ft long",
              "width_in": "in wide", "hole_diameter_in": "in hole"}


def load_catalog(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def to_text(p):
    sizes = " ".join(f"{p[f]:g} {lbl}" for f, lbl in SIZE_LABEL.items() if f in p)
    stock = "in stock" if p.get("in_stock") else "out of stock"
    return (f"{p['sku']} | {p['name']} | category: {p['category']} | material: {p['material']} | "
            f"color: {p['color']} | {sizes} | pack of {p['pack_qty']} | "
            f"temperature {p['temp_min_c']} to {p['temp_max_c']} C | {stock} | {p['description']}")
