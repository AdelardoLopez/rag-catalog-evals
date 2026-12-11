"""Aplica la salida del parser al catálogo con código determinista."""
from rag.parser import CATEGORIES, COLORS

SIZE_FIELD = {"Cable Ties": "length_in", "Split Loom Tubing": "diameter_in", "Braided Sleeving": "diameter_in",
              "Heat Shrink Tubing": "diameter_in", "Cord Covers": "length_ft", "Wire Duct": "width_in",
              "Grommets": "hole_diameter_in", "Hook & Loop Straps": "length_in"}
TO_INCH = {"in": 1.0, "ft": 12.0, "cm": 1 / 2.54, "mm": 1 / 25.4, "m": 39.3701, "km": 39370.1}
SIZE_TOLERANCE = 0.10  # por encima, la talla pedida "no existe" (0.25 daba 10 ft como exacta para 13.1 ft)


def to_field_unit(value, unit, field):
    inches = value * TO_INCH[unit]
    return inches / 12.0 if field.endswith("_ft") else inches


def nearest_size(target, available):
    best = min(available, key=lambda s: abs(s - target))
    exact = abs(best - target) / max(target, 1e-9) <= SIZE_TOLERANCE
    return best, exact


def apply_parse(parsed, catalog):
    """Devuelve (skus_candidatos_ordenados | None, info). None = sin filtros útiles: buscar en todo."""
    info = {"size_exact": None, "filters": []}
    pool = catalog
    cat = parsed.get("category") if parsed.get("category") in CATEGORIES else None
    if cat:
        pool = [p for p in pool if p["category"] == cat]
        info["filters"].append(f"category={cat}")
    color = (parsed.get("color") or "").lower()
    if color:
        narrowed = [p for p in pool if p["color"] == color] if color in COLORS else []
        if narrowed:
            pool = narrowed
            info["filters"].append(f"color={color}")
        else:
            info["color_missing"] = color  # p. ej. "purple braided sleeving": ese color no existe
    if cat and parsed.get("size_value") and parsed.get("size_unit") in TO_INCH:
        field = SIZE_FIELD[cat]
        # "50 ft de split loom" es la longitud del rollo, no el diámetro (held-out v3, W09/W10): una
        # medida en ft/m/km sobre una categoría medida en diámetro o ancho se aplica a length_ft.
        if parsed["size_unit"] in ("ft", "m", "km") and field != "length_ft" and any("length_ft" in p for p in pool):
            field = "length_ft"
        target = to_field_unit(parsed["size_value"], parsed["size_unit"], field)
        sizes = sorted({p[field] for p in pool if field in p})
        if sizes:
            best, exact = nearest_size(target, sizes)
            pool = [p for p in pool if p.get(field) == best]
            info["size_exact"] = exact
            info["filters"].append(f"{field}={best:g} (asked {target:.3g}, exact={exact})")
    sup = parsed.get("superlative")
    if sup and pool:
        if sup == "cheapest":
            m = min(p["price_usd"] for p in pool)
            pool = [p for p in pool if p["price_usd"] == m]
        elif cat:
            field = SIZE_FIELD[cat]
            if sup == "longest" and any("length_ft" in p for p in pool):
                field = "length_ft"  # "el más largo" = longitud del rollo, no diámetro
            vals = [p[field] for p in pool if field in p]
            if vals:
                m = min(vals) if sup == "smallest" else max(vals)  # largest / longest -> máximo
                pool = [p for p in pool if p.get(field) == m]
        info["filters"].append(f"superlative={sup}")
    if not info["filters"]:
        return None, info
    return [p["sku"] for p in pool], info
