"""Comprensión de la consulta antes de buscar (v2).

Hallazgos del experimento 1 que motivan cada pieza:
- Los embeddings no distinguen SKUs (sku_exact R@5 0.17, comparison 0.00) y arrastran al
  híbrido. Un SKU no se "busca": se detecta con regex y se consulta directamente.
- "¿Viene en otros colores?" no comparte palabras con los hermanos de la familia: es una
  consulta estructurada por family_id.
- El cliente escribe "1/4 inch" y el catálogo "0.25 in": normalizamos medidas.
Son normalizaciones genéricas del dominio, no parches por pregunta. Se validarán en un
held-out que no se usa para diseñar.
"""
import re

SKU_RE = re.compile(r"\bcmx[-\s]?(\d{4})\b", re.IGNORECASE)
VARIANTS_RE = re.compile(r"\b(other|different|more)\s+(colou?rs?|sizes|options|variants)\b", re.IGNORECASE)
MIXED_FRACTION = re.compile(r"\b(\d+)-(\d+)/(\d+)\b")
FRACTION = re.compile(r"\b(\d+)/(\d+)\b")
UNIT_GLUED = re.compile(r"\b(\d+(?:\.\d+)?)(in|inch|inches|ft|feet)\b", re.IGNORECASE)
COMPOUNDS = {"heatshrink": "heat shrink", "zipties": "zip ties", "ziptie": "zip tie", "splitloom": "split loom"}


def _num(x):
    return f"{x:g}"


def normalize(q):
    q = MIXED_FRACTION.sub(lambda m: _num(int(m[1]) + int(m[2]) / int(m[3])), q)
    q = FRACTION.sub(lambda m: _num(int(m[1]) / int(m[2])), q)
    q = UNIT_GLUED.sub(lambda m: f"{m[1]} {m[2]}", q)
    q = re.sub(r"\b(inch|inches)\b", "in", q, flags=re.IGNORECASE)
    q = re.sub(r"\b(feet)\b", "ft", q, flags=re.IGNORECASE)
    for a, b in COMPOUNDS.items():
        q = re.sub(rf"\b{a}\b", b, q, flags=re.IGNORECASE)
    return q


def extract_skus(q, known):
    out = []
    for m in SKU_RE.finditer(q):
        sku = f"CMX-{m[1]}"
        if sku in known and sku not in out:
            out.append(sku)
    return out


def wants_variants(q):
    return bool(VARIANTS_RE.search(q))
