"""Graders deterministas de la respuesta generada (sin juez LLM).

- behavior: se compara por GRUPO: respond (answer | list_options), clarify, refuse. En g1 el
  45 % de los fallos eran answer<->list_options con un texto correcto: la frontera entre
  "un producto" y "varios" no cambia qué hace el sistema por el cliente, y el contenido ya lo
  miden sku_hit y sku_precision. La etiqueta fina se sigue registrando.
- language: la respuesta está en el idioma de la pregunta (g1 respondía en chino).
- grounded: todo SKU y número del texto aparece en los productos o en la pregunta. Se ignoran
  los números de lista ("1. ", "2) "), que en g1 daban falsos positivos.
- consistent: clarify pregunta; respond nombra un producto.
- Un rechazo con alternativa esperada (talla o color inexistente con productos cercanos) exige
  nombrar al menos uno de esos productos (sku_hit).
- attr_consistent (cuenta para pass desde que detectó R05, R09 y R34, respuestas falsas con PASS): en una frase que nombra UN solo SKU,
  cada número debe ser un atributo de ese producto (o su conversión). Detecta lo que grounded no
  ve: "CMX-1238 is rated up to 135°C" (aguanta 110; el 135 venía de la pregunta) o "10 ft split
  loom: CMX-1098" (mide 100 ft).
- grounded acepta conversiones de unidades de números permitidos (10 ft -> "unos 3 metros"):
  ayudan al cliente y no inventan datos.
"""
import re

from rag.generate import detect_lang
from rag.parser import numbers_in

SKU_RE = re.compile(r"\bCMX-?\d{4}\b", re.IGNORECASE)
CJK = re.compile(r"[぀-ヿ㐀-鿿]")
ENUM = re.compile(r"(?m)^\s*\d+[.)]\s")
GROUP = {"answer": "respond", "list_options": "respond", "clarify": "clarify", "refuse": "refuse"}


def _norm_sku(s):
    m = re.search(r"(\d{4})", s)
    return f"CMX-{m[1]}" if m else s.upper()


def ungrounded(answer, products, question):
    shown = {p["sku"] for p in products}
    bad_skus = sorted({_norm_sku(s) for s in SKU_RE.findall(answer)} - shown)
    allowed = set(numbers_in(question))
    for p in products:
        for v in p.values():
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                allowed.add(float(v))
            elif isinstance(v, str):
                allowed |= numbers_in(v)
    conv = {a * f for a in allowed for f in (0.3048, 3.28084, 2.54, 0.393701, 30.48, 0.0328084, 1)}

    def ok(n):
        return any(abs(n - a) <= max(0.011, 0.06 * abs(a)) if a not in allowed else abs(n - a) <= 0.011
                   for a in conv)
    text = ENUM.sub(" ", SKU_RE.sub(" ", answer))
    bad_nums = sorted(n for n in numbers_in(text) if not ok(n) and n not in (0, 1))
    return bad_skus, bad_nums


DIMENSIONS = {"length_in", "diameter_in", "length_ft", "width_in", "hole_diameter_in"}
LENGTH_FACTORS = (0.3048, 3.28084, 2.54, 0.393701, 30.48, 0.0328084, 12, 1 / 12, 25.4)


def _values(p):
    """Valores admitidos para un producto: sus atributos tal cual y, solo para medidas,
    conversiones de unidades. Convertir también precios o temperaturas lo hacía tan permisivo que
    135 °C cuadraba con 55 °C x 2.54."""
    vals = set()
    for k, v in p.items():
        if isinstance(v, bool) or k == "sku":
            continue
        if isinstance(v, (int, float)):
            vals.add(float(v))
            if k in DIMENSIONS:
                vals |= {v * f for f in LENGTH_FACTORS}
        elif isinstance(v, str):
            vals |= numbers_in(v)
    return vals


NEGATION = re.compile(r"\b(don't|do not|doesn't|not|no|never|isn't|aren't|nada|ningún|ninguna|sin)\b",
                      re.IGNORECASE)


def attribute_errors(answer, catalog):
    """[(sku, número)] de números atribuidos a un producto que no tiene ese valor.
    - Una frase sin SKU hereda el de la frase anterior si esa nombraba uno solo ("It is rated up
      to 135°C" tras "We have CMX-1238", R34).
    - Las frases con negación no se juzgan: "no tenemos CMX-1003 en 4 km" repite la medida pedida."""
    errors, last = [], None
    for sent in re.split(r"(?<=[.!?;])\s+|\n+", ENUM.sub(" ", answer)):
        codes = {_norm_sku(c) for c in SKU_RE.findall(sent)}
        if len(codes) > 1:
            last = None
            continue
        code = codes.pop() if codes else last
        last = code
        if not code or NEGATION.search(sent):
            continue
        p = catalog.get(code)
        if not p:
            continue
        vals = _values(p)
        for n in numbers_in(SKU_RE.sub(" ", sent)):
            if n in (0, 1):
                continue
            if not any(abs(n - v) <= max(0.011, 0.03 * abs(v)) for v in vals):
                errors.append((code, n))
    return errors


def language_ok(answer, question):
    return not CJK.search(answer) and detect_lang(answer) == detect_lang(question)


def grade(q, out, products, known_skus, catalog=None):
    exp_beh, beh = q["expected_behavior"], out.get("behavior")
    rec = [_norm_sku(s) for s in out.get("skus") or []]
    expected = set(q.get("expected_skus") or [])
    answer = out.get("answer") or ""
    bad_skus, bad_nums = ungrounded(answer, products, q["question"])

    g = {"behavior_ok": GROUP.get(beh) == GROUP.get(exp_beh), "behavior_exact": beh == exp_beh,
         "behavior": beh, "expected_behavior": exp_beh, "language_ok": language_ok(answer, q["question"]),
         "sku_hit": None, "sku_precision": None,
         "invented_skus": [s for s in rec if s not in known_skus] + bad_skus, "ungrounded_numbers": bad_nums}
    g["grounded"] = not g["invented_skus"] and not bad_nums
    # La frase determinista (prefijo) la escribe el código: se excluye y no se hereda su SKU.
    checked = answer[len(out.get("deterministic_prefix", "")):] if out.get("deterministic_prefix") else answer
    g["attribute_errors"] = attribute_errors(checked, catalog) if catalog else []
    g["attr_consistent"] = not g["attribute_errors"] if catalog else None
    if GROUP.get(exp_beh) in ("respond", "refuse") and expected:
        g["sku_hit"] = any(s in expected for s in rec) or any(s in expected for s in map(_norm_sku, SKU_RE.findall(answer)))
        g["sku_precision"] = (sum(s in expected for s in rec) / len(rec)) if rec else None
    if beh == "clarify":
        g["consistent"] = "?" in answer
    elif GROUP.get(beh) == "respond":
        g["consistent"] = bool(rec) or bool(SKU_RE.search(answer))
    else:
        g["consistent"] = True
    g["pass"] = (g["behavior_ok"] and g["grounded"] and g["consistent"] and g["language_ok"]
                 and g["sku_hit"] is not False and g["attr_consistent"] is not False)
    return g
