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


def language_ok(answer, question):
    return not CJK.search(answer) and detect_lang(answer) == detect_lang(question)


def grade(q, out, products, known_skus):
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
                 and g["sku_hit"] is not False)
    return g
