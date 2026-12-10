"""Graders deterministas de la respuesta generada (sin juez LLM).

- behavior: el comportamiento declarado coincide con el esperado.
- sku_hit: para answer/list_options con SKUs esperados, al menos uno recomendado es correcto.
- sku_precision: fracción de SKUs recomendados que son correctos (los inventados cuentan en contra).
- grounded: todo SKU y todo número del texto aparece en los productos mostrados o en la pregunta.
- consistent: el texto respeta el comportamiento declarado (clarify pregunta; answer/list_options
  nombra al menos un SKU; refuse no presenta un producto como si fuera lo pedido sin decir que no).
"""
import re

from rag.parser import numbers_in

SKU_RE = re.compile(r"\bCMX-?\d{4}\b", re.IGNORECASE)


def _norm_sku(s):
    m = re.search(r"(\d{4})", s)
    return f"CMX-{m[1]}" if m else s.upper()


def ungrounded(answer, products, question):
    """Devuelve (skus_inventados, números_inventados)."""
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
    text = SKU_RE.sub(" ", answer)
    bad_nums = sorted(n for n in numbers_in(text)
                      if not any(abs(n - a) <= 0.011 for a in allowed) and n not in (0, 1))
    return bad_skus, bad_nums


def grade(q, out, products, known_skus):
    exp_beh = q["expected_behavior"]
    beh = out.get("behavior")
    rec = [_norm_sku(s) for s in out.get("skus") or []]
    expected = set(q.get("expected_skus") or [])
    answer = out.get("answer") or ""
    bad_skus, bad_nums = ungrounded(answer, products, q["question"])

    g = {"behavior_ok": beh == exp_beh, "behavior": beh, "expected_behavior": exp_beh,
         "sku_hit": None, "sku_precision": None,
         "invented_skus": [s for s in rec if s not in known_skus] + bad_skus,
         "ungrounded_numbers": bad_nums}
    g["grounded"] = not g["invented_skus"] and not bad_nums

    if exp_beh in ("answer", "list_options") and expected:
        g["sku_hit"] = any(s in expected for s in rec)
        g["sku_precision"] = (sum(s in expected for s in rec) / len(rec)) if rec else 0.0

    if beh == "clarify":
        g["consistent"] = "?" in answer
    elif beh in ("answer", "list_options"):
        g["consistent"] = bool(rec) or bool(SKU_RE.search(answer))
    else:
        g["consistent"] = True
    g["pass"] = g["behavior_ok"] and g["grounded"] and g["consistent"] and g["sku_hit"] is not False
    return g
