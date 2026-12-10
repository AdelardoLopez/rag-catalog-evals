"""Reconocimiento de códigos de producto, compartido por parser, retriever y generación.

Held-out v3 (PASS 0.20): los clientes escriben "SKU-1003", "sku 1003", "item #1003"; el sistema
solo aceptaba "CMX-1003", así que el código decidía "ese producto no existe" y el LLM lo afirmaba.
Regla: un prefijo de código conocido + exactamente 4 dígitos = CMX-dddd. Con 5 o más dígitos
(SKU21001, SKU-12345678910) no se trunca: es un código desconocido y hay que pedir aclaración.
"""
import re

PREFIX = r"(?:cmx|sku|item|part|ref|#)"
CODE_IN_TEXT = re.compile(rf"(?:\b{PREFIX}|#)\s*[-#:]?\s*(?<!\d)(\d{{4}})(?!\d)", re.IGNORECASE)
CODE_ALONE = re.compile(rf"\s*{PREFIX}?\s*[-#:]?\s*(?<!\d)(\d{{4}})(?!\d)", re.IGNORECASE)


def norm_code(s):
    m = CODE_ALONE.match(s or "")
    return f"CMX-{m[1]}" if m else (s or "").strip().upper()


def codes_in_text(text):
    out = []
    for d in CODE_IN_TEXT.findall(text or ""):
        c = f"CMX-{d}"
        if c not in out:
            out.append(c)
    return out


def compact(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())
