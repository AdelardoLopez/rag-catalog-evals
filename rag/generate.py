"""Generación (v2): el código decide el comportamiento cuando puede; el LLM redacta.

Análisis de errores de g1 (dev 54: PASS 0.39) que motiva cada cambio:
- El modelo respondía en CHINO o portugués a preguntas en inglés: "reply in the customer's
  language" no basta con qwen2.5. Ahora el idioma se detecta en código y se ordena explícito.
- El comportamiento declarado no cuadraba con su propio texto: "no tenemos 3 inch, lo más
  cercano es 2 inch" (texto correcto) etiquetado como list_options. Cuando las señales del
  parser son claras (SKU inexistente, talla que no existe, SKUs encontrados), el comportamiento
  lo decide el código. El LLM solo elige donde hace falta entender la pregunta.
- Respuestas largas: mediana 48 s por respuesta en CPU, dominada por el decode (TPOT).
  Ahora: máximo 80 palabras y tope de tokens.
- Bug: "CMX1119" (sin guion) se marcaba como código inexistente en las señales.
"""
import hashlib
import json
import re
import urllib.request
from pathlib import Path

BEHAVIORS = ["answer", "list_options", "clarify", "refuse"]
SCHEMA = {
    "type": "object",
    "properties": {
        "behavior": {"type": "string", "enum": BEHAVIORS},
        "skus": {"type": "array", "items": {"type": "string"}},
        "answer": {"type": "string"},
    },
    "required": ["behavior", "skus", "answer"],
}

# g3: clarify debe terminar en pregunta (R27/R30 listaban sin preguntar); un rechazo por talla o
#     color debe nombrar los códigos más cercanos (V03-V05 decían "¿le interesan estas alternativas?"
#     sin decir cuáles).
GEN_PROMPT_VERSION = "g5"
# g4: códigos SKU-/item/#, conflictos código-descripción (held-out v3).
# g5: si el código y la descripción del cliente chocan, el LLM seguía la descripción y negaba que
#     el código existiera (W08-W10). Ahora el código redacta el hecho y el LLM no ve el código.
MAX_TOKENS = 220

SPANISH_HINTS = re.compile(
    r"[ñáéíóú¿¡]|\b(que|qué|cual|cuál|tienes|teneis|tenéis|necesito|quisiera|puedo|para|de la|del|"
    r"los|las|una|algun|algún|cuanto|cuánto|como|cómo|dame|hago|producto|cables de)\b", re.IGNORECASE)


def detect_lang(text):
    return "Spanish" if len(SPANISH_HINTS.findall(text)) >= 2 else "English"


from rag.skus import norm_code as norm_sku
from rag.structured import SIZE_FIELD, SIZE_TOLERANCE, TO_INCH, to_field_unit


def _catalog(known):
    return known if isinstance(known, dict) else {}


# Palabras con las que un cliente nombra un tipo de producto. La regla de "describe otro producto"
# solo salta si la pregunta (sin el código) contiene alguna: en R05/R09 el parser se inventó
# "Cable Ties" para preguntas que solo traían un código y la respuesta habló de otro producto.
TYPE_WORDS = re.compile(
    r"\b(zip\s*ties?|cable\s*ties?|tie\s*wraps?|bridas?|wl|wire\s*loom|loom|split|corrugated|sleev\w*|"
    r"funda|heat\s*shrink|heatshrink|termo\w*|cord\s*covers?|raceways?|protector\w*|cubrecables|canaleta|"
    r"duct\w*|grommets?|velcro|hook\s*(and|&)\s*loop|straps?|barricad\w*|tubing|tubo)\b", re.IGNORECASE)


def describes_a_type(question):
    from rag.skus import CODE_IN_TEXT
    return bool(TYPE_WORDS.search(CODE_IN_TEXT.sub(" ", question or "")))


def code_conflicts(parsed, found, catalog):
    """Diferencias entre lo que pide el cliente y el producto del código que da (held-out v3):
    color o talla que ese producto no tiene (ni sus variantes), o una descripción de otro tipo."""
    out = {"color": None, "size": None, "type": None}
    for c in found:
        p = catalog.get(c)
        if not p:
            continue
        family = [x for x in catalog.values() if x["family_id"] == p["family_id"]]
        color = (parsed.get("color") or "").lower()
        if color and all(x["color"] != color for x in family):
            out["color"] = f"{c} is {p['color']} (variants: {', '.join(sorted({x['color'] for x in family}))}); not available in {color}"
        size, unit = parsed.get("size_value"), parsed.get("size_unit")
        field = SIZE_FIELD.get(p["category"])
        if size is not None and unit in TO_INCH and field in p:
            asked = to_field_unit(size, unit, field)
            if abs(p[field] - asked) / max(asked, 1e-9) > SIZE_TOLERANCE:
                out["size"] = f"{c} is {p[field]:g} {field.split('_')[-1]}; the customer asked for {size:g} {unit}"
        cat = parsed.get("category")
        if cat and cat != p["category"] and parsed.get("_describes_type", True):
            out["type"] = (f"the customer described a {cat}, but {c} is a {p['name']}. Say what {c} actually is, "
                           f"then offer {cat} options if listed")
    return out


def decide_behavior(parse, known_skus):
    """(comportamiento, motivo) cuando las señales deterministas bastan; (None, None) si no."""
    if not parse:
        return None, None
    parsed, info = parse.get("parsed", {}) or {}, parse.get("info", {}) or {}
    codes = [norm_sku(s) for s in parsed.get("skus") or []]
    found = [c for c in codes if c in known_skus]
    if found:
        conf = code_conflicts(parsed, found, _catalog(known_skus))
        if conf["type"]:
            # La descripción es de otro tipo de producto: talla y color describen ESE producto, no el
            # del código. Se responde qué es el código y se ofrece lo descrito (W08-W10).
            return "answer", "the code exists but the customer described another product type"
        if conf["color"]:
            return "refuse", conf["color"]
        if conf["size"]:
            return "refuse", conf["size"]
        return ("list_options" if parsed.get("wants_variants") else "answer"), "product codes found in the catalog"
    if codes:
        return "clarify", f"product code(s) {', '.join(codes)} do not exist in the catalog"
    if info.get("size_exact") is False:
        return "refuse", "the requested size does not exist; the products listed are the closest size"
    if info.get("color_missing"):
        return "refuse", f"we do not carry that product in {info['color_missing']}"
    if parsed.get("category") and parsed.get("size_value") is None and not parsed.get("superlative") \
            and not parsed.get("color") and not parsed.get("material"):
        return "clarify", "the product type is clear but the size is missing"
    return None, None


PROMPT = """You are the product assistant of a cable-management store. Use ONLY the products listed.
Reply in {lang}. Maximum 80 words. Plain text, no headings.

{decision}

Behaviors:
- answer: one product, or the specific codes they asked about. Give the requested facts.
- list_options: several products fit. List up to 5 with what differs between them.
- clarify: ask ONE short question to get what is missing (code, size or product type). You may name
  the product type, but the reply MUST end with that question.
- refuse: we don't sell it or that size/color/spec does not exist. Say so first. If products are
  listed, then offer the closest ones as alternatives and NAME their codes (CMX-....).

Rules:
- Never invent products, codes, prices, sizes or stock. Every number must come from the list or the
  customer's question. We only know in stock yes/no, not quantities.
- "skus": the codes you mention as recommendations (may be empty for clarify/refuse).

Signals from the search system (trust them):
{signals}

Products found:
{products}

Customer: {question}"""

FIELDS = ["sku", "name", "category", "material", "color", "length_in", "diameter_in", "length_ft",
          "width_in", "hole_diameter_in", "pack_qty", "temp_min_c", "temp_max_c", "price_usd", "in_stock"]


def format_products(products):
    return "\n".join("- " + ", ".join(f"{f}={p[f]}" for f in FIELDS if f in p) for p in products) \
        or "(no products found)"


def format_signals(parse, known_skus):
    if not parse:
        return "- none"
    parsed, info = parse.get("parsed", {}) or {}, parse.get("info", {}) or {}
    out = []
    codes = [norm_sku(s) for s in parsed.get("skus") or []]
    unknown = [c for c in codes if c not in known_skus]
    if unknown:
        out.append(f"- Product code(s) NOT in our catalog: {', '.join(unknown)}")
    found = [c for c in codes if c in known_skus]
    if found:
        out.append(f"- Product code(s) found in our catalog: {', '.join(found)}. They exist: never say otherwise.")
        conf = code_conflicts(parsed, found, _catalog(known_skus))
        if conf["type"]:
            out.append(f"- Mismatch: {conf['type']}.")
    if found and parsed.get("wants_variants"):
        out.append(f"- The products listed include all color/size variants of {', '.join(found)}.")
    if parsed.get("size_value") is not None:
        out.append(f"- Customer asked for size {parsed['size_value']} {parsed.get('size_unit') or ''}".rstrip())
    if info.get("size_exact") is False:
        out.append("- That exact size does NOT exist. The products listed are the closest available size.")
    elif info.get("size_exact") is True:
        out.append("- The requested size exists.")
    if info.get("color_missing"):
        out.append(f"- We do NOT carry this product in {info['color_missing']}.")
    if info.get("filters"):
        out.append(f"- Filters applied: {'; '.join(info['filters'])}")
    if not parsed.get("category") and not codes:
        out.append("- No product type of our catalog was recognized in the question.")
    return "\n".join(out) or "- none"


def code_fact(code, p, lang):
    """Frase determinista con lo que ES un código: la escribe el código, no el LLM."""
    stock = ("en stock" if p["in_stock"] else "sin stock") if lang == "Spanish" else \
            ("in stock" if p["in_stock"] else "out of stock")
    if lang == "Spanish":
        return f"El código {code} corresponde a: {p['name']} (${p['price_usd']}, {stock})."
    return f"Product code {code} is: {p['name']} (${p['price_usd']}, {stock})."


def build_prompt(question, products, parse, known_skus):
    """Devuelve (prompt, comportamiento_forzado, prefijo_determinista)."""
    from rag.skus import CODE_IN_TEXT
    if parse:
        parse = {**parse, "parsed": {**(parse.get("parsed") or {}), "_describes_type": describes_a_type(question)}}
    beh, why = decide_behavior(parse, known_skus)
    lang = detect_lang(question)
    prefix = ""
    parsed = (parse or {}).get("parsed", {}) or {}
    catalog = _catalog(known_skus)
    found = [c for c in (norm_sku(x) for x in parsed.get("skus") or []) if c in known_skus]
    conf = code_conflicts(parsed, found, catalog) if found and catalog else {"type": None}
    if conf["type"]:
        # El LLM no ve el código: solo ofrece lo que el cliente describió. El hecho sobre el código
        # se antepone de forma determinista.
        prefix = " ".join(code_fact(c, catalog[c], lang) for c in found)
        question = CODE_IN_TEXT.sub("", question).replace("()", "").strip()
        products = [p for p in products if p["sku"] not in found]
        parse = {"parsed": {**parsed, "skus": []}, "info": (parse or {}).get("info", {})}
        decision = (f"The customer is looking for {parsed.get('category')}. Offer the matching options from the "
                    f"list (list_options). Do not mention any product code they wrote; that is handled separately.")
        beh = "list_options"
    else:
        decision = (f"The system already decided your behavior: {beh} (because {why}). Write the reply for that behavior."
                    if beh else "Choose the behavior yourself.")
    prompt = (PROMPT.replace("{lang}", lang).replace("{decision}", decision)
              .replace("{signals}", format_signals(parse, known_skus))
              .replace("{products}", format_products(products)).replace("{question}", question))
    return prompt, (("answer" if prefix else beh)), prefix


class OllamaGenerator:
    def __init__(self, model="qwen2.5:7b", url="http://127.0.0.1:11434", cache_dir="results/.gen_cache"):
        self.model, self.url = model, url.rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _call(self, prompt):
        body = json.dumps({"model": self.model, "stream": False, "format": SCHEMA,
                           "options": {"temperature": 0, "num_predict": MAX_TOKENS}, "keep_alive": "10m",
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(f"{self.url}/api/chat", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            resp = json.loads(r.read())
        out = json.loads(resp["message"]["content"])
        # Métricas de Ollama (ns): prefill = prompt_eval, decode = eval
        out["_timing"] = {k: resp.get(k) for k in ("prompt_eval_count", "prompt_eval_duration",
                                                   "eval_count", "eval_duration", "load_duration")}
        return out

    def generate(self, prompt, forced_behavior=None):
        # La clave es el prompt exacto (no la versión): si un cambio no altera el prompt de una
        # pregunta, su respuesta cacheada sigue siendo válida y no se paga otra vez la latencia.
        key = hashlib.sha256(f"{self.model}|{MAX_TOKENS}|{prompt}".encode()).hexdigest()[:16]
        cache = self.cache_dir / f"{key}.json"
        if cache.exists():
            out = json.loads(cache.read_text(encoding="utf-8"))
        else:
            out = self._call(prompt)
            cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        out["llm_behavior"] = out.get("behavior")
        if forced_behavior:
            out["behavior"] = forced_behavior
        return out


def apply_prefix(out, prefix, codes):
    """Antepone el hecho determinista y registra el código como SKU mencionado."""
    if not prefix:
        return out
    out = dict(out)
    out["answer"] = f"{prefix} {out.get('answer', '')}".strip()
    out["skus"] = list(dict.fromkeys(list(codes) + list(out.get("skus") or [])))
    out["deterministic_prefix"] = prefix
    return out
