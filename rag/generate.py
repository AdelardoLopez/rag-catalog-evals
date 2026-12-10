"""Generación (v1): el LLM responde al cliente usando SOLO los productos recuperados.

Decisiones:
- Salida estructurada {behavior, skus, answer}. El comportamiento declarado se compara con
  `expected_behavior` de forma determinista; los SKUs declarados se comparan con los esperados.
  Sin juez LLM: en el Proyecto 1 un juez de 7B dio TNR 75 %, no fiable.
- El contexto incluye señales deterministas del parser: si la talla pedida existe
  (`size_exact`), qué códigos no existen en el catálogo y qué filtros se aplicaron. El LLM
  decide el comportamiento, pero no tiene que adivinar lo que el código ya sabe (caso "3 km").
- Top-5 productos: en el retrieval, P@5 es la métrica que hemos optimizado.
"""
import hashlib
import json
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

GEN_PROMPT_VERSION = "g1"
PROMPT = """You are the product assistant of a cable-management store. Answer the customer using ONLY
the products listed below. Reply in the customer's language.

Choose exactly one behavior:
- answer: one product clearly matches (or they asked about specific product codes that exist). Give the facts.
- list_options: several products match. List the relevant ones (max 5) with their key differences.
- clarify: you cannot tell which product they need (missing size, unknown product code, no product
  type). Ask ONE short question. You may name the product type you think fits.
- refuse: we don't sell what they ask for, or the requested size/spec does not exist. Say so plainly.
  You may suggest the closest product, but never present it as what they asked for.

Rules:
- Never invent products, codes, prices, sizes or stock. Every number you write must come from the list
  or from the customer's question.
- We only know if an item is in stock (yes/no), not quantities.
- "skus": the product codes you recommend or describe in the answer (empty for clarify/refuse unless
  you suggest an alternative).

Signals from the search system (trust them):
{signals}

Products found:
{products}

Customer: {question}"""

FIELDS = ["sku", "name", "category", "material", "color", "length_in", "diameter_in", "length_ft",
          "width_in", "hole_diameter_in", "pack_qty", "temp_min_c", "temp_max_c", "price_usd", "in_stock"]


def format_products(products):
    lines = []
    for p in products:
        parts = [f"{f}={p[f]}" for f in FIELDS if f in p]
        lines.append("- " + ", ".join(parts))
    return "\n".join(lines) if lines else "(no products found)"


def format_signals(parse, known_skus):
    if not parse:
        return "- none"
    parsed, info = parse.get("parsed", {}), parse.get("info", {}) or {}
    out = []
    unknown = [s for s in parsed.get("skus") or [] if s.upper().replace(" ", "-") not in known_skus]
    if unknown:
        out.append(f"- Product code(s) NOT in our catalog: {', '.join(unknown)}")
    if parsed.get("size_value") is not None:
        out.append(f"- Customer asked for size {parsed['size_value']} {parsed.get('size_unit') or ''}".rstrip())
    if info.get("size_exact") is False:
        out.append("- That exact size does NOT exist. The products below are the closest available size.")
    elif info.get("size_exact") is True:
        out.append("- The requested size exists.")
    if info.get("filters"):
        out.append(f"- Filters applied: {'; '.join(info['filters'])}")
    if not parsed.get("category") and not parsed.get("skus"):
        out.append("- No product type of our catalog was recognized in the question.")
    return "\n".join(out) or "- none"


def build_prompt(question, products, parse, known_skus):
    return (PROMPT.replace("{signals}", format_signals(parse, known_skus))
            .replace("{products}", format_products(products)).replace("{question}", question))


class OllamaGenerator:
    def __init__(self, model="qwen2.5:7b", url="http://127.0.0.1:11434", cache_dir="results/.gen_cache"):
        self.model, self.url = model, url.rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _call(self, prompt):
        body = json.dumps({"model": self.model, "stream": False, "format": SCHEMA,
                           "options": {"temperature": 0}, "keep_alive": "10m",
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(f"{self.url}/api/chat", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(json.loads(r.read())["message"]["content"])

    def generate(self, prompt):
        key = hashlib.sha256(f"{self.model}|{GEN_PROMPT_VERSION}|{prompt}".encode()).hexdigest()[:16]
        cache = self.cache_dir / f"{key}.json"
        if cache.exists():
            return json.loads(cache.read_text(encoding="utf-8"))
        out = self._call(prompt)
        cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        return out
