"""Parser de consultas con LLM (v3): sustituye al router de regex.

El held-out mostró que el regex sobreajustaba ("color options" no casaba con "other colors"),
y que superlativos y unidades no se resuelven buscando. El LLM convierte la pregunta, en
cualquier idioma, en filtros estructurados; el catálogo se filtra con código determinista y
el retriever solo ordena lo que queda.

Decisiones:
- Salida con JSON schema (`format` de Ollama): sin JSON inválido que parsear a mano.
- El LLM NO decide medidas finales: devuelve valor + unidad, y la conversión y el
  emparejamiento con las tallas reales los hace el código (aritmética fiable, testeable).
- Si el LLM no está seguro de un campo, null. Un filtro equivocado vacía el resultado;
  un filtro ausente solo empeora el orden.
- Caché en disco por (modelo, prompt, pregunta): las evals se repiten sin pagar latencia.
"""
import hashlib
import re
import json
import urllib.request
from pathlib import Path

CATEGORIES = ["Cable Ties", "Split Loom Tubing", "Braided Sleeving", "Heat Shrink Tubing",
              "Cord Covers", "Wire Duct", "Grommets", "Hook & Loop Straps"]
COLORS = ["black", "white", "red", "blue", "gray", "yellow", "green", "orange", "clear"]

SCHEMA = {
    "type": "object",
    "properties": {
        "skus": {"type": "array", "items": {"type": "string"}},
        "wants_variants": {"type": "boolean"},
        "category": {"type": ["string", "null"], "enum": CATEGORIES + [None]},
        "color": {"type": ["string", "null"]},
        "material": {"type": ["string", "null"]},
        "size_value": {"type": ["number", "null"]},
        "size_unit": {"type": ["string", "null"], "enum": ["in", "ft", "cm", "mm", "m", "km", None]},
        "superlative": {"type": ["string", "null"], "enum": ["smallest", "largest", "longest", "cheapest", None]},
        "search_query": {"type": "string"},
    },
    "required": ["skus", "wants_variants", "category", "color", "material", "size_value",
                 "size_unit", "superlative", "search_query"],
}

# p2: ejemplo de SKU fuera del catálogo (el de p1 coincidía con uno del held-out y el modelo
#     lo copiaba en preguntas sin SKU), glosario de cliente en español y regla de "no vendemos".
# p3 (tras medir held-out v2): unidad km, superlativo "longest" distinto de "largest", jerga WL.
PROMPT_VERSION = "p3"
PROMPT = """You turn a customer question for a cable-management store into JSON filters.
The question may be in English or Spanish. The catalog is in English.

Catalog categories (use exactly one of these names, or null if unsure):
- Cable Ties: zip ties, tie wraps, bridas. Hold or bundle cables. NOT cable protectors.
- Split Loom Tubing: corrugated/slit tubing that protects wire harnesses (cars, RVs). Also "WL", "wire loom".
- Braided Sleeving: expandable mesh sleeve over cables/connectors (PC builds, hoses).
- Heat Shrink Tubing: tube that shrinks with heat to insulate/seal splices and solder joints.
- Cord Covers: floor cord covers, wall raceways, adhesive cord channels. "Cable protector",
  "protector de cable(s)", "cubrecables", "canaleta",
  "cable cover", "hide/cover cables" on floors, walls, desks or walkways.
- Wire Duct: slotted panel duct inside electrical enclosures / control cabinets.
- Grommets: desk grommets and panel grommets that finish a cable hole.
- Hook & Loop Straps: reusable velcro-style straps.

Fields:
- skus: only product codes literally written in the question (normalize "cmx 4321" -> "CMX-4321").
  If the question has no product code, skus is [].
- wants_variants: true if they ask for other colors/sizes/options of a given SKU.
- color: one of {colors} or null. Translate Spanish colors (negro -> black).
- material: only if explicitly named.
- size_value + size_unit: the size they ask for, as written (1/4 inch -> 0.25 "in";
  1 metro -> 1 "m"; 30 centimetros -> 30 "cm"; 3 km -> 3 "km"). null if no size.
- superlative: "smallest" / "largest" (size, diameter) / "longest" (length of the roll or piece) /
  "cheapest", only if they literally ask for it. "The best option" is not a superlative: null.
- search_query: a short English keyword query describing the product (no SKU, no size).

Do not guess. If a field is not stated or clearly implied, use null (or [] / false).
If they ask for something this store does not sell (cables, markers, paper, barricades...),
category is null. Ask for the price of a product is not "cheapest".

Question: {question}"""


NULLS = {"null", "none", "", "n/a"}
COLOR_WORDS = {"black": "black", "negro": "black", "negra": "black", "white": "white", "blanco": "white",
               "blanca": "white", "red": "red", "rojo": "red", "roja": "red", "blue": "blue", "azul": "blue",
               "gray": "gray", "grey": "gray", "gris": "gray", "yellow": "yellow", "amarillo": "yellow",
               "green": "green", "verde": "green", "orange": "orange", "naranja": "orange",
               "transparente": "clear", "purple": "purple", "morado": "purple", "violeta": "purple",
               "pink": "pink", "rosa": "pink", "brown": "brown", "marron": "brown", "marrón": "brown"}


def numbers_in(question):
    """Números que el cliente escribió: enteros, decimales, fracciones (1/4) y mixtos (1-1/2)."""
    q = question.replace(",", ".")
    nums = set()
    for a, b, c in re.findall(r"\b(\d+)-(\d+)/(\d+)\b", q):
        nums.add(int(a) + int(b) / int(c))
    for a, b in re.findall(r"\b(\d+)/(\d+)\b", q):
        nums.add(int(a) / int(b))
    for x in re.findall(r"\d+(?:\.\d+)?", q):
        nums.add(float(x))
    return nums


def sanitize(parsed, question):
    """Defensa determinista frente a fallos típicos del LLM:
    - "null" como texto en vez de null;
    - SKUs que no aparecen en la pregunta (alucinados): se descartan;
    - medidas que no corresponden a ningún número escrito ("14 inch" leído como 1.5): se descartan.
    Mejor sin filtro que con un filtro equivocado."""
    out = {}
    for k, v in parsed.items():
        out[k] = None if isinstance(v, str) and v.strip().lower() in NULLS else v
    # Un código vale si está escrito en la pregunta (se descartan los alucinados). Los reconocibles
    # se normalizan a CMX-dddd; los desconocidos (SKU21001) se conservan tal cual para avisar.
    from rag.skus import codes_in_text, compact, norm_code
    in_text = codes_in_text(question)
    q = compact(question)
    kept = []
    for s in out.get("skus") or []:
        if not isinstance(s, str):
            continue
        c = norm_code(s)
        if (c in in_text or (compact(s) and compact(s) in q)) and c not in kept:
            kept.append(c)
    out["skus"] = kept + [c for c in in_text if c not in kept]
    if not out.get("color"):
        # El enum del prompt solo lista colores del catálogo: un color que no vendemos volvía como null
        # y se perdía la señal "no lo tenemos en ese color". Se recupera del texto del cliente.
        for w in re.findall(r"[a-záéíóúñ]+", question.lower()):
            if w in COLOR_WORDS:
                out["color"] = COLOR_WORDS[w]
                break
    size = out.get("size_value")
    if isinstance(size, (int, float)) and not any(abs(size - n) < 1e-6 for n in numbers_in(question)):
        out["size_value"], out["size_unit"] = None, None
    return out


class OllamaParser:
    def __init__(self, model="qwen2.5:7b", url="http://127.0.0.1:11434", cache_dir="results/.parse_cache"):
        self.model, self.url = model, url.rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _call(self, question):
        prompt = PROMPT.replace("{colors}", ", ".join(COLORS)).replace("{question}", question)
        body = json.dumps({"model": self.model, "stream": False, "format": SCHEMA,
                           "options": {"temperature": 0}, "keep_alive": "10m",
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(f"{self.url}/api/chat", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(json.loads(r.read())["message"]["content"])

    def parse(self, question):
        key = hashlib.sha256(f"{self.model}|{PROMPT_VERSION}|{question}".encode()).hexdigest()[:16]
        cache = self.cache_dir / f"{key}.json"
        if cache.exists():
            raw = json.loads(cache.read_text(encoding="utf-8"))
        else:
            raw = self._call(question)
            cache.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        return sanitize(raw, question)  # la caché guarda la salida cruda: se puede reanalizar
