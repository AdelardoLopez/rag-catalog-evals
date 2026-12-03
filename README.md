# rag-catalog-evals

RAG over a **synthetic** cable-management product catalog (538 products, 155 variant families, 8 categories), built evals-first.

No real company data: SKUs (`CMX-xxxx`), names, prices and specs are generated from templates with a fixed seed (`scripts/generate_catalog.py`).

## Status
- [x] Synthetic catalog with deliberate near-duplicates (same product in several colors / materials, consecutive SKUs)
- [x] Retrieval eval set v1: 54 questions, 9 categories, expected SKUs computed from structured filters, reviewed by a domain expert (v0 kept for history)
- [ ] Baselines: BM25 vs embeddings (Ollama) vs hybrid (RRF) — recall@k, MRR, per category
- [ ] Generation + RAG triad (context relevance, groundedness, answer relevance)
- [ ] Docker

## Eval set design (`evals/retrieval_v1.yaml`)
Each question carries the **expected behavior** of the final system and the **relevance mode** that decides its metric.

| Category | n | What it stresses | Expected behavior |
|---|---|---|---|
| sku_exact | 6 | Exact identifiers: lexical search should win, embeddings confuse neighbouring SKUs | answer |
| sku_variants | 4 | Retrieve the whole variant family of a SKU | list_options |
| descriptive | 8 | Product name + size + color in a natural sentence | answer / list_options |
| use_case | 8 | Customer describes the use and a size, never names the product | list_options |
| intent | 4 | Problem only, no size: right category + ask for the missing size | clarify |
| spec_filter | 8 | Material / temperature / stock constraints that exclude near-duplicates | answer / list_options |
| comparison | 4 | Two sibling SKUs that differ in one attribute | answer |
| typo | 4 | Misspelled chat messages and SKUs without the hyphen | answer / list_options |
| out_of_catalog | 8 | 4 unrelated products + 4 near misses (a size or color we don't carry) | refuse |

| Relevance | Metric |
|---|---|
| `sku` | recall@k, MRR |
| `set` (many valid SKUs) | precision@5 |
| `category` | category precision@5 |
| `none` | the answer must say the product is not carried |

Expected answers are never typed by hand: each question stores the filter that defines it and `scripts/build_eval_set.py` applies it to the catalog.

### v0 → v1 (domain review)
v0 was generated from templates. A review with someone who handles real customer questions for a cable-management retailer found:
- Bare SKUs and "max temperature of X" are not how customers write: removed.
- Size + color queries are usually ambiguous (several materials match): the system should **list options or ask**, not pick one. This added `expected_behavior`.
- Synonym-only queries lacked context: rewritten as use cases ("protect the wiring in my car").
- Out-of-catalog doubled, adding near misses (2" heat shrink when the largest is 1"), where RAG systems tend to invent products.

## Reproduce
```bash
pip install -r requirements.txt
python scripts/generate_catalog.py
python scripts/build_eval_set.py
python -m pytest -q
```
