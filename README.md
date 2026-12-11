# rag-catalog-evals

A product-search assistant for a cable-management catalog, built **evals-first** with local models only (Ollama: `qwen2.5:7b` + `nomic-embed-text`). It answers customers in English or Spanish, and it knows when to **answer**, **list options**, **ask for a missing detail** or **say we don't carry it**.

The catalog is **synthetic** (538 products, 155 variant families of near-duplicate SKUs). There is no real company data.

## Results
| Stage | Development set | Independent held-out (frozen system) |
|---|---|---|
| Retrieval: hybrid + LLM parser | MRR 0.95 · P@5 1.00 | MRR **1.00** · P@5 **0.88** (regex router: 0.17 · 0.32) |
| Generation: end-to-end PASS | 0.98 | **0.20** → 1.00 after fixing the single root cause (not independent) |

Every held-out was written by a domain expert who never saw the prompts, and each one exposed a new failure class:
1. Customer vocabulary ("cable protector" vs "cord cover").
2. Units ("3 km" parsed as 3 m).
3. Product codes written as `SKU-1003`.

## Architecture
```mermaid
flowchart LR
    Q[Customer question<br/>EN / ES] --> P[LLM parser<br/>qwen2.5 · JSON schema]
    P --> S[Sanitizer<br/>drop invented SKUs and sizes]
    S --> F[Structured filters<br/>category · color · size + units · superlatives]
    F --> R[Hybrid retrieval<br/>BM25 + embeddings, RRF]
    S --> D{Decision in code<br/>code exists · size or color available}
    R --> G[LLM writes the reply<br/>top-5 products + signals]
    D --> G
    D --> X[Deterministic facts<br/>what a product code is]
    G --> A[Answer + behavior + SKUs]
    X --> A
```
**Principle: the LLM handles language; code handles every decision it can verify.** In the dev set, 23 of 54 behaviors are decided by code.

## What I learned (and how I measured it)
- **Lexical vs semantic depends on who writes the questions.** On templated questions BM25 beat embeddings (R@10 0.88 vs 0.50). On human-written ones the hybrid won (MRR 0.81 vs 0.71).
- **A perfect retrieval score can still ship a false answer.** "3 km" was parsed as 3 m and matched to a 10 ft product marked as an exact size.
- **No LLM judge.** A 7B judge reached only 75% TNR against human labels in my previous project. Here I use deterministic graders: behavior, language, groundedness, correct SKU, and **attribute consistency**. The last one caught answers that passed every other check ("CMX-1238 is rated 135°C"; the product is rated 110°C).
- **Report the honest number.** The frozen system scored 0.20 on held-out v3. Changes made after looking at a held-out are labeled as such.

## Run it
```bash
docker compose up --build          # needs local Ollama with the two models pulled
# http://localhost:8000/docs -> POST /ask {"question": "Do you have 2 inch heat shrink tubing?"}
```
Without Docker: `pip install -r requirements.txt && uvicorn api:app --port 8000`.

Evals: `python run_retrieval.py`, `python run_generation.py [--eval evals/generation_holdout_v3.yaml]`, `python -m pytest`.

## Known limitations
- Global claims ("the longest we offer is 10 ft") are faithful to a top-5 context but can be false for the whole catalog.
- The parser does not extract temperature constraints (R34).
- ~40 s per answer on a CPU laptop (≈20 s prefill + ≈20 s decode at 4.5 tok/s). A 3B model and prompt trimming are the next experiments.
- Held-out sets are small (10–20 questions): a score of 2/10 has a 95% interval of roughly 0.06–0.51.

---
# Engineering log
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

## Experiment 1 — BM25 vs embeddings vs hybrid (dev set v1, 54 questions)
| category | BM25 R@10 / P@5 | Embeddings | Hybrid (RRF) |
|---|---|---|---|
| sku_exact | **1.00** | 0.17 | 0.67 |
| sku_variants | **0.26** | 0.15 | 0.17 |
| descriptive | **1.00** | 0.75 | 0.81 |
| use_case (P@5 / MRR) | **0.60** / 0.69 | 0.40 / 0.66 | 0.57 / **0.90** |
| intent (P@5) | 0.75 | 0.75 | 0.75 |
| spec_filter | **0.94** | 0.69 | 0.91 |
| comparison | **1.00** | 0.25 | 0.88 |
| typo | 0.83 | 0.75 | **0.92** |
| **ALL R@10 / MRR** | **0.88 / 0.83** | 0.50 / 0.41 | 0.75 / 0.66 |

Findings:
- **Embeddings can't tell SKUs apart** (`CMX-1211` vs `CMX-1212` are almost the same vector), and with equal-weight RRF they **drag the hybrid below BM25 alone**. Hybrid only wins where semantics matter (use_case MRR 0.90).
- **No score threshold can reject out-of-catalog queries.** Embedding top-1 cosine is *higher* for out-of-catalog (0.722) than for in-catalog (0.696). With BM25, near misses (2" heat shrink: 9.3) score above real queries (lowest 6.1). Rejection has to happen in generation, by checking the requested attributes against the retrieved products.
- BM25 errors: fractions (`1/4 inch` vs `0.25 in`), compounds (`heatshrink`), and variant questions whose siblings share no words with the query.

## Experiment 2 — query router (`rag/query.py`)
A SKU in the query is looked up, not searched (plus its `family_id` when the customer asks for other colors). Sizes are normalized (`1-1/2 inch` → `1.5 in`). Everything else goes to the base retriever.

Full run (`python run_retrieval.py`, all six variants):

| method | R@5 | R@10 | MRR | P@5 | use_case P@5 |
|---|---|---|---|---|---|
| BM25 | 0.83 | 0.88 | 0.83 | 0.65 | 0.60 |
| Embeddings | 0.32 | 0.50 | 0.41 | 0.52 | 0.40 |
| Hybrid (RRF) | 0.68 | 0.77 | 0.66 | 0.63 | 0.57 |
| **BM25 + router** | **0.99** | **1.00** | **0.98** | **0.85** | **0.90** |
| Embeddings + router | 0.77 | 0.86 | 0.77 | 0.52 | 0.40 |
| Hybrid + router | 0.91 | 0.98 | 0.87 | 0.68 | 0.65 |

Decision: **BM25 + router** is the retriever for the generation stage. Embeddings add nothing here, not even on `intent` (R30, "water" vs the catalog's "moisture", fails in every variant).

Caveat on that decision: the catalog descriptions and the dev questions come from the same templates, which favours lexical search. The held-out set, written by hand, is the real test of whether embeddings are dispensable.

⚠️ The dev set is now **saturated** and the router was designed while looking at it. These numbers are optimistic until confirmed on a held-out set written independently.

## Held-out (20 questions written by hand, without seeing the dev set)
| | dev v1 (54) | held-out EN (20) | held-out ES (20) |
|---|---|---|---|
| BM25 + router MRR | 0.98 | **0.65** | 0.76 |
| BM25 + router P@5 | 0.85 | **0.42** | 0.58 |

The router overfit the dev set. What the held-out exposed:
- **Customer vocabulary**: people say *cable protector*, the catalog says *cord cover*. Lexical search misses it (black cable protectors: P@5 0.20).
- **Brittle regex**: "What color options does CMX-1210 come in?" doesn't match the variants pattern (`other colors`), so only the queried SKU comes back.
- **Superlatives** ("the smallest cable protector") need sorting, not search.
- **Units**: "1 meter" has to become 3 ft.
- **Language**: the catalog is in English. Spanish queries are realistic for a Florida retailer.

Embeddings on the held-out (EN): MRR bm25_r 0.71 / embed_r 0.75 / **hybrid_r 0.81**; P@5 0.42 / **0.69** / 0.60. On human-written questions the semantic retrievers win, the opposite of the templated dev set. Base retriever revised to **hybrid**.

Next: replace the regex router with an LLM query parser that emits structured filters (SKUs, category, size, color, superlative), evaluated on the same held-out.

## Experiment 3 — LLM query parser (prompt p1)
| | dev v1 (54) | held-out EN (20) | held-out ES (20) |
|---|---|---|---|
| hybrid + router: MRR / P@5 | 0.87 / 0.68 | 0.81 / 0.60 | 0.83 / 0.51 |
| hybrid + parser: MRR / P@5 | 0.81 / 1.00 | **0.94 / 0.91** | 0.69 / 0.56 |

- English held-out: big gain. Superlatives, units ("1 meter") and "color options" now resolve.
- Spanish: "protector de cable" was parsed as **Cable Ties** in 3 of 4 questions, and the wrong filter is worse than no filter.
- Bug: the prompt's SKU example (`CMX-1210`) was also in the held-out, and the model **copied it into a question with no SKU**. Fixed in p2: the example now uses a SKU outside the catalog, and a deterministic guard drops any SKU that does not appear in the question text.
- The dev set regresses on descriptive, spec_filter and typo (R@10 0.99 → 0.93). Under analysis.
- Latency: ~20 s per question with qwen2.5:7b on the author's laptop (CPU). Not viable for a live chat; a 3B model or an LLM call only when needed are the next experiments.

⚠️ Prompt p2 was changed after looking at held-out v1 errors, so held-out v1 is no longer independent for the parser.

### Retrieval: final numbers
The parser was **frozen at p2** (commit `7fa0794`) and measured on held-out v2: 10 new questions written by the domain expert without seeing the prompt.

| | hybrid + router | hybrid + parser (p2) |
|---|---|---|
| dev v1 (54): R@10 / MRR / P@5 | 0.99 / 0.87 / 0.68 | **1.00 / 0.95 / 1.00** |
| **held-out v2 (10, unseen): MRR / P@5** | 0.17 / 0.32 | **1.00 / 0.88** |

Only 6 of the 10 held-out questions have a retrieval metric. The other 4 (unknown SKUs, out of catalog) are judged by answer behavior in the generation stage.

**What the metrics missed.** "Dame un protector de cable de 3 kms" was parsed as 3 **m** and matched to a 10 ft cord cover marked as an exact size: the schema had no `km` unit. Retrieval scored perfectly, and the system would still have told a customer "yes, we have it". This is why the next stage evaluates answers, not documents.

Changes after measuring held-out v2 (prompt p3, reported separately): `km` unit, `longest` (roll length) vs `largest` (diameter), "WL" as wire-loom jargon, size tolerance 25% → 10%.

## Generation: final numbers
| Set | Role | PASS |
|---|---|---|
| dev v1 (54) | development | **0.98** (R34: the parser does not extract temperature constraints) |
| held-out v2 (10) | used for design after g1 | 0.80 (V09/V10: global claims, invented superlative) |
| **held-out v3 (10), system frozen at g3** | **independent** | **0.20** (one root cause: `SKU-1003` not recognized as a code) |
| held-out v3 after g4–g5 fixes | not independent | 1.00 |

PASS = right behavior group, right language, grounded, a correct SKU when one is expected, and every number attached to the right product. Latency on a CPU laptop with qwen2.5:7b: ~20 s prefill + ~20 s decode (≈95 tokens at 4.5 tok/s).

**Architecture lesson.** The LLM handles language; code handles every decision it can verify: SKU recognition, size and color availability, behavior when signals are clear, and the sentence stating what a product code is. 23 of 54 dev behaviors are decided by code.

## Generation (log)
`run_generation.py`: hybrid + parser → top-5 products plus deterministic signals (requested size exists? unknown product codes?) → qwen2.5:7b with JSON output `{behavior, skus, answer}`.

Deterministic graders (`rag/gen_graders.py`), no LLM judge (a 7B judge reached only 75% TNR in the previous project):

| Grader | Checks |
|---|---|
| behavior | declared behavior == expected (answer / list_options / clarify / refuse) |
| sku_hit / sku_precision | recommended SKUs vs expected SKUs |
| grounded | every SKU and number in the answer appears in the products shown or the question |
| consistent | clarify asks a question; answer and list_options name a product |

### Generation v1 → v2: error analysis (dev, 54 questions)
| Failure | Count | Root cause | Fix in g2 |
|---|---|---|---|
| answer ↔ list_options with correct text | 17 | Fuzzy label boundary that doesn't change what the customer gets | Grade by group (respond / clarify / refuse); SKU content is measured by sku_hit |
| Reply in **Chinese** or Portuguese to English questions | ~15 | "Reply in the customer's language" is not enough for qwen2.5 | Language detected in code and stated explicitly; new language grader |
| Correct text, wrong declared behavior ("we don't have 3 in, closest is 2 in" labeled list_options) | 6 | The LLM decides what the code already knows | **Code decides the behavior** when signals are clear (codes found or unknown, size or color missing); the LLM writes the text |
| Numbered lists flagged as invented numbers | ~10 | Grader bug | Ignore list enumerators |
| "CMX1119" marked as a non-existent code | 1 | SKU normalization bug in the signals | Shared `norm_sku` |
| Median 48 s per answer | — | Decode-bound: long answers on CPU | Max 80 words, 220 tokens; prefill/decode timing logged |

### Generation v2 → v3
| | g1 | g2 |
|---|---|---|
| dev (54) PASS | 0.39 | **0.94** |
| language ok | ~0.72 | **1.00** |
| grounded | 0.83 | **1.00** |
| held-out v2 (10) PASS | 0.30 | 0.50 |

Latency g2: prefill 20 s + decode 20 s (93 tokens at 4.4 tok/s on CPU). Now half the time is spent reading the prompt.

Remaining failures and g3 changes:
- Code forced `clarify` but the model listed products without asking (R27, R30) → the reply must end with the question.
- "Purple braided sleeving": the parser's color enum only listed catalog colors, so *purple* came back null and the missing-color signal was lost → color recovered from the question text in the sanitizer.
- A refusal said "would you like one of these alternatives?" without naming them → refusals because of size or color must name the closest codes, and the grader requires it.
- "10 ft (about 3 meters)" was flagged as an invented number → unit conversions of allowed numbers count as grounded.
- **Label coherence** (changed after seeing results, documented in `build_holdout_v2.py`): V03–V05 were labeled list_options in held-out v2, while the same case (size not available, offer the closest) is `refuse` in the dev set. Unified to refuse-with-alternative.

### Generation held-out v3 (system frozen at g3/p3)
10 new expert questions, most with product codes: **PASS 0.20**.

One root cause behind 8 of the 8 failures: customers write `SKU-1003`, while the system only recognized `CMX-1003`. The code decided "that product doesn't exist" and the LLM said so, which is false. Manual review also covered customers whose code contradicts their description (`SKU-1032 (barricade)` is a zip tie): the right answer says what the code really is, never that it doesn't exist.

Fix (g4, reported separately because v3 is no longer independent after it):
- Shared code recognition: `SKU-`, `item #`, `#` + exactly 4 digits → CMX-dddd. 5+ digits stays unknown, so the system asks for clarification.
- If a code exists but the customer asks for a color or size that the product and its variants don't have → refuse, offering that product.
- If the customer describes another product type → say what the code is, then offer what they described.

**g4 on held-out v3: PASS 0.70** (dev 0.98 and v2 0.80 unchanged, so no regressions). The 3 remaining failures: when the code and the description clash (`SKU-1022 (WL) 100ft`), the 7B model followed the description and said "we don't sell SKU-1022", even with an explicit "this code exists" signal.

**g5**: in that case the code writes the fact ("Product code CMX-1022 is: Nylon Cable Tie 14 in long - Gray ($23.78, in stock)"), and the LLM never sees the code. It only offers what the customer described.

**g5 on held-out v3: PASS 1.00** (dev 0.98, v2 0.80 unchanged). A manual fact-check against the catalog still found 2 false answers that every grader passed:
- "We don't have 50 ft split loom" (we do) and "10 ft split loom: CMX-1098" (it is 100 ft). Root cause, a retrieval bug: a size in **ft** on a category measured by **diameter** was applied to the diameter, so the 50 ft rolls never reached the context. Fixed: ft/m/km on those categories filters the roll length.
- Why the graders missed it: `grounded` only checks that a number exists *somewhere* (the question said "50 ft"). New **attr_consistent** grader (informational for now): in a sentence that names one SKU, every number must be an attribute of that product. It catches R34 ("CMX-1238 rated up to 135°C", the product is rated 110°C) and "the 10 ft option is CMX-1098".

Follow-up: the ft fix lived in the structured filter, which was skipped for questions with a product code, so W09/W10 kept their stale context (all answers came from the cache). Now the context is filled with the product the customer *describes* even when they also give a code. The attr grader also learned to follow the previous sentence ("It is rated up to 135°C") and to skip negations ("we don't have CMX-1003 in 4 km").

The attr grader then caught a **regression hidden by PASS 0.98**: for "I'd like to order CMX-1326, how many come in a pack?" the answer talked about "packs of 500 cable ties" (CMX-1326 is heat shrink, pack of 1). The parser had invented a category for a code-only question, and the g5 mismatch rule hid the code from the LLM. Fix: the mismatch rule only fires if the customer's text names a product type. With 3 true positives (R05, R09, R34) and its one false positive fixed, **attr_consistent now counts toward PASS**.

Known limitation: global claims ("the longest we offer is 10 ft", when 100 ft exists) are faithful to a top-5 context but false for the catalog. Neither grader can catch them; only a structured query over the whole catalog can.

Generation prompt `g1` was written after the "3 km" finding, so held-outs v1/v2 are not independent for it. A held-out v3 will give the final generation number.

## Run the demo API
Requires [Ollama](https://ollama.com) with `qwen2.5:7b` and `nomic-embed-text` pulled.
```bash
docker compose up --build
# open http://localhost:8000/docs  ->  POST /ask {"question": "Do you have 2 inch heat shrink tubing?"}
```
The response includes the answer, the behavior and who decided it (`code` or `llm`), the products shown to the model, the parsed filters and the timings. The first request builds the embedding index (~2 min on CPU); later requests reuse the cache in `results/`.

Fully containerized, no local Ollama (downloads ~5 GB of models): `OLLAMA_URL=http://ollama:11434 docker compose --profile ollama up --build`.

## Reproduce
```bash
pip install -r requirements.txt
python scripts/generate_catalog.py
python scripts/build_eval_set.py
python -m pytest -q
```
