"""Métricas de retrieval, elegidas por el campo `relevance` de cada pregunta."""


def recall_at_k(retrieved, relevant, k):
    return len(set(retrieved[:k]) & set(relevant)) / len(relevant)


def mrr(retrieved, relevant):
    for i, sku in enumerate(retrieved, start=1):
        if sku in relevant:
            return 1.0 / i
    return 0.0


def precision_at_k(retrieved, relevant, k):
    top = retrieved[:k]
    return sum(s in relevant for s in top) / len(top) if top else 0.0


def score_question(q, retrieved, sku_to_category):
    """Devuelve las métricas que aplican a esta pregunta (None = no aplica)."""
    rel = set(q["expected_skus"])
    m = {"recall@5": None, "recall@10": None, "mrr": None, "precision@5": None}
    if q["relevance"] == "sku":
        m.update({"recall@5": recall_at_k(retrieved, rel, 5), "recall@10": recall_at_k(retrieved, rel, 10),
                  "mrr": mrr(retrieved, rel)})
    elif q["relevance"] == "set":
        m.update({"precision@5": precision_at_k(retrieved, rel, 5), "mrr": mrr(retrieved, rel)})
    elif q["relevance"] == "category":
        cats = [sku_to_category[s] for s in retrieved]
        want = q["expected_category"]
        m["precision@5"] = precision_at_k(cats, set(want) if isinstance(want, list) else {want}, 5)
    return m
