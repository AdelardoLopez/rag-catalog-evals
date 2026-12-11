"""API de demo.  uvicorn api:app --port 8000   ·   POST /ask {"question": "..."}"""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from rag.pipeline import Pipeline

app = FastAPI(title="rag-catalog-evals", description="Evals-first RAG over a synthetic cable-management catalog")
_pipeline = None


def pipeline():
    global _pipeline
    if _pipeline is None:  # perezoso: el índice de embeddings tarda ~2 min la primera vez (luego, caché)
        _pipeline = Pipeline()
    return _pipeline


class Question(BaseModel):
    question: str = Field(..., min_length=2, max_length=500, examples=["Do you have 2 inch heat shrink tubing?"])


@app.get("/health")
def health():
    return {"status": "ok", "loaded": _pipeline is not None}


@app.post("/ask")
def ask(q: Question):
    return pipeline().ask(q.question)
