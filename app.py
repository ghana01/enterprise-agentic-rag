from fastapi import FastAPI
from pydantic import BaseModel, Field
from retrieval import bm25, fuse
from time import perf_counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="Enterprise Retrieval Lab")

class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    documents: list[str] = Field(min_length=1, max_length=100)
    k: int = Field(default=3, ge=1, le=20)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/query")
def query(request: Query):
    start = perf_counter()
    docs = request.documents
    lexical = [i for i,s in bm25(request.question, docs) if s > 0]
    try:
        matrix = TfidfVectorizer(analyzer="char", ngram_range=(2,4)).fit_transform(docs + [request.question])
        scores = cosine_similarity(matrix[-1], matrix[:-1])[0]
        semantic = sorted((i for i,s in enumerate(scores) if s > 0), key=lambda i: -scores[i])
    except ValueError:
        semantic = []
    ids = fuse([lexical, semantic])[:request.k]
    return {"evidence": [{"id": i, "text": docs[i]} for i in ids],
            "status": "evidence_found" if ids else "abstained",
            "latency_ms": round((perf_counter()-start)*1000, 3)}
