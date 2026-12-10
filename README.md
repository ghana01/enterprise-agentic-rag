# Enterprise Retrieval Lab

Independent AI-assisted portfolio implementation of a retrieval service. Current scope is retrieval engineering, not a complete generative RAG system.

## Implemented
- FastAPI `/health` and `/query` endpoints
- BM25 and character n-gram TF-IDF rankings, combined using reciprocal rank fusion
- Evidence IDs and text, basic no-match abstention, request latency
- Recall@K and MRR metrics, six synthetic benchmark queries
- Six unit tests; initial CI run passed: https://github.com/ghana01/enterprise-agentic-rag/actions/runs/48493761156
- Docker packaging

## Run
```sh
pip install -r requirements.txt
uvicorn app:app --reload
python -m unittest -v
python benchmark.py
```
Open `/docs` to submit a question and document list.

## Limitations
TF-IDF is lexical, not neural semantic retrieval. No LLM generation, Qdrant, LangGraph, authentication, or public deployment yet. The synthetic benchmark is a smoke test, not evidence of production retrieval quality.
