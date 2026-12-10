from retrieval import bm25, metrics
from time import perf_counter
import json

docs = ["SQLite persists checkpoints across restarts", "BM25 ranks documents by term frequency", "MCP connects tools to agent hosts", "FastAPI exposes HTTP endpoints", "RRF combines ranked lists", "Recall measures relevant documents retrieved"]
cases = [("checkpoint persistence",0),("term frequency",1),("MCP tools",2),("HTTP endpoints",3),("ranked lists",4),("relevant documents",5)]
start = perf_counter()
rankings = [[i for i,s in bm25(q,docs) if s>0] for q,_ in cases]
print(json.dumps({"cases":len(cases),"metrics_at_3":metrics(rankings,[{i} for _,i in cases],3),"elapsed_ms":(perf_counter()-start)*1000},indent=2))
