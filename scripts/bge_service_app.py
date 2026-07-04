"""BGE embedding + reranker HTTP serving service.

Runs on the model server (117.72.104.84). Loads BAAI/bge-large-zh-v1.5
(embedding, 1024-dim) and BAAI/bge-reranker-large (cross-encoder) from local
ModelScope-downloaded directories and exposes:

    POST /embed    {"inputs": "text" | ["t1","t2"]}  -> {"embeddings": [[...]]}
    POST /rerank   {"query": "..", "documents": ["t1","t2"], "top_n": 8}
                   -> {"scores": [{"index": 0, "score": 0.9}, ...]}
    GET  /health   -> {"status": "ok", ...}

Memory note: both models are ~1.3GB FP32 each. On a 3.8GB box they spill to
swap; set BGE_DTYPE=float16 to halve resident memory (slower CPU ops).
"""
from __future__ import annotations

import os
import time

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field

EMBED_MODEL_DIR = os.environ.get(
    "EMBED_MODEL_DIR", "/opt/bge-service/models/bge-large-zh-v1.5"
)
RERANK_MODEL_DIR = os.environ.get(
    "RERANK_MODEL_DIR", "/opt/bge-service/models/bge-reranker-large"
)
DEVICE = os.environ.get("BGE_DEVICE", "cpu")
DTYPE_NAME = os.environ.get("BGE_DTYPE", "float32").lower()
DTYPE = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}.get(
    DTYPE_NAME, torch.float32
)
# The reranker (CrossEncoder) uses LayerNorm, whose CPU kernel does not exist
# for float16. Force it to float32 regardless of BGE_DTYPE. The embedding
# model has no such op and can run in half precision to save memory.
RERANK_DTYPE = torch.float32

_t0 = time.monotonic()
print(f"[bge] loading embedding model from {EMBED_MODEL_DIR} (dtype={DTYPE_NAME})...", flush=True)
from sentence_transformers import SentenceTransformer, CrossEncoder  # noqa: E402

try:
    embed_model = SentenceTransformer(
        EMBED_MODEL_DIR, device=DEVICE, model_kwargs={"torch_dtype": DTYPE}
    )
except Exception as e:  # pragma: no cover - fallback path
    print(f"[bge] dtype load failed ({e}); retrying default", flush=True)
    embed_model = SentenceTransformer(EMBED_MODEL_DIR, device=DEVICE)

print(f"[bge] loading reranker model from {RERANK_MODEL_DIR} (dtype=float32)...", flush=True)
try:
    rerank_model = CrossEncoder(
        RERANK_MODEL_DIR, device=DEVICE, max_length=512,
        automodel_args={"torch_dtype": RERANK_DTYPE},
    )
except Exception as e:  # pragma: no cover - fallback path
    print(f"[bge] dtype load failed ({e}); retrying default", flush=True)
    rerank_model = CrossEncoder(RERANK_MODEL_DIR, device=DEVICE, max_length=512)

_LOAD_SECONDS = round(time.monotonic() - _t0, 1)
print(f"[bge] models ready in {_LOAD_SECONDS}s", flush=True)

app = FastAPI(title="BGE Serving", version="1.0")


class EmbedRequest(BaseModel):
    inputs: str | list[str]


class RerankRequest(BaseModel):
    query: str
    documents: list[str]
    top_n: int | None = None


@app.get("/health")
def health():
    mem = {}
    try:
        import resource
        mem_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        mem["rss_mb"] = round(mem_kb / 1024, 1)
    except Exception:
        pass
    return {
        "status": "ok",
        "device": DEVICE,
        "dtype": DTYPE_NAME,
        "embed_dim": embed_model.get_sentence_embedding_dimension(),
        "load_seconds": _LOAD_SECONDS,
        "memory": mem,
    }


@app.post("/embed")
def embed(req: EmbedRequest):
    texts = [req.inputs] if isinstance(req.inputs, str) else list(req.inputs)
    if not texts:
        return {"embeddings": []}
    embs = embed_model.encode(
        texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )
    return {"embeddings": embs.tolist()}


@app.post("/rerank")
def rerank(req: RerankRequest):
    if not req.documents:
        return {"scores": []}
    pairs = [[req.query, d] for d in req.documents]
    scores = rerank_model.predict(pairs, show_progress_bar=False)
    scores_list = scores.tolist() if hasattr(scores, "tolist") else list(scores)
    order = sorted(range(len(scores_list)), key=lambda i: scores_list[i], reverse=True)
    if req.top_n is not None:
        order = order[: req.top_n]
    return {"scores": [{"index": i, "score": float(scores_list[i])} for i in order]}
