"""The ONLY place in the product that runs an AI model: Param 2 Embedding
(bharatgenai/Param2-Embedding-1.4B), either through the BharatGen API or
loaded locally from Hugging Face. Same model, same vectors, either way.

- embed(texts, kind) returns L2-normalised float32 vectors, shape (n, EMBED_DIM).
- Queries get the instruction "Retrieve text based on user query." and
  documents get none, as the model card says.
- Every vector is cached in SQLite (shared by both backends), so each text is
  embedded once and the demo keeps working without the API.
- Every model call is appended to data/cache/model_calls.log (for the README).
"""
import hashlib
import sqlite3
import time
from datetime import datetime

import numpy as np
import requests

from config import (API_SEND_EXTRAS, DEV_FAKE_EMBED, DOC_PREFIX, EMBED_BACKEND,
                    EMBED_CACHE_DB, EMBED_DIM, LOCAL_BATCH, LOCAL_MAX_LEN,
                    LOCAL_MODEL_ID, MODEL_CALL_LOG, PARAM_API_KEY, PARAM_API_URL,
                    PARAM_BATCH, PARAM_MODEL, QUERY_INSTRUCTION, QUERY_PREFIX)

_FAKE_DIM = 512


# ---------------------------------------------------------------- API backend
def _call_api(texts, kind):
    """One batch to the hosted Param 2 Embedding API (OpenAI-style /v1/embeddings)."""
    if not PARAM_API_URL or not PARAM_API_KEY:
        raise RuntimeError("PARAM_API_URL / PARAM_API_KEY missing in .env "
                           "(or set EMBED_BACKEND=local).")
    headers = {"Authorization": f"Bearer {PARAM_API_KEY}",
               "Content-Type": "application/json"}
    payload = {"model": PARAM_MODEL, "input": texts}
    if API_SEND_EXTRAS:
        payload["dimensions"] = EMBED_DIM
        if kind == "query":
            payload["instruction"] = QUERY_INSTRUCTION

    for attempt in range(6):
        r = requests.post(PARAM_API_URL, headers=headers, json=payload, timeout=90)
        if r.status_code in (429, 500, 502, 503, 504):
            wait = 2 ** attempt
            print(f"  API {r.status_code}, retrying in {wait}s")
            time.sleep(wait)
            continue
        if r.status_code >= 400:
            raise RuntimeError(f"API error {r.status_code}: {r.text[:500]}")
        data = r.json()
        if isinstance(data, dict) and "data" in data:
            vecs = [d["embedding"] for d in sorted(data["data"], key=lambda d: d.get("index", 0))]
        elif isinstance(data, dict) and "embeddings" in data:
            vecs = data["embeddings"]
        else:
            vecs = data
        _log_call("api", kind, len(texts))
        return vecs
    raise RuntimeError("Param 2 Embedding API kept failing after retries")


# ---------------------------------------------------------------- local backend
_local = None


def _local_model():
    global _local
    if _local is None:
        import torch
        from transformers import AutoModel, AutoTokenizer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        print(f"Loading {LOCAL_MODEL_ID} on {device} (first time downloads ~3 GB)...")
        tok = AutoTokenizer.from_pretrained(LOCAL_MODEL_ID, trust_remote_code=True)
        model = AutoModel.from_pretrained(LOCAL_MODEL_ID, trust_remote_code=True,
                                          dtype=dtype).to(device).eval()
        _local = (tok, model)
    return _local


def _call_local(texts, kind):
    import torch
    tok, model = _local_model()
    kwargs = {"dimensions": EMBED_DIM, "max_length": LOCAL_MAX_LEN}
    if kind == "query":
        kwargs["instruction"] = QUERY_INSTRUCTION
    with torch.inference_mode():
        v = model.encode(texts, tok, **kwargs)
    if hasattr(v, "detach"):
        v = v.detach().float().cpu().numpy()
    _log_call("local", kind, len(texts))
    return v


def _log_call(backend, kind, n):
    with open(MODEL_CALL_LOG, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat(timespec='seconds')}\t"
                f"Param 2 Embedding ({backend})\t{kind}\t{n} texts\n")


# ---------------------------------------------------------------- dev fake
def _fake_embed(texts):
    """Char 3-gram hashing. Pipeline testing only, not a model."""
    out = np.zeros((len(texts), _FAKE_DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        t = f"  {t.lower()}  "
        for j in range(len(t) - 2):
            h = int(hashlib.md5(t[j:j + 3].encode()).hexdigest()[:8], 16)
            out[i, h % _FAKE_DIM] += 1.0
    return out


# ---------------------------------------------------------------- cache
def _db():
    con = sqlite3.connect(EMBED_CACHE_DB)
    con.execute("CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, v BLOB)")
    return con


def _key(text, kind):
    # Same key for API and local: same model, same dims -> interchangeable vectors.
    model = "FAKE" if DEV_FAKE_EMBED else f"param2-embedding-1.4b-d{EMBED_DIM}"
    return hashlib.sha1(f"{model}|{kind}|{text}".encode("utf-8")).hexdigest()


def _normalise(m):
    m = np.asarray(m, dtype=np.float32)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


# ---------------------------------------------------------------- public
def embed(texts, kind="document", show_progress=False):
    """kind is 'query' or 'document'. Returns normalised (n, dim) float32."""
    prefix = QUERY_PREFIX if kind == "query" else DOC_PREFIX
    texts = [prefix + (t or "").strip() for t in texts]
    keys = [_key(t, kind) for t in texts]

    con = _db()
    found = {}
    for i in range(0, len(keys), 500):
        part = keys[i:i + 500]
        q = f"SELECT k, v FROM emb WHERE k IN ({','.join('?' * len(part))})"
        for k, v in con.execute(q, part):
            found[k] = np.frombuffer(v, dtype=np.float32)

    todo, seen = [], set()
    for i, k in enumerate(keys):
        if k not in found and k not in seen:
            seen.add(k)
            todo.append(i)

    if DEV_FAKE_EMBED:
        call, bs = (lambda b, k: _fake_embed(b)), 64
    elif EMBED_BACKEND == "local":
        call, bs = _call_local, LOCAL_BATCH
    else:
        call, bs = _call_api, PARAM_BATCH

    batches = range(0, len(todo), bs)
    if show_progress and todo:
        from tqdm import tqdm
        batches = tqdm(batches, desc=f"embedding {len(todo)} {kind} texts")
    for b in batches:
        idx = todo[b:b + bs]
        vecs = np.asarray(call([texts[i] for i in idx], kind), dtype=np.float32)
        for i, v in zip(idx, vecs):
            found[keys[i]] = v
            con.execute("INSERT OR REPLACE INTO emb VALUES (?, ?)", (keys[i], v.tobytes()))
        con.commit()
    con.close()
    return _normalise(np.stack([found[k] for k in keys]))


if __name__ == "__main__":
    # Smoke test: python src/embed_client.py
    qs = embed(["मुझे खेती के लिए हर साल पैसे की मदद चाहिए"], kind="query")
    docs = embed(["Income support of Rs 6000 per year to landholding farmer families.",
                  "எனக்கு விவசாயத்திற்கு ஆண்டுதோறும் பண உதவி வேண்டும்",
                  "Free coaching for students preparing for JEE and NEET."], kind="document")
    s = (docs @ qs[0]).round(3)
    print("backend:", "FAKE" if DEV_FAKE_EMBED else EMBED_BACKEND, "| dim:", qs.shape[1])
    print("Hindi farmer query vs English farmer doc :", s[0])
    print("Hindi farmer query vs Tamil farmer text  :", s[1])
    print("Hindi farmer query vs English coaching doc:", s[2], "(should be lowest)")
