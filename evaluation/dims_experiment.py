"""Offline experiment: how much recall do we lose with smaller / quantised vectors?

ZERO API calls. Uses the vectors already in data/cache (1024-d, from Param 2
Embedding). Smaller sizes are made by keeping the first d dimensions and
re-normalising (the model card says Param 2 vectors can be cut this way);
quantisation is applied to the chunk vectors only.

Usage: python evaluation/dims_experiment.py   -> evaluation/dims_results.md
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import embed_client  # noqa: E402
import search as search_mod  # noqa: E402
from config import EVAL_DIR  # noqa: E402

FULL = {}


def cached_query_embed(texts, kind="document", **_):
    """Read-only: return cached 1024-d vectors, never call the API."""
    import sqlite3
    con = embed_client._db()
    out = []
    for t in texts:
        k = embed_client._key(t.strip(), kind)
        row = con.execute("SELECT v FROM emb WHERE k=?", (k,)).fetchone()
        if row is None:
            raise KeyError(f"query not cached: {t[:40]}")
        out.append(np.frombuffer(row[0], dtype=np.float32))
    con.close()
    return np.stack(out)


def trunc(m, d):
    m = np.asarray(m, dtype=np.float32)[..., :d]
    return m / np.linalg.norm(m, axis=-1, keepdims=True)


def int8_roundtrip(m):
    scale = np.abs(m).max(axis=1, keepdims=True) / 127.0
    scale[scale == 0] = 1.0
    return (np.round(m / scale).astype(np.int8).astype(np.float32)) * scale


def table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def main():
    df = pd.read_csv(EVAL_DIR / "queries.csv")
    s = search_mod.SchemeSearch()
    df = df[df.expected_slug.isin(s.schemes)].reset_index(drop=True)
    base = s.vecs.copy()
    rows = []
    for d in (1024, 512, 256, 128):
        for quant in ("float32", "float16", "int8"):
            v = trunc(base, d)
            if quant == "float16":
                v = v.astype(np.float16).astype(np.float32)
            elif quant == "int8":
                v = int8_roundtrip(v)
            s.vecs = v
            search_mod.embed = lambda texts, kind="document", d=d, **_: trunc(
                cached_query_embed(texts, kind), d)
            ranks = []
            t0 = time.time()
            for _, q in df.iterrows():
                res = [r["slug"] for r in s.search(q.query, k=10)]
                ranks.append(res.index(q.expected_slug) + 1 if q.expected_slug in res else None)
            n = len(ranks)
            bytes_per = {"float32": 4, "float16": 2, "int8": 1}[quant]
            rows.append({
                "dims": d, "storage": quant, "n_queries": n,
                "R@1": sum(1 for r in ranks if r and r <= 1) / n,
                "R@5": sum(1 for r in ranks if r and r <= 5) / n,
                "MRR@10": sum(1 / r for r in ranks if r) / n,
                "MB per 1,000 schemes": round(d * bytes_per * (len(base) / len(s.schemes)) * 1000 / 1e6, 2),
                "ms/query (search only)": round((time.time() - t0) / n * 1000, 1),
            })
    out = pd.DataFrame(rows)
    md = ["# Vector size vs quality (offline, zero API calls)", "",
          f"{len(s.schemes)} schemes, {len(base)} chunks, {n} labelled queries. "
          "Smaller vectors = first d dimensions of the cached 1024-d vectors, re-normalised.", "",
          table(out)]
    (EVAL_DIR / "dims_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
