"""Embed every ready-made query ONCE, so the app works without the API.

Run before the BharatGen API closes (17 Dec, 9 pm):  python src/precompute_queries.py
Embeds: data/demo_queries.csv + evaluation/queries.csv + evaluation/queries_heldout.csv,
in batches, with Param 2 Embedding (kind="query"). Vectors go into
data/cache/embed_cache.sqlite (commit it). Already-cached queries cost nothing.
"""
import pandas as pd

from config import DEMO_QUERIES_CSV, EVAL_DIR
from embed_client import embed, is_cached


def all_ready_queries():
    frames = [pd.read_csv(DEMO_QUERIES_CSV)]
    for name in ("queries.csv", "queries_heldout.csv"):
        p = EVAL_DIR / name
        if p.exists():
            frames.append(pd.read_csv(p)[["query", "language"]])
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates("query").reset_index(drop=True)


def main():
    df = all_ready_queries()
    qs = list(df["query"])
    before = sum(is_cached(qs))
    embed(qs, kind="query", show_progress=True)
    print(f"{len(qs)} ready-made queries: {before} were cached, "
          f"{len(qs) - before} embedded now. All {sum(is_cached(qs))} are cached.")


if __name__ == "__main__":
    main()
