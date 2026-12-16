"""Evaluate retrieval quality on eval/queries.csv.

Usage: python eval/run_eval.py
Columns in queries.csv: query, language, expected_slug, note
Metrics: Recall@1, Recall@3, Recall@5, MRR@10, per language and overall,
for Param 2 Embedding search vs a BM25 keyword baseline (no model).
Writes eval/results.md (paste into README) and eval/failures.csv.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import DEV_FAKE_EMBED, EVAL_DIR  # noqa: E402
from search import BM25Search, SchemeSearch  # noqa: E402


def rank_of(expected, ranked):
    return ranked.index(expected) + 1 if expected in ranked else None


def metrics(ranks):
    n = len(ranks)
    if n == 0:
        return {}
    return {"n": n,
            "R@1": sum(1 for r in ranks if r and r <= 1) / n,
            "R@3": sum(1 for r in ranks if r and r <= 3) / n,
            "R@5": sum(1 for r in ranks if r and r <= 5) / n,
            "MRR@10": sum(1 / r for r in ranks if r and r <= 10) / n}


def main():
    df = pd.read_csv(EVAL_DIR / "queries.csv")
    sem, bm = SchemeSearch(), BM25Search()
    known = set(sem.schemes)
    missing = df[~df.expected_slug.isin(known)]
    if len(missing):
        print("WARNING: expected_slug not in dataset, skipped:", list(missing.expected_slug))
    df = df[df.expected_slug.isin(known)].reset_index(drop=True)

    rows, fails = [], []
    for _, q in df.iterrows():
        s_ranked = [r["slug"] for r in sem.search(q.query, k=10)]
        b_ranked = bm.search(q.query, k=10)
        rs, rb = rank_of(q.expected_slug, s_ranked), rank_of(q.expected_slug, b_ranked)
        rows.append({"language": q.language, "sem": rs, "bm25": rb})
        if not rs or rs > 3:
            fails.append({"query": q.query, "language": q.language,
                          "expected": q.expected_slug, "rank": rs,
                          "got_top3": " | ".join(s_ranked[:3])})
    res = pd.DataFrame(rows)

    lines = ["# Evaluation results", ""]
    if DEV_FAKE_EMBED:
        lines += ["**WARNING: DEV_FAKE_EMBED=1, these numbers are NOT Param 2 Embedding.**", ""]
    lines += [f"{len(df)} labelled queries, {res.language.nunique()} languages, "
              f"{len(known)} schemes in the index.", "",
              "| Group | n | Method | R@1 | R@3 | R@5 | MRR@10 |",
              "|---|---|---|---|---|---|---|"]
    groups = [("All", res)] + [(lang, g) for lang, g in res.groupby("language")]
    for name, g in groups:
        for col, label in (("sem", "Param 2 Embedding"), ("bm25", "BM25 keywords")):
            m = metrics(list(g[col]))
            lines.append(f"| {name} | {m['n']} | {label} | {m['R@1']:.2f} | "
                         f"{m['R@3']:.2f} | {m['R@5']:.2f} | {m['MRR@10']:.2f} |")
    out = "\n".join(lines)
    print(out)
    (EVAL_DIR / "results.md").write_text(out + "\n", encoding="utf-8")
    pd.DataFrame(fails).to_csv(EVAL_DIR / "failures.csv", index=False)
    print(f"\n{len(fails)} queries not in top 3 -> eval/failures.csv")


if __name__ == "__main__":
    main()
