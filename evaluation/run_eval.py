"""Evaluate retrieval quality on evaluation/queries.csv.

Usage: python evaluation/run_eval.py                      # tuning set -> results.md
       python evaluation/run_eval.py queries_heldout.csv  # held-out set -> results_heldout.md
Columns in the csv: query, language, expected_slug, note
expected_slug may list several correct answers separated by "|"; the best rank counts.
Metrics: Recall@1, Recall@3, Recall@5, MRR@10, per language and overall,
for Param 2 Embedding search vs a BM25 keyword baseline (no model).
Writes evaluation/results*.md (summary table), evaluation/outputs*.csv (EVERY query:
what the product returned, top 5, and the rank of the right answer) and
evaluation/failures*.csv (queries whose answer was not in the top 3).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import DEV_FAKE_EMBED, EVAL_DIR  # noqa: E402
from search import BM25Search, SchemeSearch  # noqa: E402


def rank_of(expected, ranked):
    ranks = [ranked.index(e) + 1 for e in expected.split("|") if e in ranked]
    return min(ranks) if ranks else None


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
    qfile = sys.argv[1] if len(sys.argv) > 1 else "queries.csv"
    suffix = "" if qfile == "queries.csv" else "_" + Path(qfile).stem.replace("queries_", "")
    df = pd.read_csv(EVAL_DIR / qfile)
    sem, bm = SchemeSearch(), BM25Search()
    known = set(sem.schemes)
    ok = df.expected_slug.apply(lambda v: any(e in known for e in v.split("|")))
    if (~ok).any():
        print("WARNING: expected_slug not in dataset, skipped:", list(df[~ok].expected_slug))
    df = df[ok].reset_index(drop=True)

    # Embed all queries in batches first (much faster than one call per query;
    # every vector lands in the cache, so later runs make zero API calls).
    from embed_client import embed  # noqa: E402
    embed(list(df["query"]), kind="query", show_progress=True)

    rows, fails, outputs = [], [], []
    for _, q in df.iterrows():
        s_ranked = [r["slug"] for r in sem.search(q.query, k=10)]
        detected = sem.last_detected_state
        b_ranked = bm.search(q.query, k=10)
        rs, rb = rank_of(q.expected_slug, s_ranked), rank_of(q.expected_slug, b_ranked)
        rows.append({"language": q.language, "sem": rs, "bm25": rb})
        outputs.append({
            "query": q.query, "language": q.language, "expected": q.expected_slug,
            "expected_title": " | ".join(sem.schemes[e]["title"] for e in q.expected_slug.split("|")
                                         if e in sem.schemes),
            "param2_rank": rs, "bm25_rank": rb, "state_from_question": detected or "",
            "param2_top5": " || ".join(f"{sl}: {sem.schemes[sl]['title']}" for sl in s_ranked[:5]),
            "bm25_top5": " || ".join(f"{sl}: {sem.schemes[sl]['title']}" for sl in b_ranked[:5]),
        })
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
    (EVAL_DIR / f"results{suffix}.md").write_text(out + "\n", encoding="utf-8")
    pd.DataFrame(fails).to_csv(EVAL_DIR / f"failures{suffix}.csv", index=False)
    pd.DataFrame(outputs).to_csv(EVAL_DIR / f"outputs{suffix}.csv", index=False,
                                 encoding="utf-8-sig")  # utf-8-sig: opens correctly in Excel
    print(f"\n{len(fails)} queries not in top 3 -> evaluation/failures{suffix}.csv")


if __name__ == "__main__":
    main()
