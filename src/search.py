"""Semantic scheme search: embed the query, cosine against chunks, group by scheme.

Scheme score = best chunk score + 0.1 * second best (rewards schemes that match
in more than one section). Fixed rules (see config.py): FAQ chunks get a small
penalty, and Central schemes a small boost when no state is chosen. If the
question names a state ("in UP", "राजस्थान में", "ગુજરાતમાં") and the user chose
none, that state is used as the filter (state_detect.py, a word list, no model).
Hard filters (level, state, tag) apply before ranking.

Also contains a BM25 keyword baseline (plain statistics, no model) used only
by the evaluation script for comparison.
"""
import json
import math
import re
from collections import Counter, defaultdict

import numpy as np

from config import (CENTRAL_BOOST, CHUNKS_JSON, FAQ_PENALTY, INDEX_NPY,
                    SCHEMES_JSON)
from embed_client import embed
from state_detect import detect_state


class SchemeSearch:
    def __init__(self):
        self.schemes = {s["slug"]: s for s in json.load(open(SCHEMES_JSON, encoding="utf-8"))}
        self.chunks = json.load(open(CHUNKS_JSON, encoding="utf-8"))
        self.vecs = np.load(INDEX_NPY)
        self.chunk_slug = np.array([c["slug"] for c in self.chunks])
        self.is_faq = np.array([c["kind"] == "faq" for c in self.chunks])
        self.last_detected_state = None

    def search(self, query, k=5, level=None, state=None, tag=None, auto_state=True):
        self.last_detected_state = None
        if state is None and auto_state:
            state = self.last_detected_state = detect_state(query)
        q = embed([query], kind="query")[0]
        scores = self.vecs @ q - FAQ_PENALTY * self.is_faq

        allowed = None
        if level or state or tag:
            allowed = {slug for slug, s in self.schemes.items()
                       if (not level or s["level"] == level)
                       and (not state or s["state"] in ("", state) and
                            (s["level"] == "Central" or s["state"] == state))
                       and (not tag or tag in s.get("tags", []))}

        per_scheme = defaultdict(list)
        for i in np.argsort(-scores)[:400]:
            slug = self.chunk_slug[i]
            if allowed is not None and slug not in allowed:
                continue
            per_scheme[slug].append((float(scores[i]), int(i)))

        ranked = []
        for slug, lst in per_scheme.items():
            lst.sort(reverse=True)
            score = lst[0][0] + (0.1 * lst[1][0] if len(lst) > 1 else 0.0)
            if not state and self.schemes[slug]["level"] == "Central":
                score += CENTRAL_BOOST
            ranked.append((score, slug, lst[0][1]))
        ranked.sort(reverse=True)

        results = []
        for score, slug, ci in ranked[:k]:
            c = self.chunks[ci]
            results.append({"slug": slug, "score": round(score, 4),
                            "scheme": self.schemes[slug],
                            "matched_label": c["label"], "matched_text": c["text"]})
        return results


# ------------------------------------------------------------ BM25 baseline
_tok = re.compile(r"\w+", re.U)


class BM25Search:
    def __init__(self, k1=1.5, b=0.75):
        self.chunks = json.load(open(CHUNKS_JSON, encoding="utf-8"))
        self.docs = [Counter(_tok.findall(c["text"].lower())) for c in self.chunks]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / max(len(self.len), 1)
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.k1, self.b = k1, b

    def search(self, query, k=5):
        terms = _tok.findall(query.lower())
        best = {}
        for d, L, c in zip(self.docs, self.len, self.chunks):
            s = 0.0
            for t in terms:
                if t in d:
                    tf = d[t]
                    s += self.idf[t] * tf * (self.k1 + 1) / (
                        tf + self.k1 * (1 - self.b + self.b * L / self.avg))
            if s > best.get(c["slug"], 0):
                best[c["slug"]] = s
        return [slug for slug, _ in sorted(best.items(), key=lambda x: -x[1])[:k]]


if __name__ == "__main__":
    import sys
    s = SchemeSearch()
    for r in s.search(" ".join(sys.argv[1:]) or "I am a farmer and need money for seeds"):
        print(f"{r['score']:.3f}  {r['scheme']['title']}  [{r['matched_label']}]")
