"""Split schemes into chunks and embed them with Param 2 Embedding.

Usage: python src/build_index.py
Output: data/chunks.json, data/cache/chunk_vectors.npy (+ meta)

Chunk types per scheme (every chunk starts with the scheme title):
  overview    = title + tags + details + benefits
  eligibility = title + eligibility + exclusions
  apply       = title + application process + documents
  faq         = title + one question and its answer (one chunk per FAQ)
"""
import json
import re

import numpy as np

from config import (CHUNK_MAX_CHARS, CHUNKS_JSON, INDEX_META, INDEX_NPY,
                    SCHEMES_JSON)
from embed_client import embed


def _cut(text, n=CHUNK_MAX_CHARS):
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " ..."


def _faq_pairs(text):
    """myScheme FAQ text alternates question line / answer lines."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    pairs, i = [], 0
    while i < len(blocks):
        q = blocks[i]
        if q.endswith("?") and i + 1 < len(blocks):
            pairs.append((q, blocks[i + 1]))
            i += 2
        else:
            i += 1
    return pairs


def make_chunks(s):
    sec = s["sections"]
    head = s["title"]
    tags = ", ".join(s.get("tags", []))
    out = []

    def add(kind, body, label):
        body = body.strip()
        if body:
            out.append({"slug": s["slug"], "kind": kind, "label": label,
                        "text": _cut(f"{head}\n{body}")})

    add("overview", "\n".join(x for x in [tags, sec.get("Details", ""),
                                          sec.get("Benefits", "")] if x), "Overview")
    add("eligibility", "\n".join(x for x in [sec.get("Eligibility", ""),
                                             sec.get("Exclusions", "")] if x), "Eligibility")
    add("apply", "\n".join(x for x in [sec.get("Application Process", ""),
                                       sec.get("Documents Required", "")] if x),
        "How to apply")
    for q, a in _faq_pairs(sec.get("Frequently Asked Questions", ""))[:8]:
        add("faq", f"{q}\n{a}", "FAQ")
    return out


def main():
    schemes = json.load(open(SCHEMES_JSON, encoding="utf-8"))
    chunks = [c for s in schemes for c in make_chunks(s)]
    for i, c in enumerate(chunks):
        c["id"] = i
    json.dump(chunks, open(CHUNKS_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(schemes)} schemes -> {len(chunks)} chunks")

    vecs = embed([c["text"] for c in chunks], kind="document", show_progress=True)
    np.save(INDEX_NPY, vecs)
    json.dump({"n": len(chunks), "dim": int(vecs.shape[1])}, open(INDEX_META, "w"))
    print(f"saved vectors {vecs.shape} -> {INDEX_NPY}")


if __name__ == "__main__":
    main()
