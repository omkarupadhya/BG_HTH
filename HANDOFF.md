# HANDOFF: BharatGen Embeddathon 2026

Single source of truth for project state. Update after every work session.
Repo: https://github.com/omkarupadhya/BG_HTH
Team: solo (1 participant). Team ID: `TODO`
Product name: **Yojana Khoj (योजना खोज)**

## 1. Event facts (IST)
| Item | Value |
|---|---|
| Build window | 16 Dec 6 pm to 17 Dec 6 pm 2026 |
| Submission deadline | 17 Dec 6 pm, one submission only, by the team leader |
| API access | Param 2 Embedding, emailed at 6 pm 16 Dec, ends 17 Dec 6 pm |
| Winners | 18 Dec 11 am, IIT Bombay |
| Questions | Doubt section of Techfest portal only (email is not answered) |

## 2. Hard rules (disqualification risks)
- Param 2 Embedding is the ONLY model in the product. No LLMs, other embedding models, re-rankers, STT, translation or OCR models.
- The product finds and shows content. It never generates text.
- README must list EVERY model call. A hidden call means disqualification.
- Do not share the API key. Never commit `.env`.
- Credit all open-source libraries and public datasets.
- AI coding tools are allowed for writing code.

## 3. Judging criteria (from the problem statement, exact weights come at the briefing)
1. How useful it is
2. How well it serves India
3. Works end to end
4. Quality of results
5. How clearly it is explained

## 4. What we are building
**Cross-language government scheme finder.** A citizen describes their situation in any supported language. The product returns matching schemes, even when the scheme text is in another language, and shows the matching passage as evidence.

Differentiators:
1. Optional hard filters (state, occupation, gender, age group) plus semantic ranking.
2. Show the matched passage in its original language.
3. Real evaluation: 60 to 100 labelled queries in 4 or more languages, with recall@1, recall@5 and MRR, and a same-language vs cross-language comparison.

Fallback ideas if schemes fail: complaint routing with duplicate detection; farmer-question matching.

## 5. Architecture
```
data/schemes.json  ->  chunker  ->  embed (Param 2 API)  ->  data/cache/*.npy
user query -> embed (Param 2 API) -> cosine top-k (+ metadata filters) -> Streamlit UI
eval/queries.csv -> eval script -> recall@k, MRR table (goes in README)
```
Stack: Python 3.10+, Streamlit, NumPy, pandas, requests, python-dotenv, tqdm. No vector DB (the corpus is small).

Repo layout (built 16 Dec, 19:20):
```
BG_HTH/
  HANDOFF.md  README.md (draft, TODOs marked)  requirements.txt  .gitignore  .env.example
  data/schemes.json        131 parsed schemes (71 central, 60 state), with source_url
  data/raw/                crawl output + scheme URL list (for reproducibility)
  data/cache/              created by build_index: chunk_vectors.npy, embed_cache.sqlite, model_calls.log (COMMIT these: the demo needs them after the API ends)
  src/config.py            paths + .env settings
  src/embed_client.py      ONLY model call. Batching, retries, SQLite cache, call log. TODO: adapt _call_api() to the real API docs
  src/build_dataset.py     myScheme markdown -> schemes.json
  src/build_index.py       schemes -> chunks (overview / eligibility / apply / FAQ) -> vectors
  src/search.py            SchemeSearch (cosine + group by scheme + filters), BM25Search baseline
  src/app.py               Streamlit UI (English/Hindi labels, examples, filters, matched passage)
  eval/queries.csv         63 labelled queries, 11 languages (en, hi, ta, mr, bn, te, kn, ml, pa, gu, Hinglish)
  eval/run_eval.py         R@1/3/5, MRR@10, per language, Param 2 vs BM25 -> results.md, failures.csv
```
Dev mode: DEV_FAKE_EMBED=1 in .env tests the pipeline without the API (char hashing, not a model, NOT cross-lingual). Must be 0, and data/cache rebuilt, before submission.

## 6. Model calls (copy into README)
| Where | Call | Purpose |
|---|---|---|
| src/embed.py | Param 2 Embedding | Embed scheme chunks (offline, cached) |
| src/search.py | Param 2 Embedding | Embed the user query |
No other model calls.

## 7. Status
| Task | Status |
|---|---|
| Repo created | done |
| Python venv + packages | in progress (VS Code picker; terminal venv is enough) |
| Registered, Team ID | TODO: confirm and record above |
| API key received | BLOCKED: not received at 6 pm. Doubt section + spam + BharatGen desk |
| Briefing / scoring weights | BLOCKED: missed. Ask for recording |
| Scheme dataset | done: 131 schemes from myScheme (key central schemes + 60 state schemes) |
| Starter code | done, tested end to end with DEV_FAKE_EMBED=1 (index, search, app, eval all run) |
| eval/queries.csv | done: 63 queries, 11 languages. TODO: native-speaker check of ta/te/kn/ml/pa/gu/bn lines |
| Adapt embed_client to real API | waiting on API docs |
| Real index build + real eval | waiting on API key |
| README | draft written; fill TODOs after the real eval |
| Submission | not started |

### Next steps once the key arrives (in order)
1. Put PARAM_API_URL / PARAM_API_KEY in .env; adjust `_call_api()` to the docs.
2. `python src/embed_client.py` (smoke test: Hindi/English/Tamil similarity should be high).
3. `python src/build_index.py` (about 1,371 chunks).
4. `python eval/run_eval.py`; read eval/failures.csv; tune chunking/scoring.
5. `streamlit run src/app.py`; click every example so its query vector gets cached.
6. Commit data/cache/ so the demo survives the API shutdown.

## 8. Open questions / blockers
1. API key not received. Ask in the Doubt section with the Team ID.
2. No briefing. Ask whether it was recorded and what the scoring weights are.
3. Is collecting public data before 6 pm allowed? (Moot now, the window is open.)
4. API endpoint, batch size, rate limits, embedding dimension: unknown until the docs arrive.

## 9. Known risks
- The API dies at 6 pm on 17 Dec, so live demo queries will fail afterwards. Cache document embeddings and precompute embeddings for example queries.
- Scraped data quality: record the source URL and fetch date per scheme.
- No-sleep risk: plan 8 hours sleep (3 to 8 am) in the schedule below.

## 10. Schedule
| Time | Goal |
|---|---|
| Now to 7 pm | Env fixed, dataset collection started, seed queries written |
| 7 pm to 12 am | Dataset (150 to 300 schemes), chunking, embedding (once the key arrives) |
| 12 to 3 am | Search + Streamlit UI end to end |
| 3 to 8 am | Sleep |
| 8 to 11 am | 60 to 100 test queries, run evaluation |
| 11 am to 2 pm | Fix failures |
| 2 to 4:30 pm | UI polish, README |
| 4:30 to 5:30 pm | Freeze, clean-clone test, submit |

## 11. Session log
- **16 Dec 18:00 to 18:30**: Chose scheme finder. Wrote env setup commands. Identified blockers (API key, briefing). Created this file.
- **16 Dec 18:30**: Interpreter selection not showing in VS Code (fix steps given). Tested myScheme scraping: works.
- **16 Dec 18:40 to 19:20**: Found 138 scheme URLs, scraped them plus known central schemes. 131 parsed into data/schemes.json (Sukanya Samriddhi and Ayushman Bharat have no myScheme scheme page; skipped). Wrote all starter code and a 63-query, 11-language eval set. Dry run with fake embeddings: everything runs. Still blocked on the API key.

## 12. Submission checklist
- [ ] Code pushed, link works
- [ ] README: what it does, every model call, evaluation table, data credits (draft exists)
- [ ] DEV_FAKE_EMBED=0 and data/cache rebuilt with the real API, then committed
- [ ] Short evaluation of how well it works
- [ ] Optional: live demo link
- [ ] `.env` not committed (`git log -p | grep -i key` is empty)
- [ ] Clean-clone run works
- [ ] Submitted before 6 pm 17 Dec
