# Yojana Khoj (योजना खोज): find government schemes in your own language

*BharatGen Embeddathon 2026. Solo entry.*
**Live demo:** LIVE_DEMO_URL · **Slides:** SLIDES_URL

A citizen describes their situation in plain words, in their own language. Yojana Khoj finds the
government schemes that fit, even though the scheme pages are written in English, and shows
**the exact passage that matched** with a link to the official page. It never writes new text: it
only finds and shows official content from myScheme (Government of India).

> **Example.** A farmer in Maharashtra types *"शेतात सौर पंप बसवण्यासाठी अनुदान"* (Marathi: "subsidy
> to install a solar pump on my farm"). The top result is **PM-KUSUM**, with the matched
> English overview passage. Keyword search returns unrelated schemes (employment, food processing,
> tap water), because no Marathi word appears in the English scheme text.

## The problem, and who it is for
India has thousands of welfare schemes. myScheme alone lists 4,000+ (550+ central, 3,440+ state/UT,
per Vikaspedia). Most scheme text is in English, and search needs the scheme's name. The people who
need schemes most (small farmers, widows, daily-wage and construction workers, street vendors,
students from poor families, people with disabilities) describe their *situation*, not a scheme name,
and usually not in English.

Users: citizens on a phone (they can speak instead of typing with the keyboard's 🎤 dictation), and
the people who help them: Common Service Centre operators, ASHA and anganwadi workers, gram panchayat
staff, NGO field workers and helpline staff.

## What it does
- Free-text search in any Indian language. Tested on 10 languages plus Hinglish (see Results).
- **1,072 real schemes** from myScheme: 237 central, 835 from 36 states/UTs; 11,487 passages.
- Each result shows the scheme, its benefits, **why it matched** (the passage: overview,
  eligibility, how to apply, or an FAQ answer) and the official link.
- Optional filters: central/state, your state. If the question names a state ("राजस्थान में",
  "in UP", "ગુજરાતમાં"), that state is applied automatically, and the app says so.
- English/Hindi interface (hand-written labels, no translation model).
- **Works offline** for 177 ready-made questions in 11 languages (see "Run it").

## How it works
```
myScheme pages -> parse sections -> passages per scheme: overview / eligibility / how to apply / FAQ
               -> Param 2 Embedding (documents, once; cached to disk)          [11,487 vectors]
user question  -> Param 2 Embedding (query, with the model's retrieval instruction)
               -> cosine similarity with all passages (NumPy, ~3 ms)
               -> group passages by scheme -> fixed ranking rules -> filters -> top results
```
- Scheme score = best passage similarity + 0.1 × second-best passage.
- Fixed ranking rules (deterministic, no model), tested in `evaluation/ranking_rules_b7.md`:
  FAQ passages −0.05 (long generic answers); central schemes +0.08 when no state is chosen or
  named (a national scheme applies to everyone); a state named in the question becomes the filter
  (`src/state_detect.py`, a word list in 10 scripts; the question's language is never used to guess
  the state).
- Every vector is cached in `data/cache/embed_cache.sqlite`, keyed by model + dims + text, so
  each text is embedded once. The index (`chunk_vectors.npy`) and cache are committed.

## Every model call (complete list)
Param 2 Embedding (`param2-embedding`, 1024 dims) through the BharatGen API is the **only** AI model.
All calls go through one function, `src/embed_client.py: _call_api()` (POST `/v1/embeddings`).

| Who calls `embed()` | kind | When | What is embedded |
|---|---|---|---|
| `src/build_index.py` | document | Once, to build the index | 11,487 scheme passages |
| `src/search.py` (used by `src/app.py`) | query | Each search, only if not already cached | The user's question |
| `evaluation/run_eval.py` | query | Evaluation, only uncached queries | The test queries |
| `src/precompute_queries.py` | query | Once, before the API closed | 177 ready-made + test questions |
| `src/probe_api.py` (developer diagnostic, never run by the app) | both | Once, when the API URL arrived | ~10 short test texts |
| `src/embed_client.py` `__main__` smoke test | both | Manual check | 4 short texts |

Nothing else: no LLM, no other embedding model, no re-ranker, and no translation, speech or OCR
model. We use `/v1/embeddings` only (not `/v1/rerank` or `/v1/score`). BM25 in `src/search.py` is
word-count statistics, used only as the baseline in evaluation. Voice input is the phone
keyboard's own dictation: our code never receives audio. Every real API call is logged in
`data/cache/model_calls.log` (434 calls in total). `DEV_FAKE_EMBED` (character hashing, for testing
without the API) is off. `evaluation/dims_experiment.py` and `evaluation/scale_bench.py` make no API calls.

## Results
Two labelled test sets, written as people describe needs (no scheme names). Metric: is the right
scheme in the top 1/3/5 (Recall@k), and MRR@10. Baseline: BM25 keyword search on the same passages.
Every query with what the product returned (top 5) and the rank of the right answer:
`evaluation/outputs.csv` and `evaluation/outputs_heldout.csv`.

**Held-out set** (48 queries, 9 languages; written after the ranking rules were set; the rules were
re-checked on it, see Limitations), 1,072 schemes:

| Method | R@1 | R@3 | R@5 | MRR@10 |
|---|---|---|---|---|
| **Param 2 Embedding** | **0.75** | **0.90** | **0.94** | **0.83** |
| BM25 keywords | 0.19 | 0.27 | 0.29 | 0.23 |

**Tuning set** (63 queries, 11 languages, generic all-India questions), 1,072 schemes:

| Method | R@1 | R@3 | R@5 | MRR@10 |
|---|---|---|---|---|
| **Param 2 Embedding** | **0.54** | **0.79** | **0.86** | **0.68** |
| BM25 keywords | 0.14 | 0.19 | 0.21 | 0.18 |

**By language** (both sets, 111 queries; R@5):

| Language | n | Param 2 | BM25 |
|---|---|---|---|
| English | 40 | 0.92 | 0.62 |
| Hindi | 39 | 0.92 | 0.03 |
| Tamil | 7 | 0.71 | 0.00 |
| Marathi | 6 | 0.83 | 0.00 |
| Bengali | 5 | 0.80 | 0.00 |
| Gujarati, Kannada, Punjabi, Telugu | 3 each | 0.67, 0.67, 1.00, 1.00 | 0.00 |
| Malayalam, Hinglish | 1 each | 1.00, 1.00 | 0.00, 1.00 |
| **All non-English** | **71** | **0.87** | **0.03** |

What this shows:
- **Cross-language search works.** For the 71 non-English questions, keyword search almost never
  finds the scheme (R@5 0.03); Param 2 Embedding finds it 87% of the time.
- **It also beats keywords in English** (R@5 0.92 vs 0.62), because people describe situations
  ("my husband died") rather than scheme words ("widow pension").
- **Quality held when the corpus grew 8×.** 131 → 1,072 schemes: after re-tuning two fixed rules
  (`evaluation/ranking_rules_b7.md`), held-out R@5 0.94. Without re-tuning, state copies of a scheme
  crowded out the national one (tuning set R@5 fell to 0.65): this is now handled by the state rules.
- Failure cases are listed in `evaluation/failures.csv` and `evaluation/failures_heldout.csv`.

Earlier result on the first 131 schemes (tuning set): R@5 0.95, MRR 0.73 vs BM25 0.37 / 0.27.

## Languages tested
English, Hindi, Marathi, Tamil, Telugu, Bengali, Gujarati, Kannada, Malayalam, Punjabi, and
Hinglish (Hindi in Latin script). Param 2 Embedding covers more Indian languages, but we only
claim what we tested. The UI has English and Hindi labels.

## Scalability and feasibility
| Question | Answer (measured unless noted) |
|---|---|
| Model cost per search | **1 embedding call** for the question (~10-40 tokens). Repeat and ready-made questions: 0 calls (cache). |
| Indexing cost | 1 call per 32 passages. 10,106 new passages took about 4 minutes on 17 Dec. Re-indexing only embeds passages whose text changed (text-hash cache), so daily updates cost a few calls. |
| Search time | 2.5-4 ms over 11,487 passages (NumPy brute force). An uncached question adds one API round trip (4.4 s measured on 16 Dec, the slowest part). |
| Memory | 1024 dims float32: 44 MB per 1,000 schemes. **512 dims gives the same quality** (R@5 0.86 vs 0.86) at half the size; int8 storage loses nothing: **5.5 MB per 1,000 schemes** (`evaluation/dims_results.md`). |
| All of myScheme (4,000+ schemes) | ~42,000 passages: 172 MB and 12.7 ms per search at 1024 dims, 86 MB / 5.7 ms at 512 (`evaluation/scale_results.md`, synthetic vectors). Fits on a free-tier server. |
| Far beyond that | 100,000 schemes (1M passages) at 512 dims: 2.1 GB, 185 ms brute force. Past ~1M passages we would switch NumPy for an approximate nearest-neighbour index (FAISS or similar; a library, not a model). |
| Adding a language | Nothing to re-index: questions in a new language match the same document vectors. Only the hand-written UI labels need adding. |
| Offline / low connectivity | Document vectors ship with the app. Without the API, cached questions still work (used by our public demo). |
| Deployment | One Python process (Streamlit), no database server, no GPU. Live demo runs on Streamlit Community Cloud. |

## Run it
```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
streamlit run src/app.py
```
**Without an API key** (a fresh clone): the app starts in **offline mode**. The 6 example buttons and
177 ready-made questions in 11 languages (sidebar) work, because their vectors are committed. A new
typed question gets a short explanation and the closest ready-made questions (plain string
similarity, no model).

**With a key** (live search for any question): copy `.env.example` to `.env` and fill in
`PARAM_API_URL` and `PARAM_API_KEY`. The key is never committed.

Rebuild from scratch (needs the API):
```bash
python src/build_dataset.py data/raw/batch_b2_pages.json data/raw/batch_b2b_pages.json
python src/build_index.py                  # embeds only passages not already cached
python src/precompute_queries.py           # ready-made questions
python evaluation/run_eval.py              # tuning set -> results.md, outputs.csv
python evaluation/run_eval.py queries_heldout.csv
python evaluation/dims_experiment.py       # offline, 0 API calls
python evaluation/scale_bench.py           # offline, 0 API calls
```

## Repository layout
```
src/          app.py (Streamlit UI), search.py (ranking + BM25 baseline), embed_client.py (the only
              model call + cache), state_detect.py, build_dataset.py, build_index.py,
              precompute_queries.py, probe_api.py, config.py
evaluation/   queries.csv (63), queries_heldout.csv (48), run_eval.py, results*.md, outputs*.csv,
              failures*.csv, ranking_rules_b7.md, dims_experiment.py, dims_results.md,
              scale_bench.py, scale_results.md
data/         schemes.json (1,072 schemes, with source URL and fetch date), demo_queries.csv,
              raw/ (scraped pages and URL list, for reproducibility),
              cache/ (index vectors, query cache, model_calls.log)
```

## Limitations (honest list)
- **Test queries were written by us** (with an AI coding assistant), not collected from real users,
  and non-English queries were not checked by native speakers. Gujarati, Kannada, Malayalam, Punjabi
  and Telugu have only 1-3 queries each: too few to claim much.
- The held-out set was written by looking at specific scheme pages, and many name a state, which
  makes it easier than the generic tuning set. The rule change in B7 was checked against both sets,
  so the held-out set is no longer fully untouched. The true quality is likely between the two tables.
- Known weak topics: widow pension ("husband died" is not linked strongly to *widow*); rural housing
  (PM-JANMAN for tribal groups ranks above PMAY-G); small business loans (Stand-Up India above PM
  Mudra); PM Vishwakarma (other skill-training schemes rank higher).
- 1,072 of 4,000+ myScheme schemes, collected 16-17 Dec 2026. Scheme details change; always check the
  official page (every result links to it).
- Scheme text is English only (as published); the model does the cross-language matching.
- Offline mode can only search ready-made questions.

## Future plans
- All 4,000+ myScheme schemes with a scheduled weekly refresh (only changed text is re-embedded).
- Scheme text in Indian languages where governments publish it, and native-speaker test sets.
- Short eligibility questions (age, income, state, category) as deterministic filters.
- WhatsApp and IVR channels for people without smartphones, and a mode for CSC and ASHA workers to
  search on behalf of others.

## Credits
- **Model:** BharatGen Param 2 Embedding (via the event API).
- **Data:** myScheme, Government of India (myscheme.gov.in), National e-Governance Division, MeitY.
  Every scheme keeps its source URL. Pages were fetched with the Firecrawl scraping service (data
  collection only; no AI model from Firecrawl is part of the product).
- **Libraries:** Streamlit, NumPy, pandas, requests, python-dotenv, tqdm.
- Code was written with help from an AI coding assistant (Claude), which the rules allow. The
  product itself runs no model other than Param 2 Embedding.
