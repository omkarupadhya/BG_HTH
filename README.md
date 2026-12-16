# Yojana Khoj (योजना खोज): find government schemes in your own language

*BharatGen Embeddathon 2026 entry. Solo team. Team ID: TODO*

## What it does
A citizen describes their situation in plain words, in any of 22 Indian languages or English
("मेरे पति की मृत्यु हो गई है, घर चलाने के लिए मदद चाहिए"). Yojana Khoj returns the
government schemes that fit, even though the scheme documents are written in English.
For every result it shows **which passage matched** (overview, eligibility, how to apply,
or an FAQ) and links to the official page.

It never writes new text. It only finds and shows official scheme content.

**Why it matters:** India has 4,700+ central and state schemes. Most information is in
English or formal Hindi and keyword search needs the scheme's exact name. People who need
the schemes most describe their *situation*, not the scheme name, and often in another language.

## How it works
```
myScheme pages -> parse sections -> chunks (overview / eligibility / apply / FAQ)
              -> Param 2 Embedding (documents, once, cached)
user query    -> Param 2 Embedding (query) -> cosine similarity -> group by scheme
              -> optional filters (Central/State, state) -> top results + matched passage
```
- Scheme score = best chunk similarity + 0.1 x second best chunk.
- All vectors are cached (SQLite + .npy), so each text is embedded once.

## Every model call (complete list)
| File | Function | Model | When | Input |
|---|---|---|---|---|
| `src/embed_client.py` | `_call_api()` via `embed(kind="document")` | Param 2 Embedding | Index build (`build_index.py`), once | Scheme chunks |
| `src/embed_client.py` | `_call_api()` via `embed(kind="query")` | Param 2 Embedding | Each search (`search.py`, app, eval) | User query |

No other AI model runs in the product: no LLM, no other embedding model, no re-ranker,
no translation, speech or OCR model. The BM25 baseline in `search.py` is plain word-count
statistics, used only in evaluation. Every real API call is logged in `data/cache/model_calls.log`.
`DEV_FAKE_EMBED` (character hashing for offline testing) is off in the submitted version.

## Evaluation
TODO: paste `eval/results.md` here after running `python eval/run_eval.py`.

- Test set: `eval/queries.csv`, N labelled queries in M languages, written as people
  describe their needs (no scheme names).
- Metrics: Recall@1/3/5 and MRR@10, Param 2 Embedding vs a BM25 keyword baseline.
- Key finding: TODO (e.g. BM25 fails on non-English queries, Param 2 keeps X% R@5).
- Failure analysis: TODO (from `eval/failures.csv`).

## Run it
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env        # add PARAM_API_URL and PARAM_API_KEY
python src/build_index.py   # embeds the schemes (skip if data/cache/chunk_vectors.npy exists)
streamlit run src/app.py
python eval/run_eval.py
```

## Limitations
- Data is English-only scheme text from myScheme; queries can be in any language.
- N schemes indexed, a sample of the 4,700+ on myScheme.
- Results show what matched; they do not confirm eligibility. Users should check the official page.
- After API access ended, only queries embedded before then (cached) can be searched.

## Credits
- Scheme data: myScheme (https://www.myscheme.gov.in), National e-Governance Division, Government of India. Fetched 16 Dec 2026; each record keeps its `source_url`.
- Model: BharatGen Param 2 Embedding.
- Libraries: Streamlit, NumPy, pandas, requests, python-dotenv, tqdm.
- Code written with help from AI coding tools (allowed by the rules); no AI model runs in the product except Param 2 Embedding.
