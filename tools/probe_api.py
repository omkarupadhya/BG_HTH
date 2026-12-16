"""
probe_api.py - run this ONCE, the minute the BharatGen API URL arrives.

It answers, in about 30 seconds, every question build_index.py depends on:
  1. Does the URL + key work at all? (and which auth header it wants)
  2. Does the server accept the extra fields `instruction` and `dimensions`?
     -> tells you what to put in API_SEND_EXTRAS
  3. How many numbers come back per text? -> must match EMBED_DIM
  4. Are the vectors already normalised (length 1)?
  5. How many texts fit in one request? (batch size)
  6. Does cross-language matching actually work? (Hindi query vs English scheme)

Usage (from the inner BG_HTH folder, venv active):
    python src\\probe_api.py

Reads PARAM_API_URL, PARAM_API_KEY, PARAM_MODEL, EMBED_DIM from .env.
Makes about 10 small API calls. Prints a summary with the .env values to use.
"""
import os
import sys
import time

import numpy as np
import requests
from dotenv import load_dotenv

load_dotenv()

URL = os.getenv("PARAM_API_URL", "").strip()
KEY = os.getenv("PARAM_API_KEY", "").strip()
MODEL = os.getenv("PARAM_MODEL", "bharatgenai/Param2-Embedding-1.4B").strip()
DIM = int(os.getenv("EMBED_DIM", "1024"))
QUERY_INSTRUCTION = "Retrieve text based on user query."

if not URL or not KEY:
    sys.exit("Set PARAM_API_URL and PARAM_API_KEY in .env first.")

# People often paste only the base URL. Add the standard path if missing.
if not URL.rstrip("/").endswith("embeddings"):
    URL = URL.rstrip("/") + ("/embeddings" if URL.rstrip("/").endswith("/v1") else "/v1/embeddings")
    print(f"[note] URL did not end in /embeddings, trying: {URL}")

AUTH_STYLES = {
    "bearer": lambda k: {"Authorization": f"Bearer {k}"},
    "x-api-key": lambda k: {"x-api-key": k},
    "api-key": lambda k: {"api-key": k},
}


LAST = {}  # headers of the last response, for diagnosis
UA = {}    # extra User-Agent header, set if the default one is blocked


def call(texts, auth="bearer", extras=None, timeout=60):
    """One POST. Returns (status_code, json_or_text, seconds)."""
    body = {"model": MODEL, "input": texts}
    if extras:
        body.update(extras)
    headers = {"Content-Type": "application/json", **UA, **AUTH_STYLES[auth](KEY)}
    t0 = time.time()
    try:
        r = requests.post(URL, json=body, headers=headers, timeout=timeout)
    except requests.RequestException as e:
        return None, str(e), time.time() - t0
    LAST.clear()
    LAST.update(r.headers)
    try:
        payload = r.json()
    except ValueError:
        payload = r.text[:300]
    return r.status_code, payload, time.time() - t0


def vectors(payload):
    """OpenAI-style response: {"data": [{"embedding": [...]}, ...]}"""
    items = sorted(payload["data"], key=lambda d: d.get("index", 0))
    return np.array([d["embedding"] for d in items], dtype=np.float32)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


summary = {}

# ---- 1. Basic call + auth style -------------------------------------------
print("\n0. Models this key may use")
MODELS_URL = URL.rsplit("/embeddings", 1)[0] + "/models"
try:
    r = requests.get(MODELS_URL, headers={"Authorization": f"Bearer {KEY}"}, timeout=30)
    ids = [m.get("id") for m in r.json().get("data", [])] if r.ok else []
    print(f"   GET {MODELS_URL} -> HTTP {r.status_code}")
    for i in ids:
        print(f"   - {i}")
    if ids and MODEL not in ids:
        pick = next((i for i in ids if "embed" in i.lower()), ids[0])
        print(f"   PARAM_MODEL '{MODEL}' is not in the list; using '{pick}' for this run.")
        print(f"   -> Set PARAM_MODEL={pick} in .env")
        MODEL = pick
        summary["PARAM_MODEL"] = pick
    elif not ids:
        print(f"   (no list returned: {r.text[:200]})")
except (requests.RequestException, ValueError) as e:
    print(f"   could not list models: {e}")

print("\n1. Basic call")
print(f"   URL   = {URL}")
print(f"   MODEL = {MODEL}")
# Show only the shape of the key, never the key itself.
bad_chars = any(c in KEY for c in "\"' ")
print(f"   KEY   = {len(KEY)} chars, starts '{KEY[:3]}...', quotes/spaces inside: {bad_chars}")
auth_ok = None
for ua_name, ua in (("python default", {}), ("curl-like", {"User-Agent": "curl/8.5.0"})):
    UA.clear()
    UA.update(ua)
    for style in AUTH_STYLES:
        code, payload, secs = call(["hello"], auth=style)
        print(f"   [{ua_name}] auth={style:9s} -> HTTP {code} in {secs:.1f}s")
        if code == 200:
            auth_ok = style
            break
        print(f"      server said: {str(payload)[:200]}")
        print(f"      server header: {LAST.get('server', '?')}"
              + (f", cf-ray={LAST['cf-ray']}" if 'cf-ray' in LAST else ""))
        if code not in (401, 403):  # a non-auth error: no point trying other headers
            break
    if auth_ok:
        if ua:
            print("   -> The default Python User-Agent is BLOCKED; curl-like works. "
                  "embed_client.py must send this User-Agent header too.")
            summary["User-Agent"] = "curl/8.5.0 (REQUIRED)"
        break
if not auth_ok:
    sys.exit("\nNo working call. Check the URL, the key, and the model name "
             "(the response above usually says which). Then ask the help desk.")
summary["auth header"] = auth_ok

# ---- 2. Extras accepted? ---------------------------------------------------
print("\n2. Extra fields (instruction, dimensions)")
code, payload, _ = call(["hello"], auth=auth_ok,
                        extras={"instruction": QUERY_INSTRUCTION, "dimensions": DIM})
extras_ok = code == 200
print(f"   with extras -> HTTP {code}" + ("" if extras_ok else f"  {str(payload)[:200]}"))
summary["API_SEND_EXTRAS"] = "1" if extras_ok else "0"

# ---- 3 + 4. Dimension and normalisation ------------------------------------
print("\n3. Vector size and length")
code, payload, _ = call(["hello"], auth=auth_ok,
                        extras={"dimensions": DIM} if extras_ok else None)
v = vectors(payload)[0]
print(f"   dims = {v.shape[0]}  (EMBED_DIM in .env = {DIM})")
print(f"   length = {np.linalg.norm(v):.4f}  (1.0 means already normalised)")
summary["returned dims"] = v.shape[0]
if v.shape[0] != DIM:
    summary["WARNING"] = (f"server returns {v.shape[0]} dims; set EMBED_DIM={v.shape[0]} "
                          f"or truncate to {DIM} and re-normalise in embed_client")

# ---- 5. Batch size ---------------------------------------------------------
print("\n4. Batch size")
best = 1
for n in (8, 32, 64, 128):
    code, payload, secs = call([f"test sentence number {i}" for i in range(n)], auth=auth_ok)
    ok = code == 200 and len(payload.get("data", [])) == n
    print(f"   {n:4d} texts -> HTTP {code} in {secs:.1f}s {'ok' if ok else 'FAIL'}")
    if not ok:
        break
    best = n
summary["safe batch size"] = best

# ---- 6. Cross-language sanity check ----------------------------------------
print("\n5. Cross-language check")
queries = [
    "मैं एक छोटा किसान हूँ, मुझे खेती के लिए पैसे की मदद चाहिए",  # Hindi: small farmer, need money for farming
    "நான் ஒரு சிறு விவசாயி, விவசாயத்திற்கு பண உதவி வேண்டும்",      # Tamil: same meaning
]
docs = [
    "PM-KISAN provides income support of Rs 6,000 per year to small and marginal farmer families.",
    "Free coaching for competitive exams for students from minority communities.",
    "Pension scheme for unorganised sector workers aged 18 to 40.",
]
q_extras = {"instruction": QUERY_INSTRUCTION} if extras_ok else None
_, qp, _ = call(queries, auth=auth_ok, extras=q_extras)
_, dp, _ = call(docs, auth=auth_ok)
Q, D = unit(vectors(qp)), unit(vectors(dp))
scores = Q @ D.T
for qi, q in enumerate(["Hindi farmer", "Tamil farmer"]):
    row = "  ".join(f"{s:.3f}" for s in scores[qi])
    print(f"   {q:12s} vs [PM-KISAN, coaching, pension]: {row}")
cross_ok = bool((scores.argmax(axis=1) == 0).all())
summary["cross-language works"] = "YES" if cross_ok else "NO - check instruction handling"

# ---- Summary ---------------------------------------------------------------
print("\n" + "=" * 60)
print("SUMMARY (copy into HANDOFF and .env)")
for k, val in summary.items():
    print(f"  {k:22s}: {val}")
print("=" * 60)
