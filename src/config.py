"""Central paths and settings. Everything reads from here."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "cache"
SCHEMES_JSON = DATA_DIR / "schemes.json"
CHUNKS_JSON = DATA_DIR / "chunks.json"
INDEX_NPY = CACHE_DIR / "chunk_vectors.npy"
INDEX_META = CACHE_DIR / "chunk_vectors_meta.json"
EMBED_CACHE_DB = CACHE_DIR / "embed_cache.sqlite"
MODEL_CALL_LOG = CACHE_DIR / "model_calls.log"
EVAL_DIR = ROOT / "evaluation"

# ---- Param 2 Embedding ----
# Param 2 Embedding is called through the BharatGen API only (never run locally).
# Same model either way. 2048 dims can be cut to 1024/512/256 with little loss
# (model card). Use the SAME value for index and queries.
EMBED_DIM = int(os.getenv("EMBED_DIM", "1024"))
# From the model card: queries get a task instruction, documents get none.
QUERY_INSTRUCTION = os.getenv("QUERY_INSTRUCTION", "Retrieve text based on user query.")

PARAM_API_URL = os.getenv("PARAM_API_URL", "")
PARAM_API_KEY = os.getenv("PARAM_API_KEY", "")
PARAM_MODEL = os.getenv("PARAM_MODEL", "param2-embedding")
PARAM_BATCH = int(os.getenv("PARAM_BATCH", "32"))
# Set to 0 only if the API rejects the "instruction"/"dimensions" fields (HTTP 400).
API_SEND_EXTRAS = os.getenv("API_SEND_EXTRAS", "1") == "1"

# Leave empty: the model uses the instruction mechanism above, not text prefixes.
QUERY_PREFIX = os.getenv("QUERY_PREFIX", "")
DOC_PREFIX = os.getenv("DOC_PREFIX", "")

# Offline mode: never call the API; only queries whose vectors are already in
# data/cache/embed_cache.sqlite can be searched. Switched on automatically when
# PARAM_API_KEY is empty (e.g. a fresh clone: the key is never committed).
OFFLINE_MODE = os.getenv("OFFLINE_MODE", "0") == "1" or not PARAM_API_KEY

# DEV ONLY: character n-gram hashing instead of the API, so the pipeline can be
# tested before the key arrives. It is not an AI model, but it is also useless
# across languages. MUST be 0 for the submission.
DEV_FAKE_EMBED = os.getenv("DEV_FAKE_EMBED", "0") == "1"

DEMO_QUERIES_CSV = DATA_DIR / "demo_queries.csv"

CHUNK_MAX_CHARS = 1500

# ---- Ranking rules (deterministic, no model) ----
# FAQ answers are long and generic ("how do I apply", "is there a fee"), so one
# FAQ chunk of a big scheme often beat the scheme that really fits. A small
# penalty fixes this; results are stable for any value from 0.04 to 0.10.
FAQ_PENALTY = float(os.getenv("FAQ_PENALTY", "0.05"))
# With no state chosen (and none named in the question), a national scheme applies
# to everyone, so it goes ahead of near-identical state versions (old-age pension:
# central vs Goa/Puducherry/Himachal). Re-tuned for 1,072 schemes (835 state):
# 0.02 -> 0.08, checked on both the 63 tuning and 48 held-out queries.
CENTRAL_BOOST = float(os.getenv("CENTRAL_BOOST", "0.08"))

for d in (DATA_DIR, RAW_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)
