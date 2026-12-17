"""Yojana Khoj: find government schemes in your own language.

Run: streamlit run src/app.py
The only AI model used: Param 2 Embedding (via embed_client.embed).

Live mode (PARAM_API_KEY set): any question is embedded through the BharatGen API.
Offline mode (no key, e.g. a fresh clone, or after the API closed): the ~180
ready-made questions whose vectors are committed in data/cache still work.
"""
import difflib
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from config import DEMO_QUERIES_CSV, OFFLINE_MODE  # noqa: E402
from embed_client import NotCachedError, is_cached  # noqa: E402
from precompute_queries import all_ready_queries  # noqa: E402
from search import SchemeSearch  # noqa: E402

st.set_page_config(page_title="Yojana Khoj | योजना खोज", page_icon="🔎", layout="wide")

# Hand-written UI labels (no translation model is used anywhere).
UI = {
    "English": {
        "title": "Find government schemes for you",
        "sub": "Describe your situation in any Indian language. We find the schemes "
               "that fit, even if they are written in another language.",
        "box": "Describe your need", "btn": "Search",
        "filters": "Filters (optional)", "level": "Scheme type",
        "state": "Your state", "any": "Any", "why": "Why this matched",
        "src": "Full details on myScheme", "none": "No schemes found.",
        "examples": "Try an example", "ready": "Ready-made questions",
        "ready_help": "These work even without the API.", "lang": "Language of question",
        "pick": "Pick a question", "mic": "On a phone? Tap the 🎤 on your keyboard to "
        "speak instead of typing (your phone turns speech into text; this app never "
        "receives audio).",
        "live": "Live search: any question works.",
        "offline": "Offline mode: the live search API is not available here, so only "
                   "ready-made questions can be searched.",
        "notcached": "This exact question can't be searched offline. Live search needs "
                     "the BharatGen Param 2 API, which is not available in this copy of "
                     "the app (the API key is private, and the hackathon API closed on "
                     "17 Dec 2026 at 9 pm). Try a similar ready-made question:",
        "spinner": "Searching with Param 2 Embedding…",
        "benefits": "Benefits", "results_for": "Results for",
        "detected": "State found in your question: {}. Showing central schemes and "
                    "schemes of {} (choose another state in the sidebar to change).",
    },
    "हिन्दी": {
        "title": "अपने लिए सरकारी योजनाएँ खोजें",
        "sub": "अपनी स्थिति किसी भी भारतीय भाषा में लिखें। हम सही योजनाएँ खोजेंगे, "
               "भले ही वे किसी दूसरी भाषा में लिखी हों।",
        "box": "अपनी ज़रूरत लिखें", "btn": "खोजें",
        "filters": "फ़िल्टर (वैकल्पिक)", "level": "योजना का प्रकार",
        "state": "आपका राज्य", "any": "कोई भी", "why": "यह क्यों मिला",
        "src": "myScheme पर पूरी जानकारी", "none": "कोई योजना नहीं मिली।",
        "examples": "उदाहरण आज़माएँ", "ready": "तैयार सवाल",
        "ready_help": "ये API के बिना भी चलते हैं।", "lang": "सवाल की भाषा",
        "pick": "सवाल चुनें", "mic": "फ़ोन पर हैं? टाइप करने की जगह कीबोर्ड का 🎤 दबाकर "
        "बोलें (आपका फ़ोन आवाज़ को टेक्स्ट में बदलता है; यह ऐप आवाज़ नहीं लेता)।",
        "live": "लाइव खोज: कोई भी सवाल पूछें।",
        "offline": "ऑफ़लाइन मोड: लाइव खोज API यहाँ उपलब्ध नहीं है, इसलिए सिर्फ़ तैयार "
                   "सवाल खोजे जा सकते हैं।",
        "notcached": "यह सवाल ऑफ़लाइन नहीं खोजा जा सकता। लाइव खोज के लिए BharatGen "
                     "Param 2 API चाहिए, जो ऐप की इस कॉपी में उपलब्ध नहीं है। "
                     "मिलता-जुलता तैयार सवाल आज़माएँ:",
        "spinner": "Param 2 Embedding से खोज हो रही है…",
        "benefits": "लाभ", "results_for": "इसके नतीजे",
        "detected": "आपके सवाल में राज्य मिला: {}। केंद्र की योजनाएँ और {} की योजनाएँ "
                    "दिखाई जा रही हैं (बदलने के लिए साइडबार में राज्य चुनें)।",
    },
}

LANG_NAMES = {"en": "English", "hi": "हिन्दी", "hinglish": "Hinglish", "ta": "தமிழ்",
              "te": "తెలుగు", "bn": "বাংলা", "mr": "मराठी", "gu": "ગુજરાતી",
              "kn": "ಕನ್ನಡ", "ml": "മലയാളം", "pa": "ਪੰਜਾਬੀ"}


@st.cache_resource
def get_engine():
    return SchemeSearch()


@st.cache_data
def get_ready():
    """Ready-made questions that really have a cached vector (checked, no API call)."""
    df = all_ready_queries()
    df = df[is_cached(list(df["query"]))].reset_index(drop=True)
    demo = pd.read_csv(DEMO_QUERIES_CSV)
    examples = [q for q in demo[demo.example == 1]["query"] if q in set(df["query"])]
    return df, examples


def set_query(q, run=True):
    st.session_state["q"] = q
    st.session_state["run"] = run


lang = st.sidebar.radio("Language / भाषा", list(UI))
t = UI[lang]
engine = get_engine()
ready, examples = get_ready()
offline = OFFLINE_MODE or st.session_state.get("api_down", False)

st.title("🔎 " + t["title"])
st.caption(t["sub"])
(st.warning if offline else st.success)(t["offline"] if offline else t["live"])

with st.sidebar:
    st.subheader(t["filters"])
    level = st.selectbox(t["level"], [t["any"], "Central", "State"])
    states = sorted({s["state"] for s in engine.schemes.values() if s["state"]})
    state = st.selectbox(t["state"], [t["any"]] + states)
    k = st.slider("Results", 3, 10, 5)
    st.divider()
    st.subheader(t["ready"])
    st.caption(t["ready_help"])
    langs = [l for l in LANG_NAMES if l in set(ready["language"])]
    pick_lang = st.selectbox(t["lang"], langs, format_func=LANG_NAMES.get)
    opts = list(ready[ready.language == pick_lang]["query"])
    st.selectbox(t["pick"], opts, index=None, key="ready_pick",
                 on_change=lambda: set_query(st.session_state["ready_pick"]))
    st.divider()
    st.caption(f"{len(engine.schemes):,} schemes · Powered by BharatGen Param 2 "
               "Embedding. Scheme data: myScheme (myscheme.gov.in), Government of India.")

st.write(t["examples"] + ":")
cols = st.columns(3)
for i, ex in enumerate(examples):
    cols[i % 3].button(ex[:45] + ("…" if len(ex) > 45 else ""), key=f"ex{i}",
                       on_click=set_query, args=(ex,), use_container_width=True)

query = st.text_area(t["box"], key="q", height=90)
st.caption("📱 " + t["mic"])
clicked = st.button(t["btn"], type="primary")
run = (clicked or st.session_state.pop("run", False)) and query.strip()


def show_results(results):
    if not results:
        st.info(t["none"])
    for r in results:
        s = r["scheme"]
        with st.container(border=True):
            st.markdown(f"### {s['title']}")
            meta = " · ".join(x for x in [s["nodal"], s["level"], s["state"]] if x)
            st.caption(f"{meta}  |  match {r['score']:.2f}")
            if s.get("tags"):
                st.write(" ".join(f"`{x}`" for x in s["tags"][:6]))
            st.write(s["description"])
            if s["sections"].get("Benefits"):
                st.markdown(f"**{t['benefits']}:** " + s["sections"]["Benefits"][:400])
            with st.expander(f"{t['why']} ({r['matched_label']})"):
                st.write(r["matched_text"])
            st.link_button(t["src"], s["source_url"])


def suggest(q, n=5):
    """Closest ready-made questions by plain string similarity (no model)."""
    pool = list(ready["query"])
    close = difflib.get_close_matches(q, pool, n=n, cutoff=0.3)
    return close or pool[:n]


if run:
    try:
        with st.spinner(t["spinner"]):
            results = engine.search(query, k=k,
                                    level=None if level == t["any"] else level,
                                    state=None if state == t["any"] else state)
        st.markdown(f"**{t['results_for']}:** {query}")
        if engine.last_detected_state:
            st.info("📍 " + t["detected"].format(engine.last_detected_state,
                                                engine.last_detected_state))
        show_results(results)
    except Exception as e:  # NotCachedError, or the API is unreachable / switched off
        if not isinstance(e, NotCachedError):
            st.session_state["api_down"] = True
        st.warning(t["notcached"])
        for i, sq in enumerate(suggest(query)):
            st.button(sq, key=f"sug{i}", on_click=set_query, args=(sq,))
