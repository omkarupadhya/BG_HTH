"""Yojana Khoj: find government schemes in your own language.

Run: streamlit run src/app.py
The only AI model used: Param 2 Embedding (via embed_client.embed).
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from search import SchemeSearch  # noqa: E402

st.set_page_config(page_title="Yojana Khoj | योजना खोज", page_icon="🔎", layout="wide")

# Hand-written UI labels (no translation model is used anywhere).
UI = {
    "English": {"title": "Find government schemes for you",
                "sub": "Describe your situation in any Indian language. We find the "
                       "schemes that fit, even if they are written in another language.",
                "box": "Describe your need", "btn": "Search",
                "filters": "Filters (optional)", "level": "Scheme type",
                "state": "Your state", "any": "Any", "why": "Why this matched",
                "src": "Full details on myScheme", "none": "No schemes found.",
                "examples": "Try an example"},
    "हिन्दी": {"title": "अपने लिए सरकारी योजनाएँ खोजें",
              "sub": "अपनी स्थिति किसी भी भारतीय भाषा में लिखें। हम सही योजनाएँ "
                     "खोजेंगे, भले ही वे किसी दूसरी भाषा में लिखी हों।",
              "box": "अपनी ज़रूरत लिखें", "btn": "खोजें",
              "filters": "फ़िल्टर (वैकल्पिक)", "level": "योजना का प्रकार",
              "state": "आपका राज्य", "any": "कोई भी", "why": "यह क्यों मिला",
              "src": "myScheme पर पूरी जानकारी", "none": "कोई योजना नहीं मिली।",
              "examples": "उदाहरण आज़माएँ"},
}

EXAMPLES = [
    "मेरे पति की मृत्यु हो गई है, घर चलाने के लिए मदद चाहिए",
    "I am a small farmer and need money every year for seeds and fertiliser",
    "எனக்கு சொந்தமாக சிறு தொழில் தொடங்க கடன் வேண்டும்",
    "मी गरोदर आहे, मला सरकारकडून काही मदत मिळेल का?",
    "আমি একজন ছাত্রী, কলেজের পড়ার খরচের জন্য বৃত্তি চাই",
    "I sell vegetables on a cart and need a small loan",
]


@st.cache_resource
def get_engine():
    return SchemeSearch()


lang = st.sidebar.radio("Language / भाषा", list(UI))
t = UI[lang]
engine = get_engine()

st.title("🔎 " + t["title"])
st.caption(t["sub"])

with st.sidebar:
    st.subheader(t["filters"])
    level = st.selectbox(t["level"], [t["any"], "Central", "State"])
    states = sorted({s["state"] for s in engine.schemes.values() if s["state"]})
    state = st.selectbox(t["state"], [t["any"]] + states)
    k = st.slider("Results", 3, 10, 5)
    st.divider()
    st.caption("Powered by BharatGen Param 2 Embedding. Scheme data: myScheme "
               "(myscheme.gov.in), Government of India.")

st.write(t["examples"] + ":")
cols = st.columns(3)
for i, ex in enumerate(EXAMPLES):
    if cols[i % 3].button(ex[:45] + ("…" if len(ex) > 45 else ""), key=f"ex{i}"):
        st.session_state["q"] = ex

query = st.text_area(t["box"], key="q", height=90)

if st.button(t["btn"], type="primary") and query.strip():
    with st.spinner("..."):
        try:
            results = engine.search(
                query, k=k,
                level=None if level == t["any"] else level,
                state=None if state == t["any"] else state)
        except Exception as e:  # e.g. API down after the event
            st.error(f"Search failed: {e}")
            results = []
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
                st.markdown("**Benefits:** " + s["sections"]["Benefits"][:400])
            with st.expander(f"{t['why']} ({r['matched_label']})"):
                st.write(r["matched_text"])
            st.link_button(t["src"], s["source_url"])
