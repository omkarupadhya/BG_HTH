"""Turn crawled myScheme pages (markdown) into data/schemes.json.

Usage: python src/build_dataset.py data/raw/crawl_*.json

Each input file is a JSON list (or {"data": [...]}) of pages with
"markdown" and "metadata" (sourceURL/url, title, description, keywords).
Source: myScheme (https://www.myscheme.gov.in), Government of India.
"""
import json
import re
import sys
from datetime import date

from config import SCHEMES_JSON

SECTIONS = ["Details", "Benefits", "Eligibility", "Exclusions",
            "Application Process", "Documents Required",
            "Frequently Asked Questions"]
NOISE = re.compile(r"^#+\s*(You |Your mobile|Something went wrong|It seems|Apply Now|"
                   r"Check Eligibility|Are you sure)", re.I)
STOP = ("Was this helpful?", "### Sources And References", "#### News and Updates")

STATES = ["Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
          "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka",
          "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya",
          "Mizoram", "Nagaland", "Odisha", "Punjab", "Rajasthan", "Sikkim",
          "Tamil Nadu", "Telangana", "Tripura", "Uttar Pradesh", "Uttarakhand",
          "West Bengal", "Andaman and Nicobar", "Chandigarh", "Dadra", "Daman",
          "Delhi", "Jammu and Kashmir", "Ladakh", "Lakshadweep", "Puducherry"]


def _clean(text):
    lines = [l for l in text.splitlines() if not NOISE.match(l.strip())]
    text = "\n".join(lines)
    text = re.sub(r"\*\*", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_page(md, meta):
    url = (meta.get("sourceURL") or meta.get("url") or "").split("?")[0].rstrip("/")
    if "/schemes/" not in url or meta.get("statusCode", 200) != 200:
        return None
    slug = url.rsplit("/", 1)[-1]
    title = meta.get("ogTitle") or meta.get("title") or ""
    if isinstance(title, list):
        title = title[0]
    title = title.strip()
    if not title or title.lower().startswith("page not found"):
        return None

    # Header block: "Check Eligibility - ...\n\n### <nodal>\n\n# <title>\n<tags>\n### Details"
    nodal, tags = "", []
    m = re.search(r"Check Eligibility -[^\n]*\n\n###\s*([^\n]+)\n\n#\s+([^\n]+)\n(.*?)\n###\s*Details",
                  md, re.S)
    if m:
        nodal = m.group(1).strip()
        title = m.group(2).strip() or title
        tags = [t.strip() for t in m.group(3).splitlines()
                if t.strip() and t.strip() != "Sign in to apply" and not t.startswith("#")]
    if not tags:  # fall back to page keywords
        kw = meta.get("keywords") or ""
        if isinstance(kw, list):
            kw = kw[0]
        skip = {title.lower(), slug.lower(), "myscheme"}
        tags = [k.strip() for k in kw.split(",")
                if k.strip() and k.strip().lower() not in skip
                and "scheme" not in k.lower()]

    # Sections: first occurrence of each known heading
    sections = {}
    for name in SECTIONS:
        hm = re.search(r"^###\s*" + re.escape(name) + r"\s*$", md, re.M)
        if not hm:
            continue
        rest = md[hm.end():]
        end = len(rest)
        nxt = re.search(r"^###\s*(" + "|".join(map(re.escape, SECTIONS)) + r")\s*$",
                        rest, re.M)
        if nxt:
            end = nxt.start()
        for s in STOP:
            p = rest.find(s)
            if 0 <= p < end:
                end = p
        body = _clean(rest[:end])
        if body:
            sections[name] = body

    if not sections:
        return None

    desc = meta.get("ogDescription") or meta.get("description") or ""
    if isinstance(desc, list):
        desc = desc[0]
    desc = desc.split(", GovAI Store")[0].strip()

    blob = f"{title} {nodal} {desc} {sections.get('Details', '')[:400]}"
    state = next((s for s in STATES if s.lower() in blob.lower()), "")
    level = "State" if state else "Central"

    return {
        "slug": slug,
        "title": title,
        "description": desc,
        "nodal": nodal,
        "level": level,
        "state": state,
        "tags": tags,
        "sections": sections,
        "language": "en",
        "source_url": url,
        "fetched_at": date.today().isoformat(),
    }


def load_pages(path):
    d = json.load(open(path, encoding="utf-8"))
    if isinstance(d, dict):
        d = d.get("data") or d.get("pages") or []
    return d


def main(paths):
    schemes = {}
    if SCHEMES_JSON.exists():
        for s in json.load(open(SCHEMES_JSON, encoding="utf-8")):
            schemes[s["slug"]] = s
    for p in paths:
        for page in load_pages(p):
            rec = parse_page(page.get("markdown", ""), page.get("metadata", {}))
            if rec:
                schemes[rec["slug"]] = rec
    out = sorted(schemes.values(), key=lambda s: s["title"])
    json.dump(out, open(SCHEMES_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"saved {len(out)} schemes -> {SCHEMES_JSON}")


if __name__ == "__main__":
    main(sys.argv[1:])
