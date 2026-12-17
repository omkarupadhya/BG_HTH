"""Find a state/UT named in the question (deterministic word list, no model).

Only explicit names count: a question written in Tamil does NOT imply Tamil Nadu.
Values are the state names used in data/schemes.json.
"""
import re

# Latin-script names (matched as whole words, case-insensitive)
_LATIN = {
    "Andhra Pradesh": ["andhra pradesh", "andhra"], "Arunachal Pradesh": ["arunachal"],
    "Assam": ["assam"], "Bihar": ["bihar"], "Chhattisgarh": ["chhattisgarh", "chattisgarh"],
    "Goa": ["goa"], "Gujarat": ["gujarat"], "Haryana": ["haryana"],
    "Himachal Pradesh": ["himachal"], "Jharkhand": ["jharkhand"], "Karnataka": ["karnataka"],
    "Kerala": ["kerala"], "Madhya Pradesh": ["madhya pradesh"],
    "Maharashtra": ["maharashtra"], "Manipur": ["manipur"], "Meghalaya": ["meghalaya"],
    "Mizoram": ["mizoram"], "Nagaland": ["nagaland"], "Odisha": ["odisha", "orissa"],
    "Punjab": ["punjab"], "Rajasthan": ["rajasthan"], "Sikkim": ["sikkim"],
    "Tamil Nadu": ["tamil nadu", "tamilnadu"], "Telangana": ["telangana"],
    "Tripura": ["tripura"], "Uttar Pradesh": ["uttar pradesh"],
    "Uttarakhand": ["uttarakhand", "uttaranchal"], "West Bengal": ["west bengal", "bengal"],
    "Andaman and Nicobar": ["andaman"], "Chandigarh": ["chandigarh"],
    "Dadra": ["dadra"], "Daman": ["daman"], "Delhi": ["delhi"],
    "Jammu and Kashmir": ["jammu", "kashmir"], "Ladakh": ["ladakh"],
    "Lakshadweep": ["lakshadweep"], "Puducherry": ["puducherry", "pondicherry"],
}
# Indian-script names (substring match: covers case endings like राजस्थान-में, ગુજરાત-માં)
_INDIC = {
    "Uttar Pradesh": ["उत्तर प्रदेश", "यूपी"], "Madhya Pradesh": ["मध्य प्रदेश", "एमपी"],
    "Rajasthan": ["राजस्थान", "રાજસ્થાન"], "Bihar": ["बिहार", "বিহার"],
    "Jharkhand": ["झारखंड", "झारखण्ड"], "Chhattisgarh": ["छत्तीसगढ़"],
    "Haryana": ["हरियाणा", "ਹਰਿਆਣਾ"], "Himachal Pradesh": ["हिमाचल"],
    "Uttarakhand": ["उत्तराखंड", "उत्तराखण्ड"], "Delhi": ["दिल्ली"],
    "Punjab": ["पंजाब", "ਪੰਜਾਬ"], "Gujarat": ["गुजरात", "ગુજરાત"],
    "Maharashtra": ["महाराष्ट्र"], "Goa": ["गोवा", "गोंय"],
    "Odisha": ["ओडिशा", "उड़ीसा", "ଓଡ଼ିଶା", "ଓଡିଶା"],
    "West Bengal": ["पश्चिम बंगाल", "পশ্চিমবঙ্গ", "পশ্চিম বঙ্গ"],
    "Assam": ["असम", "অসম", "আসাম"], "Tripura": ["त्रिपुरा", "ত্রিপুরা"],
    "Tamil Nadu": ["तमिलनाडु", "தமிழ்நா", "தமிழ் நா"], "Kerala": ["केरल", "കേരള"],
    "Karnataka": ["कर्नाटक", "ಕರ್ನಾಟಕ"], "Telangana": ["तेलंगाना", "తెలంగాణ"],
    "Andhra Pradesh": ["आंध्र प्रदेश", "ఆంధ్రప్రదేశ్", "ఆంధ్ర ప్రదేశ్", "ఆంధ్ర"],
    "Puducherry": ["पुडुचेरी", "புதுச்சேரி"], "Jammu and Kashmir": ["जम्मू", "कश्मीर"],
    "Ladakh": ["लद्दाख"], "Manipur": ["मणिपुर"], "Meghalaya": ["मेघालय"],
    "Sikkim": ["सिक्किम"], "Mizoram": ["मिजोरम"], "Nagaland": ["नागालैंड"],
    "Arunachal Pradesh": ["अरुणाचल"],
}
# Abbreviations only in capitals ("UP", "MP"), so "set up" is not Uttar Pradesh.
_ABBR = {"Uttar Pradesh": re.compile(r"\bU\.?P\b"), "Madhya Pradesh": re.compile(r"\bM\.?P\b")}
_LATIN_RE = [(st, re.compile(r"\b(" + "|".join(map(re.escape, names)) + r")\b", re.I))
             for st, names in _LATIN.items()]


def detect_state(text):
    """Return the one state named in the text, or None (none, or more than one)."""
    found = {st for st, rx in _LATIN_RE if rx.search(text)}
    found |= {st for st, rx in _ABBR.items() if rx.search(text)}
    found |= {st for st, names in _INDIC.items() if any(n in text for n in names)}
    return found.pop() if len(found) == 1 else None
