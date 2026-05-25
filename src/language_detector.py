from langdetect import detect_langs
from langdetect.lang_detect_exception import LangDetectException

def detect(text: str) -> dict:
    """
    Detects the language of a given text.
    Returns a dictionary with 'language' and 'confidence'.
    """
    if not text.strip():
        return {"language": "unknown", "confidence": 0.0}

    try:
        langs = detect_langs(text)
        if langs:
            top_lang = langs[0]
            return {
                "language": top_lang.lang,
                "confidence": float(top_lang.prob)
            }
        return {"language": "unknown", "confidence": 0.0}
    except LangDetectException:
        return {"language": "unknown", "confidence": 0.0}
