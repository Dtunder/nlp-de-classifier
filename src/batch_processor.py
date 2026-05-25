import pandas as pd
from src.language_detector import detect
from src.classifier import classify

def process_batch(texts: list, labels: list) -> pd.DataFrame:
    """
    Processes a batch of texts by detecting their language and classifying them.
    Returns a pandas DataFrame with columns: text, predicted_label, confidence, language, error.
    """
    results = []

    for text in texts:
        row = {
            "text": text,
            "predicted_label": None,
            "confidence": None,
            "language": None,
            "error": None
        }

        try:
            # Detect language
            lang_info = detect(text)
            row["language"] = lang_info.get("language")

            # Classify
            class_info = classify(text, labels)
            row["predicted_label"] = class_info.get("label")
            row["confidence"] = class_info.get("score")

        except Exception as e:
            row["error"] = str(e)

        results.append(row)

    return pd.DataFrame(results)
