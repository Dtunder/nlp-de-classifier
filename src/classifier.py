import os
import random

_classifier = None

def get_classifier():
    global _classifier
    if _classifier is None:
        from transformers import pipeline
        _classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    return _classifier

def classify(text: str, labels: list) -> dict:
    """
    Classifies the given text into one of the provided labels using a zero-shot model.
    Returns a dictionary with 'label' and 'score'.
    """
    if not text.strip() or not labels:
        return {"label": None, "score": 0.0}

    use_mock = os.environ.get("USE_MOCK_MODEL", "false").lower() == "true"

    if use_mock:
        return {
            "label": random.choice(labels),
            "score": round(random.uniform(0.5, 0.99), 4)
        }

    classifier = get_classifier()
    result = classifier(text, labels)

    # result structure: {'sequence': '...', 'labels': ['label1', 'label2'], 'scores': [0.9, 0.1]}
    # return the highest scored label
    return {
        "label": result["labels"][0],
        "score": result["scores"][0]
    }
