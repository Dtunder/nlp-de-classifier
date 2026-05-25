from src.language_detector import detect

def test_detect_german():
    de_texts = [
        "Das ist ein großartiges Produkt.",
        "Ich bin sehr zufrieden mit dem Service.",
        "Das Essen war köstlich und die Bedienung freundlich.",
        "Eine wunderbare Erfahrung, gerne wieder.",
        "Der Film war sehr spannend und gut gemacht."
    ]

    for text in de_texts:
        result = detect(text)
        assert result["language"] == "de"
        assert result["confidence"] > 0.0

def test_detect_english():
    en_texts = [
        "This is an amazing product.",
        "I am very happy with the service.",
        "The food was delicious and the staff was friendly.",
        "Unfortunately, the delivery was very late.",
        "The device broke after two days."
    ]

    for text in en_texts:
        result = detect(text)
        assert result["language"] == "en"
        assert result["confidence"] > 0.0

def test_detect_empty_or_whitespace():
    assert detect("") == {"language": "unknown", "confidence": 0.0}
    assert detect("   ") == {"language": "unknown", "confidence": 0.0}
