import os
import pytest
from src.classifier import classify
from src.batch_processor import process_batch
from fastapi.testclient import TestClient
from src.api import app

# Ensure mock model is used for tests
os.environ["USE_MOCK_MODEL"] = "true"

def test_classify_mock_schema():
    labels = ["positive", "negative", "neutral"]
    result = classify("Das ist gut", labels)

    assert "label" in result
    assert "score" in result
    assert result["label"] in labels
    assert isinstance(result["score"], float)
    assert 0.0 <= result["score"] <= 1.0

def test_classify_empty():
    labels = ["positive", "negative"]
    result = classify("", labels)
    assert result == {"label": None, "score": 0.0}

def test_process_batch():
    texts = ["Das ist gut", "This is bad"]
    labels = ["positive", "negative"]

    df = process_batch(texts, labels)

    assert len(df) == 2
    assert "text" in df.columns
    assert "predicted_label" in df.columns
    assert "confidence" in df.columns
    assert "language" in df.columns
    assert "error" in df.columns

    assert df.iloc[0]["text"] == "Das ist gut"
    assert df.iloc[0]["language"] == "de"
    assert df.iloc[0]["predicted_label"] in labels

    assert df.iloc[1]["text"] == "This is bad"
    assert df.iloc[1]["language"] == "en"
    assert df.iloc[1]["predicted_label"] in labels

# API Tests
client = TestClient(app)

def test_api_classify():
    response = client.post("/classify", json={
        "text": "Das ist großartig",
        "labels": ["positive", "negative"]
    })
    assert response.status_code == 200
    data = response.json()
    assert "label" in data
    assert "score" in data

def test_api_classify_batch():
    response = client.post("/classify/batch", json={
        "texts": ["Das ist großartig", "This is bad"],
        "labels": ["positive", "negative"]
    })
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 2
    assert "predicted_label" in data[0]
    assert "language" in data[0]

def test_api_detect_language():
    response = client.post("/detect-language", json={
        "text": "Das ist großartig"
    })
    assert response.status_code == 200
    data = response.json()
    assert "language" in data
    assert data["language"] == "de"
