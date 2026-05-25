# NLP DE/EN Classifier

Zero-shot classification via Transformers (mocked in CI). FastAPI + Streamlit. Batch mode with error tolerance.

## Installation

```bash
pip install -r requirements.txt
```

## Running the API

```bash
uvicorn src.api:app --reload
```

## Running the UI

```bash
streamlit run app.py
```

## Testing

```bash
PYTHONPATH=. USE_MOCK_MODEL=true pytest tests/
```

## Mocking the Model

To run the application without loading the actual zero-shot classification model (e.g., for faster testing or CI/CD pipelines), set the `USE_MOCK_MODEL` environment variable:

```bash
USE_MOCK_MODEL=true uvicorn src.api:app --reload
```
