from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import json

from src.language_detector import detect
from src.classifier import classify
from src.batch_processor import process_batch

app = FastAPI(title="NLP DE/EN Classifier API")

class SingleClassifyRequest(BaseModel):
    text: str
    labels: List[str]

class BatchClassifyRequest(BaseModel):
    texts: List[str]
    labels: List[str]

class DetectLanguageRequest(BaseModel):
    text: str

@app.post("/classify")
async def api_classify(request: SingleClassifyRequest):
    try:
        result = classify(request.text, request.labels)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/classify/batch")
async def api_classify_batch(request: BatchClassifyRequest):
    try:
        df = process_batch(request.texts, request.labels)
        # return as a list of dictionaries
        return df.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/detect-language")
async def api_detect_language(request: DetectLanguageRequest):
    try:
        result = detect(request.text)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
