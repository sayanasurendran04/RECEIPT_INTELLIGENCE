"""
main.py
=======
FastAPI REST API for the receipt extraction system.

Run:
  uvicorn main:app --reload --port 8000

Swagger UI: http://localhost:8000/docs
"""

import sys, os
sys.path.append(os.path.dirname(__file__))

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import io

from predict import extract_from_image, extract_from_text
from db import save_receipt, get_receipt, list_receipts, init_db
from qa_engine import answer

app = FastAPI(
    title="Receipt Extraction API",
    description="Extract structured info from receipts and answer questions about them.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501", "*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def startup():
    init_db()


class QueryRequest(BaseModel):
    receipt_id: str
    question: str
    mode: str = "rule"
    api_key: Optional[str] = None
    ollama_model: str = "mistral"


class ExtractionResponse(BaseModel):
    receipt_id: str
    vendor: str
    date: str
    total: str
    items: list
    prices: list
    filename: str


class QueryResponse(BaseModel):
    receipt_id: str
    question: str
    answer: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/extract", response_model=ExtractionResponse)
async def extract(
    file: Optional[UploadFile] = File(None),
    text: Optional[str] = Form(None),
):
    if file is None and not text:
        raise HTTPException(status_code=400, detail="Provide either 'file' or 'text'.")

    filename = ""

    if file is not None:
        if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported file type: {file.content_type}. Use JPEG or PNG."
            )
        from PIL import Image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        result = extract_from_image(image)
        filename = file.filename or "uploaded_image"
    else:
        result = extract_from_text(text)
        filename = "text_input"

    receipt_id = save_receipt(result, filename=filename)

    return ExtractionResponse(
        receipt_id=receipt_id,
        vendor=result.get("vendor", ""),
        date=result.get("date", ""),
        total=result.get("total", ""),
        items=result.get("items", []),
        prices=result.get("prices", []),
        filename=filename,
    )


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    record = get_receipt(req.receipt_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Receipt {req.receipt_id} not found.")

    response_text = answer(
        question=req.question,
        record=record,
        mode=req.mode,
        api_key=req.api_key,
        ollama_model=req.ollama_model,
    )

    return QueryResponse(
        receipt_id=req.receipt_id,
        question=req.question,
        answer=response_text,
    )


@app.get("/receipts")
def get_receipts(limit: int = 20):
    return list_receipts(limit=limit)


@app.get("/receipts/{receipt_id}")
def get_single_receipt(receipt_id: str):
    record = get_receipt(receipt_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Receipt not found.")
    return record
