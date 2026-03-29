"""
predict.py
==========
Load the fine-tuned model and run inference on a receipt image or raw OCR text.
"""

import os
from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification
from PIL import Image

CHECKPOINT = os.path.join(os.path.dirname(__file__), "checkpoints", "receipt_ner")
_MODEL_PATH = CHECKPOINT if os.path.isdir(CHECKPOINT) else "distilbert-base-uncased"


def get_pipeline():
    return pipeline(
        "token-classification",
        model=_MODEL_PATH,
        aggregation_strategy="simple",
        device=-1,
    )


def ocr_from_image(image: Image.Image) -> list:
    try:
        import pytesseract
        text = pytesseract.image_to_string(image, config="--psm 6")
        words = [w.strip() for line in text.splitlines()
                 for w in line.split() if w.strip()]
        return words
    except ImportError:
        raise RuntimeError(
            "pytesseract not installed. Run: pip install pytesseract\n"
            "Also install tesseract-ocr: https://github.com/UB-Mannheim/tesseract/wiki"
        )


def aggregate_entities(ner_output: list) -> dict:
    extracted = {
        "vendor": [],
        "date": [],
        "total": [],
        "items": [],
        "prices": [],
    }

    type_map = {
        "VENDOR": "vendor",
        "DATE":   "date",
        "TOTAL":  "total",
        "ITEM":   "items",
        "PRICE":  "prices",
    }

    for entity in ner_output:
        label = entity["entity_group"].upper()
        word  = entity["word"].strip()
        key   = type_map.get(label)
        if key:
            if isinstance(extracted[key], list):
                extracted[key].append(word)
            else:
                if not extracted[key] or entity["score"] > 0.5:
                    extracted[key] = word

    for field in ["vendor", "date", "total"]:
        val = extracted[field]
        if isinstance(val, list):
            extracted[field] = " ".join(val) if val else ""

    return extracted


def extract_from_words(words: list) -> dict:
    nlp = get_pipeline()
    text = " ".join(words)
    raw_output = nlp(text)
    result = aggregate_entities(raw_output)
    result["raw_entities"] = raw_output
    return result


def extract_from_image(image: Image.Image) -> dict:
    words = ocr_from_image(image)
    result = extract_from_words(words)
    result["ocr_words"] = words
    return result


def extract_from_text(text: str) -> dict:
    words = text.split()
    return extract_from_words(words)


if __name__ == "__main__":
    sample_words = [
        "PARIS", "BAGUETTE", "CAFE",
        "Date:", "2024-03-15",
        "Coffee", "$3.50",
        "Croissant", "$2.75",
        "TOTAL", "$6.25",
    ]
    result = extract_from_words(sample_words)
    import json
    print(json.dumps(result, indent=2))
