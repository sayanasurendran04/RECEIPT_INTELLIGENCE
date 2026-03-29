# Document Information Extraction & QA System

## Project Structure
```
receipt_extraction_system/
├── data/
│   └── preprocessing.py        # CORD dataset loading & preprocessing
├── model/
│   ├── train.py                 # Fine-tuning script (DistilBERT + LoRA or token-cls)
│   ├── predict.py               # Inference / extraction
│   └── evaluate.py             # Precision, recall, F1 evaluation
├── storage/
│   └── db.py                    # JSON + SQLite storage layer
├── api/
│   └── main.py                  # FastAPI REST API (/extract, /query)
├── qa/
│   └── qa_engine.py             # Question answering over extracted data
├── ui/
│   └── app.py                   # Streamlit UI
├── requirements.txt
└── README.md
```

## Setup Instructions
```bash
pip install -r requirements.txt

# Train (optional – pretrained checkpoint included)
python model/train.py

# Start API
uvicorn api.main:app --reload --port 8000

# Start UI (in another terminal)
streamlit run ui/app.py
```

## System Architecture
- **Model**: DistilBERT fine-tuned for token classification (NER) on CORD dataset
- **Fine-tuning**: Hugging Face Trainer API with optional LoRA (PEFT)
- **Storage**: SQLite for structured records; raw JSON files per receipt
- **API**: FastAPI with /extract and /query endpoints
- **QA**: Retrieved record + GPT-3.5/local LLM answering over structured JSON
- **UI**: Streamlit for upload, display, and interactive querying
