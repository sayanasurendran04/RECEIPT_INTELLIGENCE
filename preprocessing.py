"""
preprocessing.py
================
Load and preprocess the CORD dataset from Hugging Face.
Returns tokenized inputs ready for token-classification fine-tuning.
"""

import json
import os
from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_CHECKPOINT = "distilbert-base-uncased"
MODEL = MODEL_CHECKPOINT
MAX_LEN = 512
SAVE_DIR = "processed_data"

LABELS = [
    "O",
    "B-VENDOR", "I-VENDOR",
    "B-DATE",   "I-DATE",
    "B-TOTAL",  "I-TOTAL",
    "B-ITEM",   "I-ITEM",
    "B-PRICE",  "I-PRICE",
]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL  = {i: l for i, l in enumerate(LABELS)}


def parse_ground_truth(example):
    """Parse CORD v2 ground_truth JSON → words + BIO ner_tags."""
    try:
        gt = json.loads(example["ground_truth"])
        gt_parse = gt.get("gt_parse", {})
    except Exception:
        return {"words": [], "ner_tags": []}

    words    = []
    ner_tags = []

    def process_field(tag, value):
        tag = tag.upper()
        if tag not in [l.split("-")[-1] for l in LABELS]:
            tag = "ITEM"          # fallback for unknown fields
        if isinstance(value, str):
            tokens = value.split()
            for i, t in enumerate(tokens):
                words.append(t)
                ner_tags.append(f"B-{tag}" if i == 0 else f"I-{tag}")
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    for k, v in item.items():
                        process_field(k, str(v))
                elif isinstance(item, str):
                    process_field(tag, item)

    for field, value in gt_parse.items():
        process_field(field, value)

    return {"words": words, "ner_tags": ner_tags}


def tokenize_and_align(example, tokenizer):
    """Tokenize words and align BIO labels to sub-word tokens."""
    words    = example.get("words", [])
    ner_tags = example.get("ner_tags", [])

    if not words:
        words    = ["[PAD]"]
        ner_tags = ["O"]

    tokenized = tokenizer(
        words,
        truncation=True,
        is_split_into_words=True,
        padding="max_length",
        max_length=MAX_LEN,
    )

    word_ids  = tokenized.word_ids(batch_index=0)
    label_ids = []
    prev_wid  = None

    for wid in word_ids:
        if wid is None:
            label_ids.append(-100)
        elif wid != prev_wid:
            tag = ner_tags[wid] if wid < len(ner_tags) else "O"
            label_ids.append(LABEL2ID.get(tag, 0))
        else:
            label_ids.append(-100)
        prev_wid = wid

    # Pad / truncate labels to exactly MAX_LEN
    label_ids = label_ids[:MAX_LEN]
    label_ids += [-100] * (MAX_LEN - len(label_ids))
    tokenized["labels"] = label_ids
    return tokenized


def get_tokenized_datasets(max_train=400, max_val=100):
    print("Loading dataset...")
    ds_train = load_dataset("naver-clova-ix/cord-v2", split="train")
    ds_val   = load_dataset("naver-clova-ix/cord-v2", split="validation")

    ds_train = ds_train.select(range(min(max_train, len(ds_train))))
    ds_val   = ds_val.select(range(min(max_val,   len(ds_val))))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)

    print("Parsing ground truth...")
    ds_train = ds_train.map(parse_ground_truth)
    ds_val   = ds_val.map(parse_ground_truth)

    print("Tokenizing...")
    train_tok = ds_train.map(
        lambda ex: tokenize_and_align(ex, tokenizer),
        remove_columns=ds_train.column_names,
    )
    val_tok = ds_val.map(
        lambda ex: tokenize_and_align(ex, tokenizer),
        remove_columns=ds_val.column_names,
    )

    os.makedirs(SAVE_DIR, exist_ok=True)
    train_tok.save_to_disk(f"{SAVE_DIR}/train")
    val_tok.save_to_disk(f"{SAVE_DIR}/val")
    print(f"Saved processed data to {SAVE_DIR}/")

    return train_tok, val_tok, tokenizer


if __name__ == "__main__":
    get_tokenized_datasets()