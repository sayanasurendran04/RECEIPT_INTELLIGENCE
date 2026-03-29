"""
evaluate.py
===========
Evaluate the fine-tuned model on the CORD validation set.

Run: python evaluate.py
"""

import os
import numpy as np
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    Trainer,
    DataCollatorForTokenClassification,
)
from seqeval.metrics import classification_report

from preprocessing import get_tokenized_datasets, ID2LABEL, LABEL2ID

CHECKPOINT = os.path.join(os.path.dirname(__file__), "checkpoints", "receipt_ner")


def evaluate():
    print("Loading validation dataset...")
    _, val_ds, tokenizer = get_tokenized_datasets(max_train=1, max_val=150)

    print("Loading model from", CHECKPOINT)
    model = AutoModelForTokenClassification.from_pretrained(CHECKPOINT)

    data_collator = DataCollatorForTokenClassification(tokenizer)

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    predictions, labels, _ = trainer.predict(val_ds)
    preds_argmax = np.argmax(predictions, axis=-1)

    true_labels, pred_labels = [], []
    for pred_row, label_row in zip(preds_argmax, labels):
        row_true, row_pred = [], []
        for p, l in zip(pred_row, label_row):
            if l == -100:
                continue
            row_true.append(ID2LABEL[l])
            row_pred.append(ID2LABEL[p])
        true_labels.append(row_true)
        pred_labels.append(row_pred)

    print("\n=== Evaluation Report ===")
    print(classification_report(true_labels, pred_labels))


if __name__ == "__main__":
    evaluate()
