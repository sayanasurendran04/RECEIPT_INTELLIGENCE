"""
train.py
========
Fine-tune DistilBERT for token classification (NER) on CORD.
"""

import os
import numpy as np
from transformers import (
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification,
)
from seqeval.metrics import f1_score

from preprocessing import (
    get_tokenized_datasets,
    LABEL2ID, ID2LABEL,
    MODEL_CHECKPOINT,
)

USE_LORA   = False
OUTPUT_DIR = "./checkpoints/receipt_ner"
EPOCHS     = 5
BATCH_SIZE = 16
LR         = 3e-5


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    true_labels, true_preds = [], []
    for pred_row, label_row in zip(predictions, labels):
        row_true, row_pred = [], []
        for p, l in zip(pred_row, label_row):
            if l == -100:
                continue
            row_true.append(ID2LABEL[l])
            row_pred.append(ID2LABEL[p])
        true_labels.append(row_true)
        true_preds.append(row_pred)

    return {"f1": f1_score(true_labels, true_preds)}


def build_model(num_labels):
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_CHECKPOINT,
        num_labels=num_labels,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    if USE_LORA:
        from peft import get_peft_model, LoraConfig, TaskType
        lora_config = LoraConfig(
            task_type=TaskType.TOKEN_CLS,
            r=8,
            lora_alpha=16,
            lora_dropout=0.1,
            target_modules=["q_lin", "v_lin"],
            bias="none",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    return model


def train():
    print("Loading datasets...")
    train_ds, val_ds, tokenizer = get_tokenized_datasets(
        max_train=400, max_val=100
    )

    model = build_model(num_labels=len(LABEL2ID))
    data_collator = DataCollatorForTokenClassification(tokenizer)

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LR,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=20,
        push_to_hub=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("Starting fine-tuning...")
    trainer.train()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Model saved to {OUTPUT_DIR}")

    results = trainer.evaluate()
    print("Final eval results:", results)


if __name__ == "__main__":
    train()