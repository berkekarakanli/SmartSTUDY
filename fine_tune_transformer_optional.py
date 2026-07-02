import json
import importlib.util
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

from evaluation_metrics import evaluate_with_reference


STATUS_PATH = Path("models/training_status.json")


def write_status(**payload):
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload["updated_at"] = datetime.now().isoformat(timespec="seconds")
    with STATUS_PATH.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def main():
    write_status(state="running", message="Paketler ve Transformer modeli hazırlanıyor...")
    ensure_training_dependencies()
    try:
        from datasets import Dataset
        from transformers import (
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
            DataCollatorForSeq2Seq,
            Seq2SeqTrainer,
            Seq2SeqTrainingArguments,
        )
    except ImportError as exc:
        write_status(
            state="error",
            message="Eksik paket var. pip install -r requirements.txt çalıştır.",
            error=str(exc),
        )
        raise SystemExit(
            "Bu opsiyonel fine-tuning scripti için şu paketler gerekir: "
            "transformers datasets sentencepiece torch. "
            f"Eksik paket: {exc}"
        )

    data_path = Path("data/training_samples.json")
    output_dir = Path("models/transformer_finetuned")
    base_model = "google/mt5-small"

    write_status(state="running", message="Eğitim verisi okunuyor...", base_model=base_model)
    with data_path.open("r", encoding="utf-8") as file:
        rows = json.load(file)

    dataset = Dataset.from_list(
        [{"source": "summarize: " + row["text"], "target": row["summary"]} for row in rows]
    ).train_test_split(test_size=0.2, seed=42)

    write_status(state="running", message="Base model indiriliyor/yükleniyor...", base_model=base_model)
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(base_model)

    def preprocess(batch):
        model_inputs = tokenizer(batch["source"], max_length=512, truncation=True)
        labels = tokenizer(text_target=batch["target"], max_length=128, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized = dataset.map(preprocess, batched=True, remove_columns=["source", "target"])
    args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        learning_rate=3e-4,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        num_train_epochs=3,
        predict_with_generate=True,
        save_total_limit=2,
        logging_steps=5,
        report_to=[],
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    )
    write_status(
        state="running",
        message="Fine-tuning çalışıyor. Bu adım bilgisayara göre uzun sürebilir...",
        base_model=base_model,
        train_examples=len(dataset["train"]),
        eval_examples=len(dataset["test"]),
    )
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    write_status(state="running", message="Model değerlendiriliyor...", model_path=str(output_dir))
    predictions = []
    for row in dataset["test"]:
        inputs = tokenizer(row["source"], return_tensors="pt", max_length=512, truncation=True)
        generated_ids = model.generate(**inputs, max_length=128, num_beams=4)
        generated = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        predictions.append(evaluate_with_reference(row["source"], row["target"], generated))

    metrics = _average_metrics(predictions)
    write_status(
        state="done",
        message="Fine-tuning tamamlandı.",
        base_model=base_model,
        model_path=str(output_dir),
        train_examples=len(dataset["train"]),
        eval_examples=len(dataset["test"]),
        metrics=metrics,
    )
    print(f"Transformer fine-tuned model kaydedildi: {output_dir}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def ensure_training_dependencies():
    required = {
        "datasets": "datasets>=2.18",
        "accelerate": "accelerate>=0.28",
        "google.protobuf": "protobuf>=4.25",
        "tiktoken": "tiktoken>=0.7",
        "sentencepiece": "sentencepiece>=0.2",
    }
    missing = [package for module, package in required.items() if not has_module(module)]
    if not missing:
        return

    write_status(
        state="running",
        message="Eksik fine-tuning paketleri otomatik kuruluyor...",
        installing=missing,
    )
    subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])


def has_module(module):
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


def _average_metrics(rows):
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: round(sum(row[key] for row in rows) / len(rows), 3) for key in keys}


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        write_status(
            state="error",
            message="Fine-tuning hata ile durdu.",
            error=str(exc),
            traceback=traceback.format_exc()[-4000:],
        )
        raise
