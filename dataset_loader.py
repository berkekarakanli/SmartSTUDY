import csv
import json
from pathlib import Path


BASE_DATA_PATH = Path("data/training_samples.json")
EXTERNAL_DATA_DIR = Path("data/external")

REPORT_DATASETS = [
    {
        "name": "Turkish XLSum",
        "source": "Hugging Face",
        "type": "Metin",
        "target": "Alt-metin ve Özet",
        "expected_examples": "40.000+",
        "files": ("turkish_xlsum.jsonl", "turkish_xlsum.json", "turkish_xlsum.csv"),
    },
    {
        "name": "TR-News",
        "source": "Kaggle",
        "type": "Metin",
        "target": "Haber Metni ve Başlık",
        "expected_examples": "50.000+",
        "files": ("tr_news.jsonl", "tr_news.json", "tr_news.csv"),
    },
    {
        "name": "IMDB Reviews",
        "source": "Kaggle",
        "type": "Metin",
        "target": "Pozitif/Negatif Duygu",
        "expected_examples": "50.000",
        "files": ("imdb_reviews.jsonl", "imdb_reviews.json", "imdb_reviews.csv"),
    },
]


def load_training_samples(limit_per_dataset=1200):
    samples = _load_base_samples()
    dataset_status = []

    for dataset in REPORT_DATASETS:
        loaded_rows = _load_external_dataset(dataset, limit_per_dataset)
        samples.extend(loaded_rows)
        dataset_status.append(
            {
                "name": dataset["name"],
                "source": dataset["source"],
                "type": dataset["type"],
                "target": dataset["target"],
                "expected_examples": dataset["expected_examples"],
                "loaded_examples": len(loaded_rows),
                "state": "active" if loaded_rows else "waiting_for_file",
            }
        )

    return samples, dataset_status


def _load_base_samples():
    if not BASE_DATA_PATH.exists():
        return []
    with BASE_DATA_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def _load_external_dataset(dataset, limit):
    EXTERNAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for filename in dataset["files"]:
        path = EXTERNAL_DATA_DIR / filename
        if path.exists():
            rows = _read_rows(path)
            return _convert_rows(dataset["name"], rows, limit)
    return []


def _read_rows(path):
    if path.suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))
    if path.suffix == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if isinstance(payload, list):
        return payload
    for key in ("data", "rows", "train"):
        if isinstance(payload.get(key), list):
            return payload[key]
    return []


def _convert_rows(dataset_name, rows, limit):
    samples = []
    for row in rows:
        sample = _row_to_sample(dataset_name, row)
        if sample:
            samples.append(sample)
        if len(samples) >= limit:
            break
    return samples


def _row_to_sample(dataset_name, row):
    lowered = {str(key).lower(): value for key, value in row.items()}

    if dataset_name == "Turkish XLSum":
        text = _first(lowered, "text", "article", "document", "content", "metin")
        summary = _first(lowered, "summary", "ozet", "özet", "target")
        title = _first(lowered, "title", "başlık", "baslik") or "Turkish XLSum"
    elif dataset_name == "TR-News":
        text = _first(lowered, "text", "content", "article", "news", "metin", "haber")
        summary = _first(lowered, "title", "headline", "başlık", "baslik")
        title = summary or "TR-News"
    else:
        text = _first(lowered, "review", "text", "comment", "yorum", "content")
        sentiment = _first(lowered, "sentiment", "label", "target", "duygu")
        if not text or not sentiment:
            return None
        summary = f"Bu yorumun duygu etiketi {sentiment} olarak sınıflandırılmıştır."
        title = "IMDB Reviews Duygu Analizi"

    if not text or not summary:
        return None
    if len(str(text).split()) < 20:
        return None
    return {"title": str(title), "text": str(text), "summary": str(summary)}


def _first(row, *keys):
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return value
    return None
