import json
import math
import random
from pathlib import Path

from dataset_loader import load_training_samples
from nlp_utils import content_words, dot, keyword_counter, sentence_features, sigmoid, split_sentences


MODEL_PATH = Path("models/ml_sentence_ranker.json")
FEATURE_NAMES = [
    "bias",
    "length",
    "position",
    "keyword_density",
    "title_overlap",
    "domain_term",
    "has_number",
    "ends_strong",
]


def rouge_like(sentence, summary):
    sentence_words = set(content_words(sentence))
    summary_words = set(content_words(summary))
    if not sentence_words or not summary_words:
        return 0.0
    overlap = len(sentence_words & summary_words)
    precision = overlap / len(sentence_words)
    recall = overlap / len(summary_words)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def build_examples(samples):
    examples = []
    for sample in samples:
        sentences = split_sentences(sample["text"])
        corpus_keywords = keyword_counter(sample["text"])
        labels = []
        for index, sentence in enumerate(sentences):
            label = 1 if rouge_like(sentence, sample["summary"]) >= 0.22 else 0
            labels.append(label)
            examples.append((
                sentence_features(sentence, index, len(sentences), sample["title"], corpus_keywords),
                label,
            ))
        if sentences and sum(labels) == 0:
            best_index = max(range(len(sentences)), key=lambda i: rouge_like(sentences[i], sample["summary"]))
            features = sentence_features(sentences[best_index], best_index, len(sentences), sample["title"], corpus_keywords)
            examples.append((features, 1))
    return examples


def split_examples(examples, test_ratio=0.25, seed=42):
    positives = [example for example in examples if example[1] == 1]
    negatives = [example for example in examples if example[1] == 0]
    rng = random.Random(seed)
    rng.shuffle(positives)
    rng.shuffle(negatives)

    positive_test_size = max(1, int(len(positives) * test_ratio))
    negative_test_size = max(1, int(len(negatives) * test_ratio))
    test_examples = positives[:positive_test_size] + negatives[:negative_test_size]
    train_examples = positives[positive_test_size:] + negatives[negative_test_size:]
    rng.shuffle(train_examples)
    rng.shuffle(test_examples)
    return train_examples, test_examples


def train(examples, epochs=700, learning_rate=0.08):
    weights = {name: 0.0 for name in FEATURE_NAMES}
    for _ in range(epochs):
        for features, label in examples:
            prediction = sigmoid(dot(weights, features))
            error = label - prediction
            for name in FEATURE_NAMES:
                weights[name] += learning_rate * error * features.get(name, 0.0)
    return weights


def choose_threshold(weights, examples):
    best_threshold = 0.5
    best_f1 = -1
    for step in range(25, 76, 5):
        threshold = step / 100
        metrics = evaluate(weights, examples, threshold=threshold)
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_threshold = threshold
    return best_threshold


def evaluate(weights, examples, threshold=0.5):
    correct = 0
    loss = 0.0
    true_positive = 0
    false_positive = 0
    false_negative = 0
    for features, label in examples:
        prediction = sigmoid(dot(weights, features))
        predicted_label = 1 if prediction >= threshold else 0
        correct += int(predicted_label == label)
        true_positive += int(predicted_label == 1 and label == 1)
        false_positive += int(predicted_label == 1 and label == 0)
        false_negative += int(predicted_label == 0 and label == 1)
        prediction = min(max(prediction, 1e-8), 1 - 1e-8)
        loss += -(label * math.log(prediction) + (1 - label) * math.log(1 - prediction))
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {
        "examples": len(examples),
        "threshold": threshold,
        "accuracy": round(correct / max(len(examples), 1), 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "loss": round(loss / max(len(examples), 1), 3),
    }


def main():
    samples, dataset_status = load_training_samples()

    examples = build_examples(samples)
    train_examples, test_examples = split_examples(examples)
    weights = train(train_examples)
    threshold = choose_threshold(weights, train_examples)
    metrics = {
        "total_examples": len(examples),
        "positive_examples": sum(1 for _, label in examples if label == 1),
        "negative_examples": sum(1 for _, label in examples if label == 0),
        "train": evaluate(weights, train_examples, threshold=threshold),
        "test": evaluate(weights, test_examples, threshold=threshold),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "model_type": "logistic_sentence_ranker",
                "description": "Weakly-supervised extractive summarization model trained on Turkish lesson-note samples.",
                "training_setup": {
                    "split": "75% train / 25% test",
                    "seed": 42,
                    "decision_threshold": threshold,
                    "labeling": "A sentence is positive when its ROUGE-like overlap with the reference summary is high.",
                },
                "report_alignment": {
                    "models": ["TextRank", "BERT", "T5"],
                    "datasets": dataset_status,
                },
                "weights": weights,
                "metrics": metrics,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Model kaydedildi: {MODEL_PATH}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
