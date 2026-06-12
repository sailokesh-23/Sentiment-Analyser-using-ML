from __future__ import annotations

import json
import csv
from collections import Counter, defaultdict
from pathlib import Path

from sentiment_analyser.analyzer import PROJECT_ROOT, clean_text, predict_with_loaded_model


DATA_PATH = PROJECT_ROOT / "data" / "sentiment_samples.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_model.json"
REPORTS_DIR = PROJECT_ROOT / "reports"


def read_dataset(data_path: Path = DATA_PATH) -> list[dict[str, str]]:
    with data_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows or not {"text", "label"}.issubset(rows[0]):
        raise ValueError("Dataset must contain `text` and `label` columns.")

    return rows


def split_dataset(rows: list[dict[str, str]], test_ratio: float = 0.25):
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["label"]].append(row)

    train_rows = []
    test_rows = []
    for label_rows in grouped.values():
        split_at = max(1, round(len(label_rows) * (1 - test_ratio)))
        train_rows.extend(label_rows[:split_at])
        test_rows.extend(label_rows[split_at:])

    return train_rows, test_rows


def build_model(rows: list[dict[str, str]]) -> dict[str, object]:
    labels = sorted({row["label"] for row in rows})
    vocabulary: set[str] = set()
    label_word_counts: dict[str, Counter[str]] = {label: Counter() for label in labels}
    label_document_counts = Counter(row["label"] for row in rows)

    for row in rows:
        tokens = clean_text(row["text"]).split()
        vocabulary.update(tokens)
        label_word_counts[row["label"]].update(tokens)

    return {
        "vocabulary": sorted(vocabulary),
        "labels": {
            label: {
                "prior": label_document_counts[label] / len(rows),
                "total_words": sum(label_word_counts[label].values()),
                "word_counts": dict(label_word_counts[label]),
            }
            for label in labels
        },
    }


def predict_with_model(text: str, model: dict[str, object]) -> str:
    return str(predict_with_loaded_model(text, model)["label"])


def evaluate(rows: list[dict[str, str]], model: dict[str, object]) -> dict[str, object]:
    labels = sorted(model["labels"])
    confusion = {actual: {predicted: 0 for predicted in labels} for actual in labels}
    correct = 0

    for row in rows:
        prediction = predict_with_model(row["text"], model)
        actual = row["label"]
        confusion[actual][prediction] += 1
        correct += int(prediction == actual)

    accuracy = correct / len(rows) if rows else 0.0
    return {"accuracy": round(accuracy, 4), "confusion_matrix": confusion}


def save_confusion_matrix(confusion: dict[str, dict[str, int]]) -> None:
    labels = sorted(confusion)
    lines = ["actual\\predicted," + ",".join(labels)]
    for actual in labels:
        lines.append(actual + "," + ",".join(str(confusion[actual][predicted]) for predicted in labels))
    (REPORTS_DIR / "confusion_matrix.txt").write_text("\n".join(lines), encoding="utf-8")


def train(data_path: Path = DATA_PATH) -> dict[str, object]:
    rows = read_dataset(data_path)
    train_rows, test_rows = split_dataset(rows)
    model = build_model(train_rows)
    metrics = evaluate(test_rows, model)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.write_text(json.dumps(model, indent=2), encoding="utf-8")
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_confusion_matrix(metrics["confusion_matrix"])

    return metrics


def main() -> None:
    metrics = train()
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Accuracy: {metrics['accuracy']}")
    print(f"Reports saved to: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
