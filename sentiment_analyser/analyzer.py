from __future__ import annotations

import re
import string
import json
import math
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_model.json"

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for",
    "from", "has", "have", "i", "in", "is", "it", "its", "of", "on", "or",
    "that", "the", "this", "to", "was", "were", "will", "with", "you",
    "your",
}


def clean_text(text: str) -> str:
    """Normalize text for model training and prediction."""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+|#\w+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = [word for word in text.split() if word not in STOP_WORDS]
    return " ".join(tokens)


def load_model(model_path: Path = DEFAULT_MODEL_PATH):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run `python -m sentiment_analyser.train` first."
        )
    return json.loads(model_path.read_text(encoding="utf-8"))


def predict_with_loaded_model(text: str, model: dict[str, object]) -> dict[str, object]:
    tokens = clean_text(text).split()
    token_counts = Counter(tokens)
    vocabulary_size = max(1, len(model["vocabulary"]))
    scores: dict[str, float] = {}

    for label, label_model in model["labels"].items():
        log_score = math.log(label_model["prior"])
        total_words = label_model["total_words"]
        word_counts = label_model["word_counts"]

        for token, count in token_counts.items():
            smoothed_probability = (
                word_counts.get(token, 0) + 1
            ) / (total_words + vocabulary_size)
            log_score += count * math.log(smoothed_probability)

        scores[label] = log_score

    max_score = max(scores.values())
    exp_scores = {label: math.exp(score - max_score) for label, score in scores.items()}
    normalizer = sum(exp_scores.values())
    probabilities = {
        label: round(score / normalizer, 4)
        for label, score in sorted(exp_scores.items())
    }
    prediction = max(probabilities, key=probabilities.get)

    return {"label": prediction, "scores": probabilities}


def predict_sentiment(text: str, model_path: Path = DEFAULT_MODEL_PATH) -> dict[str, object]:
    return predict_with_loaded_model(text, load_model(model_path))
