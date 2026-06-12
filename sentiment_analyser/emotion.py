from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from sentiment_analyser.analyzer import PROJECT_ROOT, clean_text


DEFAULT_LEXICON_PATH = PROJECT_ROOT / "data" / "emotions.txt"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "reports" / "emotions.png"


def load_emotion_lexicon(path: Path = DEFAULT_LEXICON_PATH) -> dict[str, str]:
    lexicon: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        cleaned = line.replace(",", "").replace("'", "").strip()
        if not cleaned or ":" not in cleaned:
            continue
        word, emotion = cleaned.split(":", maxsplit=1)
        lexicon[word.strip()] = emotion.strip()
    return lexicon


def count_emotions(text: str, lexicon_path: Path = DEFAULT_LEXICON_PATH) -> Counter[str]:
    lexicon = load_emotion_lexicon(lexicon_path)
    words = clean_text(text).split()
    return Counter(lexicon[word] for word in words if word in lexicon)


def save_emotion_chart(counts: Counter[str], output_path: Path = DEFAULT_OUTPUT_PATH) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not counts:
        counts = Counter({"no emotion keywords found": 1})

    try:
        import matplotlib.pyplot as plt

        labels, values = zip(*counts.most_common())
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(labels, values, color="#4f8fc0")
        ax.set_title("Emotion Keyword Counts")
        ax.set_xlabel("Emotion")
        ax.set_ylabel("Count")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(output_path, dpi=160)
        plt.close(fig)
        return output_path
    except ModuleNotFoundError:
        fallback_path = output_path.with_suffix(".txt")
        lines = [f"{emotion}: {count}" for emotion, count in counts.most_common()]
        fallback_path.write_text("\n".join(lines), encoding="utf-8")
        return fallback_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Count emotion keywords in a text file.")
    parser.add_argument("--file", type=Path, required=True, help="Path to a UTF-8 text file.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Chart output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    counts = count_emotions(args.file.read_text(encoding="utf-8"))
    output_path = save_emotion_chart(counts, args.output)
    print(dict(counts))
    print(f"Chart saved to: {output_path}")


if __name__ == "__main__":
    main()
