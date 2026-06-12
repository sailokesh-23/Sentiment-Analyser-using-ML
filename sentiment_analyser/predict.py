from __future__ import annotations

import argparse
import json
from pathlib import Path

from sentiment_analyser.analyzer import predict_sentiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict sentiment for text.")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--text", help="Text to analyze.")
    input_group.add_argument("--file", type=Path, help="Path to a UTF-8 text file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    text = args.text if args.text is not None else args.file.read_text(encoding="utf-8")
    print(json.dumps(predict_sentiment(text), indent=2))


if __name__ == "__main__":
    main()
