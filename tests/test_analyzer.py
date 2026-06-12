import unittest

from sentiment_analyser.analyzer import clean_text
from sentiment_analyser.emotion import count_emotions


class AnalyzerTests(unittest.TestCase):
    def test_clean_text_removes_urls_mentions_and_punctuation(self):
        text = "I LOVE this!!! Visit https://example.com @user #wow"
        self.assertEqual(clean_text(text), "love visit")

    def test_count_emotions_finds_known_words(self):
        counts = count_emotions("I feel happy and attracted")
        self.assertGreaterEqual(sum(counts.values()), 1)


if __name__ == "__main__":
    unittest.main()
