# Sentiment Analyser ML Project

A small, trainable sentiment analysis project inspired by
`attreyabhatt/Sentiment-Analysis`.

The project combines two ideas:

- A dependency-free Multinomial Naive Bayes sentiment classifier.
- Emotion keyword analysis using the reference `emotions.txt` lexicon.

## Project Structure

```text
sentiment_analyser/
  data/
    sentiment_samples.csv   # starter labelled dataset
    emotions.txt            # emotion lexicon from the reference project
    sample_text.txt          # sample input text from the reference project
  models/                   # trained model output
  reports/                  # charts and metrics output
  sentiment_analyser/
    analyzer.py             # shared preprocessing and prediction helpers
    emotion.py              # emotion counting and charting
    train.py                # train and evaluate the ML model
    predict.py              # predict from CLI text or a text file
  tests/
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
```

The core sentiment model uses only the Python standard library. Install
`requirements.txt` only if you want matplotlib charts.

## Train the model

```bash
python -m sentiment_analyser.train
```

This saves:

- `models/sentiment_model.json`
- `reports/metrics.json`
- `reports/confusion_matrix.txt`

## Predict sentiment

Analyze inline text:

```bash
python -m sentiment_analyser.predict --text "I love this product, it works beautifully"
```

Analyze a text file:

```bash
python -m sentiment_analyser.predict --file data/sample_text.txt
```

## Emotion chart

Create a chart from a text file using the emotion lexicon:

```bash
python -m sentiment_analyser.emotion --file data/sample_text.txt
```

This saves `reports/emotions.png`.

## Notes

If matplotlib is not installed, the emotion command saves
`reports/emotions.txt` instead.

The included CSV is intentionally small so the project runs immediately. For a
stronger model, replace `data/sentiment_samples.csv` with a larger labelled
dataset that has `text` and `label` columns.
