#!/usr/bin/env python
"""
Load the saved XGBoost mental-health text classifier and make predictions.

Usage:
    python predict.py                       # interactive: type text, get a prediction
    python predict.py "some text here"      # predict one or more texts from the command line
    python predict.py --file input.txt      # whole file is classified as one text
    python predict.py --file a.txt --file b.txt   # one prediction per file
    python predict.py --top 3 "..."         # show the top 3 classes with probabilities
"""
import argparse
import os
import re
import sys
import warnings

warnings.filterwarnings("ignore")  # silence sklearn/xgboost version-mismatch warnings

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
import nltk
from nltk.stem import PorterStemmer
from nltk.tokenize import sent_tokenize, word_tokenize

HERE = os.path.dirname(os.path.abspath(__file__))
PIPELINE_PATH = os.path.join(HERE, "xgb_pipeline.joblib")

# Tokenizer data used in training (one-time download if missing)
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

_stemmer = PorterStemmer()


# --- Preprocessing: identical to the training notebook ---------------------
def remove_patterns(text):
    # Remove URLs
    text = re.sub(r'http[s]?://\S+', '', text)
    # Remove markdown-style links
    text = re.sub(r'\[.*?\]\(.*?\)', '', text)
    # Remove handles (that start with '@')
    text = re.sub(r'@\w+', '', text)
    # Remove punctuation and other special characters
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip()


def clean_text(text: str) -> str:   
    cleaned = remove_patterns(text.lower())
    return " ".join(_stemmer.stem(str(tok)) for tok in word_tokenize(cleaned))


def numeric_features(text: str) -> list:
    return [len(text), len(sent_tokenize(text))]


class Predictor:
    def __init__(self, path=PIPELINE_PATH):
        p = joblib.load(path)
        self.model = p["model"]
        self.vectorizer = p["vectorizer"]
        self.label_encoder = p["label_encoder"]
        self.classes = list(self.label_encoder.classes_)

    def _features(self, texts):
        tfidf = self.vectorizer.transform([clean_text(t) for t in texts])
        nums = csr_matrix(np.array([numeric_features(t) for t in texts], dtype=np.float32))
        return hstack([tfidf, nums]).tocsr()

    def predict(self, texts):
        """Return a list of (label, {class: probability}) for each text."""
        probs = self.model.predict_proba(self._features(texts))
        out = []
        for row in probs:
            label = self.classes[int(np.argmax(row))]
            out.append((label, dict(zip(self.classes, row.tolist()))))
        return out


def show(text, label, probs, top):
    flat = " ".join(text.split())  # collapse newlines for a one-line preview
    preview = flat if len(flat) <= 70 else flat[:67] + "..."
    print(f"\nText: {preview}")
    print(f"Prediction: {label}")
    for cls, pr in sorted(probs.items(), key=lambda kv: -kv[1])[:top]:
        print(f"  {cls:<22} {pr:6.1%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("texts", nargs="*", help="text(s) to classify")
    ap.add_argument("--file", action="append", default=[],
                    help="file whose whole contents are classified as one text (repeat for several files)")
    ap.add_argument("--top", type=int, default=3, help="number of top classes to show (default 3)")
    args = ap.parse_args()

    print("Loading model...", file=sys.stderr)
    predictor = Predictor()

    texts = list(args.texts)
    for path in args.file:
        with open(path, encoding="utf-8") as f:
            content = f.read().strip()
        if not content:
            sys.exit(f"Error: {path} is empty")
        texts.append(content)

    if texts:
        for t, (label, probs) in zip(texts, predictor.predict(texts)):
            show(t, label, probs, args.top)
        return

    print("Model ready. Type some text and press Enter (blank line or Ctrl-D to quit).")
    while True:
        try:
            text = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            break
        label, probs = predictor.predict([text])[0]
        show(text, label, probs, args.top)


if __name__ == "__main__":
    main()
