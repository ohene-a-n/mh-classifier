#!/usr/bin/env python
"""
HTTP server for the XGBoost mental-health text classifier.

Run:
    python server.py                 # serves on http://127.0.0.1:8000
    python server.py --port 9000 --host 0.0.0.0
    gunicorn -b 0.0.0.0:8000 server:app   # production (what the Dockerfile runs)

Environment:
    API_KEY      if set, POST /predict requires header  X-API-Key: <value>
    CORS_ORIGIN  allowed browser origin (default *)
    PORT         port to listen on (default 8000)

Endpoints:
    GET  /health     -> {"status": "ok", "labels": [...]}
    POST /predict    -> label probabilities

    Request body (JSON), either:
        {"text": "I can't stop worrying about everything"}
        {"texts": ["first text", "second text"]}

    Response for {"text": ...}:
        {"prediction": "Anxiety",
         "probabilities": {"Anxiety": 0.97, "Bipolar": 0.001, ...}}

    Response for {"texts": [...]}:
        {"results": [{"text": ..., "prediction": ..., "probabilities": {...}}, ...]}
"""
import argparse
import hmac
import os

from flask import Flask, jsonify, request

from predict import Predictor

MAX_BATCH = 100
MAX_CHARS = 20_000          # per text; keeps one request from hogging the CPU
API_KEY = os.environ.get("API_KEY")  # if set, /predict requires header X-API-Key

app = Flask(__name__)
app.json.sort_keys = False  # keep probabilities ordered most -> least likely
predictor = Predictor()  # loaded once at startup


def _result(label, probs):
    # Sort labels from most to least likely
    ordered = dict(sorted(probs.items(), key=lambda kv: -kv[1]))
    return {"prediction": label, "probabilities": ordered}


@app.get("/health")
def health():
    return jsonify(status="ok", labels=predictor.classes)


@app.before_request
def check_key():
    if API_KEY and request.path == "/predict":
        given = request.headers.get("X-API-Key", "")
        if not hmac.compare_digest(given, API_KEY):
            return jsonify(error="Missing or invalid X-API-Key header"), 401


@app.after_request
def cors(resp):
    # Allow a browser front end on another origin to call the API
    resp.headers["Access-Control-Allow-Origin"] = os.environ.get("CORS_ORIGIN", "*")
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, X-API-Key"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp


@app.route("/predict", methods=["OPTIONS"])
def predict_preflight():
    return "", 204


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error='Send a JSON body like {"text": "..."} or {"texts": ["...", "..."]}'), 400

    if "text" in data:
        text = data["text"]
        if not isinstance(text, str) or not text.strip():
            return jsonify(error='"text" must be a non-empty string'), 400
        if len(text) > MAX_CHARS:
            return jsonify(error=f"Text longer than {MAX_CHARS} characters"), 400
        label, probs = predictor.predict([text])[0]
        return jsonify(_result(label, probs))

    if "texts" in data:
        texts = data["texts"]
        if (not isinstance(texts, list) or not texts
                or not all(isinstance(t, str) and t.strip() for t in texts)):
            return jsonify(error='"texts" must be a non-empty list of non-empty strings'), 400
        if len(texts) > MAX_BATCH:
            return jsonify(error=f"At most {MAX_BATCH} texts per request"), 400
        if any(len(t) > MAX_CHARS for t in texts):
            return jsonify(error=f"Each text must be at most {MAX_CHARS} characters"), 400
        results = [{"text": t, **_result(label, probs)}
                   for t, (label, probs) in zip(texts, predictor.predict(texts))]
        return jsonify(results=results)

    return jsonify(error='Body must contain "text" or "texts"'), 400


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Serve the mental-health classifier over HTTP")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    args = ap.parse_args()
    app.run(host=args.host, port=args.port)
