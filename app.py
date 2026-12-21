"""
Simple Flask web app for the AI Spam Email / SMS Classifier.
Run: python app.py
"""

import json
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request

from train_model import METRICS_PATH, MODEL_PATH, train_and_save_model

app = Flask(__name__)


def load_model_and_metrics():
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        return train_and_save_model()
    model = joblib.load(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return model, metrics


model, metrics = load_model_and_metrics()


def get_top_keywords(message: str, limit: int = 5):
    """Return words/phrases in the message that most influenced the Naive Bayes prediction."""
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    vec = vectorizer.transform([message])
    feature_names = vectorizer.get_feature_names_out()
    classes = list(classifier.classes_)
    spam_idx = classes.index("spam")
    ham_idx = classes.index("ham")

    # Positive score pushes toward "spam", negative pushes toward "ham"
    log_odds = classifier.feature_log_prob_[spam_idx] - classifier.feature_log_prob_[ham_idx]

    keywords = []
    for col_idx, weight in zip(vec.indices, vec.data):
        impact = float(weight * log_odds[col_idx])
        if abs(impact) < 0.05:
            continue
        keywords.append(
            {
                "word": str(feature_names[col_idx]),
                "direction": "spam" if impact > 0 else "ham",
                "score": round(abs(impact), 2),
            }
        )

    keywords.sort(key=lambda item: item["score"], reverse=True)
    return keywords[:limit]


def classify_message(message: str):
    """Run the trained ML pipeline on a single message and return rich details."""
    classes = list(model.classes_)
    probabilities = model.predict_proba([message])[0]
    spam_prob = float(probabilities[classes.index("spam")])
    ham_prob = float(probabilities[classes.index("ham")])

    is_spam = spam_prob >= 0.5
    confidence = spam_prob if is_spam else ham_prob

    return {
        "message": message,
        "label": "Spam" if is_spam else "Not Spam",
        "is_spam": is_spam,
        "confidence": round(confidence * 100, 1),
        "spam_probability": round(spam_prob * 100, 1),
        "ham_probability": round(ham_prob * 100, 1),
        "keywords": get_top_keywords(message),
    }


@app.route("/")
def index():
    return render_template("index.html", metrics=metrics)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or request.form.get("message") or "").strip()

    if not message:
        return jsonify({"error": "Please enter a message to check."}), 400

    return jsonify(classify_message(message))


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    data = request.get_json(silent=True) or {}
    raw_messages = data.get("messages") or []
    messages = [str(m).strip() for m in raw_messages if str(m).strip()][:50]

    if not messages:
        return jsonify({"error": "Please enter at least one message (one per line)."}), 400

    results = [classify_message(msg) for msg in messages]
    spam_count = sum(1 for item in results if item["is_spam"])

    return jsonify(
        {
            "total": len(results),
            "spam_count": spam_count,
            "ham_count": len(results) - spam_count,
            "results": results,
        }
    )


if __name__ == "__main__":
    print("SpamShield is running at http://127.0.0.1:5000")
    app.run(debug=False, port=5000)
