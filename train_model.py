"""
Train a simple AI Spam Classifier using TF-IDF and Multinomial Naive Bayes.
Run: python train_model.py
"""

import csv
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "messages.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "spam_model.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"


def load_dataset(csv_path: Path):
    messages = []
    labels = []
    with csv_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            labels.append(row["label"].strip().lower())
            messages.append(row["message"].strip())
    return messages, labels


def train_and_save_model():
    messages, labels = load_dataset(DATA_PATH)

    # Split data: 80% for training, 20% for testing
    X_train, X_test, y_train, y_test = train_test_split(
        messages,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    # Simple 2-step ML pipeline: text -> numbers (TF-IDF) -> Naive Bayes classifier
    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                ),
            ),
            ("classifier", MultinomialNB(alpha=0.5)),
        ]
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    metrics = {
        "accuracy": round(accuracy * 100, 1),
        "total_messages": len(messages),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "spam_count": labels.count("spam"),
        "ham_count": labels.count("ham"),
        "algorithm": "Multinomial Naive Bayes",
        "vectorizer": "TF-IDF (1-2 grams)",
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Dataset loaded: {len(messages)} messages ({metrics['spam_count']} spam, {metrics['ham_count']} ham)")
    print(f"Test Accuracy: {metrics['accuracy']}%")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))
    print("Confusion Matrix [ham, spam]:")
    print(confusion_matrix(y_test, predictions, labels=["ham", "spam"]))
    print(f"\nSaved model to: {MODEL_PATH}")

    return model, metrics


if __name__ == "__main__":
    train_and_save_model()
