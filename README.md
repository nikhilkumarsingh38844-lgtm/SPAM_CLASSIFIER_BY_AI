# SpamShield — Simple AI Spam Classifier

A small, beginner-friendly AI web app that predicts whether an SMS or email message is **Spam** or **Not Spam (Ham)** using Python, **scikit-learn**, and **Flask**.

## How It Works

1. **Dataset (`data/messages.csv`)** — 160 labeled example messages (80 spam, 80 normal).
2. **Feature Extraction (`TF-IDF`)** — Converts text into numbers based on word importance.
3. **AI Model (`Multinomial Naive Bayes`)** — Learns which words and phrases are more likely to appear in spam vs. normal messages.
4. **Web App (`Flask`)** — Lets you paste any message, see the prediction, confidence score, and the top words that influenced the decision.

## Quick Start

1. Open a terminal inside this folder (`e:\ANTIGRAVITY\SPAM_CLASSIFIER`).
2. Install dependencies (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```
3. *(Optional)* Train the model separately to see accuracy & metrics:
   ```bash
   python train_model.py
   ```
4. Start the web app:
   ```bash
   python app.py
   ```
5. Open your browser and go to: **http://127.0.0.1:5000**

## Project Structure

```text
SPAM_CLASSIFIER/
├── app.py                # Flask web server & prediction API
├── train_model.py        # Trains and saves the ML model
├── data/
│   └── messages.csv      # Labeled spam & ham dataset
├── model/
│   ├── spam_model.pkl    # Trained model (auto-generated)
│   └── metrics.json      # Model accuracy & stats (auto-generated)
├── templates/
│   └── index.html        # Interactive tabbed web interface
├── static/
│   ├── style.css         # Light & dark theme styling
│   └── script.js         # Live check, gauge, highlighter, bulk scan & quiz logic
└── requirements.txt      # Python dependencies
```

## Interactive Features
- **Single Checker** with live check-as-you-type toggle, animated confidence gauge, quick text signals, and inline word highlighting
- **Bulk Scanner** to scan multiple messages at once (one per line)
- **Beat the AI Quiz** game to test your spam-spotting score against the ML model
- **Light / Dark Theme** toggle and persistent **Recent Checks** history (`localStorage`)

## Ideas to Extend This Project
- Add more messages to `data/messages.csv` and re-run `python train_model.py`.
- Try comparing `MultinomialNB` with `LogisticRegression` in `train_model.py`.
- Add a CSV upload option to check multiple messages at once.
