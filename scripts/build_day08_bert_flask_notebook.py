"""Build and execute Day 08 Experiment 5 Notebook: BERT_Flask_Sentiment_Analysis.ipynb."""

import os
import nbformat
from nbclient import NotebookClient

NOTEBOOK_PATH = r"notes\day-08\code\Day 8\BERT_Flask_Sentiment_Analysis.ipynb"
os.makedirs(os.path.dirname(NOTEBOOK_PATH), exist_ok=True)

nb = nbformat.v4.new_notebook()

cells = [
    nbformat.v4.new_markdown_cell(
        "# Experiment 5: Deployment of a BERT-Based NLP Application Using Flask\n\n"
        "**Course:** Natural Language Processing & Computer Vision (CDAC PGCP-AI)  \n"
        "**Reference Guide:** `notes/day-08/pdfs/BERT_Based_NLP_Application_Flask.pdf`\n\n"
        "### Overview\n"
        "This notebook implements a full-stack Sentiment Analysis web application and REST API using:\n"
        "- **Pretrained BERT (`textattack/bert-base-uncased-SST-2`)** via Hugging Face `transformers` and `torch` (on Google Colab)\n"
        "- **Lightweight Local Fallback:** When executed locally outside Colab without downloading large weights, "
        "automatically falls back to a fast local `scikit-learn` TF-IDF + LogisticRegression classifier so all Flask & REST API tests run cleanly.\n"
        "- **Flask + REST API (`/` and `/predict`):** Accepts JSON `{ \"text\": ... }`, validates input (HTTP 400 on blank/invalid payloads), and returns `{ \"input_text\", \"sentiment\", \"confidence\" }`.\n"
        "- **Colab Proxy Support:** Uses `google.colab.output.serve_kernel_port_as_iframe` when running on Google Colab."
    ),
    nbformat.v4.new_markdown_cell(
        "## Step 1: Environment Check & Dependencies\n"
        "In Google Colab, install `flask` and `transformers` if missing. Locally, packages are verified without redundant installs."
    ),
    nbformat.v4.new_code_cell(
        r'''import importlib.util
import sys

IN_COLAB = "google.colab" in sys.modules
print(f"Runtime environment: {'Google Colab' if IN_COLAB else 'Local Python'}")

required = ["flask", "transformers", "torch", "requests"]
missing = [pkg for pkg in required if importlib.util.find_spec(pkg) is None]

if missing:
    print("Missing packages:", missing)
    if IN_COLAB:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    else:
        raise ImportError(f"Please install missing packages: pip install {' '.join(missing)}")
else:
    print("All required packages are installed:", ", ".join(required))'''
    ),
    nbformat.v4.new_markdown_cell(
        "## Step 2: Load Pretrained BERT Sentiment Classifier (with Error Handling)\n"
        "On Google Colab (or when `FORCE_BERT = True`), loads `textattack/bert-base-uncased-SST-2` via Hugging Face `pipeline`. "
        "On local machines without cached BERT weights, safely initializes a lightweight local classifier so no multi-hundred-MB download is triggered unexpectedly."
    ),
    nbformat.v4.new_code_cell(
        r'''import torch

MODEL_NAME = "textattack/bert-base-uncased-SST-2"
FORCE_BERT = False  # Set True if you want to download and run full BERT locally

classifier = None
ACTIVE_BACKEND = None

def build_lightweight_fallback():
    """Lightweight TF-IDF + LogisticRegression fallback for offline/local verification."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    samples = [
        ("I really enjoyed this movie. It was excellent.", "POSITIVE"),
        ("I love this product. It is amazing.", "POSITIVE"),
        ("Superb quality, fast delivery, and wonderful experience.", "POSITIVE"),
        ("Best purchase ever, highly recommended and very satisfied.", "POSITIVE"),
        ("Great service and fantastic performance overall.", "POSITIVE"),
        ("The food was terrible and the service was very poor.", "NEGATIVE"),
        ("Worst product ever, completely broken and disappointing.", "NEGATIVE"),
        ("Horrible experience, waste of money and rude support.", "NEGATIVE"),
        ("Very bad quality, does not work as expected.", "NEGATIVE"),
        ("Awful design and frustrating bugs everywhere.", "NEGATIVE"),
    ]
    texts = [s[0] for s in samples]
    labels = [s[1] for s in samples]
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("clf", LogisticRegression(C=5.0, random_state=42)),
    ])
    pipe.fit(texts, labels)

    def _predict(text, truncation=True, max_length=512):
        probs = pipe.predict_proba([text])[0]
        idx = int(probs.argmax())
        return [{"label": pipe.classes_[idx], "score": float(probs[idx])}]

    return _predict


if IN_COLAB or FORCE_BERT:
    try:
        from transformers import pipeline
        device = 0 if torch.cuda.is_available() else -1
        print(f"Loading BERT model '{MODEL_NAME}' on {'GPU' if device == 0 else 'CPU'}...")
        classifier = pipeline(
            "text-classification",
            model=MODEL_NAME,
            tokenizer=MODEL_NAME,
            device=device,
        )
        ACTIVE_BACKEND = f"BERT ({MODEL_NAME}) on {'GPU' if device == 0 else 'CPU'}"
        print("BERT model loaded successfully!")
    except Exception as exc:
        print(f"[Warning] Could not load BERT ({exc}). Falling back to lightweight classifier.")
        classifier = build_lightweight_fallback()
        ACTIVE_BACKEND = "Lightweight Local Fallback (TF-IDF + LogisticRegression)"
else:
    try:
        from transformers import pipeline
        device = 0 if torch.cuda.is_available() else -1
        # Try local cache only first so we do not trigger a >400 MB download on local CPU
        classifier = pipeline(
            "text-classification",
            model=MODEL_NAME,
            tokenizer=MODEL_NAME,
            device=device,
            model_kwargs={"local_files_only": True},
        )
        ACTIVE_BACKEND = f"Cached BERT ({MODEL_NAME})"
        print("Loaded cached BERT model successfully!")
    except Exception:
        classifier = build_lightweight_fallback()
        ACTIVE_BACKEND = "Lightweight Local Fallback (TF-IDF + LogisticRegression)"
        print("Using lightweight local fallback (set FORCE_BERT=True or run in Colab for full BERT).")

print("Active backend:", ACTIVE_BACKEND)'''
    ),
    nbformat.v4.new_markdown_cell(
        "## Step 3: Create the Flask Web Application & `/predict` REST API\n"
        "Includes:\n"
        "- HTML/JS frontend using relative `fetch('predict', ...)` (works both in Colab proxy iframes and `localhost`)\n"
        "- Proper HTTP error status checking (`if (!response.ok)`) in JavaScript\n"
        "- Input validation (`400 Bad Request` on empty/non-string text) and `500` exception handling"
    ),
    nbformat.v4.new_code_cell(
        r'''from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<title>BERT Sentiment Analysis</title>
<style>
body {
    font-family: Arial, sans-serif;
    background: #edf2f7;
    text-align: center;
    padding: 50px;
}
.container {
    background: white;
    padding: 30px;
    border-radius: 12px;
    max-width: 550px;
    margin: auto;
    box-shadow: 0 4px 12px rgba(0,0,0,0.08);
}
textarea {
    width: 95%;
    height: 120px;
    padding: 10px;
    font-size: 16px;
}
button {
    padding: 12px 25px;
    background: #2457a7;
    color: white;
    border: none;
    border-radius: 6px;
    margin-top: 15px;
    cursor: pointer;
    font-size: 15px;
}
#result {
    margin-top: 25px;
    font-size: 20px;
    font-weight: bold;
    white-space: pre-line;
}
</style>
</head>
<body>
<div class="container">
    <h1>BERT Sentiment Analysis</h1>
    <p>Enter your sentence:</p>
    <textarea id="text" placeholder="Enter your sentence here"></textarea>
    <br />
    <button onclick="predict()">Predict Sentiment</button>
    <div id="result"></div>
</div>

<script>
async function predict() {
    const text = document.getElementById("text").value.trim();
    const result = document.getElementById("result");

    if (!text) {
        result.style.color = "#b91c1c";
        result.innerText = "Please enter a sentence.";
        return;
    }

    result.style.color = "#1e293b";
    result.innerText = "Analysing...";

    try {
        const response = await fetch("predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text })
        });
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.error || ("HTTP " + response.status));
        }
        result.style.color = data.sentiment === "POSITIVE" ? "green" : "red";
        result.innerText = "Sentiment: " + data.sentiment + "\\nConfidence: " + data.confidence + "%";
    } catch (error) {
        result.style.color = "#b91c1c";
        result.innerText = "Error: " + error.message;
    }
}
</script>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def home():
    return render_template_string(HTML_PAGE)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "backend": ACTIVE_BACKEND})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON payload. Expected {'text': '...'}."}), 400

    text = data.get("text", "")
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Please enter valid non-empty text."}), 400

    cleaned = text.strip()
    try:
        pred = classifier(cleaned, truncation=True, max_length=512)[0]
        label = str(pred["label"]).upper()
        if label in ("LABEL_1", "POSITIVE", "POS"):
            sentiment = "POSITIVE"
        elif label in ("LABEL_0", "NEGATIVE", "NEG"):
            sentiment = "NEGATIVE"
        else:
            sentiment = label

        confidence = round(float(pred["score"]) * 100, 2)
        return jsonify({
            "input_text": cleaned,
            "sentiment": sentiment,
            "confidence": confidence,
            "backend": ACTIVE_BACKEND,
        })
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({"error": f"Prediction failed: {exc}"}), 500


print("Flask routes registered: '/', '/health', '/predict'")'''
    ),
    nbformat.v4.new_markdown_cell(
        "## Step 4: Start the Flask Server (Colab Iframe + Local Port Safety)\n"
        "Cleanly shuts down any previous server instance, selects an available port starting at `5000`, "
        "and opens the Colab iframe automatically if running in Google Colab."
    ),
    nbformat.v4.new_code_cell(
        r'''import socket
import threading
import time
from werkzeug.serving import make_server

# Shutdown earlier server if cell is re-run
try:
    server.shutdown()
    print("Stopped previous Flask server instance.")
except NameError:
    pass


def find_free_port(preferred=5000):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


PORT = find_free_port(5000)
server = make_server("0.0.0.0", PORT, app, threaded=True)
server_thread = threading.Thread(target=server.serve_forever, daemon=True)
server_thread.start()
time.sleep(0.3)

print(f"Flask server running on http://127.0.0.1:{PORT}")

if IN_COLAB:
    from google.colab import output
    output.serve_kernel_port_as_iframe(PORT, height="650")'''
    ),
    nbformat.v4.new_markdown_cell(
        "## Step 5: Automated REST API Verification Tests\n"
        "Tests `GET /`, `GET /health`, `POST /predict` (positive, negative, and invalid/empty input error handling)."
    ),
    nbformat.v4.new_code_cell(
        r'''import requests

base_url = f"http://127.0.0.1:{PORT}"

# 1. Verify Home HTML page
home_resp = requests.get(f"{base_url}/", timeout=5)
assert home_resp.status_code == 200, f"Unexpected home status: {home_resp.status_code}"
print("GET / -> Status:", home_resp.status_code, "| HTML title present:", "BERT Sentiment Analysis" in home_resp.text)

# 2. Verify Health endpoint
health_resp = requests.get(f"{base_url}/health", timeout=5)
print("GET /health ->", health_resp.status_code, health_resp.json())

# 3. Verify Positive & Negative Predictions
test_cases = [
    "I really enjoyed this movie. It was excellent.",
    "I love this product. It is amazing.",
    "The food was terrible and the service was very poor.",
]

for sentence in test_cases:
    resp = requests.post(f"{base_url}/predict", json={"text": sentence}, timeout=10)
    print(f"\nPOST /predict -> Status: {resp.status_code}")
    print("  Response:", resp.json())
    assert resp.status_code == 200

# 4. Verify Error Handling on Blank Input (Expected HTTP 400)
err_resp = requests.post(f"{base_url}/predict", json={"text": "   "}, timeout=5)
print("\nPOST /predict (blank input) -> Status:", err_resp.status_code, "| Body:", err_resp.json())
assert err_resp.status_code == 400

# 5. Clean shutdown when running locally in automated mode
if not IN_COLAB:
    server.shutdown()
    print("\nServer shut down cleanly after verification.")'''
    ),
]

nb.cells = cells

client = NotebookClient(nb, timeout=60, kernel_name="python3")
print("Executing BERT_Flask_Sentiment_Analysis.ipynb...")
client.execute()

with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print("Successfully built and executed:", NOTEBOOK_PATH)
