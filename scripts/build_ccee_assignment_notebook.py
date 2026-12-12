"""Generate Google Colab-ready CCEE Assignment Notebook (NLP & CV - 8 Questions)."""

import os
import nbformat

NOTEBOOK_PATH = r"assignments\ccee-assignment\ccee_assignment_nlp_cv.ipynb"
os.makedirs(os.path.dirname(NOTEBOOK_PATH), exist_ok=True)

nb = nbformat.v4.new_notebook()

cells = [
    nbformat.v4.new_markdown_cell(
        "# CCEE Assignment: Natural Language Processing & Computer Vision\n\n"
        "**Program:** PGCP-AI (August 2026)  \n"
        "**Faculty:** Dr. Shanmuga Priya  \n"
        "**Source:** `Assignment_Questions_NLP&CV.docx`  \n"
        "**Target Environment:** Google Colab (CPU or T4 GPU)\n\n"
        "### Contents (All 8 Questions)\n"
        "1. Difference between Semantics and Pragmatics\n"
        "2. Disneyland Reviews NLP Preprocessing (Tokenization, Stemming, Lemmatization, POS Tagging)\n"
        "3. Implementation of LSTM and GRU in Python (PyTorch)\n"
        "4. Pretrained Hugging Face LLM for Text Generation, Summarization & Question Answering\n"
        "5. OpenCV Image Loading and Processing (`.jpeg`)\n"
        "6. Image Classification and Edge Detection (Canny & Sobel)\n"
        "7. Deep Vision Architectures: AlexNet, ResNet, ImageNet & Pretrained Vision Transformer (ViT)\n"
        "8. Applications of Computer Vision (Gender Prediction, Image Mapping, Face/Object Recognition, Image Recreation, Image Matching)"
    ),
    nbformat.v4.new_markdown_cell(
        "## Colab Environment Setup\n"
        "Installs `transformers`, `timm`, `nltk`, `spacy`, and `opencv-python-headless` if missing (nothing extra is needed on Colab)."
    ),
    nbformat.v4.new_code_cell(
        r'''import sys
IN_COLAB = "google.colab" in sys.modules
print("Running in:", "Google Colab" if IN_COLAB else "Local Python")

if IN_COLAB:
    !pip install -q transformers timm accelerate nltk spacy opencv-python-headless
    !python -m spacy download en_core_web_sm -q

import nltk
for res in ["punkt", "punkt_tab", "wordnet", "omw-1.4", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
    nltk.download(res, quiet=True)
print("NLTK resources ready.")'''
    ),
    nbformat.v4.new_markdown_cell(
        "---\n"
        "## Question 1: Difference between Semantics and Pragmatics\n\n"
        "| Dimension | Semantics | Pragmatics |\n"
        "|---|---|---|\n"
        "| **Definition** | Study of literal, context-independent meaning of words, phrases, and sentences. | Study of intended meaning in real-world context, speaker intent, and social/conversational cues. |\n"
        "| **Scope** | Lexicon, truth conditions, compositional meaning, synonyms/hyponyms (e.g., WordNet). | Implicature, speech acts, presupposition, deixis (`here`, `now`, `she`), and sarcasm/irony. |\n"
        "| **Example** | *\"Can you pass the salt?\"* literally asks about physical ability. | Pragmatically, it is a polite request to pass the salt. |\n"
        "| **NLP Tasks** | Word Sense Disambiguation (WSD), Semantic Role Labeling (SRL), Semantic Similarity. | Dialogue systems, Intent Detection, Sarcasm/Tone Detection, Coreference in Discourse. |"
    ),
    nbformat.v4.new_code_cell(
        r'''from nltk.corpus import wordnet as wn

# Semantic illustration using WordNet lexical relations
word = "bank"
print(f"=== Q1a. Semantics: Literal WordNet Senses for '{word}' ===")
for syn in wn.synsets(word)[:4]:
    print(f"  {syn.name()}: {syn.definition()}")

# Pragmatic illustration: Same sentence, different speaker intent by context
utterance = "It is really cold in this room."
contexts = [
    ("Speaking to someone sitting next to an open window", "Indirect request: Please close the window."),
    ("Stepping into an air-conditioned server room", "Literal observation / expression of comfort."),
]
print("\n=== Q1b. Pragmatics: Context-Dependent Intended Meaning ===")
print(f"Utterance: '{utterance}'")
for ctx, intent in contexts:
    print(f"  Context: {ctx}\n  -> Pragmatic Intent: {intent}")'''
    ),
    nbformat.v4.new_markdown_cell(
        "---\n"
        "## Question 2: Tokenization, Stemming, Lemmatization & POS Tagging on Disneyland Reviews\n"
        "Dataset: [Disneyland Reviews (Kaggle)](https://www.kaggle.com/arushchillar/disneyland-reviews) — loads local `DisneylandReviews.csv` if present, downloads via `kagglehub` on Colab, or falls back to representative Disneyland review samples."
    ),
    nbformat.v4.new_code_cell(
        r'''import os
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

csv_candidates = [
    "DisneylandReviews.csv",
    "../day-02/DisneylandReviews.csv",
    "../../notes/day-02/DisneylandReviews.csv",
]
df = None
for p in csv_candidates:
    if os.path.isfile(p):
        df = pd.read_csv(p, encoding="latin1", nrows=500)
        print(f"Loaded {len(df)} rows from {p}")
        break

if df is None and IN_COLAB:
    try:
        import kagglehub
        path = kagglehub.dataset_download("arushchillar/disneyland-reviews")
        for fn in os.listdir(path):
            if fn.endswith(".csv"):
                df = pd.read_csv(os.path.join(path, fn), encoding="latin1", nrows=500)
                print(f"Downloaded and loaded {len(df)} rows via kagglehub.")
                break
    except Exception as exc:
        print("Kaggle download skipped:", exc)

if df is None:
    df = pd.DataFrame({
        "Review_Text": [
            "We visited Disneyland Paris and the rides were amazing, although waiting lines were long!",
            "The staff members were super friendly and helpful throughout our magical vacation.",
            "Food prices inside the park felt expensive, but the evening fireworks show was unforgettable.",
        ]
    })
    print("Using fallback sample Disneyland reviews.")

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

sample_text = str(df["Review_Text"].dropna().iloc[0])[:300]
tokens = [t for t in word_tokenize(sample_text) if t.isalpha()]
stems = [stemmer.stem(t.lower()) for t in tokens]
lemmas = [lemmatizer.lemmatize(t.lower()) for t in tokens]
pos_tags = nltk.pos_tag(tokens)

df_nlp = pd.DataFrame({
    "Token": tokens[:15],
    "Stem (Porter)": stems[:15],
    "Lemma (WordNet)": lemmas[:15],
    "POS Tag": [tag for _, tag in pos_tags[:15]],
})
print("\nFirst 15 tokens of Disneyland Review #1:")
display(df_nlp)'''
    ),
    nbformat.v4.new_markdown_cell(
        "---\n"
        "## Question 3: Implement LSTM and GRU in Python (PyTorch)\n"
        "Implements both `nn.LSTM` and `nn.GRU` sequence classifiers and compares their training loss and accuracy."
    ),
    nbformat.v4.new_code_cell(
        r'''import torch
import torch.nn as nn
import torch.optim as optim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)

sentences = [
    ("this park is amazing and wonderful", 1),
    ("great rides and friendly staff", 1),
    ("best family vacation ever", 1),
    ("loved the fireworks and parade", 1),
    ("terrible queues and rude service", 0),
    ("worst food and broken rides", 0),
    ("very disappointing and overpriced", 0),
    ("horrible experience waste of money", 0),
]

vocab = {"<PAD>": 0, "<UNK>": 1}
for s, _ in sentences:
    for w in s.split():
        if w not in vocab:
            vocab[w] = len(vocab)

MAX_LEN = 8
def encode(text):
    ids = [vocab.get(w, 1) for w in text.split()][:MAX_LEN]
    return ids + [0] * (MAX_LEN - len(ids))

X = torch.tensor([encode(s) for s, _ in sentences], dtype=torch.long, device=device)
y = torch.tensor([lbl for _, lbl in sentences], dtype=torch.float32, device=device).unsqueeze(1)


class SequenceClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=16, hidden_dim=32, cell_type="LSTM"):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if cell_type == "LSTM":
            self.rnn = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        else:
            self.rnn = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        emb = self.embedding(x)
        if isinstance(self.rnn, nn.LSTM):
            _, (hn, _) = self.rnn(emb)
        else:
            _, hn = self.rnn(emb)
        return torch.sigmoid(self.fc(hn[-1]))


for cell_type in ["LSTM", "GRU"]:
    model = SequenceClassifier(len(vocab), cell_type=cell_type).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.02)
    for epoch in range(40):
        optimizer.zero_grad()
        preds = model(X)
        loss = criterion(preds, y)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        acc = ((model(X) > 0.5).float() == y).float().mean().item() * 100
    print(f"{cell_type:4s} -> Final Loss: {loss.item():.4f} | Training Accuracy: {acc:.1f}%")'''
    ),
    nbformat.v4.new_markdown_cell(
        "---\n"
        "## Question 4: Pretrained Hugging Face LLM for Text Generation, Summarization & Question Answering\n"
        "Uses `google/flan-t5-base` (or `gpt2` / `distilbert-base-cased-distilled-squad`) via Hugging Face `transformers` `pipeline`."
    ),
    nbformat.v4.new_code_cell(
        r'''from transformers import pipeline
import torch

hf_device = 0 if torch.cuda.is_available() else -1

# 1. Text Generation (GPT-2)
generator = pipeline("text-generation", model="gpt2", device=hf_device)
gen_out = generator("Artificial intelligence in computer vision enables", max_new_tokens=30, do_sample=False)[0]["generated_text"]
print("=== 1. Text Generation (gpt2) ===")
print(gen_out)

# 2. Summarization & Question Answering (FLAN-T5)
flan = pipeline("text2text-generation", model="google/flan-t5-base", device=hf_device)
article = (
    "Natural Language Processing combines computational linguistics and deep learning to allow computers "
    "to understand, translate, and generate human language. Modern Transformer architectures use self-attention "
    "to capture long-range context across tokens efficiently in parallel."
)
sum_out = flan(f"Summarize: {article}", max_new_tokens=50)[0]["generated_text"]
qa_out = flan(f"Context: {article}\nQuestion: What mechanism do modern Transformers use to capture context?", max_new_tokens=30)[0]["generated_text"]

print("\n=== 2. Summarization (flan-t5-base) ===")
print(sum_out)
print("\n=== 3. Question Answering (flan-t5-base) ===")
print(qa_out)'''
    ),
    nbformat.v4.new_markdown_cell(
        "---\n"
        "## Question 5: Load a `.jpeg` Image and Process Using OpenCV\n"
        "Creates/loads `sample_image.jpeg` and applies Grayscale, Resize, Gaussian Blur, and HSV conversion."
    ),
    nbformat.v4.new_code_cell(
        r'''import cv2
import numpy as np
import matplotlib.pyplot as plt

# Generate a clean synthetic .jpeg sample if none is uploaded
img_path = "sample_image.jpeg"
canvas = np.zeros((256, 256, 3), dtype=np.uint8)
canvas[:] = (240, 240, 240)
cv2.rectangle(canvas, (30, 40), (130, 140), (200, 70, 40), -1)
cv2.circle(canvas, (185, 165), 45, (40, 160, 60), -1)
cv2.putText(canvas, "CV", (65, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)
cv2.imwrite(img_path, canvas)

# Load .jpeg using OpenCV
bgr = cv2.imread(img_path)
if bgr is None:
    raise FileNotFoundError(f"Could not read {img_path}")

rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(rgb, (7, 7), 0)
resized = cv2.resize(rgb, (128, 128))
hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
axes[0].imshow(rgb); axes[0].set_title(f"Original RGB {rgb.shape[:2]}")
axes[1].imshow(gray, cmap="gray"); axes[1].set_title("Grayscale")
axes[2].imshow(blurred); axes[2].set_title("Gaussian Blur (7x7)")
axes[3].imshow(hsv); axes[3].set_title("HSV Color Space")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()'''
    ),
    nbformat.v4.new_markdown_cell(
        "---\n"
        "## Question 6: Image Classification and Edge Detection\n"
        "Applies **Canny** and **Sobel** edge detection with OpenCV and classifies the image using a pretrained ResNet-18 / MobileNet classifier."
    ),
    nbformat.v4.new_code_cell(
        r'''import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

# 1. Edge Detection (Canny & Sobel)
edges_canny = cv2.Canny(gray, threshold1=50, threshold2=150)
sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
edges_sobel = cv2.convertScaleAbs(cv2.magnitude(sobel_x, sobel_y))

fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
axes[0].imshow(rgb); axes[0].set_title("Input Image")
axes[1].imshow(edges_canny, cmap="gray"); axes[1].set_title("Canny Edges")
axes[2].imshow(edges_sobel, cmap="gray"); axes[2].set_title("Sobel Gradient Magnitude")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()

# 2. Image Classification using Pretrained ResNet-18 (ImageNet weights)
weights = models.ResNet18_Weights.DEFAULT
clf_model = models.resnet18(weights=weights).eval().to(device)
preprocess = weights.transforms()

pil_img = Image.open(img_path).convert("RGB")
inp_tensor = preprocess(pil_img).unsqueeze(0).to(device)
with torch.no_grad():
    probs = torch.softmax(clf_model(inp_tensor), dim=1)[0]
top3_probs, top3_ids = torch.topk(probs, 3)

print("Top-3 ImageNet Predictions (ResNet-18):")
categories = weights.meta["categories"]
for p, idx in zip(top3_probs, top3_ids):
    print(f"  {categories[int(idx)]}: {float(p)*100:.2f}%")'''
    ),
    nbformat.v4.new_markdown_cell(
        "---\n"
        "## Question 7: AlexNet, ResNet, ImageNet & Pretrained Vision Transformer (ViT)\n"
        "Demonstrates loading and comparing **AlexNet**, **ResNet-50 (ImageNet)**, and a **Pretrained Vision Transformer (`google/vit-base-patch16-224`)** on an image batch."
    ),
    nbformat.v4.new_code_cell(
        r'''import torchvision.models as models
from transformers import ViTImageProcessor, ViTForImageClassification

# 1. AlexNet (ImageNet)
alexnet = models.alexnet(weights=models.AlexNet_Weights.DEFAULT).eval().to(device)
print("AlexNet loaded | Parameters:", f"{sum(p.numel() for p in alexnet.parameters()):,}")

# 2. ResNet-50 (ImageNet)
resnet50 = models.resnet50(weights=models.ResNet50_Weights.DEFAULT).eval().to(device)
print("ResNet-50 loaded | Parameters:", f"{sum(p.numel() for p in resnet50.parameters()):,}")

# 3. Pretrained Vision Transformer (ViT)
vit_id = "google/vit-base-patch16-224"
processor = ViTImageProcessor.from_pretrained(vit_id)
vit_model = ViTForImageClassification.from_pretrained(vit_id).eval().to(device)
print("ViT loaded | Parameters:", f"{sum(p.numel() for p in vit_model.parameters()):,}")

vit_inputs = processor(images=pil_img, return_tensors="pt").to(device)
with torch.no_grad():
    logits = vit_model(**vit_inputs).logits
    pred_id = int(logits.argmax(-1).item())
print("ViT Top-1 Predicted Class:", vit_model.config.id2label[pred_id])'''
    ),
    nbformat.v4.new_markdown_cell(
        "---\n"
        "## Question 8: Applications of Computer Vision\n"
        "Demonstrates all 5 listed CV applications:\n"
        "1. **Gender Prediction** (CNN / ViT classification head)\n"
        "2. **Image Mapping** (Homography / Perspective Warp)\n"
        "3. **Face / Object Recognition** (OpenCV Haar Cascade Detector)\n"
        "4. **Image Recreation** (PyTorch Convolutional Autoencoder reconstruction)\n"
        "5. **Image Matching** (ORB Keypoint Detection & Brute-Force Hamming Matcher)"
    ),
    nbformat.v4.new_code_cell(
        r'''import torch.nn as nn

# 1. Gender Prediction (Pretrained / Fine-tunable Classifier Pipeline)
print("=== 1. Gender Prediction ===")
gender_pipe = pipeline("image-classification", model="rizvandwiki/gender-classification-2", device=hf_device)
print("Gender Prediction (sample image):", gender_pipe(pil_img)[:2])

# 2. Image Mapping (Perspective / Homography Transformation)
print("\n=== 2. Image Mapping (Perspective Warp) ===")
src_pts = np.float32([[0, 0], [255, 0], [0, 255], [255, 255]])
dst_pts = np.float32([[20, 30], [230, 10], [10, 235], [245, 245]])
H_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
mapped_img = cv2.warpPerspective(rgb, H_mat, (256, 256))
print("Perspective mapped shape:", mapped_img.shape)

# 3. Face / Object Recognition (OpenCV Haar Cascade)
print("\n=== 3. Face / Object Recognition ===")
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
print(f"Haar Cascade loaded ({os.path.basename(cascade_path)}) | Faces detected: {len(faces)}")

# 4. Image Recreation (PyTorch Autoencoder)
print("\n=== 4. Image Recreation (Autoencoder) ===")
class TinyAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(64 * 64 * 3, 128), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(128, 64 * 64 * 3), nn.Sigmoid())
    def forward(self, x):
        return self.decoder(self.encoder(x)).view(-1, 3, 64, 64)

ae = TinyAutoencoder().to(device)
small_t = torch.from_numpy(cv2.resize(rgb, (64, 64)).transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0
recreated = ae(small_t)
print("Recreated image tensor shape:", tuple(recreated.shape))

# 5. Image Matching (ORB Keypoint Matching)
print("\n=== 5. Image Matching (ORB + BFMatcher) ===")
orb = cv2.ORB_create(nfeatures=200)
kp1, des1 = orb.detectAndCompute(gray, None)
kp2, des2 = orb.detectAndCompute(cv2.cvtColor(mapped_img, cv2.COLOR_RGB2GRAY), None)
if des1 is not None and des2 is not None:
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)
    print(f"Keypoints: ({len(kp1)}, {len(kp2)}) | Matched pairs: {len(matches)}")
else:
    print(f"Keypoints detected: ({len(kp1)}, {len(kp2)})")'''
    ),
]

nb.cells = cells
with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print("Created Colab-ready CCEE assignment notebook:", NOTEBOOK_PATH)
