# NLP & Computer Vision — CDAC PGCP-AI (Aug 2026)

Course materials, lecture notes, lab notebooks, assignments, and applied projects for the **Natural Language Processing & Computer Vision** module.

**Faculty:** Dr. Shanmuga Priya

---

## Complete Sessions Index (Days 1–7, Sessions 1–10)

| Day | Sessions | Core Topics | Notes & Index |
|---|---|---|---|
| **Day 01** | Sessions 1 & 2 | Language in Cognitive Science, NLP Generations, Syntagmatic/Paradigmatic Relations, WordNet, Zipf's Law, NLU/NLG/NLI | [notes/day-01](notes/day-01/README.md) |
| **Day 02** | Session 3 | Tokenization, Stopwords, Stemming, Lemmatization, POS Tagging, Chunking, NER, WSD, MWE, Disneyland Reviews | [notes/day-02](notes/day-02/README.md) |
| **Day 03** | Session 4 | Deep Parsing (CFG, CYK), spaCy Dependency Parsing, Semantic Parsing, SRL, Anaphora/Coreference, Discourse, Ontology/RDF | [notes/day-03](notes/day-03/README.md) |
| **Day 04** | Session 5 | Statistical NLP: N-gram Models, Markov Chains, Entropy, PCFG, Naive Bayes, Linear SVM, K-Means Clustering, Centroid Classifier | [notes/day-04](notes/day-04/README.md) |
| **Day 05** | Session 6 | NLP with ML & DL: Sentiment Analysis (LogReg/SVM), Word2Vec, ANN, RNN, LSTM Sentiment & Next-Word Prediction | [notes/day-05](notes/day-05/README.md) |
| **Day 06** | Recaps + Session 7 | Sessions 1–6 Recap Decks, BoW vs. TF-IDF, ANN on MNIST (97.39% accuracy), CNN Architecture (Cats vs. Dogs) | [notes/day-06](notes/day-06/README.md) |
| **Day 07** | Sessions 8, 9 & 10 | Gates/GRU/LSTM, Pretrained LLMs (FLAN-T5), Word Embeddings, Word2Vec (CBOW/Skip-gram), GloVe, RNN Seq2Seq Translation, Scaled Dot-Product Self-Attention, Transformers & Prompt Engineering | [notes/day-07](notes/day-07/README.md) |

---

## Assignments Index

See [assignments/README.md](assignments/README.md) for the full tracker separating **Old (Pre-CCEE)** and **New (CCEE)** assignments.

### Pre-CCEE Assignments (Old — Complete)

| Assignment | Topic Coverage | Notebook | Status |
|---|---|---|---|
| **Assignment 01** | Day 1: Tokenization, Stemming, Lemmatization, POS, Chunking, NER | [old_assignment_01.ipynb](assignments/old-assignment-01/old_old_assignment_01.ipynb) | Old (Pre-CCEE) — Complete (12 cells, 0 errors) |
| **Assignment 02** | Day 2: Disneyland Reviews Preprocessing, WSD, MWE, Morphology | [old_assignment_02.ipynb](assignments/old-assignment-02/old_old_assignment_02.ipynb) | Old (Pre-CCEE) — Complete (8 cells, 0 errors) |
| **Assignment 03** | Day 3: CFG, CYK, spaCy Dependency Parsing, SRL, Coreference, Discourse | [old_assignment_03.ipynb](assignments/old-assignment-03/old_old_assignment_03.ipynb) | Old (Pre-CCEE) — Complete (9 cells, 0 errors) |
| **Assignment 04** | Day 4: Statistical Approaches (N-gram, Markov, Entropy, PCFG, SVM, K-Means, Centroid) | [old_assignment_04.ipynb](assignments/old-assignment-04/old_old_assignment_04.ipynb) | Old (Pre-CCEE) — Complete (9 cells, 0 errors) |
| **Assignment 05** | Day 5: ML & DL for NLP (Naive Bayes, Word2Vec, ANN, RNN, PyTorch LSTM) | [old_assignment_05.ipynb](assignments/old-assignment-05/old_old_assignment_05.ipynb) | Old (Pre-CCEE) — Complete (9 cells, 0 errors) |

### CCEE Assignments (New)

| Assignment | Topic Coverage | Notebook | Status |
|---|---|---|---|
| **CCEE Assignment (NLP & CV)** | Semantics vs. Pragmatics, Disneyland Reviews NLP, LSTM/GRU, Hugging Face LLM (Gen/Sum/QA), OpenCV, Edge Detection, AlexNet/ResNet/ViT, CV Applications | [ccee_assignment_nlp_cv.ipynb](assignments/ccee-assignment/ccee_assignment_nlp_cv.ipynb) | Ready for Google Colab (8 Questions) |

---

## Projects Index

| Project | Focus & Stack | Folder |
|---|---|---|
| **Project 1: Duplicate Question Detector** | Semantic similarity (`all-MiniLM-L6-v2`), FastAPI, PostgreSQL (`pgvector` + SQLite fallback), Interactive Notebook | [project-01-duplicate-question-detector](projects/project-01-duplicate-question-detector/README.md) |
| **Project 2: Content Summarizer** | Extractive summarization (`sumy` TextRank), lightweight synthesis, Streamlit UI | [project-02-content-summarizer](projects/project-02-content-summarizer/app.py) |
| **Project 3: Resume Parser & Candidate Matcher** | spaCy NER (`en_core_web_sm`), regex extraction, skill-boundary matching, Streamlit, FastAPI, Elasticsearch fallback, Interactive Notebook | [project-03-resume-parser-matcher](projects/project-03-resume-parser-matcher/README.md) |

See [projects/README.md](projects/README.md) for the full project roadmap and learning manuals.

---

## Repository Structure

```text
NLP_CDAC/
|-- notes/                          # Lecture content organized by day (day-01 to day-07)
|   |-- day-01/ .. day-07/
|   |   |-- README.md               # Day summary & session topic index
|   |   |-- slides/                 # .pptx lecture slides
|   |   |-- code/                   # .py scripts and .ipynb lab notebooks
|   |   `-- pdfs/                   # PDF code explanations and lab manuals
|-- assignments/                    # Solved & executed assignment notebooks (01 to 05)
|-- projects/                       # Applied NLP projects (01 to 03) + official guides
|-- reference-books/                # Textbooks & reference PDFs (gitignored)
|-- raw-downloads/                  # Original zips from CloudFoundry (gitignored)
|-- scripts/                        # Automation tools
|   |-- sync-cloud.py               # Automated CloudFoundry WebDAV sync (166 items)
|   |-- add-day.ps1                 # Organize a local zip into notes/day-NN/
|   |-- new-assignment.ps1          # Scaffold a new assignment notebook
|   `-- build_assignment_*.py       # Notebook build & execution scripts
|-- requirements.txt                # Python dependencies
`-- README.md
```

---

## Quick Setup & CloudFoundry Sync

```powershell
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python scripts/sync-cloud.py
```

**CloudFoundry Course Share:**
```text
https://cf.cdacb.in/index.php/s/l0rOWydcrtrzkiI?path=%2F002_Modulewise%20Contents%2F006_Natural%20Language%20Processing%20%26%20Computer%20Vision
Password: AI@EC2
```

---

## Reference Books
* Bhattacharyya & Joshi — *Natural Language Processing* (Wiley India, 2023)
* Pushpak Bhattacharyya — *Natural Language Processing*
* Shlomo Vaknin — *The Big Book of NLP*
* CDAC PGCP-AI Syllabus PDF
