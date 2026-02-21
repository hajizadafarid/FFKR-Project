# 🔍 Lost & Found Matcher

An AI-powered image similarity search engine built with Streamlit. Upload a photo of a found item and get the top 10 most similar lost reports from the database. Uses Vision Transformers (ViT) for high-accuracy matching, with a lightweight perceptual-hashing fallback when deep learning dependencies are not installed.

---

## ✨ Features

- **Dual-engine CV pipeline** — Vision Transformers (ViT) for high-accuracy matching when `torch` and `timm` are installed; otherwise pHash + dHash + color histogram (Pillow + NumPy).
- **Smart search** — Upload a photo to instantly see the top 10 most similar lost reports (cosine similarity on embeddings).
- **Report system** — Report lost items with photo upload, category, location, and optional description.
- **Interactive gallery** — Browse the database with filtering by category or item name.
- **Dark-mode UI** — Custom-styled interface with similarity progress bars and rank-based highlighting.

---

## ⚙️ Technical overview

| Mode | When | How |
|------|------|-----|
| **Deep learning** | `torch` and `timm` installed | ViT-Small (or ResNet) embeddings via `timm`; similarity via cosine similarity. |
| **Lightweight** | No `torch` / `timm` | Perceptual hash (pHash, dHash) + color histogram; no GPU required. |

`gallery_meta.json` stores report metadata; image files live in `gallery/`. The app syncs metadata with the files on load.

---

## 🚀 Getting started

### Prerequisites

- Python **3.8+**

### Installation

```bash
pip install -r requirements.txt
```

For a **lightweight install** (pHash-only, no PyTorch), comment out or remove the optional block in `requirements.txt`:

```text
# Optional — remove if you want the lightweight pHash-only mode
# torch>=2.0
# torchvision>=0.15
# timm>=0.9
```

### Project structure

```text
.
├── app.py              # Main Streamlit application
├── gallery_meta.json   # Report metadata (created/updated by the app)
├── gallery/            # Uploaded images (created on first run)
├── requirements.txt
└── README.md
```

### Run the app

```bash
streamlit run app.py
```

Then open the URL shown in the terminal (usually `http://localhost:8501`).
