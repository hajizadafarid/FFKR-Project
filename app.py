"""
Lost & Found Matcher — Streamlit App
=====================================
Upload a query photo → find top-10 similar items from the gallery.

CV Pipeline (no GPU required):
  • ViT / ResNet embeddings via timm  (if torch is installed)
  • Fallback: pHash + dHash + color histogram via Pillow + NumPy

Run:
    pip install streamlit pillow numpy torch timm
    streamlit run app.py
"""

import os
import json
import hashlib
import struct
from pathlib import Path
from datetime import datetime

import numpy as np
import streamlit as st
from PIL import Image

# ── Optional heavy deps (graceful fallback) ───────────────────────────────────
try:
    import torch
    import torch.nn.functional as F
    import timm
    from torchvision import transforms
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# ─────────────────────────────────────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent
GALLERY_DIR  = BASE_DIR / "gallery"
META_FILE    = BASE_DIR / "gallery_meta.json"
GALLERY_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
#  GALLERY METADATA  (load / save)
# ─────────────────────────────────────────────────────────────────────────────
def load_meta() -> list[dict]:
    if META_FILE.exists():
        return json.loads(META_FILE.read_text())
    return []

def save_meta(meta: list[dict]):
    META_FILE.write_text(json.dumps(meta, indent=2, ensure_ascii=False))

def sync_meta_with_disk(meta: list[dict]) -> list[dict]:
    """Add entries for any image files in gallery/ not yet in meta."""
    existing_files = {m["filename"] for m in meta}
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    for p in sorted(GALLERY_DIR.iterdir()):
        if p.suffix.lower() in exts and p.name not in existing_files:
            meta.append({
                "id":       hashlib.md5(p.name.encode()).hexdigest()[:8],
                "filename": p.name,
                "name":     p.stem.replace("_", " ").title(),
                "category": "Unknown",
                "location": "Unknown",
                "date":     datetime.now().strftime("%b %d, %Y"),
                "desc":     "",
                "reporter": "",
            })
    # Remove entries whose files have been deleted
    meta = [m for m in meta if (GALLERY_DIR / m["filename"]).exists()]
    save_meta(meta)
    return meta

# ─────────────────────────────────────────────────────────────────────────────
#  CV ENGINE  — embeddings (timm) OR hashing fallback
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading vision model…")
def load_model():
    if not TORCH_AVAILABLE:
        return None
    model = timm.create_model("vit_small_patch16_224", pretrained=True, num_classes=0)
    model.eval()
    return model

TRANSFORM = None
if TORCH_AVAILABLE:
    from torchvision import transforms as T
    TRANSFORM = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225]),
    ])

def embed_torch(img: Image.Image, model) -> np.ndarray:
    tensor = TRANSFORM(img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        vec = model(tensor).squeeze().numpy()
    return vec / (np.linalg.norm(vec) + 1e-9)


# ── Perceptual hash helpers ──────────────────────────────────────────────────
def _gray_pixels(img: Image.Image, size: tuple) -> np.ndarray:
    return np.array(img.convert("L").resize(size, Image.LANCZOS), dtype=float)

def ahash(img: Image.Image, size=8) -> np.ndarray:
    p = _gray_pixels(img, (size, size))
    return (p >= p.mean()).flatten().astype(np.uint8)

def dhash(img: Image.Image, size=8) -> np.ndarray:
    p = _gray_pixels(img, (size + 1, size))
    return (p[:, :-1] > p[:, 1:]).flatten().astype(np.uint8)

def phash(img: Image.Image, hash_size=8, highfreq_factor=4) -> np.ndarray:
    n = hash_size * highfreq_factor          # 32
    p = _gray_pixels(img, (n, n))
    # Separable 1-D DCT via numpy
    from scipy.fft import dctn
    try:
        dct = dctn(p, norm="ortho")
    except Exception:
        # fallback: very simple DCT approximation
        dct = np.fft.fft2(p).real
    low = dct[:hash_size, :hash_size].flatten()
    med = np.median(low)
    return (low >= med).astype(np.uint8)

def color_histogram(img: Image.Image, bins=32) -> np.ndarray:
    arr = np.array(img.convert("RGB"))
    hists = []
    for ch in range(3):
        h, _ = np.histogram(arr[:, :, ch], bins=bins, range=(0, 256))
        hists.append(h / (h.sum() + 1e-9))
    return np.concatenate(hists)

def embed_hash(img: Image.Image) -> np.ndarray:
    """Lightweight fallback: concatenated hash bits + colour histogram."""
    try:
        ph = phash(img).astype(float)
    except Exception:
        ph = ahash(img, size=8).astype(float)
    ah = ahash(img).astype(float)
    dh = dhash(img).astype(float)
    ch = color_histogram(img)
    # weights
    vec = np.concatenate([ph * 2.0, dh * 1.5, ah * 0.8, ch * 1.0])
    return vec / (np.linalg.norm(vec) + 1e-9)


def get_embedding(img: Image.Image, model) -> np.ndarray:
    if model is not None:
        return embed_torch(img, model)
    return embed_hash(img)

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


# ─────────────────────────────────────────────────────────────────────────────
#  EMBEDDING CACHE  (session-level)
# ─────────────────────────────────────────────────────────────────────────────
def get_gallery_embeddings(meta: list[dict], model) -> dict:
    """Compute / return cached embeddings for all gallery items."""
    if "embed_cache" not in st.session_state:
        st.session_state["embed_cache"] = {}
    cache = st.session_state["embed_cache"]

    for item in meta:
        fid = item["id"]
        if fid not in cache:
            path = GALLERY_DIR / item["filename"]
            try:
                img = Image.open(path).convert("RGB")
                cache[fid] = get_embedding(img, model)
            except Exception:
                cache[fid] = None
    return cache


# ─────────────────────────────────────────────────────────────────────────────
#  SEARCH
# ─────────────────────────────────────────────────────────────────────────────
def search(query_img: Image.Image, meta: list[dict], model, top_k=10) -> list[dict]:
    cache  = get_gallery_embeddings(meta, model)
    q_emb  = get_embedding(query_img, model)
    scores = []
    for item in meta:
        emb = cache.get(item["id"])
        if emb is None:
            continue
        sim = cosine_similarity(q_emb, emb)
        scores.append({**item, "similarity": round(sim * 100, 1)})
    scores.sort(key=lambda x: x["similarity"], reverse=True)
    return scores[:top_k]


# ─────────────────────────────────────────────────────────────────────────────
#  STREAMLIT UI
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Lost & Found Matcher",
    page_icon="🔍",
    layout="wide",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .stApp { background: #0e0e12; color: #e8e8f0; }
  section[data-testid="stSidebar"] { background: #14141a; border-right: 1px solid #2a2a38; }
  h1, h2, h3 { font-family: system-ui, sans-serif; }
  .match-card {
    background: #14141a;
    border: 1px solid #2a2a38;
    border-radius: 12px;
    padding: 14px;
    margin-bottom: 10px;
    transition: border-color .2s;
  }
  .match-card:hover { border-color: #6ee7b7; }
  .rank-1 { border-color: rgba(110,231,183,0.5) !important; }
  .rank-2 { border-color: rgba(129,140,248,0.4) !important; }
  .rank-3 { border-color: rgba(251,146,60,0.4) !important; }
  .badge {
    display:inline-block;
    padding: 2px 10px;
    border-radius: 100px;
    font-size: 11px;
    font-weight: 700;
    margin-right: 6px;
  }
  .badge-1 { background:#6ee7b7; color:#0c0c0f; }
  .badge-2 { background:#818cf8; color:#fff; }
  .badge-3 { background:#fb923c; color:#fff; }
  .badge-n { background:#2a2a38; color:#6b6b80; }
  .sim-bar-bg {
    background:#1c1c26; border-radius:4px; height:6px; margin-top:6px;
  }
  .sim-bar-fill {
    height:6px; border-radius:4px;
    background: linear-gradient(90deg,#818cf8,#6ee7b7);
  }
  .pill {
    display:inline-block;
    background:#1c1c26;
    border:1px solid #2a2a38;
    border-radius:100px;
    padding:2px 10px;
    font-size:12px;
    color:#6b6b80;
    margin:2px;
  }
</style>
""", unsafe_allow_html=True)

# ── Sidebar: Report / Gallery ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 Lost & Found")
    st.caption("AI-powered image similarity search")
    st.divider()

    mode = st.radio("Mode", ["🔍 Search", "➕ Report Lost Item", "🗂️ Gallery"], label_visibility="collapsed")
    st.divider()

    engine = "ViT (timm)" if TORCH_AVAILABLE else "pHash + Histogram"
    st.caption(f"**CV Engine:** {engine}")
    st.caption(f"**Gallery:** {len(load_meta())} items")

# ── Load resources ────────────────────────────────────────────────────────────
model = load_model()
meta  = sync_meta_with_disk(load_meta())

# ═════════════════════════════════════════════════════════════════════════════
#  TAB: SEARCH
# ═════════════════════════════════════════════════════════════════════════════
if "Search" in mode:
    st.title("Find Your Lost Item")
    st.caption("Upload a photo — we'll scan the database and return the closest matches.")

    uploaded = st.file_uploader(
        "Drop your photo here",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )

    if uploaded:
        query_img = Image.open(uploaded).convert("RGB")
        col_img, col_btn = st.columns([1, 2])
        with col_img:
            st.image(query_img, caption="Your photo", use_container_width=True)
        with col_btn:
            st.markdown(f"**File:** {uploaded.name}  \n**Size:** {uploaded.size // 1024} KB")
            run = st.button("🔍 Find Matches", type="primary", use_container_width=True)

        if run:
            if not meta:
                st.warning("Gallery is empty. Add items via **Report Lost Item**.")
            else:
                with st.spinner("Analyzing image and scoring gallery…"):
                    results = search(query_img, meta, model, top_k=10)

                st.divider()
                st.subheader(f"Top {len(results)} Matches")
                st.caption(f"Scanned {len(meta)} items · Best match: **{results[0]['similarity']}%**")

                RANK_LABELS = ["Best Match","2nd","3rd","4th","5th","6th","7th","8th","9th","10th"]
                BADGE_CLS   = ["badge-1","badge-2","badge-3"] + ["badge-n"]*7

                for i, item in enumerate(results):
                    rank_cls  = f"rank-{min(i+1,3)}"
                    badge_cls = BADGE_CLS[i]
                    label     = RANK_LABELS[i]
                    sim       = item["similarity"]
                    bar_w     = int(sim)

                    img_path = GALLERY_DIR / item["filename"]
                    c1, c2 = st.columns([1, 3])
                    with c1:
                        if img_path.exists():
                            st.image(str(img_path), use_container_width=True)
                    with c2:
                        st.markdown(f"""
<div class="match-card {rank_cls}">
  <span class="badge {badge_cls}">{label}</span>
  <strong style="font-size:17px">{item['name']}</strong><br>
  <span class="pill">📍 {item['location']}</span>
  <span class="pill">📅 {item['date']}</span>
  <span class="pill">🏷️ {item['category']}</span><br><br>
  <span style="color:#6b6b80;font-size:13px">{item.get('desc','')}</span>
  <div class="sim-bar-bg">
    <div class="sim-bar-fill" style="width:{bar_w}%"></div>
  </div>
  <small style="color:#6ee7b7;font-weight:700">{sim}% similarity</small>
</div>
""", unsafe_allow_html=True)
                    st.divider()

# ═════════════════════════════════════════════════════════════════════════════
#  TAB: REPORT LOST ITEM
# ═════════════════════════════════════════════════════════════════════════════
elif "Report" in mode:
    st.title("Report a Lost Item")
    st.caption("Fill in the details — the item will be added to the searchable database instantly.")

    with st.form("report_form", clear_on_submit=True):
        st.subheader("① Item Details")
        c1, c2 = st.columns(2)
        with c1:
            name = st.text_input("Item Name *", placeholder="e.g. Blue Nike Backpack")
        with c2:
            category = st.selectbox("Category *", [
                "Bag", "Electronics", "Wallet", "Keys",
                "Clothing", "Jewelry", "Books", "Documents", "Other"
            ])

        desc = st.text_area("Description", placeholder="Color, brand, markings, what's inside…", height=100)
        photo = st.file_uploader("Photo *", type=["jpg","jpeg","png","webp"],
                                  help="A clear photo greatly improves matching accuracy")

        st.subheader("② Location & Date")
        c3, c4 = st.columns(2)
        with c3:
            location = st.text_input("Last seen location *", placeholder="e.g. Library, Floor 2")
        with c4:
            date_lost = st.date_input("Date lost *", value=datetime.today())

        st.subheader("③ Contact Info")
        c5, c6 = st.columns(2)
        with c5:
            reporter = st.text_input("Your Name *", placeholder="Full name")
        with c6:
            email = st.text_input("Email *", placeholder="you@university.edu")

        urgency = st.select_slider("Urgency", options=["Low","Medium","High"], value="Medium")

        submitted = st.form_submit_button("✅ Submit Report", type="primary", use_container_width=True)

    if submitted:
        errors = []
        if not name.strip():     errors.append("Item name is required")
        if not photo:            errors.append("Photo is required")
        if not location.strip(): errors.append("Location is required")
        if not reporter.strip(): errors.append("Your name is required")
        if not email.strip() or "@" not in email: errors.append("Valid email required")

        if errors:
            for e in errors:
                st.error(f"⚠️ {e}")
        else:
            # Save image to gallery/
            track_id  = f"LF-{hashlib.md5(f'{name}{datetime.now()}'.encode()).hexdigest()[:6].upper()}"
            ext       = Path(photo.name).suffix.lower() or ".jpg"
            filename  = f"{track_id}{ext}"
            img_path  = GALLERY_DIR / filename
            img       = Image.open(photo).convert("RGB")
            img.save(img_path)

            # Add to metadata
            new_item = {
                "id":       track_id,
                "filename": filename,
                "name":     name.strip(),
                "category": category,
                "location": location.strip(),
                "date":     date_lost.strftime("%b %d, %Y"),
                "desc":     desc.strip(),
                "reporter": reporter.strip(),
                "email":    email.strip(),
                "urgency":  urgency,
                "track_id": track_id,
            }
            meta = load_meta()
            meta.insert(0, new_item)
            save_meta(meta)

            # Pre-compute and cache the embedding
            if "embed_cache" not in st.session_state:
                st.session_state["embed_cache"] = {}
            st.session_state["embed_cache"][track_id] = get_embedding(img, model)

            st.success(f"✅ Report submitted! Your tracking ID: **{track_id}**")
            st.info("Your item is now visible in the gallery and included in all future searches.")
            st.balloons()

# ═════════════════════════════════════════════════════════════════════════════
#  TAB: GALLERY
# ═════════════════════════════════════════════════════════════════════════════
elif "Gallery" in mode:
    st.title("Lost Item Database")

    meta = sync_meta_with_disk(load_meta())
    st.caption(f"{len(meta)} items in database")

    if not meta:
        st.info("No items yet. Add some via **Report Lost Item**.")
    else:
        # Filter bar
        cats = ["All"] + sorted({m["category"] for m in meta})
        col_f1, col_f2 = st.columns([2, 1])
        with col_f1:
            search_q = st.text_input("Search by name…", placeholder="backpack, wallet…")
        with col_f2:
            cat_filter = st.selectbox("Category", cats)

        filtered = meta
        if search_q:
            filtered = [m for m in filtered if search_q.lower() in m["name"].lower()]
        if cat_filter != "All":
            filtered = [m for m in filtered if m["category"] == cat_filter]

        st.caption(f"Showing {len(filtered)} items")
        st.divider()

        # Grid: 4 columns
        cols = st.columns(4)
        for i, item in enumerate(filtered):
            with cols[i % 4]:
                img_path = GALLERY_DIR / item["filename"]
                if img_path.exists():
                    st.image(str(img_path), use_container_width=True)
                st.markdown(f"**{item['name']}**")
                st.caption(f"📍 {item['location']}  \n📅 {item['date']}  \n🏷️ {item['category']}")
                if item.get("desc"):
                    with st.expander("Details"):
                        st.write(item["desc"])
                        if item.get("track_id"):
                            st.code(item["track_id"])
                st.divider()
