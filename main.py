import fitz
import pytesseract
from PIL import Image
import io
import re
import json
import os
import sys
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from dotenv import load_dotenv
from config import (
    PDF_PATH, EMBED_MODEL, CHUNK_SIZE, CHUNK_OVERLAP,
    INDEX_PATH, CHUNKS_PATH, THREADS_PATH, PAGES_CACHE_PATH, TEXT_PATH,
)

load_dotenv()


# ─── Text utils ───────────────────────────────────────────────────────────────

def is_noise(text):
    s = text.strip()
    if len(s) < 20:
        return True
    non_alpha = len(re.findall(r'[^a-zA-Z0-9 ]', s))
    return non_alpha > len(s) * 0.3


def clean_text(text):
    text = re.sub(r"[^a-zA-Z0-9.,!?():;\-=\n %*&/']", ' ', text)
    text = re.sub(r'(?<![.!?:\-])\n(?=[a-z])', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()


# ─── PDF extraction ───────────────────────────────────────────────────────────

def ocr_block(page, rect):
    pix = page.get_pixmap(matrix=fitz.Matrix(3, 3), clip=rect)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    config = r'--psm 6 --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,!?():-=%*&'
    return pytesseract.image_to_string(img, config=config)


def read_pdf(pdf_path):
    """Return list of [page_num, text] pairs (1-indexed)."""
    doc = fitz.open(pdf_path)
    pages = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        blocks = sorted(page.get_text("blocks"), key=lambda b: (b[1], b[0]))
        page_text = ""
        for b in blocks:
            x0, y0, x1, y1, text, *_ = b
            if text.strip() and not is_noise(text):
                page_text += text + "\n"
            else:
                ocr_text = ocr_block(page, fitz.Rect(x0, y0, x1, y1))
                if not is_noise(ocr_text):
                    page_text += ocr_text + "\n"
        pages.append([page_num + 1, clean_text(page_text)])
    doc.close()
    return pages


# ─── Chunking ─────────────────────────────────────────────────────────────────

def make_chunks(text, source_meta, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    step = max(1, chunk_size - overlap)
    chunks = []
    for i in range(0, len(words), step):
        window = words[i: i + chunk_size]
        if len(window) < 20:
            continue
        chunks.append({"text": " ".join(window), **source_meta})
    return chunks


# ─── Embedding ────────────────────────────────────────────────────────────────

_embed_model = SentenceTransformer(EMBED_MODEL)


def embed(texts):
    vecs = _embed_model.encode(texts, show_progress_bar=True, batch_size=32).astype("float32")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.maximum(norms, 1e-10)  # normalize → cosine similarity via inner product


# ─── Main pipeline ────────────────────────────────────────────────────────────

def build_index(force=False):
    if not force and os.path.exists(INDEX_PATH) and os.path.exists(CHUNKS_PATH):
        print(f"Index already exists. Run with --rebuild to regenerate.")
        return

    all_chunks = []

    # 1. PDF (with cache to skip re-OCR on subsequent runs)
    if os.path.exists(PAGES_CACHE_PATH) and not force:
        print(f"Loading cached PDF pages from {PAGES_CACHE_PATH}")
        with open(PAGES_CACHE_PATH, "r", encoding="utf-8") as f:
            pages = json.load(f)
    else:
        print(f"Extracting text from {PDF_PATH} (this may take a while for scanned PDFs)...")
        pages = read_pdf(PDF_PATH)
        with open(PAGES_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(pages, f, ensure_ascii=False, indent=2)
        # also save human-readable output
        with open(TEXT_PATH, "w", encoding="utf-8") as f:
            for page_num, text in pages:
                f.write(f"\n\n--- PAGE {page_num} ---\n\n{text}")
        print(f"Cached to {PAGES_CACHE_PATH} and {TEXT_PATH}")

    for page_num, text in pages:
        if text.strip():
            all_chunks.extend(make_chunks(text, {"source": "pdf", "page": page_num}))
    print(f"PDF chunks: {len(all_chunks)}")

    # 2. BGG threads
    if os.path.exists(THREADS_PATH):
        with open(THREADS_PATH, "r", encoding="utf-8") as f:
            threads_data = json.load(f)

        bgg_count_before = len(all_chunks)
        for item in threads_data:
            if isinstance(item, str):
                # legacy format from old read_xml.py
                text = item
                meta = {"source": "bgg", "thread_id": "", "subject": ""}
            else:
                text = item.get("content", "")
                meta = {
                    "source": "bgg",
                    "thread_id": item.get("thread_id", ""),
                    "subject": item.get("subject", ""),
                }
            if text.strip():
                all_chunks.extend(make_chunks(text, meta))

        print(f"BGG chunks: {len(all_chunks) - bgg_count_before}")
    else:
        print(f"No {THREADS_PATH} found — run read_xml.py first to include forum data.")

    print(f"\nTotal chunks: {len(all_chunks)}")

    # 3. Embed
    texts = [c["text"] for c in all_chunks]
    print("Embedding chunks...")
    vectors = embed(texts)

    # 4. FAISS index — inner product on normalized vectors = cosine similarity
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    # 5. Persist
    faiss.write_index(index, INDEX_PATH)
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"\nIndex saved: {INDEX_PATH} ({index.ntotal} vectors, dim={dim})")
    print(f"Chunks saved: {CHUNKS_PATH}")
    print("Done!")


if __name__ == "__main__":
    build_index(force="--rebuild" in sys.argv)
