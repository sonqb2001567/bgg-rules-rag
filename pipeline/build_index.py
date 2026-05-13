import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fitz
import pytesseract
from PIL import Image
import io
import re
import json
import os
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from dotenv import load_dotenv
from config import (
    PDF_PATH, EMBED_MODEL, CHUNK_SIZE, CHUNK_OVERLAP,
    INDEX_PATH, CHUNKS_PATH, THREADS_PATH, PAGES_CACHE_PATH, TEXT_PATH,
    VISUAL_DESCRIPTIONS,
)

load_dotenv()

VISUAL_PROMPT = (
    "This is a page from a board game rulebook. "
    "Describe ALL visual elements: icons, symbols, diagrams, tables, illustrations, "
    "color coding, and any text inside images or callout boxes. "
    "For each symbol or icon, state what it represents if the page shows this. "
    "Be thorough — players will search these descriptions to understand game mechanics."
)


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


def describe_page_visually(client, page, page_num, log=print):
    """Render page as PNG and ask Gemini Vision to describe all visual content."""
    try:
        from google.genai import types
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        png_bytes = pix.tobytes("png")
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                VISUAL_PROMPT,
            ],
        )
        return response.text.strip()
    except Exception as e:
        log(f"  Visual description failed for page {page_num}: {e}")
        return ""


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

_embed_model = None  # loaded lazily on first use


def embed(texts, show_progress=True):
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBED_MODEL)
    vecs = _embed_model.encode(texts, show_progress_bar=show_progress, batch_size=32).astype("float32")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.maximum(norms, 1e-10)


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
        print(f"No {THREADS_PATH} found — run fetch_threads.py first to include forum data.")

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


def build_index_for_game(pdf_path, threads_path, index_path, chunks_path,
                         pages_cache_path, text_path, force=False, log=print,
                         visual_cache_path=None, gemini_client=None):
    """Build index for any game with explicit paths and a progress log callback."""
    if not force and os.path.exists(index_path) and os.path.exists(chunks_path):
        log("Index already exists.")
        return

    all_chunks = []

    if os.path.exists(pages_cache_path) and not force:
        log(f"Loading cached PDF pages...")
        with open(pages_cache_path, "r", encoding="utf-8") as f:
            pages = json.load(f)
    else:
        log("Extracting text from PDF (may take a while for scanned pages)...")
        pages = read_pdf(pdf_path)
        with open(pages_cache_path, "w", encoding="utf-8") as f:
            json.dump(pages, f, ensure_ascii=False, indent=2)
        with open(text_path, "w", encoding="utf-8") as f:
            for page_num, text in pages:
                f.write(f"\n\n--- PAGE {page_num} ---\n\n{text}")
        log("PDF cached.")

    for page_num, text in pages:
        if text.strip():
            all_chunks.extend(make_chunks(text, {"source": "pdf", "page": page_num}))
    log(f"PDF chunks: {len(all_chunks)}")

    # Visual descriptions via Gemini Vision
    if VISUAL_DESCRIPTIONS and visual_cache_path:
        visual_cache = {}
        if os.path.exists(visual_cache_path) and not force:
            log("Loading cached visual descriptions...")
            with open(visual_cache_path, "r", encoding="utf-8") as f:
                visual_cache = json.load(f)
        else:
            log("Generating visual descriptions with Gemini Vision...")

        client = gemini_client
        if client is None:
            from google import genai
            api_key = os.getenv("GEMINI_API_KEY")
            if api_key:
                client = genai.Client(api_key=api_key)

        if client:
            doc = fitz.open(pdf_path)
            new_pages = 0
            for page_num, _ in pages:
                key = str(page_num)
                if key not in visual_cache:
                    page = doc[page_num - 1]
                    desc = describe_page_visually(client, page, page_num, log)
                    visual_cache[key] = desc
                    new_pages += 1
                    with open(visual_cache_path, "w", encoding="utf-8") as f:
                        json.dump(visual_cache, f, ensure_ascii=False, indent=2)
            doc.close()
            if new_pages:
                log(f"Visual descriptions generated for {new_pages} page(s).")

            visual_before = len(all_chunks)
            for key, desc in visual_cache.items():
                if desc.strip():
                    all_chunks.extend(
                        make_chunks(desc, {"source": "pdf_visual", "page": int(key)})
                    )
            log(f"Visual chunks: {len(all_chunks) - visual_before}")
        else:
            log("Skipping visual descriptions — GEMINI_API_KEY not set.")

    if os.path.exists(threads_path):
        with open(threads_path, "r", encoding="utf-8") as f:
            threads_data = json.load(f)
        bgg_before = len(all_chunks)
        for item in threads_data:
            if isinstance(item, str):
                text, meta = item, {"source": "bgg", "thread_id": "", "subject": ""}
            else:
                text = item.get("content", "")
                meta = {"source": "bgg", "thread_id": item.get("thread_id", ""),
                        "subject": item.get("subject", "")}
            if text.strip():
                all_chunks.extend(make_chunks(text, meta))
        log(f"BGG chunks: {len(all_chunks) - bgg_before}")
    else:
        log("No threads file found — skipping BGG data.")

    log(f"Total chunks: {len(all_chunks)}")
    log("Embedding chunks (this takes a minute)...")
    vectors = embed([c["text"] for c in all_chunks], show_progress=False)

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    faiss.write_index(index, index_path)
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    log(f"Index saved: {index.ntotal} vectors, dim={dim}")


if __name__ == "__main__":
    build_index(force="--rebuild" in sys.argv)
