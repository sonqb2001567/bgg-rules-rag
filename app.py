import faiss
import json
import numpy as np
import os
import re
import threading
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv
from config import (
    EMBED_MODEL, LLM_MODEL, TOP_K, MIN_SCORE,
    BGG_RUNTIME_ENABLED, BGG_RUNTIME_PAGES, BGG_RUNTIME_MAX_THREADS,
    BGG_RUNTIME_CATALOG_TTL, BGG_RUNTIME_MIN_SCORE,
)
import firebase_storage as fb
import bgg_runtime

load_dotenv()

app = Flask(__name__)
ROOT = Path(__file__).parent

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise EnvironmentError("GEMINI_API_KEY not set in .env")

_client = genai.Client(api_key=GEMINI_API_KEY)
_embed_model = SentenceTransformer(EMBED_MODEL)

REGISTRY_PATH = ROOT / "games" / "registry.json"
GAMES = {}        # game_id → info dict
_game_cache = {}  # game_id → (faiss_index, chunks)
_pipeline = {}    # game_id → {"running": bool, "logs": [], "error": str|None}


# ── Game registry ─────────────────────────────────────────────────────────────

def _load_registry():
    if not REGISTRY_PATH.exists():
        fb.download_file("registry.json", str(REGISTRY_PATH))
    if REGISTRY_PATH.exists():
        with open(REGISTRY_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}

def _save_registry(reg):
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=2)
    fb.upload_file(str(REGISTRY_PATH), "registry.json")

def _make_game_entry(game_id, name, bgg_id):
    d = ROOT / "games" / game_id
    return {
        "name":              name,
        "bgg_id":            int(bgg_id),
        "pdf_path":          str(d / "rules.pdf"),
        "index_path":        str(d / "index.faiss"),
        "chunks_path":       str(d / "chunks.json"),
        "threads_path":      str(d / "threads.json"),
        "pages_cache_path":  str(d / "pages_cache.json"),
        "text_path":         str(d / "output.txt"),
        "visual_cache_path": str(d / "visual_cache.json"),
    }

for _gid, _gdata in _load_registry().items():
    GAMES[_gid] = _make_game_entry(_gid, _gdata["name"], _gdata["bgg_id"])


# ── Helpers ───────────────────────────────────────────────────────────────────

def _pull_from_firebase(game_id):
    """Download index + chunks from Firebase if missing locally."""
    g = GAMES.get(game_id, {})
    remote = f"games/{game_id}"
    for key, fname in (("index_path", "index.faiss"), ("chunks_path", "chunks.json")):
        local = g.get(key, "")
        if local and not Path(local).exists():
            fb.download_file(f"{remote}/{fname}", local)

def _is_ready(game_id):
    _pull_from_firebase(game_id)
    g = GAMES.get(game_id, {})
    return (Path(g.get("index_path", "")).exists() and
            Path(g.get("chunks_path", "")).exists())

def _load_game(game_id):
    if game_id not in _game_cache:
        g = GAMES[game_id]
        idx = faiss.read_index(g["index_path"])
        with open(g["chunks_path"], encoding="utf-8") as f:
            chunks = json.load(f)
        _game_cache[game_id] = (idx, chunks)
    return _game_cache[game_id]

def _embed(text):
    vec = _embed_model.encode([text]).astype("float32")
    norm = np.linalg.norm(vec, axis=1, keepdims=True)
    return vec / np.maximum(norm, 1e-10)

def _embed_batch(texts):
    vecs = _embed_model.encode(texts).astype("float32")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.maximum(norms, 1e-10)

def _merge(results, k):
    seen, out = set(), []
    for r in sorted(results, key=lambda x: x["score"], reverse=True):
        chunk = r["chunk"]
        fp = chunk["text"][:80] if isinstance(chunk, dict) else chunk[:80]
        if fp not in seen:
            seen.add(fp)
            out.append(r)
    return out[:k]

def _source_label(chunk):
    if isinstance(chunk, str):
        return "[Source]"
    src = chunk.get("source", "")
    if src == "pdf":
        return f"[Rulebook p.{chunk.get('page', '?')}]"
    if src == "pdf_visual":
        return f"[Rulebook p.{chunk.get('page', '?')} (visual)]"
    if src == "bgg":
        return f"[BGG: {(chunk.get('subject') or 'thread')[:60]}]"
    return "[Source]"


# ── Pipeline runner ───────────────────────────────────────────────────────────

def _run_pipeline_thread(game_id):
    ps = _pipeline[game_id]

    def log(msg):
        print(f"[{game_id}] {msg}")
        ps["logs"].append(str(msg))

    try:
        from pipeline.fetch_threads import fetch_all_for_game
        from pipeline.build_index import build_index_for_game
        from config import BGG_PAGES

        g = GAMES[game_id]
        log(f"Step 1/2 — Fetching BGG forum threads for {g['name']}...")
        fetch_all_for_game(g["bgg_id"], g["threads_path"], pages=BGG_PAGES, log=log)

        log("Step 2/2 — Building FAISS index...")
        build_index_for_game(
            pdf_path=g["pdf_path"],
            threads_path=g["threads_path"],
            index_path=g["index_path"],
            chunks_path=g["chunks_path"],
            pages_cache_path=g["pages_cache_path"],
            text_path=g["text_path"],
            visual_cache_path=g["visual_cache_path"],
            gemini_client=_client,
            log=log,
        )
        _game_cache.pop(game_id, None)  # bust cached index

        log("Uploading to Firebase Storage...")
        remote = f"games/{game_id}"
        for key, fname in (
            ("index_path",        "index.faiss"),
            ("chunks_path",       "chunks.json"),
            ("threads_path",      "threads.json"),
            ("visual_cache_path", "visual_cache.json"),
        ):
            local = g.get(key, "")
            if local and Path(local).exists():
                fb.upload_file(local, f"{remote}/{fname}")

        ps["running"] = False
        log("Pipeline complete!")
    except Exception as e:
        ps["running"] = False
        ps["error"] = str(e)
        log(f"Error: {e}")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/games", methods=["GET"])
def list_games():
    return jsonify([
        {"id": gid, "name": g["name"], "ready": _is_ready(gid)}
        for gid, g in GAMES.items()
    ])


@app.route("/games", methods=["POST"])
def add_game():
    name   = (request.form.get("name") or "").strip()
    bgg_id = (request.form.get("bgg_id") or "").strip()
    pdf    = request.files.get("pdf")

    if not name:
        return jsonify({"error": "Game name is required"}), 400
    if not bgg_id or not bgg_id.isdigit():
        return jsonify({"error": "BGG Game ID must be a number"}), 400
    if not pdf or not pdf.filename:
        return jsonify({"error": "Rulebook PDF is required"}), 400
    if not pdf.filename.lower().endswith(".pdf"):
        return jsonify({"error": "File must be a PDF"}), 400

    game_id = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    if not game_id:
        return jsonify({"error": "Cannot create a valid ID from that name"}), 400
    if game_id in GAMES:
        return jsonify({"error": f'A game named "{name}" already exists'}), 409

    game_dir = ROOT / "games" / game_id
    game_dir.mkdir(parents=True, exist_ok=True)
    pdf_local = str(game_dir / "rules.pdf")
    pdf.save(pdf_local)
    fb.upload_file(pdf_local, f"games/{game_id}/rules.pdf")

    GAMES[game_id] = _make_game_entry(game_id, name, int(bgg_id))
    reg = _load_registry()
    reg[game_id] = {"name": name, "bgg_id": int(bgg_id)}
    _save_registry(reg)

    return jsonify({"id": game_id, "name": name, "ready": False}), 201


@app.route("/games/<game_id>/status")
def game_status(game_id):
    if game_id not in GAMES:
        return jsonify({"error": "Unknown game"}), 404
    ps = _pipeline.get(game_id)
    return jsonify({
        "ready": _is_ready(game_id),
        "pipeline": {
            "running": ps["running"],
            "logs":    ps["logs"],
            "error":   ps["error"],
        } if ps else None,
    })


@app.route("/games/<game_id>/sync", methods=["POST"])
def sync_game(game_id):
    if game_id not in GAMES:
        return jsonify({"error": "Unknown game"}), 404
    g = GAMES[game_id]
    remote = f"games/{game_id}"
    results = {}
    for key, fname in (
        ("index_path",        "index.faiss"),
        ("chunks_path",       "chunks.json"),
        ("threads_path",      "threads.json"),
        ("visual_cache_path", "visual_cache.json"),
        ("pdf_path",          "rules.pdf"),
    ):
        local = g.get(key, "")
        if local:
            ok = fb.download_file(f"{remote}/{fname}", local)
            results[fname] = "downloaded" if ok else "not found"
    _game_cache.pop(game_id, None)
    return jsonify({"game_id": game_id, "files": results})


@app.route("/pipeline/run/<game_id>", methods=["POST"])
def run_pipeline(game_id):
    if game_id not in GAMES:
        return jsonify({"error": "Unknown game"}), 404
    ps = _pipeline.get(game_id)
    if ps and ps["running"]:
        return jsonify({"error": "Pipeline already running"}), 409

    _pipeline[game_id] = {"running": True, "logs": [], "error": None}
    threading.Thread(target=_run_pipeline_thread, args=(game_id,), daemon=True).start()
    return jsonify({"started": True})


@app.route("/ask", methods=["POST"])
def ask():
    data     = request.get_json(silent=True) or {}
    game_id  = data.get("game_id", "")
    question = (data.get("question") or "").strip()

    if not question:
        return jsonify({"error": "No question provided"}), 400
    if game_id not in GAMES:
        return jsonify({"error": "Unknown game"}), 400
    if not _is_ready(game_id):
        return jsonify({"error": "Index not built yet — run the pipeline first"}), 409

    game_name = GAMES[game_id]["name"]
    bgg_id = GAMES[game_id]["bgg_id"]
    idx, chunks = _load_game(game_id)

    q_vec = _embed(question)
    scores, indices = idx.search(q_vec, TOP_K)

    results = [
        {"chunk": chunks[i], "score": float(score)}
        for score, i in zip(scores[0], indices[0])
        if i >= 0 and score >= MIN_SCORE
    ]

    if BGG_RUNTIME_ENABLED:
        runtime = bgg_runtime.runtime_bgg_search(
            bgg_id=bgg_id,
            query=question,
            query_vec=q_vec[0],
            embed_fn=_embed_batch,
            pages=BGG_RUNTIME_PAGES,
            max_threads=BGG_RUNTIME_MAX_THREADS,
            ttl_seconds=BGG_RUNTIME_CATALOG_TTL,
            min_score=BGG_RUNTIME_MIN_SCORE,
        )
        results = _merge(results + runtime, TOP_K)

    context_parts, seen_sources = [], []
    for r in results:
        chunk  = r["chunk"]
        label  = _source_label(chunk)
        text   = chunk["text"] if isinstance(chunk, dict) else chunk
        context_parts.append(f"{label}\n{text}")
        if label not in seen_sources:
            seen_sources.append(label)

    context = "\n\n---\n\n".join(context_parts)
    prompt = f"""You are a rules assistant for {game_name}. Answer using ONLY the reference material below.
Be concise and direct. Quote the rule briefly if it states the answer exactly.
If the material does not cover this, say so — do not guess.

{context}

Question: {question}
Answer:"""

    response = _client.models.generate_content(model=LLM_MODEL, contents=prompt)
    return jsonify({"answer": response.text, "sources": seen_sources})


if __name__ == "__main__":
    app.run(debug=True, port=5000, threaded=True, use_reloader=False)
