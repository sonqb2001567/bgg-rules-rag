import faiss
import json
import numpy as np
import os

from flask import Flask, jsonify, render_template, request
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv
from config import EMBED_MODEL, INDEX_PATH, CHUNKS_PATH

load_dotenv()

app = Flask(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise EnvironmentError("GEMINI_API_KEY not set in .env")

_client = genai.Client(api_key=GEMINI_API_KEY)
_embed_model = SentenceTransformer(EMBED_MODEL)

GAMES = {
    "catan": {
        "name": "Catan",
        "index_path": INDEX_PATH,
        "chunks_path": CHUNKS_PATH,
    }
}

_game_cache = {}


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


def _source_label(chunk):
    if isinstance(chunk, str):
        return "[Source]"
    src = chunk.get("source", "")
    if src == "pdf":
        return f"[Rulebook p.{chunk.get('page', '?')}]"
    if src == "bgg":
        subj = (chunk.get("subject") or "thread")[:60]
        return f"[BGG: {subj}]"
    return "[Source]"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/games")
def games():
    return jsonify([{"id": k, "name": v["name"]} for k, v in GAMES.items()])


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    game_id = data.get("game_id", "catan")
    question = (data.get("question") or "").strip()

    if not question:
        return jsonify({"error": "No question provided"}), 400
    if game_id not in GAMES:
        return jsonify({"error": "Unknown game"}), 400

    game_name = GAMES[game_id]["name"]
    idx, chunks = _load_game(game_id)

    scores, indices = idx.search(_embed(question), 8)

    context_parts = []
    seen_sources = []
    for score, i in zip(scores[0], indices[0]):
        if i < 0:
            continue
        chunk = chunks[i]
        label = _source_label(chunk)
        text = chunk["text"] if isinstance(chunk, dict) else chunk
        context_parts.append(f"{label}\n{text}")
        if label not in seen_sources:
            seen_sources.append(label)

    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are a precise rules assistant for the board game {game_name}.

Answer the question ONLY using the reference material provided below.
- Give a clear, direct answer.
- If the exact rule is stated, quote it briefly.
- If the material does not contain enough information, say: "The rules material I have doesn't cover this directly."
- Do not guess or infer beyond what the material says.

Reference material:
{context}

Question: {question}
Answer:"""

    response = _client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    return jsonify({"answer": response.text, "sources": seen_sources})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
