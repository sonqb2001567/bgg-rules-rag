import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv
import os
import logging
import bgg_runtime
from config import (
    EMBED_MODEL, LLM_MODEL, INDEX_PATH, CHUNKS_PATH, GAME_NAME, GAME_ID,
    BGG_RUNTIME_ENABLED, BGG_RUNTIME_PAGES, BGG_RUNTIME_MAX_THREADS,
    BGG_RUNTIME_CATALOG_TTL, BGG_RUNTIME_MIN_SCORE,
)

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise EnvironmentError("GEMINI_API_KEY not set. Add it to your .env file.")
_client = genai.Client(api_key=GEMINI_API_KEY)

_embed_model = SentenceTransformer(EMBED_MODEL)

index = faiss.read_index(INDEX_PATH)
with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    chunks = json.load(f)


def _embed_query(text):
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


def search(query, k=8):
    q_vec = _embed_query(query)
    scores, indices = index.search(q_vec, k)
    results = [
        {"chunk": chunks[idx], "score": float(score)}
        for score, idx in zip(scores[0], indices[0])
        if idx >= 0
    ]
    if BGG_RUNTIME_ENABLED:
        runtime = bgg_runtime.runtime_bgg_search(
            bgg_id=GAME_ID,
            query=query,
            query_vec=q_vec[0],
            embed_fn=_embed_batch,
            pages=BGG_RUNTIME_PAGES,
            max_threads=BGG_RUNTIME_MAX_THREADS,
            ttl_seconds=BGG_RUNTIME_CATALOG_TTL,
            min_score=BGG_RUNTIME_MIN_SCORE,
        )
        results = _merge(results + runtime, k)
    return results


def _source_label(chunk):
    if isinstance(chunk, str):
        return "[Source]"
    src = chunk.get("source", "")
    if src == "pdf":
        return f"[Rulebook p.{chunk.get('page', '?')}]"
    if src == "pdf_visual":
        return f"[Rulebook p.{chunk.get('page', '?')} (visual)]"
    if src == "bgg":
        subj = (chunk.get("subject") or "thread")[:60]
        return f"[BGG: {subj}]"
    return "[Source]"


def ask(query, k=8):
    results = search(query, k=k)

    context_parts = []
    seen_sources = []
    for r in results:
        label = _source_label(r["chunk"])
        text = r["chunk"]["text"] if isinstance(r["chunk"], dict) else r["chunk"]
        context_parts.append(f"{label}\n{text}")
        if label not in seen_sources:
            seen_sources.append(label)

    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are a precise rules assistant for the board game {GAME_NAME}.

Answer the question ONLY using the reference material provided below.
- Give a clear, direct answer.
- If the exact rule is stated, quote it briefly.
- If the material does not contain enough information, say: "The rules material I have doesn't cover this directly."
- Do not guess or infer beyond what the material says.

Reference material:
{context}

Question: {query}
Answer:"""

    response = _client.models.generate_content(model=LLM_MODEL, contents=prompt)

    print("\n=== Sources ===")
    for s in seen_sources:
        print(f"  {s}")
    print("\n=== Answer ===")
    print(response.text)

    return response.text


def main():
    print(f"Board Game Rules Assistant — {GAME_NAME}")
    print("Type your rules question, or 'quit' to exit.\n")
    while True:
        try:
            query = input("Question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        ask(query)
        print()


if __name__ == "__main__":
    main()
