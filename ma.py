import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from dotenv import load_dotenv
import os
from config import EMBED_MODEL, LLM_MODEL, INDEX_PATH, CHUNKS_PATH, GAME_NAME

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise EnvironmentError("GEMINI_API_KEY not set. Add it to your .env file.")
genai.configure(api_key=GEMINI_API_KEY)

_embed_model = SentenceTransformer(EMBED_MODEL)
_llm = genai.GenerativeModel(LLM_MODEL)

index = faiss.read_index(INDEX_PATH)
with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    chunks = json.load(f)


def _embed_query(text):
    vec = _embed_model.encode([text]).astype("float32")
    norm = np.linalg.norm(vec, axis=1, keepdims=True)
    return vec / np.maximum(norm, 1e-10)


def search(query, k=8):
    scores, indices = index.search(_embed_query(query), k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        results.append({"chunk": chunks[idx], "score": float(score)})
    return results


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

    response = _llm.generate_content(prompt)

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
