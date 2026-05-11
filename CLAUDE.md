# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Git discipline

Commit and push after every meaningful change — completed feature, bug fix, refactor, or config update. Do not batch unrelated changes into one commit.

```bash
git add <specific files>
git commit -m "short description of what changed and why"
git push
```

Commit message format: imperative mood, under 72 characters, focused on the *why* not the *what* when non-obvious (e.g. `"Switch FAISS to IndexFlatIP for correct cosine similarity"` not `"Update main.py"`).

## Running the pipeline

The app has three stages run in order:

```bash
# 1. Fetch BGG Rules forum threads for the configured game
python read_xml.py

# 2. Build the FAISS index from PDF + fetched threads
python main.py

# Force-rebuild even if index.faiss already exists (e.g. after changing config or sources)
python main.py --rebuild

# 3. Launch the interactive rules Q&A loop
python ma.py
```

All scripts require the virtual environment and a `.env` file with `GEMINI_API_KEY` and `BGG_TOKEN`.

## Architecture

### Pipeline overview

```
read_xml.py  →  threads.json  →┐
                                ├→  main.py  →  index.faiss + chunks.json  →  ma.py
config.py → PDF (local file)  →┘
```

**`read_xml.py`** calls the BGG XML API (`forumlist` → `forum` → `thread` endpoints), strips HTML from post bodies, and saves a list of article dicts to `threads.json`.

**`main.py`** handles two source types:
- PDF: PyMuPDF extracts text block by block; Tesseract OCR is used as a fallback for blocks that appear noisy/empty. Extracted pages are cached in `pages_cache.json` so OCR is only run once.
- BGG threads: loaded from `threads.json` (supports both the old plain-string format and the new dict format for backward compatibility).

Both sources are chunked with word-level sliding windows (`CHUNK_SIZE`/`CHUNK_OVERLAP` from `config.py`). Each chunk is a dict:
```python
{"text": "...", "source": "pdf", "page": 3}
{"text": "...", "source": "bgg", "thread_id": "12345", "subject": "..."}
```
Embeddings are L2-normalized before being stored in a `faiss.IndexFlatIP` — this makes inner product equivalent to cosine similarity.

**`ma.py`** encodes the query with the same embedding model (also normalized), searches the index for the top-k chunks, formats them with source labels (`[Rulebook p.N]` / `[BGG: subject]`), and passes them as context to Gemini.

### Configuration (`config.py`)

All game-specific and model settings live here. To add a new game, update `GAME_ID`, `GAME_NAME`, and `PDF_PATH`, then re-run the full pipeline.

### Key design constraints

- **Index format**: `IndexFlatIP` requires normalized vectors. If you switch embedding models, you must rebuild the index (`--rebuild`) — the existing `index.faiss` will silently return wrong results if used with a different model or normalization.
- **chunks.json is the source of truth for retrieval metadata** — the FAISS index only stores vectors; chunk text and source metadata come from the parallel `chunks.json` array at the same index positions.
- **BGG API rate limiting**: `read_xml.py` sleeps between requests (0.5s per page, 0.3s per thread). Do not remove these or the API will throttle/block.
