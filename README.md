# Board Game Rules Assistant

A Retrieval-Augmented Generation (RAG) system that answers board game rules questions in natural
language, with citations back to the exact rulebook page or forum thread the answer came from.

Instead of flipping through a 30-page PDF rulebook or digging through forum archives, you ask a
question and get a short answer plus its sources — `[Rulebook p.12]`, `[BGG: Robber placement]`.

---

## Why RAG

An LLM asked about board game rules from memory will confidently invent them. This system
retrieves the most relevant passages from the actual rules corpus first, then passes *only those
passages* to the model as mandatory context. The prompt instructs the model to answer from the
supplied material alone and to say so explicitly when the material does not cover the question.

---

## Features

- **Grounded Q&A** — every answer ships with the sources it was derived from.
- **Two knowledge sources** — the official rulebook PDF *and* the BoardGameGeek (BGG) *Rules*
  forum, so community clarifications of ambiguous rules are searchable too.
- **Visual understanding** — each PDF page is rendered and described by Gemini Vision (icons,
  diagrams, tables, colour coding, text inside illustrations). Those descriptions are indexed
  alongside the text, so questions about symbols and diagrams are answerable.
- **OCR fallback** — text blocks that come out noisy or empty from the PDF parser are re-rendered
  at 3× and run through Tesseract, so scanned rulebooks work.
- **Runtime BGG retrieval** — on top of the prebuilt index, every query also searches BGG live,
  picking up discussions posted after the index was built. Fails silently: if BGG is unreachable,
  answers still come from the rulebook.
- **Multi-game** — add a new game from the web UI by uploading a PDF and entering its BGG ID.
  No code changes.
- **Optional cloud sync** — indexes and derived artifacts sync to Firebase Storage, so a second
  machine can serve queries without rebuilding anything.
- **Two interfaces** — a web UI and an interactive CLI.

---

## Architecture

```
PHASE 1 — INDEX BUILD (once per game)

  rules.pdf ──► PyMuPDF block extraction
                      │   (noisy/empty blocks → Tesseract OCR)
                      ├──► pages_cache.json    (cache, so OCR runs only once)
                      └──► output.txt          (human-readable dump for inspection)
                      │
  rules.pdf ──► Gemini Vision page descriptions ──► visual_cache.json
                      │
  BGG XML API ──► fetch_threads.py ──► threads.json
                      │
                      ▼
            Sliding-window chunking (300 words, 50 overlap)
                      ▼
            Embed + L2-normalise (all-MiniLM-L6-v2)
                      ▼
            index.faiss + chunks.json ──► Firebase Storage


PHASE 2 — QUERY (per question)

  question ──► embed ──► FAISS top-5 (score ≥ 0.30)
                   │
                   └──► live BGG search (keyword-match thread subjects,
                        fetch bodies, embed, score ≥ 0.35)
                   ▼
           merge, deduplicate, take top-5
                   ▼
           build prompt with source labels
                   ▼
           Gemini ──► { answer, sources }
```

### Design notes

- `IndexFlatIP` + L2-normalised vectors means inner product **is** cosine similarity. Skip the
  normalisation and the scores are meaningless.
- `chunks.json` is the source of truth for retrieval metadata. FAISS stores vectors only —
  position *i* in the index maps to element *i* in `chunks.json`. The two files are a matched
  pair and must be rebuilt together.
- Changing the embedding model **requires** `--rebuild`. A stale index will not error; it will
  quietly return wrong results.

---

## Tech stack

| Layer | Technology |
|---|---|
| Web server | Flask |
| PDF extraction | PyMuPDF (`fitz`) |
| OCR fallback | Tesseract via `pytesseract` |
| Visual understanding | Gemini Vision (`gemini-2.5-flash`) |
| Embeddings | `sentence-transformers` — `all-MiniLM-L6-v2` (384-dim) |
| Vector search | FAISS — `IndexFlatIP` (cosine similarity) |
| Answer generation | Google Gemini (`gemini-2.5-flash`) |
| Community source | BoardGameGeek XML API 2 |
| Cloud storage | Firebase Admin SDK / Storage (optional) |

---

## Prerequisites

- **Python 3.10+** (developed and tested on 3.14)
- **Tesseract OCR** installed and on `PATH` — required for the index build only, not for
  querying. On Windows the UB-Mannheim build is the usual choice.
- **A Google Gemini API key** — required.
- **A BGG token** — optional, raises API rate limits.
- **A Firebase service account** — optional, only for cloud sync.

---

## Installation

```bash
git clone https://github.com/sonqb2001567/bgg-rules-rag.git
cd bgg-rules-rag

python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux / Git Bash
source .venv/bin/activate

pip install flask python-dotenv requests \
            pymupdf pytesseract pillow \
            sentence-transformers faiss-cpu numpy \
            google-genai firebase-admin
```

Then create a `.env` file in the project root:

```ini
GEMINI_API_KEY=your-gemini-api-key
BGG_TOKEN=your-bgg-token          # optional

# Optional — only needed for Firebase sync
FIREBASE_SERVICE_ACCOUNT=/absolute/path/to/serviceAccount.json
FIREBASE_STORAGE_BUCKET=your-bucket.appspot.com
```

`.env` and service-account JSON files are gitignored. Never commit them.

> **Note:** make sure you are running the interpreter inside `.venv`, not a global Python.
> `ModuleNotFoundError: No module named 'faiss'` almost always means the virtualenv is not active.

---

## Usage

### Web UI (recommended)

```bash
python app.py
```

Open <http://localhost:5000>.

1. Pick a game from the dropdown. The status dot shows whether its index is built.
2. If it is not built, click **Build Index**. The pipeline runs in a background thread and
   streams its progress log into the page.
3. Once the index is ready, the input box appears. Ask away.

**Adding a game:** click **+ Add Game**, enter a name, the BGG game ID, and upload the rulebook
PDF. The BGG ID comes from the game's URL — `boardgamegeek.com/boardgame/13/catan` → `13`.
A `games/<game_id>/` directory is created and the game is added to the registry; then click
**Build Index**.

The first build takes anywhere from a few minutes to much longer depending on page count — OCR
and Gemini Vision are the slow steps. Both are cached, so subsequent builds are fast.

### CLI

Set the target game in `config.py` (`GAME_ID`, `GAME_NAME`, `PDF_PATH`) first, then:

```bash
# 1. Fetch BGG Rules forum threads
python pipeline/fetch_threads.py

# 2. Build the FAISS index from PDF + threads
python pipeline/build_index.py

# Force a full rebuild (after changing config or sources)
python pipeline/build_index.py --rebuild

# 3. Interactive Q&A loop
python ma.py
```

`--rebuild` bypasses every cache: the PDF is re-parsed, OCR re-runs, and visual descriptions are
regenerated. Use it whenever you change `EMBED_MODEL`, `CHUNK_SIZE`, or `CHUNK_OVERLAP`.

---

## API

| Method & path | Purpose |
|---|---|
| `GET /` | Web UI |
| `GET /games` | List games with a `ready` flag |
| `POST /games` | Add a game (`name`, `bgg_id`, `pdf` multipart upload) |
| `GET /games/<id>/status` | Index readiness plus live pipeline logs |
| `POST /games/<id>/sync` | Pull all artifacts for a game from Firebase |
| `POST /pipeline/run/<id>` | Kick off the index build in a background thread |
| `POST /ask` | `{game_id, question}` → `{answer, sources}` |

```bash
curl -X POST http://localhost:5000/ask \
     -H "Content-Type: application/json" \
     -d '{"game_id":"catan","question":"Can I build a road through another player'\''s settlement?"}'
```

---

## Project layout

```
app.py                  Flask server — UI + REST API
ma.py                   CLI Q&A loop
config.py               Game and model settings
bgg_runtime.py          Live BGG thread retrieval
firebase_storage.py     Firebase Storage wrapper
pipeline/
  fetch_threads.py      BGG XML API → threads.json
  build_index.py        PDF + threads → index.faiss + chunks.json
templates/
  index.html            Entire web UI (vanilla HTML/CSS/JS, no build step)
games/
  registry.json         game_id → {name, bgg_id}
  <game_id>/
    rules.pdf           source rulebook
    index.faiss         vector index          (generated)
    chunks.json         metadata, parallel to the index (generated)
    threads.json        BGG forum articles    (generated)
    pages_cache.json    PDF text/OCR cache    (generated)
    visual_cache.json   Gemini Vision output  (generated)
    output.txt          readable text dump    (generated)
```

Everything marked *(generated)* is gitignored and reproducible from the pipeline.

---

## Configuration

All settings live in `config.py`. Paths are built with `pathlib` relative to the project root, so
scripts work from any working directory.

| Setting | Default | Meaning |
|---|---|---|
| `EMBED_MODEL` | `all-MiniLM-L6-v2` | Embedding model (384-dim) |
| `LLM_MODEL` | `gemini-2.5-flash` | Answer generation model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 300 / 50 | Sliding window, in words |
| `TOP_K` | 5 | Chunks passed to the LLM as context |
| `MIN_SCORE` | 0.30 | Minimum cosine score for FAISS hits |
| `VISUAL_DESCRIPTIONS` | `True` | Toggle the Gemini Vision step |
| `BGG_PAGES` | 3 | Forum pages crawled during the build |
| `BGG_RUNTIME_ENABLED` | `True` | Toggle live BGG retrieval at query time |
| `BGG_RUNTIME_MAX_THREADS` | 5 | Max thread bodies fetched per query |
| `BGG_RUNTIME_CATALOG_TTL` | 3600 | Seconds before the subject catalog refreshes |
| `BGG_RUNTIME_MIN_SCORE` | 0.35 | Minimum cosine score for live BGG chunks |

In web mode the game list comes from `games/registry.json`; the game-specific values in
`config.py` apply to the CLI and to pipeline scripts run directly.

> BGG rate limiting: `fetch_threads.py` sleeps between requests (0.5 s per forum page, 0.3 s per
> thread). Removing those sleeps will get you throttled or blocked.

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'faiss'` | Virtualenv not active — run `.venv/Scripts/python.exe app.py` |
| `EnvironmentError: GEMINI_API_KEY not set` | Missing or misplaced `.env` in the project root |
| `TesseractNotFoundError` | Tesseract not installed or not on `PATH`. Affects index builds only |
| `Index not built yet` when asking | Click **Build Index**, or run `pipeline/build_index.py` |
| Answers are nonsense | Index was likely built with a different embedding model — rebuild with `--rebuild` |
| No `[BGG: ...]` sources appear | No thread subject matched the query keywords, or BGG is unreachable. Rulebook answers still work |
| `Firebase not configured` in the log | Expected when not using Firebase; everything works locally |

---

## Known issues & roadmap

Honest status of the project, roughly in priority order:

- **Chunks are silently truncated at embedding time.** `all-MiniLM-L6-v2` has a 256-token limit,
  but chunking counts *words* (300). Measured on the Catan index: 74 of 140 chunks (52.9%) exceed
  the limit, losing an average of 143 tokens each. Those tails are never embedded, so some rules
  are unfindable by search even though they are in the index. Fix: chunk by tokenizer output
  rather than whitespace.
- **No evaluation harness.** No retrieval or generation metrics exist yet. Planned: a golden set
  with page-level ground truth (Recall@k, MRR, nDCG), RAGAS, LLM-as-a-judge, and claim-level
  hallucination checks. Needed before any of the improvements below can be shown to help.
- **Retrieval is dense-only.** Rulebooks are full of exact terms (*longest road*, *robber*,
  *rolling a 7*) where lexical search wins. Planned: BM25 + dense hybrid fused with RRF, and a
  cross-encoder reranker over a wider candidate set.
- **Similarity thresholds are hand-picked.** `MIN_SCORE` and `BGG_RUNTIME_MIN_SCORE` were guessed,
  not tuned. They should be fitted on the eval set.
- **Weak deduplication.** `_merge()` fingerprints the first 80 characters, but overlapping chunks
  differ at the *start* and repeat in the *middle*, so near-duplicates still reach the context.
- **No tests, no dependency manifest, no CI.** All planned.
- **`app.run(debug=True)`** — the Werkzeug debugger is an RCE risk if ever exposed beyond
  localhost. `POST /games` also accepts unauthenticated, unbounded PDF uploads. Both need fixing
  before any real deployment.
