from pathlib import Path

ROOT = Path(__file__).parent
CATAN_DIR = ROOT / "games" / "catan"

GAME_ID = 13
GAME_NAME = "Catan"
PDF_PATH = str(CATAN_DIR / "rules.pdf")

EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "gemini-2.5-flash"

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
BGG_PAGES = 3
TOP_K = 5
MIN_SCORE = 0.3
VISUAL_DESCRIPTIONS = True
VISUAL_CACHE_PATH = str(CATAN_DIR / "visual_cache.json")

INDEX_PATH = str(CATAN_DIR / "index.faiss")
CHUNKS_PATH = str(CATAN_DIR / "chunks.json")
THREADS_PATH = str(CATAN_DIR / "threads.json")
PAGES_CACHE_PATH = str(CATAN_DIR / "pages_cache.json")
TEXT_PATH = str(CATAN_DIR / "output.txt")
