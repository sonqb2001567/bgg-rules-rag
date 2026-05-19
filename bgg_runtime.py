"""
Runtime BGG thread retrieval.

Fetches the forum subject catalog once per session (TTL-refreshed), then on each
query fetches only the thread bodies whose subjects keyword-match the query.
Results are embedded with the caller's model and merged with FAISS scores.

All BGG calls fail silently — FAISS results are always returned unchanged.
"""

import logging
import re
import threading
import time

import numpy as np

logger = logging.getLogger(__name__)

# Session-level state
_subject_catalog: dict = {}   # bgg_id -> {"fetched_at": float, "subjects": [(tid, subject)]}
_thread_body_cache: dict = {} # thread_id -> [article_dict, ...]
_bgg_blocked_until: float = 0.0  # epoch; skip BGG until this passes

_catalog_lock = threading.Lock()
_body_lock = threading.Lock()


def _keywords(text: str) -> set:
    """Lowercase words > 3 chars with punctuation stripped."""
    return {w for w in re.sub(r"[^a-z0-9 ]", " ", text.lower()).split() if len(w) > 3}


def ensure_subject_catalog(bgg_id: int, pages: int, ttl_seconds: float) -> list:
    """Return (thread_id, subject) pairs, fetching from BGG if cache is stale."""
    with _catalog_lock:
        entry = _subject_catalog.get(bgg_id)
        if entry and (time.time() - entry["fetched_at"]) < ttl_seconds:
            return entry["subjects"]

    try:
        from pipeline.fetch_threads import get_rules_forum_id, get_thread_subjects
        forum_id = get_rules_forum_id(bgg_id)
        subjects = get_thread_subjects(forum_id, pages)
        with _catalog_lock:
            _subject_catalog[bgg_id] = {"fetched_at": time.time(), "subjects": subjects}
        logger.info("BGG subject catalog: %d threads for game %s", len(subjects), bgg_id)
        return subjects
    except Exception as exc:
        logger.warning("BGG subject catalog fetch failed: %s", exc)
        with _catalog_lock:
            return _subject_catalog.get(bgg_id, {}).get("subjects", [])


def fetch_thread_bodies_for_query(
    bgg_id: int,
    query: str,
    pages: int,
    max_threads: int,
    ttl_seconds: float,
) -> list:
    """Return article dicts for threads whose subjects keyword-match the query."""
    global _bgg_blocked_until

    if time.time() < _bgg_blocked_until:
        logger.debug("BGG blocked, skipping runtime fetch")
        return []

    subjects = ensure_subject_catalog(bgg_id, pages, ttl_seconds)
    if not subjects:
        return []

    query_kw = _keywords(query)
    candidates = [
        tid for tid, subj in subjects
        if query_kw & _keywords(subj)
    ][:max_threads]

    if not candidates:
        logger.debug("No BGG threads matched keywords for query: %r", query[:60])
        return []

    articles = []
    try:
        from pipeline.fetch_threads import get_thread_articles

        for tid in candidates:
            with _body_lock:
                if tid in _thread_body_cache:
                    articles.extend(_thread_body_cache[tid])
                    continue

            try:
                fetched = get_thread_articles(tid)
                with _body_lock:
                    _thread_body_cache[tid] = fetched
                articles.extend(fetched)
                time.sleep(0.3)
            except Exception as exc:
                logger.warning("Failed to fetch BGG thread %s: %s", tid, exc)

    except (ConnectionError, OSError) as exc:
        logger.warning("BGG connection error, blocking for 5 min: %s", exc)
        _bgg_blocked_until = time.time() + 300

    return articles


def runtime_bgg_search(
    bgg_id: int,
    query: str,
    query_vec: np.ndarray,
    embed_fn,
    pages: int,
    max_threads: int,
    ttl_seconds: float,
    min_score: float,
) -> list:
    """
    Fetch relevant BGG thread chunks and score them against query_vec.

    Returns list of {"chunk": dict, "score": float} sorted descending by score.
    Returns [] on any failure — never raises.
    """
    try:
        from pipeline.build_index import make_chunks

        articles = fetch_thread_bodies_for_query(
            bgg_id, query, pages, max_threads, ttl_seconds
        )
        if not articles:
            return []

        all_chunks = []
        for art in articles:
            meta = {"source": "bgg", "thread_id": art["thread_id"], "subject": art["subject"]}
            all_chunks.extend(make_chunks(art["content"], meta))

        if not all_chunks:
            return []

        texts = [c["text"] for c in all_chunks]
        vecs = embed_fn(texts)  # shape (N, dim), L2-normalized by caller

        # inner product on normalized vectors == cosine similarity
        scores = (vecs @ query_vec).tolist()

        results = [
            {"chunk": c, "score": float(s)}
            for c, s in zip(all_chunks, scores)
            if float(s) >= min_score
        ]
        results.sort(key=lambda r: r["score"], reverse=True)
        logger.info("BGG runtime: %d chunks from %d articles, %d above threshold",
                    len(all_chunks), len(articles), len(results))
        return results

    except Exception as exc:
        logger.warning("runtime_bgg_search failed: %s", exc)
        return []
