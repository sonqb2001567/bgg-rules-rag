import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests
import xml.etree.ElementTree as ET
import html
import re
import time
import json
import os
from dotenv import load_dotenv
from config import GAME_ID, BGG_PAGES, THREADS_PATH

load_dotenv()

BGG_TOKEN = os.getenv("BGG_TOKEN")
_headers = {"Authorization": f"Bearer {BGG_TOKEN}"} if BGG_TOKEN else {}


def _get(url, retries=3):
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=_headers, timeout=30)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def _strip_html(text):
    if not text:
        return ""
    text = html.unescape(text)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def get_rules_forum_id(game_id=GAME_ID):
    url = f"https://boardgamegeek.com/xmlapi2/forumlist?id={game_id}&type=thing"
    root = ET.fromstring(_get(url).content)
    for forum in root.findall("forum"):
        if forum.attrib.get("title") == "Rules":
            return forum.attrib["id"]
    raise ValueError(f"No Rules forum found for game {game_id}")


def get_thread_ids(forum_id, pages=BGG_PAGES):
    ids = []
    for page in range(1, pages + 1):
        url = f"https://boardgamegeek.com/xmlapi2/forum?id={forum_id}&page={page}"
        root = ET.fromstring(_get(url).content)
        threads_el = root.find("threads")
        if threads_el is None:
            break
        page_ids = [t.attrib["id"] for t in threads_el.findall("thread") if "id" in t.attrib]
        if not page_ids:
            break
        ids.extend(page_ids)
        time.sleep(0.5)
    return ids


def get_thread_subjects(forum_id, pages=BGG_PAGES):
    """Return (thread_id, subject) pairs from the forum listing without fetching bodies."""
    results = []
    for page in range(1, pages + 1):
        url = f"https://boardgamegeek.com/xmlapi2/forum?id={forum_id}&page={page}"
        root = ET.fromstring(_get(url).content)
        threads_el = root.find("threads")
        if threads_el is None:
            break
        page_pairs = [
            (t.attrib["id"], t.attrib.get("subject", ""))
            for t in threads_el.findall("thread")
            if "id" in t.attrib
        ]
        if not page_pairs:
            break
        results.extend(page_pairs)
        time.sleep(0.5)
    return results


def get_thread_articles(thread_id):
    url = f"https://boardgamegeek.com/xmlapi2/thread?id={thread_id}"
    root = ET.fromstring(_get(url).content)

    subject_el = root.find("subject")
    subject = subject_el.text.strip() if subject_el is not None and subject_el.text else ""

    articles = []
    articles_el = root.find("articles")
    if articles_el is None:
        return articles

    for article in articles_el.findall("article"):
        body_el = article.find("body")
        if body_el is None or not body_el.text:
            continue
        content = _strip_html(body_el.text).strip()
        if len(content) >= 30:
            articles.append({
                "thread_id": thread_id,
                "subject": subject,
                "author": article.attrib.get("username", ""),
                "content": content,
            })
    return articles


def fetch_all(game_id=GAME_ID, pages=BGG_PAGES):
    return fetch_all_for_game(game_id, THREADS_PATH, pages=pages)


def fetch_all_for_game(bgg_id, threads_path, pages=BGG_PAGES, log=print):
    log(f"Getting Rules forum for game {bgg_id}...")
    forum_id = get_rules_forum_id(bgg_id)
    log(f"Forum ID: {forum_id}")

    thread_ids = get_thread_ids(forum_id, pages)
    log(f"Found {len(thread_ids)} threads across {pages} page(s)")

    all_articles = []
    for i, tid in enumerate(thread_ids, 1):
        try:
            arts = get_thread_articles(tid)
            all_articles.extend(arts)
        except Exception as e:
            log(f"  Warning: failed thread {tid}: {e}")
        if i % 10 == 0:
            log(f"  {i}/{len(thread_ids)} threads done, {len(all_articles)} articles so far")
        time.sleep(0.3)

    log(f"Total articles fetched: {len(all_articles)}")
    with open(threads_path, "w", encoding="utf-8") as f:
        json.dump(all_articles, f, ensure_ascii=False, indent=2)
    log(f"Saved to {threads_path}")
    return all_articles


if __name__ == "__main__":
    fetch_all_for_game(GAME_ID, THREADS_PATH)
    print(f"Saved to {THREADS_PATH}")
