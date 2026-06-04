"""
tools/doc_loader.py
Document ingestion:  PDF | plain text | URL → list of text chunks.
No heavy frameworks – uses only PyPDF2, requests, and BeautifulSoup.
"""
from __future__ import annotations
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import config

logger = logging.getLogger(__name__)


@dataclass
class DocChunk:
    text: str
    source: str
    page: int = 0
    chunk_index: int = 0
    metadata: dict = field(default_factory=dict)


# ── Chunking ───────────────────────────────────────────────────────────────
def _chunk_text(
    text: str,
    source: str,
    page: int = 0,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> List[DocChunk]:
    """Split `text` into overlapping windows."""
    size = chunk_size or config.CHUNK_SIZE
    ovlp = overlap or config.CHUNK_OVERLAP
    words = text.split()
    chunks: List[DocChunk] = []
    start = 0
    idx = 0
    while start < len(words):
        end = start + size
        chunk_words = words[start:end]
        chunks.append(DocChunk(
            text=" ".join(chunk_words),
            source=source,
            page=page,
            chunk_index=idx,
        ))
        start += size - ovlp
        idx += 1
    return chunks


# ── PDF loader ─────────────────────────────────────────────────────────────
def load_pdf(path: str | Path) -> List[DocChunk]:
    path = Path(path)
    try:
        import PyPDF2
        chunks: List[DocChunk] = []
        with open(path, "rb") as fh:
            reader = PyPDF2.PdfReader(fh)
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                text = re.sub(r"\s+", " ", text).strip()
                if text:
                    chunks.extend(_chunk_text(text, str(path), page=page_num + 1))
        logger.info("Loaded PDF %s → %d chunks", path.name, len(chunks))
        return chunks
    except Exception as exc:
        logger.error("PDF load failed (%s): %s", path, exc)
        return []


# ── Plain-text / markdown loader ───────────────────────────────────────────
def load_text_file(path: str | Path) -> List[DocChunk]:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
        chunks = _chunk_text(text, str(path))
        logger.info("Loaded text %s → %d chunks", path.name, len(chunks))
        return chunks
    except Exception as exc:
        logger.error("Text load failed (%s): %s", path, exc)
        return []


# ── URL loader ─────────────────────────────────────────────────────────────
def load_url(url: str) -> List[DocChunk]:
    try:
        import requests
        from bs4 import BeautifulSoup

        headers = {"User-Agent": "ResearchAgent/1.0"}
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")
        # Remove script / style / nav noise
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        text = soup.get_text(separator=" ", strip=True)
        text = re.sub(r"\s+", " ", text).strip()
        chunks = _chunk_text(text, url)
        logger.info("Loaded URL %s → %d chunks", url, len(chunks))
        return chunks
    except Exception as exc:
        logger.error("URL load failed (%s): %s", url, exc)
        return []


# ── Dispatcher ─────────────────────────────────────────────────────────────
def load_document(source: str) -> List[DocChunk]:
    """
    Auto-detect source type and return a list of DocChunk objects.
    `source` can be a file path (PDF / txt / md) or a URL.
    """
    if source.startswith("http://") or source.startswith("https://"):
        return load_url(source)
    p = Path(source)
    if p.suffix.lower() == ".pdf":
        return load_pdf(p)
    return load_text_file(p)
