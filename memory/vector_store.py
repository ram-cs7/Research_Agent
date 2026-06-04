"""
memory/vector_store.py
ChromaDB-backed vector store.
Embeddings are generated locally using sentence-transformers (free, no API key).
"""
from __future__ import annotations
import logging
import uuid
from typing import List, Optional

import chromadb

import config
from tools.doc_loader import DocChunk

logger = logging.getLogger(__name__)

# Lazy-loaded singletons
_chroma_client: chromadb.PersistentClient | None = None
_embedder = None  # sentence_transformers.SentenceTransformer


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading embedding model: %s", config.EMBEDDING_MODEL)
        _embedder = SentenceTransformer(config.EMBEDDING_MODEL)
    return _embedder


def _get_client() -> chromadb.PersistentClient:
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(
            path=str(config.CHROMA_PERSIST_DIR),
        )
    return _chroma_client


def _embed(texts: List[str]) -> List[List[float]]:
    embedder = _get_embedder()
    vecs = embedder.encode(texts, show_progress_bar=False)
    return vecs.tolist()


# ── Collection helpers ─────────────────────────────────────────────────────
def get_or_create_collection(name: str) -> chromadb.Collection:
    client = _get_client()
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(
    chunks: List[DocChunk],
    collection_name: str = "documents",
) -> int:
    """Embed and store DocChunk objects. Returns the number added."""
    if not chunks:
        return 0
    collection = get_or_create_collection(collection_name)
    texts = [c.text for c in chunks]
    embeddings = _embed(texts)
    ids = [str(uuid.uuid4()) for _ in chunks]
    metadatas = [
        {
            "source": c.source,
            "page": c.page,
            "chunk_index": c.chunk_index,
        }
        for c in chunks
    ]
    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )
    logger.info("Added %d chunks to collection '%s'", len(chunks), collection_name)
    return len(chunks)


def query_similar(
    query_text: str,
    collection_name: str = "documents",
    n_results: int = 5,
) -> List[dict]:
    """
    Return the top-n most similar chunks for `query_text`.
    Each result: {"text": ..., "source": ..., "score": ...}
    """
    collection = get_or_create_collection(collection_name)
    if collection.count() == 0:
        return []
    q_emb = _embed([query_text])
    results = collection.query(
        query_embeddings=q_emb,
        n_results=min(n_results, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    output = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        output.append(
            {
                "text": doc,
                "source": meta.get("source", "unknown"),
                "page": meta.get("page", 0),
                "score": round(1 - dist, 4),  # cosine → similarity
            }
        )
    return output


def collection_count(collection_name: str = "documents") -> int:
    try:
        return get_or_create_collection(collection_name).count()
    except Exception:
        return 0


def delete_collection(collection_name: str) -> None:
    try:
        _get_client().delete_collection(collection_name)
        logger.info("Deleted collection '%s'", collection_name)
    except Exception:
        pass
