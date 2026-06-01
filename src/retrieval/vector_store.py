"""
Vector Store — ChromaDB-backed persistent vector database.

Uses sentence-transformers (all-MiniLM-L6-v2) for local embedding — no API key needed.

Usage:
    store = VectorStore(persist_dir="data/vector_db")
    store.add("linked lists", ["Linked list is...", "A node has..."])
    results = store.query("linked lists", k=5)
"""

from __future__ import annotations

import os
import re
from typing import List

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


class VectorStore:
    """
    Persistent ChromaDB vector store with local sentence-transformer embeddings.
    Each topic gets its own collection.
    """

    EMBEDDING_MODEL = "all-MiniLM-L6-v2"

    def __init__(self, persist_dir: str = "data/vector_db"):
        os.makedirs(persist_dir, exist_ok=True)
        self.persist_dir = persist_dir

        # Load embedding model once (cached after first call)
        self._encoder = SentenceTransformer(self.EMBEDDING_MODEL)

        # Persistent ChromaDB client
        self._client = chromadb.PersistentClient(path=persist_dir)

    # ──────────────────────────────────────────────────────────────
    # Write
    # ──────────────────────────────────────────────────────────────

    def add(self, topic: str, chunks: List[str]) -> None:
        """
        Embed and store text chunks under a topic collection.

        Args:
            topic:  Topic name (used as collection identifier).
            chunks: List of text chunk strings.
        """
        if not chunks:
            return

        collection_name = self._normalize(topic)
        collection = self._client.get_or_create_collection(collection_name)

        # Embed all chunks at once (batch)
        embeddings = self._encoder.encode(chunks, show_progress_bar=False).tolist()

        # Build IDs — prefix with existing count to avoid collisions on re-run
        existing_count = collection.count()
        ids = [f"chunk_{existing_count + i}" for i in range(len(chunks))]

        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=[{"topic": topic, "chunk_idx": i} for i in range(len(chunks))],
        )

    # ──────────────────────────────────────────────────────────────
    # Read
    # ──────────────────────────────────────────────────────────────

    def query(self, topic: str, query_text: str = "", k: int = 5) -> List[str]:
        """
        Retrieve top-k most relevant chunks for a topic.

        Args:
            topic:      Topic name (maps to a collection).
            query_text: Query to embed and compare. Defaults to topic name.
            k:          Number of chunks to return.

        Returns:
            List of text chunk strings, ordered by relevance.
        """
        collection_name = self._normalize(topic)

        try:
            collection = self._client.get_collection(collection_name)
        except Exception:
            return []  # no data for this topic yet

        if collection.count() == 0:
            return []

        if not query_text:
            query_text = topic

        query_embedding = self._encoder.encode([query_text]).tolist()
        n_results = min(k, collection.count())

        results = collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
        )

        return results["documents"][0] if results["documents"] else []

    # ──────────────────────────────────────────────────────────────
    # Student Memory
    # ──────────────────────────────────────────────────────────────

    def add_memory(self, topic: str, memory_snippet: str) -> None:
        """
        Save an extracted missed concept to the student's memory collection.
        """
        if not memory_snippet:
            return

        collection = self._client.get_or_create_collection("student_memory")
        embedding = self._encoder.encode([memory_snippet], show_progress_bar=False).tolist()
        
        # Simple ID generation
        existing_count = collection.count()
        doc_id = f"mem_{existing_count}"

        collection.add(
            ids=[doc_id],
            embeddings=embedding,
            documents=[memory_snippet],
            metadatas=[{"topic": topic}],
        )

    def query_memory(self, topic: str, query_text: str, k: int = 2) -> List[str]:
        """
        Retrieve relevant past mistakes for the current topic.
        """
        try:
            collection = self._client.get_collection("student_memory")
        except Exception:
            return []

        if collection.count() == 0:
            return []

        query_embedding = self._encoder.encode([query_text]).tolist()
        n_results = min(k, collection.count())

        # Pre-filter by topic to increase precision
        results = collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            where={"topic": topic}
        )

        return results["documents"][0] if results["documents"] else []

    def list_topics(self) -> List[str]:
        """Return all topic collection names currently stored."""
        return [c.name for c in self._client.list_collections()]

    def topic_exists(self, topic: str) -> bool:
        names = self.list_topics()
        return self._normalize(topic) in names

    def get_chunk_count(self, topic: str) -> int:
        """Return number of stored chunks for a topic."""
        try:
            col = self._client.get_collection(self._normalize(topic))
            return col.count()
        except Exception:
            return 0

    # ──────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────

    @staticmethod
    def _normalize(topic: str) -> str:
        """Normalise topic name to a valid ChromaDB collection name."""
        name = topic.lower()
        # Replace any non-allowed characters with underscores
        name = re.sub(r"[^a-z0-9\._\-]", "_", name)
        # Collapse multiple consecutive separators
        name = re.sub(r"_+", "_", name)
        name = re.sub(r"\-+", "-", name)
        name = re.sub(r"\.+", ".", name)
        # Ensure it starts and ends with alphanumeric
        name = name.strip("._-")
        # Ensure valid length
        if len(name) < 3:
            name = f"col_{name}"
        return name[:60].strip("._-")
