"""
Ingestion Pipeline — orchestrates search → fetch → chunk → store.

Usage:
    pipeline = IngestionPipeline(vector_store, web_searcher, fetcher)
    count = pipeline.run("binary search trees")
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.retrieval.vector_store import VectorStore
    from src.search.web_search import WebSearcher
    from src.ingestion.fetcher import ContentFetcher


class IngestionPipeline:
    """
    End-to-end pipeline:
      1. Search for URLs related to a topic
      2. Fetch and parse each URL
      3. Chunk text into segments
      4. Store chunks in the vector database

    Returns the total number of chunks stored.
    """

    def __init__(
        self,
        vector_store: "VectorStore",
        web_searcher: "WebSearcher",
        fetcher: "ContentFetcher",
        max_urls: int = 5,
    ):
        self.vector_store = vector_store
        self.web_searcher = web_searcher
        self.fetcher = fetcher
        self.max_urls = max_urls

    def run(self, topic: str, domain: str = "") -> int:
        """
        Run the full ingestion pipeline for a single topic.

        Args:
            topic:  Topic string (e.g. "linked lists").
            domain: Optional domain hint (e.g. "python") to enrich queries.

        Returns:
            Number of chunks stored.
        """
        query = f"{domain} {topic} tutorial explained" if domain else f"{topic} tutorial"
        print(f"  [Ingestion] 🔍 Searching: {query!r}")

        urls = self.web_searcher.search(query, n=self.max_urls)
        if not urls:
            print(f"  [Ingestion] ⚠️  No URLs found for topic: {topic!r}")
            return 0

        all_chunks: list[str] = []
        for url in urls:
            print(f"  [Ingestion] 📥 Fetching: {url}")
            chunks = self.fetcher.fetch_and_chunk(url)
            all_chunks.extend(chunks)

        if not all_chunks:
            print(f"  [Ingestion] ⚠️  No text extracted for topic: {topic!r}")
            return 0

        # Deduplicate chunks before storing
        seen: set[str] = set()
        unique_chunks: list[str] = []
        for c in all_chunks:
            key = c[:100]  # compare first 100 chars
            if key not in seen:
                seen.add(key)
                unique_chunks.append(c)

        self.vector_store.add(topic=topic, chunks=unique_chunks)
        print(f"  [Ingestion] ✅ Stored {len(unique_chunks)} chunks for: {topic!r}")
        return len(unique_chunks)
