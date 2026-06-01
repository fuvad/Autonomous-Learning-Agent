"""
Retriever — retrieves and formats relevant context from the vector store.
"""

from __future__ import annotations

from src.retrieval.vector_store import VectorStore


class Retriever:
    """
    Retrieves the top-k most relevant text chunks for a topic from ChromaDB
    and joins them into a single context string for the teacher agent.
    """

    def __init__(self, vector_store: VectorStore, top_k: int = 5):
        self.vector_store = vector_store
        self.top_k = top_k

    def get_context(self, topic: str, query: str = "") -> str:
        """
        Fetch top-k chunks and return as a single string context block.

        Args:
            topic: Topic name (collection key).
            query: Optional query to guide retrieval. Defaults to topic.

        Returns:
            Joined context string, newline-separated chunks.
        """
        chunks = self.vector_store.query(
            topic=topic,
            query_text=query or topic,
            k=self.top_k,
        )

        if not chunks:
            return f"No stored content found for topic: {topic}"

        return "\n\n---\n\n".join(chunks)
