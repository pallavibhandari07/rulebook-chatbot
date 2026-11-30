"""Vector store management using ChromaDB and Sentence Transformers embeddings."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any

import chromadb
from chromadb.api import ClientAPI
from sentence_transformers import SentenceTransformer

from text_splitter import TextChunk

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
_EMBEDDER_CACHE: dict[str, SentenceTransformer] = {}


def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformer:
    """Load and cache the SentenceTransformer model in memory.

    Args:
        model_name: Name of the SentenceTransformer model.

    Returns:
        Loaded SentenceTransformer instance.
    """
    if model_name not in _EMBEDDER_CACHE:
        _EMBEDDER_CACHE[model_name] = SentenceTransformer(model_name)
    return _EMBEDDER_CACHE[model_name]


@dataclass(frozen=True)
class RetrievedChunk:
    """Represents a retrieved document chunk with source context and similarity score."""

    chunk_id: str
    text: str
    page_number: int
    source: str
    score: float


class RulebookVectorStore:
    """Manages document vector indexing, semantic search, and lifecycle in ChromaDB."""

    def __init__(
        self,
        collection_name: str = "rulebook_collection",
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        persist_directory: str | None = None,
    ) -> None:
        """Initialize the vector store with ChromaDB client and embedding model.

        Args:
            collection_name: Name of the active ChromaDB collection.
            embedding_model_name: SentenceTransformer model name.
            persist_directory: Optional persistent folder. If None, uses in-memory store.
        """
        self.embedding_model_name = embedding_model_name
        self.embedder = get_embedding_model(embedding_model_name)

        if persist_directory:
            self.client: ClientAPI = chromadb.PersistentClient(path=persist_directory)
        else:
            self.client = chromadb.EphemeralClient()

        self.collection_name = collection_name
        self.collection = self._get_or_create_collection(self.collection_name)

    def _get_or_create_collection(self, name: str) -> Any:
        """Get existing collection or create a fresh one."""
        return self.client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[TextChunk], batch_size: int = 64) -> int:
        """Embed and insert document chunks into ChromaDB in batches.

        Args:
            chunks: List of TextChunk objects to index.
            batch_size: Batch size for embedding and insertion.

        Returns:
            Total number of chunks indexed.
        """
        if not chunks:
            return 0

        total_chunks = len(chunks)
        for i in range(0, total_chunks, batch_size):
            batch = chunks[i : i + batch_size]
            texts = [chunk.text for chunk in batch]
            embeddings = self.embedder.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=True,
            ).tolist()

            ids = [chunk.chunk_id for chunk in batch]
            metadatas = [
                {
                    "page_number": int(chunk.page_number),
                    "chunk_index": int(chunk.chunk_index),
                    "source": str(chunk.source),
                }
                for chunk in batch
            ]

            self.collection.upsert(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )

        return total_chunks

    def query(self, query_text: str, top_k: int = 4) -> list[RetrievedChunk]:
        """Perform semantic retrieval for a user question.

        Args:
            query_text: User question or search query.
            top_k: Number of most relevant chunks to return.

        Returns:
            List of RetrievedChunk items ordered by relevance.
        """
        if not query_text or not query_text.strip():
            return []

        count = self.collection.count()
        if count == 0:
            return []

        actual_k = min(top_k, count)
        query_embedding = self.embedder.encode(
            [query_text],
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        ).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=actual_k,
            include=["documents", "metadatas", "distances"],
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        ids = results.get("ids", [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for chunk_id, doc, meta, dist in zip(ids, documents, metadatas, distances):
            # ChromaDB cosine distance range is [0, 2]; convert to similarity score.
            similarity = max(0.0, 1.0 - float(dist)) if dist is not None else 0.0
            page = int(meta.get("page_number", 1)) if meta else 1
            source = str(meta.get("source", "document.pdf")) if meta else "document.pdf"

            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=doc,
                    page_number=page,
                    source=source,
                    score=round(similarity, 4),
                )
            )

        return retrieved

    def clear(self) -> None:
        """Delete current collection data and recreate an empty collection."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self.collection = self._get_or_create_collection(self.collection_name)

    def count(self) -> int:
        """Return total number of chunks currently stored in the collection."""
        return self.collection.count()


def build_collection_name(filename: str) -> str:
    """Create a valid, safe ChromaDB collection name from a filename."""
    hash_suffix = hashlib.md5(filename.encode("utf-8")).hexdigest()[:8]
    return f"rulebook_{hash_suffix}"
