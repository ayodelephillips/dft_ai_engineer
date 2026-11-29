"""Embed chunks locally, store them in Chroma, and search them."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass

import chromadb
from chromadb import Collection
from chromadb.api.types import PyEmbedding
from chromadb.config import Settings
from fastembed import TextEmbedding

from govdocs.chunking import Chunk, chunk_document
from govdocs.config import AppConfig
from govdocs.parsing import parse_document
from govdocs.source import iter_documents

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Embedder:
    """The three things the index needs from an embedding model.

    embed_documents: vectors for chunk texts, used when building the index.
    embed_query: the vector for a question, used when searching.
    count_tokens: a text's length in the model's tokens, used to size chunks.

    The app builds one from fastembed; tests build one from simple fakes.
    """

    embed_documents: Callable[[list[str]], list[PyEmbedding]]
    embed_query: Callable[[str], PyEmbedding]
    count_tokens: Callable[[str], int]


def load_embedder(config: AppConfig) -> Embedder:
    """Load the local embedding model, downloading it on first use."""
    model = TextEmbedding(config.embedding_model, cache_dir=config.embedding_cache_dir)
    # fastembed's ONNX models expose their Hugging Face tokenizer here, but the
    # attribute is not declared on the base class, hence the ignore.
    tokenizer = model.model.tokenizer  # type: ignore[attr-defined]

    def embed_documents(texts: list[str]) -> list[PyEmbedding]:
        """Embed chunk texts for storage in the index."""
        return [vector.tolist() for vector in model.passage_embed(texts)]

    def embed_query(text: str) -> PyEmbedding:
        """Embed one question for searching the index."""
        return next(iter(model.query_embed(text))).tolist()

    def count_tokens(text: str) -> int:
        """Count a text's tokens as the model will read it."""
        # Includes the two special tokens the model adds to every input.
        return len(tokenizer.encode(text).ids)

    return Embedder(
        embed_documents=embed_documents,
        embed_query=embed_query,
        count_tokens=count_tokens,
    )


def build_or_load(
    config: AppConfig, embedder: Embedder, rebuild: bool = False
) -> Collection:
    """Return the Chroma collection, building it if missing, stale or asked to.

    The collection stores a fingerprint of everything that changes its
    contents. If the stored fingerprint differs from the current settings, the
    index is rebuilt.
    """
    client = chromadb.PersistentClient(
        path=config.chroma_dir, settings=Settings(anonymized_telemetry=False)
    )
    fingerprint = _fingerprint(config)
    exists = config.chroma_collection in {c.name for c in client.list_collections()}

    if exists and not rebuild:
        collection = client.get_collection(
            config.chroma_collection, embedding_function=None
        )
        if (collection.metadata or {}).get("fingerprint") == fingerprint:
            logger.info("Reusing index with %d chunks", collection.count())
            return collection

    # Fetch, chunk and embed before deleting the old index, so a failure in any
    # of those steps leaves the existing index in place.
    chunks = [
        chunk
        for filename, text in iter_documents(config)
        for chunk in chunk_document(
            parse_document(filename, text), config, embedder.count_tokens
        )
    ]
    texts = [chunk.text for chunk in chunks]
    embeddings = embedder.embed_documents(texts)
    if exists:
        client.delete_collection(config.chroma_collection)
    collection = client.create_collection(
        config.chroma_collection,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"fingerprint": fingerprint},
        embedding_function=None,
    )
    collection.add(
        ids=[chunk.chunk_id for chunk in chunks],
        documents=texts,
        metadatas=[_metadata(chunk) for chunk in chunks],
        embeddings=embeddings,
    )
    logger.info("Built index with %d chunks", len(chunks))
    return collection


def search(
    collection: Collection, embedder: Embedder, question: str, k: int
) -> list[tuple[Chunk, float]]:
    """Return the k most similar chunks with their cosine similarity, best first.

    Chroma returns cosine distances, already sorted closest first; similarity
    is 1 minus the distance, so 1.0 means the same direction of meaning.
    """
    result = collection.query(
        query_embeddings=[embedder.embed_query(question)], n_results=k
    )
    # Chroma's types allow None, but a query returns these three by default.
    if not (result["documents"] and result["metadatas"] and result["distances"]):
        return []

    results: list[tuple[Chunk, float]] = []
    for text, metadata, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
        strict=True,
    ):
        fields = {key: str(value) for key, value in metadata.items()}
        results.append((Chunk(text=text, **fields), 1 - distance))
    return results


def _fingerprint(config: AppConfig) -> str:
    """The settings that decide the index contents, joined into one string.

    Stored in the collection's metadata. If it differs on startup, the
    index is out of date and is rebuilt.
    """
    return "|".join(
        [
            config.docs_repo,
            config.docs_ref,
            config.docs_path,
            config.embedding_model,
            str(config.chunk_size_tokens),
        ]
    )


def _metadata(chunk: Chunk) -> dict[str, str]:
    """A chunk's fields except its text, stored next to its vector in Chroma."""
    return {key: value for key, value in asdict(chunk).items() if key != "text"}
