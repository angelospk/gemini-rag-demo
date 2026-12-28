"""Retrieval helpers that keep collection-wide questions from losing sources."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any


_COLLECTION_QUERY = re.compile(
    r"\b(?:κάθε|όλα|όλους|όλες|σύνολο|ανά\s+φεκ|each|all|every)\b"
    r"|κάθε\s+ένα",
    re.IGNORECASE,
)


def asks_for_collection(question: str) -> bool:
    """Return true when a question asks for an answer covering all sources."""
    return bool(_COLLECTION_QUERY.search(question))


def select_diverse_documents(
    documents: Sequence[Any],
    limit: int,
    source_key: str = "source_file",
) -> list[Any]:
    """Keep the best ranked document from each source, then fill by rank."""
    if limit <= 0:
        return []

    selected: list[Any] = []
    seen_sources: set[str] = set()
    for document in documents:
        source = str(document.metadata.get(source_key, ""))
        if source in seen_sources:
            continue
        selected.append(document)
        seen_sources.add(source)
        if len(selected) == limit:
            return selected

    for document in documents:
        if document not in selected:
            selected.append(document)
            if len(selected) == limit:
                break
    return selected


def retrieve_documents(vectorstore: Any, question: str, k: int = 4) -> list[Any]:
    """Retrieve relevant chunks and diversify collection-wide questions by source."""
    if not asks_for_collection(question):
        return vectorstore.similarity_search(question, k=k)

    documents_by_id = getattr(getattr(vectorstore, "docstore", None), "_dict", {})
    source_count = len(
        {
            str(doc.metadata.get("source_file", ""))
            for doc in documents_by_id.values()
            if doc.metadata.get("source_file")
        }
    )
    target = max(k, source_count)
    fetch_k = max(target * 4, 20)
    ranked = vectorstore.similarity_search(question, k=fetch_k)
    return select_diverse_documents(ranked, target)
