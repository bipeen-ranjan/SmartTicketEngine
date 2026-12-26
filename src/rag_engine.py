import re
from typing import Callable, Dict, List, Optional, Tuple, Any

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.config import BATCH_SIZE, EMBED_DIM, EMBED_MODEL, FAISS_INDEX_FILE
from src.storage import load_metadata, save_metadata

REQUIRED_COLUMNS = [
    "subject",
    "body",
    "answer",
    "type",
    "queue",
    "priority",
    "language",
    "version",
]


def load_embedder(model_name: str = EMBED_MODEL) -> SentenceTransformer:
    """Load the SentenceTransformer embedding model."""
    return SentenceTransformer(model_name)


def _normalize_whitespace(text: str) -> str:
    """Collapse repeated spaces/newlines and trim ends."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text).strip()


def clean_ticket_dataframe(
    df: pd.DataFrame, language_filter: Optional[str] = None
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Clean raw ticket dataset (e.g., Tobi-Bueck/customer-support-tickets) before indexing.

    Returns:
        (cleaned_df, stats_dict)
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)

    # Ensure all expected columns exist
    for col in REQUIRED_COLUMNS:
        if col not in cleaned.columns:
            cleaned[col] = ""

    # Convert NaN to empty strings and normalize whitespace on core text columns
    for col in ["subject", "body", "answer", "type", "queue", "priority", "language", "version"]:
        cleaned[col] = cleaned[col].fillna("").astype(str).apply(_normalize_whitespace)

    # Drop rows missing either body or answer (useless for RAG context)
    cleaned = cleaned[(cleaned["body"] != "") & (cleaned["answer"] != "")]
    after_blank_drop = len(cleaned)

    # Optional language filter (e.g., "en" for English-only)
    if language_filter and language_filter.lower() != "all":
        cleaned = cleaned[cleaned["language"].str.lower() == language_filter.lower()]
    after_lang_filter = len(cleaned)

    # Remove duplicate (subject, body) tickets so Top-K isn't repetitive
    cleaned = cleaned.drop_duplicates(subset=["subject", "body"], keep="first")
    cleaned = cleaned.reset_index(drop=True)
    final_rows = len(cleaned)

    stats = {
        "initial_rows": initial_rows,
        "dropped_blanks": initial_rows - after_blank_drop,
        "dropped_other_lang": after_blank_drop - after_lang_filter,
        "dropped_duplicates": after_lang_filter - final_rows,
        "final_rows": final_rows,
    }
    return cleaned, stats


def build_index(
    df: pd.DataFrame,
    embedder: SentenceTransformer,
    language_filter: Optional[str] = None,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> Dict[str, int]:
    """
    Clean the dataframe, embed all tickets, and save FAISS index + metadata JSON.
    Returns cleaning stats dictionary.
    """
    cleaned_df, stats = clean_ticket_dataframe(df, language_filter=language_filter)
    if cleaned_df.empty:
        raise ValueError("No valid tickets remain after cleaning.")

    texts: List[str] = []
    metadata: List[Dict[str, Any]] = []

    for _, row in cleaned_df.iterrows():
        tags = [
            _normalize_whitespace(str(row[f"tag_{i}"]))
            for i in range(1, 9)
            if f"tag_{i}" in cleaned_df.columns
            and pd.notna(row.get(f"tag_{i}"))
            and str(row.get(f"tag_{i}")).strip()
        ]

        text = (
            f"Subject: {row['subject']}\n"
            f"Body: {row['body']}\n"
            f"Answer: {row['answer']}\n"
            f"Type: {row['type']}\n"
            f"Queue: {row['queue']}\n"
            f"Priority: {row['priority']}\n"
            f"Language: {row['language']}\n"
            f"Tags: {', '.join(tags)}"
        )
        texts.append(text)

        metadata.append(
            {
                "subject": row["subject"],
                "body": row["body"],
                "answer": row["answer"],
                "type": row["type"],
                "queue": row["queue"],
                "priority": row["priority"],
                "language": row["language"],
                "version": row["version"],
                "tags": tags,
            }
        )

    n = len(texts)
    embeddings = np.zeros((n, EMBED_DIM), dtype="float32")

    for start in range(0, n, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n)
        batch_emb = embedder.encode(
            texts[start:end], show_progress_bar=False, convert_to_numpy=True
        )
        embeddings[start:end] = batch_emb.astype("float32")
        if progress_callback:
            progress_callback(end / n)

    index = faiss.IndexFlatL2(EMBED_DIM)
    index.add(embeddings)

    FAISS_INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(FAISS_INDEX_FILE))
    save_metadata(metadata)
    return stats


def load_index() -> Tuple[Optional[faiss.Index], List[Dict[str, Any]]]:
    """Load the saved FAISS index and ticket metadata from disk."""
    if not FAISS_INDEX_FILE.exists():
        return None, []
    index = faiss.read_index(str(FAISS_INDEX_FILE))
    metadata = load_metadata()
    return index, metadata


def search_similar_tickets(
    index: faiss.Index,
    metadata: List[Dict[str, Any]],
    embedder: SentenceTransformer,
    query_text: str,
    top_k: int = 3,
    filters: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Search FAISS for top_k similar tickets with optional metadata filters."""
    if index is None or index.ntotal == 0 or not metadata:
        return []

    query_emb = embedder.encode([query_text], convert_to_numpy=True).astype("float32")
    search_k = min(top_k * 3 if filters else top_k, index.ntotal)
    distances, indices = index.search(query_emb, search_k)

    results: List[Dict[str, Any]] = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx < 0 or idx >= len(metadata):
            continue
        item = metadata[idx].copy()
        if filters:
            if filters.get("queue") and item.get("queue") != filters["queue"]:
                continue
            if filters.get("priority") and item.get("priority") != filters["priority"]:
                continue
            if filters.get("language") and item.get("language") != filters["language"]:
                continue
        item["distance"] = round(float(dist), 4)
        results.append(item)
        if len(results) >= top_k:
            break

    return results