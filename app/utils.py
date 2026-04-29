"""
utils.py
--------
Utility functions for the RAG application.
Covers formatting, source display, validation, and session state helpers.
"""

import re
from typing import List, Dict, Any
from pathlib import Path

from langchain.schema import Document


# ── Supported file types ───────────────────────────────────────────────────────
SUPPORTED_EXTENSIONS = {".pdf", ".csv"}

# ── Ollama default models ──────────────────────────────────────────────────────
DEFAULT_MODELS = [
    "llama3",
    "llama3.1",
    "llama3.2",
    "mistral",
    "mistral-nemo",
    "gemma2",
    "gemma2:2b",
    "phi3",
    "phi3.5",
    "qwen2.5:7b",   
    "deepseek-r1:7b",
]


# ── Validation ─────────────────────────────────────────────────────────────────

def is_valid_file(filename: str) -> bool:
    """
    Check whether a filename has a supported extension.

    Args:
        filename: Name of the file to validate.

    Returns:
        True if the extension is in SUPPORTED_EXTENSIONS, False otherwise.
    """
    return Path(filename).suffix.lower() in SUPPORTED_EXTENSIONS


def is_valid_question(question: str) -> bool:
    """
    Validate that the user's question is non-empty and meaningful.

    Args:
        question: Raw text from the user input field.

    Returns:
        True if the question has at least 3 non-whitespace characters.
    """
    return bool(question) and len(question.strip()) >= 3


# ── Source Formatting ──────────────────────────────────────────────────────────

def format_source_documents(source_docs: List[Document]) -> List[Dict[str, Any]]:
    """
    Transform raw LangChain Document objects into clean, display-ready dicts.

    Args:
        source_docs: List of Document objects returned by the RAG chain.

    Returns:
        List of dicts with keys: 'source', 'page', 'preview'.
    """
    formatted = []

    for doc in source_docs:
        metadata = doc.metadata or {}
        source_file = metadata.get("source_file", metadata.get("source", "Unknown"))
        page = metadata.get("page", metadata.get("row", None))

        # Create a short preview of the chunk content
        content_preview = clean_text_preview(doc.page_content, max_chars=300)

        formatted.append({
            "source": source_file,
            "page": page,
            "preview": content_preview,
            "full_content": doc.page_content,
        })

    # Deduplicate by content preview
    seen = set()
    unique = []
    for item in formatted:
        key = item["preview"]
        if key not in seen:
            seen.add(key)
            unique.append(item)

    return unique


def clean_text_preview(text: str, max_chars: int = 300) -> str:
    """
    Clean and truncate a text chunk for display as a source preview.

    Args:
        text: Raw chunk content.
        max_chars: Maximum characters to include in the preview.

    Returns:
        Cleaned, truncated string ending with '…' if truncated.
    """
    # Collapse excessive whitespace
    cleaned = re.sub(r"\s+", " ", text).strip()

    if len(cleaned) <= max_chars:
        return cleaned

    # Truncate at the last space before max_chars to avoid cutting words
    truncated = cleaned[:max_chars]
    last_space = truncated.rfind(" ")
    if last_space > max_chars * 0.7:
        truncated = truncated[:last_space]

    return truncated + "…"


def get_page_label(page: Any) -> str:
    """
    Generate a human-readable label for the source page/row reference.

    Args:
        page: Page number (int), row index (int), or None.

    Returns:
        Formatted label string.
    """
    if page is None:
        return ""
    try:
        page_int = int(page)
        return f"Page {page_int + 1}"
    except (ValueError, TypeError):
        return str(page)


# ── File Size Formatting ───────────────────────────────────────────────────────

def format_file_size(size_bytes: int) -> str:
    """
    Convert a byte count into a human-readable string.

    Args:
        size_bytes: File size in bytes.

    Returns:
        Formatted string like '1.4 MB' or '340 KB'.
    """
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 ** 2:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / (1024 ** 2):.1f} MB"


# ── Session State Helpers ──────────────────────────────────────────────────────

def get_session_defaults() -> Dict[str, Any]:
    """
    Return the default values for Streamlit session state keys.

    Returns:
        Dictionary of key → default value.
    """
    return {
        "vectorstore": None,
        "rag_chain": None,
        "processed_files": [],
        "chat_history": [],
        "selected_model": DEFAULT_MODELS[0],
    }


def append_chat_message(
    chat_history: List[Dict[str, str]],
    role: str,
    content: str,
) -> List[Dict[str, str]]:
    """
    Append a message to the chat history list.

    Args:
        chat_history: Existing list of {'role': ..., 'content': ...} dicts.
        role: Either 'user' or 'assistant'.
        content: Message text.

    Returns:
        Updated chat history list.
    """
    chat_history.append({"role": role, "content": content})
    return chat_history


# ── Stats Helpers ──────────────────────────────────────────────────────────────

def get_document_stats(processed_files: List[str]) -> str:
    """
    Generate a brief status string about loaded documents.

    Args:
        processed_files: List of filenames that have been indexed.

    Returns:
        Human-readable summary string.
    """
    count = len(processed_files)
    if count == 0:
        return "No documents loaded yet."
    elif count == 1:
        return f"1 document indexed: {processed_files[0]}"
    else:
        return f"{count} documents indexed: {', '.join(processed_files)}"
