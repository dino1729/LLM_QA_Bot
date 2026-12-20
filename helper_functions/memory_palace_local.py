"""
Memory Palace Local - SimpleVectorStore-based persistent memory storage.
No LlamaIndex dependency.
"""
import os
import shutil
import re
import logging
import hashlib
import uuid
from typing import List, Dict
from datetime import datetime

from helper_functions.vector_store import (
    SimpleVectorStore,
    Document,
    StreamingResult,
    STORE_FILENAME,
    chunk_text,
)
from config import config
from helper_functions.llm_client import get_client

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MEMORY_PALACE_ROOT = config.MEMORY_PALACE_FOLDER

# Create root dir if not exists
if not os.path.exists(MEMORY_PALACE_ROOT):
    os.makedirs(MEMORY_PALACE_ROOT)


def _sanitize_filename(name: str) -> str:
    """Sanitize string for use in directory names"""
    return re.sub(r'[^a-zA-Z0-9_-]', '_', name)


def get_memory_palace_index_dir(provider: str, embedding_model: str) -> str:
    """
    Get the specific index directory for a provider and embedding model combination.
    This ensures we don't mix embeddings from different models.
    """
    sanitized_provider = _sanitize_filename(provider)
    sanitized_model = _sanitize_filename(embedding_model)
    dir_name = f"{sanitized_provider}__{sanitized_model}"
    return os.path.join(MEMORY_PALACE_ROOT, dir_name)


def _resolve_provider(model_name: str) -> str:
    """Resolve LLM provider from model name string."""
    return "ollama" if model_name.lower().startswith("ollama") else "litellm"


def _get_client_for_model(model_name: str):
    """Get a UnifiedLLMClient based on model_name string."""
    provider = _resolve_provider(model_name)
    return get_client(provider=provider, model_tier="smart")


def _get_embedding_model(provider: str) -> str:
    """Get the embedding model name for a provider."""
    if provider == "litellm":
        return config.litellm_embedding
    else:
        return config.ollama_embedding


def save_memory(
    title: str,
    content: str,
    source_type: str,
    source_ref: str,
    model_name: str
) -> str:
    """
    Save a new memory to the persistent store.

    Args:
        title: Title of the memory
        content: The main content (summary, takeaways, etc.)
        source_type: Type of source (video, article, etc.)
        source_ref: URL or filename
        model_name: The model name string to derive embedding config
    """
    provider = _resolve_provider(model_name)

    embedding_model = _get_embedding_model(provider)
    persist_dir = get_memory_palace_index_dir(provider, embedding_model)

    # Create Document
    full_text = f"Title: {title}\n\nKey Takeaways:\n{content}\n\nSource: {source_ref}"

    doc = Document(
        text=full_text,
        metadata={
            "source_type": source_type,
            "source_title": title,
            "source_ref": source_ref,
            "created_at": datetime.now().isoformat(),
            "type": "memory"
        }
    )

    # Get embedding function
    client = _get_client_for_model(model_name)
    store = SimpleVectorStore(persist_dir=persist_dir, embed_fn=client.get_embedding)
    store.insert(doc)

    return "Saved to Memory Palace"


def save_source_copy(
    title: str,
    content: str,
    source_type: str,
    source_ref: str,
    model_name: str = "LITELLM",
    chunk_size: int = 6000,
    overlap: int = 500,
) -> str:
    """Store a complete source as retrievable, idempotent chunks."""
    normalized = re.sub(r"[ \t]+", " ", content or "").strip()
    if not normalized:
        raise ValueError("Cannot save an empty source copy")

    provider = _resolve_provider(model_name)
    embedding_model = _get_embedding_model(provider)
    persist_dir = get_memory_palace_index_dir(provider, embedding_model)
    client = _get_client_for_model(model_name)
    store = SimpleVectorStore(
        persist_dir=persist_dir,
        embed_fn=client.get_embedding,
        embed_batch_fn=client.get_embeddings,
    )

    content_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def is_previous_copy(_doc_id: str, data: Dict) -> bool:
        # Only replace earlier source copies; save_memory() summaries for the
        # same URL (type "memory") must survive.
        metadata = data.get("metadata", {})
        return (
            metadata.get("type") == "source_copy"
            and metadata.get("source_ref") == source_ref
        )

    for doc_id, data in store.docs.items():
        if is_previous_copy(doc_id, data) and data["metadata"].get("content_hash") == content_hash:
            return "Source already saved (unchanged)"

    chunks = chunk_text(normalized, chunk_size=chunk_size, overlap=overlap)
    now = datetime.now().isoformat()
    documents = []
    for index, source_chunk in enumerate(chunks, 1):
        documents.append(
            Document(
                doc_id=str(uuid.uuid4()),
                text=(
                    f"Title: {title}\n\n"
                    f"Source content ({index}/{len(chunks)}):\n{source_chunk}\n\n"
                    f"Source: {source_ref}"
                ),
                metadata={
                    "source_type": source_type,
                    "source_title": title,
                    "source_ref": source_ref,
                    "content_hash": content_hash,
                    "chunk_index": index,
                    "chunk_count": len(chunks),
                    "created_at": now,
                    "type": "source_copy",
                },
            )
        )

    store.replace_many(documents, remove_where=is_previous_copy)
    return f"Saved complete source ({len(chunks)} chunks)"


def _store_is_empty(persist_dir: str) -> bool:
    """True when no store file exists yet.

    Checks for vector_store.json rather than listing the directory, because
    SimpleVectorStore always creates a vector_store.lock file next to it.
    """
    return not os.path.exists(os.path.join(persist_dir, STORE_FILENAME))


def _positive_int_config(name: str, default: int) -> int:
    value = getattr(config, name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        return default
    return int(value)


def _history_messages(history, max_turns: int) -> List[Dict[str, str]]:
    """Convert Gradio-style [[user, assistant], ...] history into chat messages."""
    messages: List[Dict[str, str]] = []
    for turn in list(history or [])[-max_turns:] if max_turns > 0 else []:
        if not isinstance(turn, (list, tuple)):
            continue
        for role, text in zip(("user", "assistant"), turn):
            if isinstance(text, str) and text.strip():
                messages.append({"role": role, "content": text})
    return messages


def search_memories(
    query: str,
    model_name: str,
    top_k: int = 5
) -> List[Dict]:
    """Search for memories similar to the query."""
    provider = _resolve_provider(model_name)

    embedding_model = _get_embedding_model(provider)
    persist_dir = get_memory_palace_index_dir(provider, embedding_model)

    if _store_is_empty(persist_dir):
        return []

    client = _get_client_for_model(model_name)
    store = SimpleVectorStore(persist_dir=persist_dir, embed_fn=client.get_embedding)
    results = store.search(query, top_k=top_k)

    return [
        {
            "content": r.text,
            "score": r.score,
            "metadata": r.metadata
        }
        for r in results
    ]


def prepare_memory_stream(
    message: str,
    history: List[List[str]],
    model_name: str,
    top_k: int = 5
):
    """
    Prepare a streaming response using retrieved memories.
    Returns a StreamingResult with .response_gen generator.
    """
    provider = _resolve_provider(model_name)

    embedding_model = _get_embedding_model(provider)
    persist_dir = get_memory_palace_index_dir(provider, embedding_model)

    if _store_is_empty(persist_dir):
        raise ValueError("Memory Palace is empty. Please save some memories first.")

    client = _get_client_for_model(model_name)
    store = SimpleVectorStore(persist_dir=persist_dir, embed_fn=client.get_embedding)
    results = store.search(message, top_k=top_k)

    # Cap retrieved context with a dedicated budget: source copies are stored
    # as ~6000-char chunks, larger than the generic max_input_size.
    max_context_chars = _positive_int_config("memory_palace_context_chars", 24000)
    parts = []
    remaining = max_context_chars
    for r in results:
        if remaining <= 0:
            break
        text = r.text if len(r.text) <= remaining else r.text[:remaining].rstrip()
        parts.append(text)
        remaining -= len(text) + 2
    context = "\n\n".join(parts)

    mp_qa_prompt = (
        "You are a helpful AI assistant with access to a Memory Palace.\n"
        "Use the following retrieved memories to answer the user's question.\n"
        "If the answer is not in the memories, you can say so or use your general knowledge but mention it's not from memory.\n"
        "---------------------\n"
        f"{context}\n"
        "---------------------\n"
        f"User Question: {message}\n"
        "Answer: "
    )

    max_turns = _positive_int_config("memory_palace_history_turns", 6)
    messages = _history_messages(history, max_turns)
    messages.append({"role": "user", "content": mp_qa_prompt})

    gen = client.stream_chat_completion(
        messages=messages,
        temperature=config.temperature,
        max_tokens=config.max_tokens
    )

    return StreamingResult(gen)


def reset_memory_palace(model_name: str) -> str:
    """Reset (delete) the memory palace index for the specific embedding model."""
    provider = _resolve_provider(model_name)

    embedding_model = _get_embedding_model(provider)
    persist_dir = get_memory_palace_index_dir(provider, embedding_model)

    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)
        return f"Memory Palace reset for {provider} (embeddings: {embedding_model})"
    else:
        return "Memory Palace was already empty."
