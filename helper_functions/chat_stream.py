"""
Chat streaming using direct RAG (retrieve + stream LLM response).
No LlamaIndex dependency - uses SimpleVectorStore and UnifiedLLMClient.
"""
from helper_functions.vector_store import SimpleVectorStore, StreamingResult
from helper_functions.llm_client import get_client
from config import config
import logging
import os

logger = logging.getLogger(__name__)

# Module-level cache: persist_dir -> SimpleVectorStore instance
_store_cache: dict = {}


class ChatStreamSetupError(ValueError):
    """A user-correctable problem found before streaming starts (no index, no matches)."""


def get_index_embedding_client():
    """Return the client whose embedding model built the document index.

    analyzers.build_index() embeds with the default analyzers provider/tier, so
    queries must embed with the same client. Mixing in the chat model's
    provider (for example 768-dim Ollama vs 3072-dim LiteLLM embeddings) makes
    the similarity search fail with a dimension mismatch.
    """
    return get_client(
        provider=getattr(config, "default_analyzers_provider", None) or "litellm",
        model_tier=getattr(config, "default_analyzers_tier", None) or "fast",
    )


def retrieve_context(question, vector_folder, top_k=10):
    """Search the document index and return the joined chunk text.

    Raises ChatStreamSetupError with a readable message when the index is
    missing, incompatible, or has no matches.
    """
    if not os.path.exists(vector_folder) or not os.listdir(vector_folder):
        raise ChatStreamSetupError("Index not found. Please upload documents first.")

    embed_client = get_index_embedding_client()

    # Reuse cached store or create and cache a new one
    store = _store_cache.get(vector_folder)
    if store is None:
        store = SimpleVectorStore(persist_dir=vector_folder, embed_fn=embed_client.get_embedding)
        _store_cache[vector_folder] = store
    else:
        store.embed_fn = embed_client.get_embedding

    try:
        results = store.search(question, top_k=top_k)
    except ValueError as exc:
        logger.warning("Document index search failed: %s", exc)
        raise ChatStreamSetupError(
            "The document index was built with a different embedding model. "
            "Reset the database and process your documents again."
        ) from exc

    if not results:
        logger.warning("No relevant document chunks found for query: %s", question)
        raise ChatStreamSetupError(
            "No relevant document chunks found for query; "
            "try uploading more documents or broadening the query."
        )

    return "\n\n".join([r.text for r in results])


def prepare_chat_stream(question, model_name, vector_folder, qa_template, parse_model_name_func):
    """
    Prepare the chat stream by retrieving relevant chunks and streaming an LLM response.
    Returns a StreamingResult with .response_gen generator.

    Retrieval embeds with the index's embedding client; only the answer is
    generated with the user-selected chat model.
    """
    context = retrieve_context(question, vector_folder)

    provider, tier, actual_model = parse_model_name_func(model_name)
    chat_client = get_client(provider=provider, model_tier=tier, model_name=actual_model)

    # Format prompt - qa_template is a string with {context_str} and {query_str} placeholders
    template_str = qa_template if isinstance(qa_template, str) else str(qa_template)
    prompt = template_str.format(context_str=context, query_str=question)

    # Stream LLM response
    gen = chat_client.stream_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=config.temperature,
        max_tokens=config.max_tokens
    )

    return StreamingResult(gen)
