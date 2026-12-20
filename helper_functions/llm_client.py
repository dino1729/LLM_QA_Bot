"""
Unified LLM Client for LiteLLM and Ollama
Provides a consistent interface for interacting with different LLM providers
"""
import logging
from openai import OpenAI
from typing import Any, List, Optional
from config import config

logger = logging.getLogger(__name__)


class UnifiedLLMClient:
    """
    Unified client for LiteLLM and Ollama that uses OpenAI-compatible API
    """

    def __init__(self, provider="litellm", model_tier="smart", model_name=None):
        """
        Initialize the unified LLM client

        Args:
            provider: Either "litellm" or "ollama"
            model_tier: Either "fast", "smart", or "strategic" (ignored if model_name is provided)
            model_name: Optional specific model name to use (overrides model_tier)
        """
        self.provider = provider
        self.model_tier = model_tier

        if provider == "litellm":
            self.base_url = config.litellm_base_url
            self.api_key = config.litellm_api_key
            self.embedding_model = config.litellm_embedding

            # Use explicit model name if provided, otherwise use tier
            if model_name:
                self.model = model_name
            elif model_tier == "fast":
                self.model = config.litellm_fast_llm
            elif model_tier == "smart":
                self.model = config.litellm_smart_llm
            elif model_tier == "strategic":
                self.model = config.litellm_strategic_llm
            else:
                # Use configured default tier instead of hardcoded "smart"
                default_tier = config.default_llm_tier
                if default_tier == "fast":
                    self.model = config.litellm_fast_llm
                elif default_tier == "strategic":
                    self.model = config.litellm_strategic_llm
                else:
                    self.model = config.litellm_smart_llm

        elif provider == "ollama":
            self.base_url = config.ollama_base_url
            self.api_key = "ollama"  # Ollama doesn't need a real API key
            self.embedding_model = config.ollama_embedding

            # Use explicit model name if provided, otherwise use tier
            if model_name:
                self.model = model_name
            elif model_tier == "fast":
                self.model = config.ollama_fast_llm
            elif model_tier == "smart":
                self.model = config.ollama_smart_llm
            elif model_tier == "strategic":
                self.model = config.ollama_strategic_llm
            else:
                # Use configured default tier instead of hardcoded "smart"
                default_tier = config.default_llm_tier
                if default_tier == "fast":
                    self.model = config.ollama_fast_llm
                elif default_tier == "strategic":
                    self.model = config.ollama_strategic_llm
                else:
                    self.model = config.ollama_smart_llm
        else:
            raise ValueError(f"Unsupported provider: {provider}")

        self.model_chain = self._build_model_chain(self.model)
        self.last_model_used = None

        # Create OpenAI client
        self.client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key
        )

        # Log the model being used for debugging
        logger.info(
            "LLM Client initialized: provider=%s, tier=%s, model=%s, fallback_count=%s",
            provider,
            model_tier,
            self.model,
            max(len(self.model_chain) - 1, 0),
        )

    # Routing prefixes that may precede a model name in config or UI selectors
    # (for example "openai:gpt-x" or "LITELLM:model"). Anything else before a
    # colon is part of the model name itself, such as Ollama tags
    # ("gemma3:4b", "nomic-embed-text:latest").
    _PROVIDER_PREFIXES = ("openai", "litellm", "ollama")

    @classmethod
    def _strip_prefix(cls, name: str) -> str:
        """Strip a known provider prefix (case-insensitive) from a model name."""
        prefix, sep, rest = name.partition(":")
        if sep and rest and prefix.strip().lower() in cls._PROVIDER_PREFIXES:
            return rest
        return name

    @staticmethod
    def _coerce_model_list(value: Any) -> List[str]:
        """Return a clean model list from YAML strings/lists, ignoring mock/default noise."""
        if value is None:
            return []
        if isinstance(value, str):
            candidates = [value]
        elif isinstance(value, (list, tuple, set)):
            candidates = value
        else:
            return []

        models = []
        for model in candidates:
            if not isinstance(model, str):
                continue
            model = model.strip()
            if model:
                models.append(model)
        return models

    def _configured_fallback_models(self) -> List[str]:
        """Load ordered fallback models for the current provider/tier from config."""
        valid_tiers = {"fast", "smart", "strategic"}
        tier = self.model_tier
        if tier not in valid_tiers:
            default_tier = getattr(config, "default_llm_tier", "smart")
            tier = default_tier if isinstance(default_tier, str) else "smart"
        if tier not in valid_tiers:
            tier = "smart"

        attrs = [
            f"{self.provider}_{tier}_fallback_models",
            f"{self.provider}_fallback_models",
            f"{tier}_fallback_models",
            "fallback_models",
        ]

        fallback_models = []
        for attr in attrs:
            fallback_models.extend(
                self._coerce_model_list(getattr(config, attr, None))
            )
        return fallback_models

    def _build_model_chain(self, primary_model: Optional[str]) -> List[str]:
        """Build an ordered, de-duplicated primary-plus-fallback chain."""
        candidates = self._coerce_model_list([primary_model])
        candidates.extend(self._configured_fallback_models())

        chain = []
        seen = set()
        for model in candidates:
            dedupe_key = self._strip_prefix(model)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            chain.append(model)
        return chain

    @staticmethod
    def _extract_chat_content(response) -> str:
        """Extract content from normal and reasoning-model chat responses."""
        # Handle reasoning models that return content in reasoning_content field
        message = response.choices[0].message
        content = message.content

        # If content is empty, try reasoning_content field
        if not content and hasattr(message, 'reasoning_content') and message.reasoning_content:
            content = message.reasoning_content

        # Strip <think>...</think> reasoning blocks (nemotron, deepseek, etc.)
        if content and "</think>" in content:
            content = content.split("</think>", 1)[-1].lstrip()
        elif content and "<think>" in content and "</think>" not in content:
            logger.warning("Truncated <think> block detected (no closing tag), response may be incomplete")

        return content if content else ""

    def chat_completion(self, messages, temperature=0.7, max_tokens=1024, **kwargs):
        """
        Generate a chat completion

        Args:
            messages: List of message dictionaries with 'role' and 'content'
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters to pass to the API

        Returns:
            The generated text response
        """
        if not self.model_chain:
            raise ValueError(
                f"No chat model configured for provider={self.provider}, tier={self.model_tier}"
            )

        last_error = None
        self.last_model_used = None

        for idx, configured_model in enumerate(self.model_chain):
            model_name = self._strip_prefix(configured_model)
            try:
                response = self.client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **kwargs
                )
                self.last_model_used = configured_model
                return self._extract_chat_content(response)
            except Exception as exc:
                last_error = exc
                next_model = (
                    self._strip_prefix(self.model_chain[idx + 1])
                    if idx + 1 < len(self.model_chain)
                    else None
                )
                if next_model:
                    logger.warning(
                        "LLM chat completion failed for model=%s; trying fallback model=%s: %s",
                        model_name,
                        next_model,
                        exc,
                    )
                else:
                    logger.error(
                        "LLM chat completion failed for all configured models. Last model=%s: %s",
                        model_name,
                        exc,
                    )

        raise last_error

    def stream_chat_completion(self, messages, temperature=0.7, max_tokens=1024, **kwargs):
        """
        Stream a chat completion, yielding text chunks.

        Args:
            messages: List of message dictionaries with 'role' and 'content'
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Yields:
            Text chunks as they arrive
        """
        if not self.model_chain:
            raise ValueError(
                f"No chat model configured for provider={self.provider}, tier={self.model_tier}"
            )

        last_error = None
        self.last_model_used = None

        for idx, configured_model in enumerate(self.model_chain):
            model_name = self._strip_prefix(configured_model)
            try:
                response = self.client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                    **kwargs
                )
            except Exception as exc:
                last_error = exc
                next_model = (
                    self._strip_prefix(self.model_chain[idx + 1])
                    if idx + 1 < len(self.model_chain)
                    else None
                )
                if next_model:
                    logger.warning(
                        "LLM stream setup failed for model=%s; trying fallback model=%s: %s",
                        model_name,
                        next_model,
                        exc,
                    )
                    continue
                logger.error(
                    "LLM stream setup failed for all configured models. Last model=%s: %s",
                    model_name,
                    exc,
                )
                break

            self.last_model_used = configured_model
            for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
            return

        raise last_error

    def get_embedding(self, text, input_type="passage"):
        """
        Generate embeddings for text

        Args:
            text: Text to generate embeddings for
            input_type: Type of input - "query" or "passage" (for asymmetric models)

        Returns:
            Embedding vector
        """
        model_name, extra_body = self._embedding_request_args(input_type)
        response = self.client.embeddings.create(
            model=model_name,
            input=text,
            extra_body=extra_body
        )
        return response.data[0].embedding

    def get_embeddings(self, texts, input_type="passage", batch_size=None):
        """
        Generate embeddings for several texts with batched API requests.

        Args:
            texts: Sequence of texts to embed
            input_type: Type of input - "query" or "passage" (for asymmetric models)
            batch_size: Texts per request (defaults to config ``embed_batch_size``)

        Returns:
            List of embedding vectors in the same order as ``texts``
        """
        texts = list(texts)
        if not texts:
            return []
        if batch_size is None:
            batch_size = getattr(config, "embed_batch_size", 10)
        if not isinstance(batch_size, int) or batch_size < 1:
            batch_size = 10

        model_name, extra_body = self._embedding_request_args(input_type)
        embeddings = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            response = self.client.embeddings.create(
                model=model_name,
                input=batch,
                extra_body=extra_body
            )
            items = sorted(
                enumerate(response.data),
                key=lambda pair: getattr(pair[1], "index", pair[0]),
            )
            if len(items) != len(batch):
                raise ValueError(
                    f"Embedding API returned {len(items)} vectors for {len(batch)} inputs"
                )
            embeddings.extend(item.embedding for _, item in items)
        return embeddings

    def _embedding_request_args(self, input_type):
        """Return the model name and provider-specific body for embedding calls."""
        model_name = self._strip_prefix(self.embedding_model)
        is_asymmetric = "nv-embedqa" in model_name or "nv-embed" in model_name
        extra_body = {"input_type": input_type} if is_asymmetric else {}
        return model_name, extra_body


def get_client(provider="litellm", model_tier="smart", model_name=None):
    """
    Factory function to get a unified LLM client

    Args:
        provider: Either "litellm" or "ollama"
        model_tier: Either "fast", "smart", or "strategic" (ignored if model_name is provided)
        model_name: Optional specific model name to use (overrides model_tier)

    Returns:
        UnifiedLLMClient instance
    """
    return UnifiedLLMClient(provider=provider, model_tier=model_tier, model_name=model_name)


def list_available_models(provider="litellm"):
    """
    List all available models from LiteLLM or Ollama

    Args:
        provider: Either "litellm" or "ollama"

    Returns:
        List of available model names, or empty list if failed
    """
    try:
        if provider == "litellm":
            base_url = config.litellm_base_url
            api_key = config.litellm_api_key
        elif provider == "ollama":
            base_url = config.ollama_base_url
            api_key = "ollama"
        else:
            return []

        client = OpenAI(base_url=base_url, api_key=api_key)

        # Call /v1/models endpoint
        models = client.models.list()

        # Extract model names
        model_names = [model.id for model in models.data]

        return sorted(model_names)

    except Exception as e:
        print(f"Error fetching models from {provider}: {str(e)}")
        return []
