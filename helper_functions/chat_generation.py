"""
Chat Generation Module
Supports multiple LLM providers: LiteLLM, Ollama, Gemini aliases via LiteLLM, and Groq
"""
import logging

from config import config
from helper_functions.llm_client import get_client

try:
    from groq import Groq
except ImportError:
    Groq = None

# Configured aliases for Gemini-compatible routes on LiteLLM
gemini_model_name = config.gemini_model_name or config.litellm_fast_llm
gemini_thinkingmodel_name = config.gemini_thinkingmodel_name or config.litellm_smart_llm
groq_api_key = config.groq_api_key
groq_model_name = config.groq_model_name
groq_llama_model_name = config.groq_llama_model_name
groq_qwen_model_name = config.groq_qwen_model_name

logger = logging.getLogger(__name__)


# Selector tokens generate_chat understands without a provider prefix.
LEGACY_MODEL_TOKENS = frozenset({
    "LITELLM",
    "LITELLM_FAST",
    "LITELLM_SMART",
    "LITELLM_STRATEGIC",
    "OLLAMA",
    "OLLAMA_FAST",
    "OLLAMA_SMART",
    "OLLAMA_STRATEGIC",
    "GEMINI",
    "GEMINI_THINKING",
    "GROQ",
    "GROQ_LLAMA",
    "GROQ_MIXTRAL",
})


def normalize_model_name(model_name, default_provider="litellm"):
    """Turn a bare model name (e.g. "claude-haiku-4-5") into "LITELLM:<name>".

    Prefixed names and legacy selector tokens pass through unchanged so callers
    can feed config defaults or UI selections straight into generate_chat.
    """
    if not model_name or not str(model_name).strip():
        return None
    model_name = str(model_name).strip()
    upper = model_name.upper()
    if upper.startswith("LITELLM:"):
        return f"LITELLM:{model_name.split(':', 1)[1]}"
    if upper.startswith("OLLAMA:"):
        return f"OLLAMA:{model_name.split(':', 1)[1]}"
    if upper in LEGACY_MODEL_TOKENS:
        return upper
    prefix = "OLLAMA" if str(default_provider).lower() == "ollama" else "LITELLM"
    return f"{prefix}:{model_name}"


def parse_model_name(model_name):
    """Split a model selector into ``(provider, tier, model_name)`` for get_client.

    Supported formats:
    - "LITELLM:model" / "OLLAMA:model" -> (provider, "smart", "model")
    - "LITELLM_FAST" / "OLLAMA_STRATEGIC" -> (provider, tier, None)
    - "LITELLM" / "OLLAMA" -> (provider, configured fallback tier, None)
    - other legacy tokens (GEMINI, GROQ, ...) -> configured fallback provider/tier
    - a bare model name ("claude-haiku-4-5") -> fallback provider with that model
    """
    fallback_provider = getattr(config, "default_parse_fallback_provider", None) or "litellm"
    fallback_tier = getattr(config, "default_parse_fallback_tier", None) or "fast"
    if not model_name or not str(model_name).strip():
        return fallback_provider, fallback_tier, None

    model_name = str(model_name).strip()
    if ":" in model_name:
        provider, actual_model = model_name.split(":", 1)
        return provider.lower(), "smart", actual_model

    upper = model_name.upper()
    for provider in ("LITELLM", "OLLAMA"):
        if upper == provider:
            return provider.lower(), fallback_tier, None
        if upper.startswith(f"{provider}_"):
            return provider.lower(), upper[len(provider) + 1:].lower(), None
    if upper in LEGACY_MODEL_TOKENS:
        return fallback_provider, fallback_tier, None
    return fallback_provider, fallback_tier, model_name


def _extract_message_content(message):
    """Extract text from OpenAI-compatible chat messages across providers."""
    content = getattr(message, "content", None)

    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict):
                text = part.get("text") or part.get("content")
                if text:
                    text_parts.append(str(text))
            elif part:
                text_parts.append(str(part))
        content = "\n".join(text_parts)

    if not content and hasattr(message, "reasoning_content") and message.reasoning_content:
        content = message.reasoning_content

    if content and "</think>" in content:
        content = content.split("</think>", 1)[-1].lstrip()
    elif content and "<think>" in content and "</think>" not in content:
        logger.warning("Truncated <think> block detected (no closing tag), response may be incomplete")

    return content.strip() if isinstance(content, str) else ""


def _generate_litellm_alias_chat(model_name, conversation, temperature, max_tokens, model_tier):
    """Route compatibility aliases through LiteLLM with an explicit model name."""
    client = get_client(provider="litellm", model_tier=model_tier, model_name=model_name)
    return client.chat_completion(conversation, temperature, max_tokens)


def generate_chat(model_name, conversation, temperature, max_tokens):
    """
    Generate chat completion using the specified model

    Args:
        model_name: Name of the model provider/type (can be predefined or dynamic "PROVIDER:model_name")
        conversation: List of message dictionaries
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate

    Returns:
        Generated text response
    """
    
    # Dynamic model names with a provider prefix (e.g. "LITELLM:deepseek-v3.1"
    # or "OLLAMA:granite4:3b") route through the unified client so provider
    # quirks (reasoning_content, <think> blocks, fallbacks) are handled once.
    for prefix, provider in (("LITELLM:", "litellm"), ("OLLAMA:", "ollama")):
        if model_name.startswith(prefix):
            actual_model = model_name.split(prefix, 1)[1]
            client = get_client(provider=provider, model_name=actual_model)
            response = client.chat_completion(conversation, temperature, max_tokens)
            return response.strip() if isinstance(response, str) else ""

    # LiteLLM models (predefined tiers)
    if model_name == "LITELLM_FAST":
        client = get_client(provider="litellm", model_tier="fast")
        return client.chat_completion(conversation, temperature, max_tokens)

    elif model_name == "LITELLM_SMART":
        client = get_client(provider="litellm", model_tier="smart")
        return client.chat_completion(conversation, temperature, max_tokens)

    elif model_name == "LITELLM_STRATEGIC":
        client = get_client(provider="litellm", model_tier="strategic")
        return client.chat_completion(conversation, temperature, max_tokens)

    # Ollama models (predefined tiers)
    elif model_name == "OLLAMA_FAST":
        client = get_client(provider="ollama", model_tier="fast")
        return client.chat_completion(conversation, temperature, max_tokens)

    elif model_name == "OLLAMA_SMART":
        client = get_client(provider="ollama", model_tier="smart")
        return client.chat_completion(conversation, temperature, max_tokens)

    elif model_name == "OLLAMA_STRATEGIC":
        client = get_client(provider="ollama", model_tier="strategic")
        return client.chat_completion(conversation, temperature, max_tokens)

    # Gemini compatibility aliases now route through LiteLLM
    elif model_name == "GEMINI":
        return _generate_litellm_alias_chat(
            gemini_model_name,
            conversation,
            temperature,
            max_tokens,
            model_tier="fast",
        )

    elif model_name == "GEMINI_THINKING":
        return _generate_litellm_alias_chat(
            gemini_thinkingmodel_name,
            conversation,
            temperature,
            max_tokens,
            model_tier="smart",
        )

    # Groq
    elif model_name == "GROQ":
        if Groq is None:
            raise ImportError("groq package not installed")
        groq_client = Groq(api_key=groq_api_key)
        response = groq_client.chat.completions.create(
            model=groq_model_name,
            messages=conversation,
            temperature=temperature,
            max_completion_tokens=max_tokens,
            top_p=0.9
        )
        return _extract_message_content(response.choices[0].message)

    elif model_name == "GROQ_LLAMA":
        if Groq is None:
            raise ImportError("groq package not installed")
        groq_client = Groq(api_key=groq_api_key)
        response = groq_client.chat.completions.create(
            model=groq_llama_model_name,
            messages=conversation,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=0.9,
            frequency_penalty=0.6,
            presence_penalty=0.1
        )
        return _extract_message_content(response.choices[0].message)

    elif model_name == "GROQ_MIXTRAL":
        if Groq is None:
            raise ImportError("groq package not installed")
        groq_client = Groq(api_key=groq_api_key)
        response = groq_client.chat.completions.create(
            model=groq_qwen_model_name,
            messages=conversation,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=0.9,
            frequency_penalty=0.6,
            presence_penalty=0.1
        )
        return _extract_message_content(response.choices[0].message)

    else:
        return f"Invalid model name: {model_name}. Please choose from: LITELLM_FAST, LITELLM_SMART, LITELLM_STRATEGIC, OLLAMA_FAST, OLLAMA_SMART, OLLAMA_STRATEGIC, GEMINI, GEMINI_THINKING, GROQ, GROQ_LLAMA, GROQ_MIXTRAL"
