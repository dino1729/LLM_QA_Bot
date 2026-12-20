"""
Pytest configuration and common fixtures for all tests
"""
import os
import sys
import pytest
import tempfile
import shutil
from unittest.mock import Mock

# Add the parent directory to sys.path to import modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import config


# ============================================================================
# Test Configuration Fixtures
# These fixtures provide access to config values for tests
# Tests should use these instead of hardcoding values like "litellm", "morgan_freeman", etc.
# ============================================================================

@pytest.fixture
def test_llm_provider():
    """Get the default LLM provider from config (e.g., 'litellm' or 'ollama')"""
    return getattr(config, 'default_analyzers_provider', None) or 'litellm'


@pytest.fixture
def test_llm_tier():
    """Get the default LLM tier from config (e.g., 'fast', 'smart', 'strategic')"""
    return getattr(config, 'default_llm_tier', None) or 'smart'


@pytest.fixture
def test_tts_model_type():
    """Get the Chatterbox TTS model type from config (e.g., 'turbo', 'standard', 'multilingual')"""
    return getattr(config, 'chatterbox_tts_model_type', None) or 'turbo'


@pytest.fixture
def test_tts_device():
    """Get the Chatterbox TTS device from config (e.g., 'cuda', 'cpu', 'macos')"""
    return getattr(config, 'chatterbox_tts_device', None) or 'cpu'


@pytest.fixture
def test_default_voice():
    """Get the default voice from config"""
    return getattr(config, 'chatterbox_tts_default_voice', None)


@pytest.fixture
def test_progress_voice():
    """Get the newsletter progress voice from config"""
    return getattr(config, 'newsletter_progress_voice', None)


@pytest.fixture
def test_news_voice():
    """Get the newsletter news voice from config"""
    return getattr(config, 'newsletter_news_voice', None)


@pytest.fixture
def test_podcast_voice_a():
    """Get the podcast voice A from config"""
    return getattr(config, 'podcast_voice_a', None)


@pytest.fixture
def test_podcast_voice_b():
    """Get the podcast voice B from config"""
    return getattr(config, 'podcast_voice_b', None)


@pytest.fixture
def test_podcast_provider():
    """Get the podcast provider from config"""
    return getattr(config, 'podcast_voice_a_provider', None) or 'litellm'


@pytest.fixture
def test_podcast_model():
    """Get the podcast model name from config"""
    return getattr(config, 'podcast_voice_a_model_name', None)


# ============================================================================
# Notes on Hardcoded Values in Tests
# ============================================================================
# Some tests intentionally use hardcoded values like "litellm", "turbo", etc.
# These are NOT bugs - they're testing specific code paths:
#
# 1. INTENTIONAL HARDCODED VALUES (keep as-is):
#    - "litellm", "ollama" in provider tests - testing provider-specific logic
#    - "turbo", "multilingual" in TTS tests - testing model-specific behavior
#    - "LITELLM_FAST", "OLLAMA_SMART" - testing tier routing
#    - Model name patterns like "LITELLM:model-name" - testing parsing
#
# 2. USE CONFIG FIXTURES for:
#    - Integration tests that need real config values
#    - Tests that verify config is being used correctly
#    - Tests for features that have configurable voices/models
#
# When adding new tests, use the fixtures above when testing config-dependent
# behavior, and use explicit values when testing specific code paths.


@pytest.fixture
def temp_upload_folder():
    """Create a temporary upload folder for testing"""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    # Cleanup after test
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def temp_summary_folder():
    """Create a temporary summary folder for testing"""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def temp_vector_folder():
    """Create a temporary vector folder for testing"""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def temp_bing_folder():
    """Create a temporary bing folder for testing"""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def mock_file():
    """Create a mock file object"""
    file = Mock()
    file.name = "test.pdf"
    return file


@pytest.fixture
def mock_openai_client():
    """Create a mock OpenAI client"""
    client = Mock()
    response = Mock()
    response.choices = [Mock()]
    response.choices[0].message.content = "Test response"
    client.chat.completions.create.return_value = response
    return client


@pytest.fixture
def mock_unified_llm_client():
    """Create a mock UnifiedLLMClient"""
    client = Mock()
    client.chat_completion.return_value = "Test response"
    client.get_embedding.return_value = [0.1] * 1536
    client.stream_chat_completion.side_effect = lambda *a, **kw: iter(["Test ", "response"])

    return client


@pytest.fixture
def mock_riva_tts_service():
    """Create a mock NVIDIA Riva TTS service"""
    service = Mock()
    response = Mock()
    response.audio = b"fake_audio_data"
    service.synthesize_online.return_value = [response]
    return service


@pytest.fixture(autouse=True)
def reset_settings():
    """No-op after LlamaIndex removal - kept for fixture compatibility."""
    yield
