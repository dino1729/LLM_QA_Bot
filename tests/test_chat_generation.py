"""
Unit tests for helper_functions/chat_generation.py
Tests for multi-provider LLM chat completion support

Note: These tests intentionally use specific model names like "LITELLM_FAST",
"OLLAMA_SMART", "LITELLM:test-model" to test the model routing logic.
This is correct behavior for unit tests - we're testing specific code paths,
not using actual configuration values.
"""
import pytest
from unittest.mock import Mock, patch
from helper_functions import chat_generation


class TestGenerateChat:
    """Tests for generate_chat() function - uses test placeholder model names"""
    
    @patch('helper_functions.chat_generation.get_client')
    def test_generate_chat_dynamic_litellm(self, mock_get_client):
        """Dynamic LiteLLM model (LITELLM:test-model) routes through get_client."""
        mock_client = Mock()
        mock_client.chat_completion.return_value = "LiteLLM response"
        mock_get_client.return_value = mock_client

        conversation = [{"role": "user", "content": "Hello"}]
        result = chat_generation.generate_chat(
            "LITELLM:test-litellm-model",
            conversation,
            0.7,
            1000
        )

        assert result == "LiteLLM response"
        mock_get_client.assert_called_once_with(provider="litellm", model_name="test-litellm-model")
        mock_client.chat_completion.assert_called_once_with(conversation, 0.7, 1000)

    @patch('helper_functions.chat_generation.get_client')
    def test_generate_chat_dynamic_litellm_empty_content(self, mock_get_client):
        """Dynamic LiteLLM routes should return an empty string, not None."""
        mock_client = Mock()
        mock_client.chat_completion.return_value = None
        mock_get_client.return_value = mock_client

        result = chat_generation.generate_chat(
            "LITELLM:test-litellm-model",
            [{"role": "user", "content": "Hello"}],
            0.7,
            1000
        )

        assert result == ""

    @patch('helper_functions.chat_generation.get_client')
    def test_generate_chat_dynamic_ollama(self, mock_get_client):
        """Dynamic Ollama model (OLLAMA:test-model:3b) keeps the tag after the prefix."""
        mock_client = Mock()
        mock_client.chat_completion.return_value = "Ollama response"
        mock_get_client.return_value = mock_client

        conversation = [{"role": "user", "content": "Hello"}]
        result = chat_generation.generate_chat(
            "OLLAMA:test-ollama:3b",
            conversation,
            0.7,
            1000
        )

        assert result == "Ollama response"
        mock_get_client.assert_called_once_with(provider="ollama", model_name="test-ollama:3b")

    @patch('helper_functions.chat_generation.get_client')
    def test_generate_chat_litellm_fast(self, mock_get_client):
        """Test predefined LiteLLM FAST tier"""
        mock_client = Mock()
        mock_client.chat_completion.return_value = "Fast response"
        mock_get_client.return_value = mock_client
        
        conversation = [{"role": "user", "content": "Hello"}]
        result = chat_generation.generate_chat(
            "LITELLM_FAST", 
            conversation, 
            0.7, 
            1000
        )
        
        assert result == "Fast response"
        mock_get_client.assert_called_once_with(provider="litellm", model_tier="fast")
    
    @patch('helper_functions.chat_generation.get_client')
    def test_generate_chat_litellm_smart(self, mock_get_client):
        """Test predefined LiteLLM SMART tier"""
        mock_client = Mock()
        mock_client.chat_completion.return_value = "Smart response"
        mock_get_client.return_value = mock_client
        
        conversation = [{"role": "user", "content": "Hello"}]
        result = chat_generation.generate_chat(
            "LITELLM_SMART", 
            conversation, 
            0.7, 
            1000
        )
        
        assert result == "Smart response"
        mock_get_client.assert_called_once_with(provider="litellm", model_tier="smart")
    
    @patch('helper_functions.chat_generation.get_client')
    def test_generate_chat_litellm_strategic(self, mock_get_client):
        """Test predefined LiteLLM STRATEGIC tier"""
        mock_client = Mock()
        mock_client.chat_completion.return_value = "Strategic response"
        mock_get_client.return_value = mock_client
        
        conversation = [{"role": "user", "content": "Hello"}]
        result = chat_generation.generate_chat(
            "LITELLM_STRATEGIC", 
            conversation, 
            0.7, 
            1000
        )
        
        assert result == "Strategic response"
        mock_get_client.assert_called_once_with(provider="litellm", model_tier="strategic")
    
    @patch('helper_functions.chat_generation.get_client')
    def test_generate_chat_ollama_fast(self, mock_get_client):
        """Test predefined Ollama FAST tier"""
        mock_client = Mock()
        mock_client.chat_completion.return_value = "Ollama fast response"
        mock_get_client.return_value = mock_client
        
        conversation = [{"role": "user", "content": "Hello"}]
        result = chat_generation.generate_chat(
            "OLLAMA_FAST", 
            conversation, 
            0.7, 
            1000
        )
        
        assert result == "Ollama fast response"
        mock_get_client.assert_called_once_with(provider="ollama", model_tier="fast")
    
    @patch('helper_functions.chat_generation.get_client')
    def test_generate_chat_ollama_smart(self, mock_get_client):
        """Test predefined Ollama SMART tier"""
        mock_client = Mock()
        mock_client.chat_completion.return_value = "Ollama smart response"
        mock_get_client.return_value = mock_client
        
        conversation = [{"role": "user", "content": "Hello"}]
        result = chat_generation.generate_chat(
            "OLLAMA_SMART", 
            conversation, 
            0.7, 
            1000
        )
        
        assert result == "Ollama smart response"
        mock_get_client.assert_called_once_with(provider="ollama", model_tier="smart")
    
    @patch('helper_functions.chat_generation.get_client')
    def test_generate_chat_ollama_strategic(self, mock_get_client):
        """Test predefined Ollama STRATEGIC tier"""
        mock_client = Mock()
        mock_client.chat_completion.return_value = "Ollama strategic response"
        mock_get_client.return_value = mock_client
        
        conversation = [{"role": "user", "content": "Hello"}]
        result = chat_generation.generate_chat(
            "OLLAMA_STRATEGIC", 
            conversation, 
            0.7, 
            1000
        )
        
        assert result == "Ollama strategic response"
        mock_get_client.assert_called_once_with(provider="ollama", model_tier="strategic")
    
    def test_generate_chat_cohere_invalid(self):
        """Cohere is no longer a supported chat router token."""
        conversation = [{"role": "user", "content": "Hello"}]
        result = chat_generation.generate_chat(
            "COHERE",
            conversation,
            0.7,
            1000
        )

        assert "Invalid model name" in result
    
    @patch('helper_functions.chat_generation.get_client')
    def test_generate_chat_gemini(self, mock_get_client):
        """Test Gemini alias routing through LiteLLM."""
        mock_client = Mock()
        mock_client.chat_completion.return_value = "Gemini response"
        mock_get_client.return_value = mock_client

        conversation = [{"role": "user", "content": "Hello"}]
        result = chat_generation.generate_chat(
            "GEMINI",
            conversation,
            0.7,
            1000
        )

        assert result == "Gemini response"
        mock_get_client.assert_called_once_with(
            provider="litellm",
            model_tier="fast",
            model_name=chat_generation.gemini_model_name,
        )

    @patch('helper_functions.chat_generation.get_client')
    def test_generate_chat_gemini_thinking(self, mock_get_client):
        """Test Gemini thinking alias routing through LiteLLM."""
        mock_client = Mock()
        mock_client.chat_completion.return_value = "Gemini thinking response"
        mock_get_client.return_value = mock_client

        conversation = [{"role": "user", "content": "Complex question"}]
        result = chat_generation.generate_chat(
            "GEMINI_THINKING",
            conversation,
            0.7,
            1000
        )

        assert result == "Gemini thinking response"
        mock_get_client.assert_called_once_with(
            provider="litellm",
            model_tier="smart",
            model_name=chat_generation.gemini_thinkingmodel_name,
        )
    
    @patch('helper_functions.chat_generation.Groq')
    def test_generate_chat_groq(self, mock_groq_class):
        """Test Groq provider"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Groq response"
        mock_client.chat.completions.create.return_value = mock_response
        mock_groq_class.return_value = mock_client
        
        conversation = [{"role": "user", "content": "Hello"}]
        result = chat_generation.generate_chat(
            "GROQ", 
            conversation, 
            0.7, 
            1000
        )
        
        assert result == "Groq response"
    
    @patch('helper_functions.chat_generation.groq_llama_model_name', 'test-groq-llama-model')
    @patch('helper_functions.chat_generation.groq_api_key', 'test-key')
    @patch('helper_functions.chat_generation.Groq')
    def test_generate_chat_groq_llama(self, mock_groq_class):
        """Test Groq with Llama model - patches module-level variables captured at import time"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Groq Llama response"
        mock_client.chat.completions.create.return_value = mock_response
        mock_groq_class.return_value = mock_client
        
        conversation = [{"role": "user", "content": "Hello"}]
        result = chat_generation.generate_chat(
            "GROQ_LLAMA", 
            conversation, 
            0.7, 
            1000
        )
        
        assert result == "Groq Llama response"
        # Verify the configured model was used
        call_args = mock_client.chat.completions.create.call_args
        assert call_args[1]["model"] == "test-groq-llama-model"
    
    @patch('helper_functions.chat_generation.groq_qwen_model_name', 'test-groq-mixtral-model')
    @patch('helper_functions.chat_generation.groq_api_key', 'test-key')
    @patch('helper_functions.chat_generation.Groq')
    def test_generate_chat_groq_mixtral(self, mock_groq_class):
        """Test Groq with Mixtral model - patches module-level variables captured at import time"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Groq Mixtral response"
        mock_client.chat.completions.create.return_value = mock_response
        mock_groq_class.return_value = mock_client
        
        conversation = [{"role": "user", "content": "Hello"}]
        result = chat_generation.generate_chat(
            "GROQ_MIXTRAL", 
            conversation, 
            0.7, 
            1000
        )
        
        assert result == "Groq Mixtral response"
        # Verify the configured model was used
        call_args = mock_client.chat.completions.create.call_args
        assert call_args[1]["model"] == "test-groq-mixtral-model"
    
    def test_generate_chat_invalid_model(self):
        """Test with invalid model name"""
        conversation = [{"role": "user", "content": "Hello"}]
        result = chat_generation.generate_chat(
            "INVALID_MODEL", 
            conversation, 
            0.7, 
            1000
        )
        
        assert "Invalid model name" in result
    
    @patch('helper_functions.chat_generation.get_client')
    def test_generate_chat_empty_conversation(self, mock_get_client):
        """Test with empty conversation"""
        mock_client = Mock()
        mock_client.chat_completion.return_value = "Response"
        mock_get_client.return_value = mock_client
        
        result = chat_generation.generate_chat(
            "LITELLM_FAST", 
            [], 
            0.7, 
            1000
        )
        
        assert result == "Response"
    
    @patch('helper_functions.chat_generation.get_client')
    def test_generate_chat_temperature_parameter(self, mock_get_client):
        """Test that temperature parameter is passed correctly"""
        mock_client = Mock()
        mock_client.chat_completion.return_value = "Response"
        mock_get_client.return_value = mock_client
        
        conversation = [{"role": "user", "content": "Hello"}]
        
        for temp in [0.0, 0.5, 1.0, 1.5]:
            chat_generation.generate_chat(
                "LITELLM_FAST", 
                conversation, 
                temp, 
                1000
            )
            
            call_args = mock_client.chat_completion.call_args
            assert call_args[0][1] == temp
    
    @patch('helper_functions.chat_generation.get_client')
    def test_generate_chat_max_tokens_parameter(self, mock_get_client):
        """Test that max_tokens parameter is passed correctly"""
        mock_client = Mock()
        mock_client.chat_completion.return_value = "Response"
        mock_get_client.return_value = mock_client
        
        conversation = [{"role": "user", "content": "Hello"}]
        
        for max_tokens in [100, 500, 1000, 2000]:
            chat_generation.generate_chat(
                "LITELLM_FAST", 
                conversation, 
                0.7, 
                max_tokens
            )
            
            call_args = mock_client.chat_completion.call_args
            assert call_args[0][2] == max_tokens
    
    @patch('helper_functions.chat_generation.get_client')
    def test_generate_chat_conversation_format(self, mock_get_client):
        """Test that conversation messages are passed correctly"""
        mock_client = Mock()
        mock_client.chat_completion.return_value = "Response"
        mock_get_client.return_value = mock_client
        
        conversation = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
            {"role": "user", "content": "How are you?"}
        ]
        
        chat_generation.generate_chat(
            "LITELLM_SMART", 
            conversation, 
            0.7, 
            1000
        )
        
        # Verify conversation was passed as-is
        call_args = mock_client.chat_completion.call_args
        assert call_args[0][0] == conversation


class TestAPIKeyConfiguration:
    """Tests for API key configuration"""
    
    def test_api_keys_loaded_from_config(self):
        """Test that API keys are loaded from config"""
        assert hasattr(chat_generation, 'groq_api_key')
    
    def test_model_names_loaded_from_config(self):
        """Test that model names are loaded from config"""
        assert hasattr(chat_generation, 'gemini_model_name')
        assert hasattr(chat_generation, 'gemini_thinkingmodel_name')


class TestEdgeCases:
    """Tests for edge cases and error handling"""
    
    @patch('helper_functions.chat_generation.get_client')
    def test_generate_chat_with_exception(self, mock_get_client):
        """Test handling of exceptions during chat generation"""
        mock_client = Mock()
        mock_client.chat_completion.side_effect = Exception("API error")
        mock_get_client.return_value = mock_client
        
        conversation = [{"role": "user", "content": "Hello"}]
        
        with pytest.raises(Exception):
            chat_generation.generate_chat(
                "LITELLM_FAST", 
                conversation, 
                0.7, 
                1000
            )
    
    @patch('helper_functions.chat_generation.get_client')
    def test_generate_chat_with_unicode_content(self, mock_get_client):
        """Test handling of unicode content in conversation"""
        mock_client = Mock()
        mock_client.chat_completion.return_value = "Response with unicode: café ñ"
        mock_get_client.return_value = mock_client

        conversation = [{"role": "user", "content": "Tell me about café culture"}]
        result = chat_generation.generate_chat(
            "LITELLM:test-model",
            conversation,
            0.7,
            1000
        )

        assert "café" in result
        assert "ñ" in result


class TestNormalizeModelName:
    """Bare config/UI model names must become tokens generate_chat accepts."""

    def test_bare_name_gets_litellm_prefix(self):
        assert chat_generation.normalize_model_name("test-bare-model") == "LITELLM:test-bare-model"

    def test_bare_name_uses_ollama_when_requested(self):
        assert chat_generation.normalize_model_name("test-model", default_provider="ollama") == "OLLAMA:test-model"

    def test_prefixed_and_legacy_names_pass_through(self):
        assert chat_generation.normalize_model_name("litellm:test-model") == "LITELLM:test-model"
        assert chat_generation.normalize_model_name("OLLAMA:test:3b") == "OLLAMA:test:3b"
        assert chat_generation.normalize_model_name("litellm_fast") == "LITELLM_FAST"

    def test_empty_name_returns_none(self):
        assert chat_generation.normalize_model_name("") is None
        assert chat_generation.normalize_model_name(None) is None

    @patch('helper_functions.chat_generation.get_client')
    def test_normalized_bare_name_is_accepted_by_generate_chat(self, mock_get_client):
        mock_client = Mock()
        mock_client.chat_completion.return_value = "ok"
        mock_get_client.return_value = mock_client

        name = chat_generation.normalize_model_name("test-bare-model")
        assert chat_generation.generate_chat(name, [], 0.1, 10) == "ok"


class TestParseModelName:
    """parse_model_name is shared by the API and analyzers."""

    def test_prefixed_names(self):
        assert chat_generation.parse_model_name("LITELLM:test-model") == ("litellm", "smart", "test-model")
        assert chat_generation.parse_model_name("OLLAMA:test:3b") == ("ollama", "smart", "test:3b")

    def test_tier_tokens(self):
        assert chat_generation.parse_model_name("LITELLM_SMART") == ("litellm", "smart", None)
        assert chat_generation.parse_model_name("OLLAMA_FAST") == ("ollama", "fast", None)

    @patch('helper_functions.chat_generation.config')
    def test_legacy_and_bare_names_use_fallback_provider(self, mock_config):
        mock_config.default_parse_fallback_provider = "litellm"
        mock_config.default_parse_fallback_tier = "fast"
        assert chat_generation.parse_model_name("GEMINI") == ("litellm", "fast", None)
        assert chat_generation.parse_model_name("LITELLM") == ("litellm", "fast", None)
        assert chat_generation.parse_model_name("test-bare-model") == ("litellm", "fast", "test-bare-model")
        assert chat_generation.parse_model_name(None) == ("litellm", "fast", None)
