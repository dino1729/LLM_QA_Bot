"""
Unit tests for helper_functions/audio_processors.py
Tests for NVIDIA Riva-based audio transcription and text-to-speech
"""
import numpy as np
from unittest.mock import Mock, patch
from helper_functions import audio_processors


class TestChunkTextForTTS:
    """Tests for chunk_text_for_tts() function"""
    
    def test_chunk_short_text(self):
        """Test that short text returns single chunk"""
        text = "Hello, this is a short test."
        chunks = audio_processors.chunk_text_for_tts(text)
        
        assert len(chunks) == 1
        assert chunks[0] == text
    
    def test_chunk_empty_text(self):
        """Test that empty text returns empty list"""
        chunks = audio_processors.chunk_text_for_tts("")
        assert chunks == []
        
        chunks = audio_processors.chunk_text_for_tts("   ")
        assert chunks == []
    
    def test_chunk_multiple_sentences(self):
        """Test chunking text with multiple sentences"""
        text = "First sentence. Second sentence. Third sentence."
        chunks = audio_processors.chunk_text_for_tts(text)
        
        assert len(chunks) >= 1
        # All sentences should be preserved in output
        full_output = " ".join(chunks)
        assert "First sentence" in full_output
        assert "Second sentence" in full_output
        assert "Third sentence" in full_output
    
    def test_chunk_long_text_respects_max_length(self):
        """Test that chunks respect maximum length"""
        # Create text longer than MAX_CHARS_PER_REQUEST
        long_text = "This is a test sentence. " * 100
        chunks = audio_processors.chunk_text_for_tts(long_text, max_chunk_length=500)
        
        for chunk in chunks:
            assert len(chunk) <= 500
    
    def test_chunk_preserves_all_content(self):
        """Test that all content is preserved after chunking"""
        text = "First. Second. Third. Fourth. Fifth."
        chunks = audio_processors.chunk_text_for_tts(text)
        
        # Reconstruct and verify
        reconstructed = " ".join(chunks)
        for word in ["First", "Second", "Third", "Fourth", "Fifth"]:
            assert word in reconstructed


class TestBreakLongSentence:
    """Tests for _break_long_sentence() function"""
    
    def test_short_sentence_unchanged(self):
        """Test that short sentences are not broken"""
        sentence = "This is a short sentence."
        parts = audio_processors._break_long_sentence(sentence, max_length=100)
        
        assert len(parts) == 1
        assert parts[0] == sentence
    
    def test_break_at_comma(self):
        """Test breaking at comma for long sentences"""
        sentence = "This is the first part of a long sentence, and this is the second part that continues."
        parts = audio_processors._break_long_sentence(sentence, max_length=60)
        
        assert len(parts) >= 2
        # Original sentence content should be preserved
        full = " ".join(parts)
        assert "first part" in full
        assert "second part" in full
    
    def test_break_at_conjunction(self):
        """Test breaking at conjunction for long sentences"""
        sentence = "A very long text that goes on forever and continues with more content that is also quite long"
        parts = audio_processors._break_long_sentence(sentence, max_length=50)
        
        assert len(parts) >= 2
        for part in parts:
            assert len(part) <= 50 or len(part.split()) <= 2  # Allow slight overflow for single words


class TestTimeLimit:
    """Tests for time_limit context manager"""
    
    def test_time_limit_no_timeout(self):
        """Test that code completes within time limit"""
        result = None
        with audio_processors.time_limit(5):
            result = "completed"
        
        assert result == "completed"
    
    def test_timeout_exception_class_exists(self):
        """Test that TimeoutException class exists"""
        assert hasattr(audio_processors, 'TimeoutException')
        assert issubclass(audio_processors.TimeoutException, Exception)


class TestTextToSpeechNoSpeak:
    """Tests for text_to_speech_nospeak() function"""
    
    @patch('helper_functions.audio_processors.RIVA_AVAILABLE', True)
    @patch('helper_functions.audio_processors.tts_service')
    @patch('helper_functions.audio_processors.sf.write')
    @patch('helper_functions.audio_processors.time_limit')
    def test_text_to_speech_nospeak_success(self, mock_time_limit, mock_write, 
                                           mock_tts_service, tmp_path):
        """Test text-to-speech without playback"""
        output_path = tmp_path / "output.wav"
        
        mock_response = Mock()
        mock_response.audio = np.array([0, 100, -100], dtype=np.int16).tobytes()
        mock_tts_service.synthesize.return_value = mock_response
        
        mock_time_limit.return_value.__enter__ = Mock(return_value=None)
        mock_time_limit.return_value.__exit__ = Mock(return_value=False)
        
        result = audio_processors.text_to_speech_nospeak(
            "Hello world", 
            str(output_path)
        )
        
        assert result is True
        mock_write.assert_called()
    
    @patch('helper_functions.audio_processors.RIVA_AVAILABLE', False)
    def test_text_to_speech_nospeak_riva_unavailable(self, tmp_path):
        """Test TTS nospeak when Riva is unavailable"""
        output_path = tmp_path / "output.wav"
        
        result = audio_processors.text_to_speech_nospeak(
            "Hello world", 
            str(output_path)
        )
        
        assert result is False
    
    @patch('helper_functions.audio_processors.RIVA_AVAILABLE', True)
    @patch('helper_functions.audio_processors.tts_service')
    @patch('helper_functions.audio_processors.time_limit')
    def test_text_to_speech_nospeak_different_languages(self, mock_time_limit, 
                                                        mock_tts_service, tmp_path):
        """Test TTS with different languages"""
        output_path = tmp_path / "output.wav"
        
        mock_response = Mock()
        mock_response.audio = np.array([0, 100], dtype=np.int16).tobytes()
        mock_tts_service.synthesize.return_value = mock_response
        
        mock_time_limit.return_value.__enter__ = Mock(return_value=None)
        mock_time_limit.return_value.__exit__ = Mock(return_value=False)
        
        for language in ["en-US", "hi-IN", "te-IN"]:
            with patch('helper_functions.audio_processors.sf.write'):
                result = audio_processors.text_to_speech_nospeak(
                    "Test", str(output_path), language=language
                )
                assert result is True
    
    @patch('helper_functions.audio_processors.RIVA_AVAILABLE', True)
    @patch('helper_functions.audio_processors.tts_service')
    @patch('helper_functions.audio_processors.sf.write')
    @patch('helper_functions.audio_processors.time_limit')
    def test_text_to_speech_nospeak_long_text_chunking(self, mock_time_limit, mock_write,
                                                       mock_tts_service, tmp_path):
        """Test TTS with long text that requires chunking"""
        output_path = tmp_path / "output.wav"
        
        # Create text that exceeds chunk limit
        long_text = "This is a test sentence. " * 100
        
        mock_response = Mock()
        mock_response.audio = np.array([0, 100], dtype=np.int16).tobytes()
        mock_tts_service.synthesize.return_value = mock_response
        
        mock_time_limit.return_value.__enter__ = Mock(return_value=None)
        mock_time_limit.return_value.__exit__ = Mock(return_value=False)
        
        result = audio_processors.text_to_speech_nospeak(
            long_text, str(output_path)
        )
        
        assert result is True
        # Should have called synthesize multiple times for chunks
        assert mock_tts_service.synthesize.call_count >= 1


class TestVoiceMapping:
    """Tests for get_riva_voice_name() function - voice config from config.yml"""
    
    def test_get_riva_voice_name_exists(self):
        """Test that get_riva_voice_name function is defined"""
        assert hasattr(audio_processors, 'get_riva_voice_name')
        assert callable(audio_processors.get_riva_voice_name)
    
    @patch('helper_functions.audio_processors.config')
    def test_get_riva_voice_name_returns_config_value(self, mock_config):
        """Test that get_riva_voice_name returns config value when set"""
        mock_config.riva_tts_voice_name = "test-voice-name"
        result = audio_processors.get_riva_voice_name()
        assert result == "test-voice-name"
    
    @patch('helper_functions.audio_processors.config')
    def test_get_riva_voice_name_returns_none_when_empty(self, mock_config):
        """Test that get_riva_voice_name returns None when config is empty"""
        mock_config.riva_tts_voice_name = ""
        result = audio_processors.get_riva_voice_name()
        assert result is None
    
    def test_get_riva_voice_name_returns_none_when_missing(self):
        """Test that get_riva_voice_name returns None when config attr is missing"""
        # Use spec=True to prevent MagicMock from auto-creating attributes
        with patch('helper_functions.audio_processors.config', spec=[]) as mock_config:
            # spec=[] means the mock has no attributes, so hasattr returns False
            result = audio_processors.get_riva_voice_name()
            assert result is None


class TestRivaServiceInitialization:
    """Tests for NVIDIA Riva service initialization"""
    
    def test_riva_available_flag_exists(self):
        """Test that RIVA_AVAILABLE flag is defined"""
        assert hasattr(audio_processors, 'RIVA_AVAILABLE')
        assert isinstance(audio_processors.RIVA_AVAILABLE, bool)
    
    def test_tts_service_exists(self):
        """Test that tts_service is defined"""
        assert hasattr(audio_processors, 'tts_service')



class TestRivaConfig:
    """Riva endpoint and function ID come from config with known-good defaults"""

    def test_defaults_when_config_missing(self):
        import importlib
        with patch('config.config.riva_grpc_uri', None, create=True), \
             patch('config.config.riva_tts_function_id', None, create=True):
            module = importlib.reload(audio_processors)
            assert module.RIVA_GRPC_URI == "grpc.nvcf.nvidia.com:443"
            assert module.RIVA_TTS_FUNCTION_ID == "877104f7-e885-42b9-8de8-f6e4c6303969"
        importlib.reload(audio_processors)

    def test_config_overrides(self):
        import importlib
        with patch('config.config.riva_grpc_uri', "test-host:443", create=True), \
             patch('config.config.riva_tts_function_id', "test-function-id", create=True):
            module = importlib.reload(audio_processors)
            assert module.RIVA_GRPC_URI == "test-host:443"
            assert module.RIVA_TTS_FUNCTION_ID == "test-function-id"
        importlib.reload(audio_processors)
