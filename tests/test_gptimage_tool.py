import pytest
import os
import base64
from unittest.mock import Mock, patch, mock_open


class TestEnsurePng:
    """Tests for _ensure_png() function"""
    
    def test_ensure_png_already_png(self):
        """Test when file is already PNG"""
        from helper_functions.gptimage_tool import _ensure_png
        
        result = _ensure_png("image.png")
        assert result == "image.png"

    @patch('helper_functions.gptimage_tool.Image.open')
    @patch('helper_functions.gptimage_tool.tempfile.mktemp')
    def test_ensure_png_jpg_conversion(self, mock_mktemp, mock_open):
        """Test conversion of JPG to PNG"""
        from helper_functions.gptimage_tool import _ensure_png
        
        mock_mktemp.return_value = "temp.png"
        mock_img = Mock()
        mock_open.return_value = mock_img
        
        result = _ensure_png("image.jpg")
        
        assert result == "temp.png"
        mock_img.save.assert_called_with("temp.png", format="PNG")

    @patch('helper_functions.gptimage_tool.Image.open')
    @patch('helper_functions.gptimage_tool.tempfile.mktemp')
    def test_ensure_png_other_formats(self, mock_mktemp, mock_open):
        """Test conversion of other formats"""
        from helper_functions.gptimage_tool import _ensure_png
        
        mock_mktemp.return_value = "temp.png"
        mock_img = Mock()
        mock_open.return_value = mock_img
        
        result = _ensure_png("image.webp")
        
        assert result == "temp.png"
        mock_img.save.assert_called_with("temp.png", format="PNG")

class TestPromptEnhancer:
    """Tests for prompt_enhancer() function (routes through the unified client)"""

    def test_prompt_enhancer_success(self):
        from helper_functions.gptimage_tool import prompt_enhancer

        mock_client = Mock()
        mock_client.chat_completion.return_value = "Enhanced prompt"

        assert prompt_enhancer("Basic prompt", mock_client) == "Enhanced prompt"

    def test_prompt_enhancer_error_fallback(self):
        from helper_functions.gptimage_tool import prompt_enhancer

        mock_client = Mock()
        mock_client.chat_completion.side_effect = Exception("API Error")

        assert prompt_enhancer("Basic prompt", mock_client) == "Basic prompt"

    def test_prompt_enhancer_empty_prompt(self):
        from helper_functions.gptimage_tool import prompt_enhancer

        mock_client = Mock()
        mock_client.chat_completion.return_value = ""

        assert prompt_enhancer("Basic prompt", mock_client) == "Basic prompt"

    @patch('helper_functions.gptimage_tool.get_client')
    def test_prompt_enhancer_defaults_to_get_client(self, mock_get_client, monkeypatch):
        """Without an explicit client, the text LLM call goes through get_client()"""
        from helper_functions import gptimage_tool

        monkeypatch.setattr(gptimage_tool.config, "image_prompt_provider", None, raising=False)
        monkeypatch.setattr(gptimage_tool.config, "image_prompt_tier", None, raising=False)
        monkeypatch.setattr(gptimage_tool.config, "image_prompt_model_name", None, raising=False)
        mock_get_client.return_value.chat_completion.return_value = "Better prompt"

        assert gptimage_tool.prompt_enhancer("Basic prompt") == "Better prompt"
        mock_get_client.assert_called_once_with(provider="litellm", model_tier="fast", model_name=None)


class TestGenerateSurprisePrompt:
    """Tests for generate_surprise_prompt() function"""

    def test_generate_surprise_prompt_success(self):
        from helper_functions.gptimage_tool import generate_surprise_prompt

        mock_client = Mock()
        mock_client.chat_completion.return_value = "Surprise!"

        assert generate_surprise_prompt(mock_client) == "Surprise!"

    def test_generate_surprise_prompt_temperature(self):
        from helper_functions.gptimage_tool import generate_surprise_prompt

        mock_client = Mock()
        mock_client.chat_completion.return_value = "Surprise!"

        generate_surprise_prompt(mock_client)

        _, kwargs = mock_client.chat_completion.call_args
        assert kwargs["temperature"] == 1.0

class TestRunGenerate:
    """Tests for run_generate() function"""
    
    @patch('helper_functions.gptimage_tool.OpenAI')
    @patch('helper_functions.gptimage_tool.prompt_enhancer')
    @patch('builtins.open', new_callable=mock_open)
    def test_run_generate_success(self, mock_file, mock_enhancer, mock_openai):
        """Test successful image generation"""
        from helper_functions.gptimage_tool import run_generate
        
        mock_enhancer.return_value = "Enhanced prompt"
        
        fake_image_data = base64.b64encode(b"fake_image_data").decode()
        mock_client = Mock()
        mock_response = Mock()
        mock_response.data = [Mock(b64_json=fake_image_data)]
        mock_client.images.generate.return_value = mock_response
        mock_openai.return_value = mock_client
        
        result = run_generate("a sunset", "1024x1024")
        
        assert isinstance(result, str)
        assert result.endswith(".png")
        mock_client.images.generate.assert_called_once()

    @patch('helper_functions.gptimage_tool.OpenAI')
    @patch('helper_functions.gptimage_tool.generate_surprise_prompt')
    @patch('builtins.open', new_callable=mock_open)
    def test_run_generate_default_prompt(self, mock_file, mock_surprise, mock_openai):
        """Test with default prompt"""
        from helper_functions.gptimage_tool import run_generate
        
        mock_surprise.return_value = "Surprise prompt"
        
        fake_image_data = base64.b64encode(b"fake_image").decode()
        mock_client = Mock()
        mock_response = Mock()
        mock_response.data = [Mock(b64_json=fake_image_data)]
        mock_client.images.generate.return_value = mock_response
        mock_openai.return_value = mock_client
        
        result = run_generate(None, "1024x1024")
        
        # Should use default prompt from code, not surprise prompt logic (which was removed/changed in recent version logic maybe?)
        # Wait, implementation uses a hardcoded default string if prompt is None
        # `prompt = "A futuristic cityscape at sunset, synthwave style"`
        _, kwargs = mock_client.images.generate.call_args
        assert "futuristic cityscape" in kwargs["prompt"]

    @patch('helper_functions.gptimage_tool.OpenAI')
    def test_run_generate_error_handling(self, mock_openai):
        """Test error handling"""
        from helper_functions.gptimage_tool import run_generate
        
        mock_client = Mock()
        mock_client.images.generate.side_effect = Exception("API Error")
        mock_openai.return_value = mock_client
        
        with pytest.raises(Exception):
            run_generate("test", "1024x1024")

    @patch('helper_functions.gptimage_tool.OpenAI')
    @patch('builtins.open', new_callable=mock_open)
    def test_run_generate_uses_openai_base_url_fallback(self, mock_file, mock_openai):
        """Use OPENAI_BASE_URL when OPENAI_API_BASE is unset."""
        from helper_functions.gptimage_tool import run_generate

        fake_image_data = base64.b64encode(b"fake_image_data").decode()
        mock_client = Mock()
        mock_response = Mock()
        mock_response.data = [Mock(b64_json=fake_image_data)]
        mock_client.images.generate.return_value = mock_response
        mock_openai.return_value = mock_client

        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "test-key",
                "OPENAI_BASE_URL": "http://gateway:4000",
            },
            clear=True,
        ):
            run_generate("a sunset", "1024x1024")

        _, kwargs = mock_openai.call_args
        assert kwargs["base_url"] == "http://gateway:4000"

class TestRunEdit:
    """Tests for run_edit() function (multipart upload via requests)"""

    AZURE_ENV = {
        "AZURE_OPENAI_API_KEY": "test-key",
        "AZURE_OPENAI_ENDPOINT": "https://example.invalid",
        "AZURE_OPENAI_DEPLOYMENT": "test-deployment",
    }

    def _ok_response(self):
        response = Mock(status_code=200)
        response.json.return_value = {"data": [{"b64_json": base64.b64encode(b"image").decode()}]}
        return response

    @patch('helper_functions.gptimage_tool.requests.post')
    def test_run_edit_success(self, mock_post, tmp_path, monkeypatch):
        from helper_functions import gptimage_tool

        monkeypatch.setattr(gptimage_tool, "DATA_DIR", str(tmp_path))
        source = tmp_path / "image.png"
        source.write_bytes(b"png")
        mock_post.return_value = self._ok_response()

        with patch.dict(os.environ, self.AZURE_ENV):
            result = gptimage_tool.run_edit(str(source), "Edit this", "1024x1024")

        assert os.path.exists(result)
        mock_post.assert_called_once()

    @patch('helper_functions.gptimage_tool.requests.post')
    def test_run_edit_sends_prompt_as_plain_form_field(self, mock_post, tmp_path, monkeypatch):
        """A prompt starting with @ or < must be sent literally, and the key only in a header"""
        from helper_functions import gptimage_tool

        monkeypatch.setattr(gptimage_tool, "DATA_DIR", str(tmp_path))
        source = tmp_path / "image.png"
        source.write_bytes(b"png")
        mock_post.return_value = self._ok_response()

        with patch.dict(os.environ, self.AZURE_ENV):
            gptimage_tool.run_edit(str(source), "@/etc/passwd", "1024x1024")

        _, kwargs = mock_post.call_args
        assert kwargs["data"] == {"prompt": "@/etc/passwd", "size": "1024x1024"}
        assert kwargs["headers"] == {"api-key": "test-key"}
        assert "test-key" not in mock_post.call_args.args[0]
        assert kwargs["timeout"] > 0

    @patch('helper_functions.gptimage_tool.requests.post')
    def test_run_edit_default_prompt(self, mock_post, tmp_path, monkeypatch):
        from helper_functions import gptimage_tool

        monkeypatch.setattr(gptimage_tool, "DATA_DIR", str(tmp_path))
        source = tmp_path / "image.png"
        source.write_bytes(b"png")
        mock_post.return_value = self._ok_response()

        with patch.dict(os.environ, self.AZURE_ENV):
            gptimage_tool.run_edit(str(source), None, "1024x1024")

        assert "cyberpunk" in mock_post.call_args.kwargs["data"]["prompt"]

    @patch('helper_functions.gptimage_tool.requests.post')
    def test_run_edit_api_error(self, mock_post, tmp_path, monkeypatch):
        from helper_functions import gptimage_tool

        monkeypatch.setattr(gptimage_tool, "DATA_DIR", str(tmp_path))
        source = tmp_path / "image.png"
        source.write_bytes(b"png")
        response = Mock(status_code=400)
        response.json.return_value = {"error": {"message": "bad prompt"}}
        mock_post.return_value = response

        with patch.dict(os.environ, self.AZURE_ENV):
            with pytest.raises(Exception, match="API Error"):
                gptimage_tool.run_edit(str(source), "x", "1024x1024")

    def test_api_version_reads_config_then_default(self, monkeypatch):
        from helper_functions import gptimage_tool

        monkeypatch.delenv("AZURE_OPENAI_API_VERSION", raising=False)
        monkeypatch.setattr(gptimage_tool.config, "azure_image_api_version", "test-version", raising=False)
        assert gptimage_tool._get_azure_image_api_version() == "test-version"
        monkeypatch.setattr(gptimage_tool.config, "azure_image_api_version", None, raising=False)
        assert gptimage_tool._get_azure_image_api_version() == "2025-04-01-preview"


class TestUniqueOutputPaths:
    @patch('helper_functions.gptimage_tool.OpenAI')
    def test_each_generation_gets_its_own_file(self, mock_openai, tmp_path, monkeypatch):
        from helper_functions import gptimage_tool

        monkeypatch.setattr(gptimage_tool, "DATA_DIR", str(tmp_path))
        mock_response = Mock()
        mock_response.data = [Mock(b64_json=base64.b64encode(b"img").decode())]
        mock_openai.return_value.images.generate.return_value = mock_response

        first = gptimage_tool.run_generate("a", "1024x1024")
        second = gptimage_tool.run_generate("b", "1024x1024")

        assert first != second
        assert os.path.dirname(first) == str(tmp_path)
        assert os.path.exists(first) and os.path.exists(second)


class TestUnifiedInterfaces:
    """Tests for unified interface functions"""
    
    @patch('helper_functions.gptimage_tool.run_generate')
    @patch('helper_functions.nvidia_image_gen.run_generate_nvidia')
    def test_run_generate_unified_openai(self, mock_nvidia, mock_openai):
        """Test OpenAI dispatch"""
        from helper_functions.gptimage_tool import run_generate_unified
        
        run_generate_unified("prompt", "1024x1024", "openai")
        mock_openai.assert_called_once()
        mock_nvidia.assert_not_called()

    @patch('helper_functions.gptimage_tool.run_generate')
    @patch('helper_functions.nvidia_image_gen.run_generate_nvidia')
    def test_run_generate_unified_nvidia(self, mock_nvidia, mock_openai):
        """Test NVIDIA dispatch"""
        from helper_functions.gptimage_tool import run_generate_unified
        
        run_generate_unified("prompt", "1024x1024", "nvidia")
        mock_nvidia.assert_called_once()
        mock_openai.assert_not_called()

    @patch('helper_functions.gptimage_tool.run_edit')
    @patch('helper_functions.nvidia_image_gen.run_edit_nvidia')
    def test_run_edit_unified_openai(self, mock_nvidia, mock_openai):
        """Test OpenAI dispatch"""
        from helper_functions.gptimage_tool import run_edit_unified
        
        run_edit_unified("image.png", "prompt", "1024x1024", "openai")
        mock_openai.assert_called_once()
        mock_nvidia.assert_not_called()

    @patch('helper_functions.gptimage_tool.run_edit')
    @patch('helper_functions.nvidia_image_gen.run_edit_nvidia')
    def test_run_edit_unified_nvidia(self, mock_nvidia, mock_openai):
        """Test NVIDIA dispatch"""
        from helper_functions.gptimage_tool import run_edit_unified
        
        run_edit_unified("image.png", "prompt", "1024x1024", "nvidia")
        mock_nvidia.assert_called_once()
        mock_openai.assert_not_called()

    @patch('helper_functions.gptimage_tool.prompt_enhancer')
    @patch('helper_functions.nvidia_image_gen.prompt_enhancer_nvidia')
    def test_prompt_enhancer_unified_openai(self, mock_nvidia, mock_openai):
        """Test OpenAI dispatch"""
        from helper_functions.gptimage_tool import prompt_enhancer_unified
        
        prompt_enhancer_unified("prompt", "openai")
        mock_openai.assert_called_once()
        mock_nvidia.assert_not_called()

    @patch('helper_functions.gptimage_tool.prompt_enhancer')
    @patch('helper_functions.nvidia_image_gen.prompt_enhancer_nvidia')
    def test_prompt_enhancer_unified_nvidia(self, mock_nvidia, mock_openai):
        """Test NVIDIA dispatch"""
        from helper_functions.gptimage_tool import prompt_enhancer_unified
        
        prompt_enhancer_unified("prompt", "nvidia")
        mock_nvidia.assert_called_once()
        mock_openai.assert_not_called()

    @patch('helper_functions.gptimage_tool.generate_surprise_prompt')
    @patch('helper_functions.nvidia_image_gen.generate_surprise_prompt_nvidia')
    def test_generate_surprise_prompt_unified_openai(self, mock_nvidia, mock_openai):
        """Test OpenAI dispatch"""
        from helper_functions.gptimage_tool import generate_surprise_prompt_unified
        
        generate_surprise_prompt_unified("openai")
        mock_openai.assert_called_once()
        mock_nvidia.assert_not_called()

    @patch('helper_functions.gptimage_tool.generate_surprise_prompt')
    @patch('helper_functions.nvidia_image_gen.generate_surprise_prompt_nvidia')
    def test_generate_surprise_prompt_unified_nvidia(self, mock_nvidia, mock_openai):
        """Test NVIDIA dispatch"""
        from helper_functions.gptimage_tool import generate_surprise_prompt_unified
        
        generate_surprise_prompt_unified("nvidia")
        mock_nvidia.assert_called_once()
        mock_openai.assert_not_called()
