"""
Unit tests for helper_functions/analyzers.py
Tests for content analysis functions for files, videos, articles, and media
"""
import importlib
import os
import pytest
from unittest.mock import Mock, patch

# Temporarily patch get_client only during module import to prevent the
# module-level get_client() call from failing when config has empty provider
# values.  The mock is removed once the import completes.
with patch('helper_functions.llm_client.get_client', return_value=Mock()):
    analyzers = importlib.import_module('helper_functions.analyzers')


class TestClearAllFiles:
    """Tests for clearallfiles() function"""
    
    def test_clearallfiles_empty_folder(self, temp_upload_folder, temp_vector_folder,
                                       temp_summary_folder, monkeypatch):
        """Test clearing an empty folder"""
        monkeypatch.setattr(analyzers, 'UPLOAD_FOLDER', temp_upload_folder)
        monkeypatch.setattr(analyzers, 'VECTOR_FOLDER', temp_vector_folder)
        monkeypatch.setattr(analyzers, 'SUMMARY_FOLDER', temp_summary_folder)
        analyzers.clearallfiles()
        assert len(os.listdir(temp_upload_folder)) == 0

    def test_clearallfiles_with_files(self, temp_upload_folder, temp_vector_folder,
                                      temp_summary_folder, monkeypatch):
        """Test clearing a folder with files"""
        monkeypatch.setattr(analyzers, 'UPLOAD_FOLDER', temp_upload_folder)
        monkeypatch.setattr(analyzers, 'VECTOR_FOLDER', temp_vector_folder)
        monkeypatch.setattr(analyzers, 'SUMMARY_FOLDER', temp_summary_folder)
        # Create test files
        for i in range(3):
            with open(os.path.join(temp_upload_folder, f"test{i}.txt"), "w") as f:
                f.write("test content")

        assert len(os.listdir(temp_upload_folder)) == 3
        analyzers.clearallfiles()
        assert len(os.listdir(temp_upload_folder)) == 0

    def test_clearallfiles_keeps_other_features_uploads(self, temp_upload_folder, temp_vector_folder,
                                                       temp_summary_folder, monkeypatch):
        """Subdirectories of UPLOAD_FOLDER (e.g. Image Studio uploads) must survive a reset"""
        monkeypatch.setattr(analyzers, 'UPLOAD_FOLDER', temp_upload_folder)
        monkeypatch.setattr(analyzers, 'VECTOR_FOLDER', temp_vector_folder)
        monkeypatch.setattr(analyzers, 'SUMMARY_FOLDER', temp_summary_folder)
        uploads = os.path.join(temp_upload_folder, "uploads")
        os.makedirs(uploads)
        image_upload = os.path.join(uploads, "photo.png")
        with open(image_upload, "w") as f:
            f.write("image bytes")
        with open(os.path.join(temp_upload_folder, "article.txt"), "w") as f:
            f.write("analyzer upload")
        nested_vector = os.path.join(temp_vector_folder, "nested")
        os.makedirs(nested_vector)
        with open(os.path.join(nested_vector, "vector_store.json"), "w") as f:
            f.write("{}")

        analyzers.clearallfiles()

        assert os.path.exists(image_upload)
        assert not os.path.exists(os.path.join(temp_upload_folder, "article.txt"))
        assert not os.path.exists(os.path.join(nested_vector, "vector_store.json"))


class TestFileFormatValidityCheck:
    """Tests for fileformatvaliditycheck() function"""
    
    def test_valid_single_file(self):
        """Test with a single valid file"""
        file = Mock()
        file.name = "test.pdf"
        assert analyzers.fileformatvaliditycheck([file]) is True
    
    def test_valid_multiple_files(self):
        """Documents and transcribable audio are accepted"""
        files = []
        for ext in ["pdf", "txt", "docx", "md", "mp3", "m4a", "wav"]:
            file = Mock()
            file.name = f"test.{ext}"
            files.append(file)
        assert analyzers.fileformatvaliditycheck(files) is True

    def test_images_are_rejected(self):
        """Images cannot be indexed as text, so they are rejected up front"""
        for ext in ["png", "jpg", "jpeg"]:
            file = Mock()
            file.name = f"photo.{ext}"
            assert analyzers.fileformatvaliditycheck([file]) is False
    
    def test_invalid_file_format(self):
        """Test with an invalid file format"""
        file = Mock()
        file.name = "test.exe"
        assert analyzers.fileformatvaliditycheck([file]) is False
    
    def test_mixed_valid_invalid_files(self):
        """Test with mixed valid and invalid files"""
        files = []
        file1 = Mock()
        file1.name = "test.pdf"
        file2 = Mock()
        file2.name = "test.exe"
        files.extend([file1, file2])
        assert analyzers.fileformatvaliditycheck(files) is False
    
    def test_empty_file_list(self):
        """Test with empty file list"""
        assert analyzers.fileformatvaliditycheck([]) is True
    
    def test_case_insensitive_extension(self):
        """Test that file extension check is case insensitive"""
        file = Mock()
        file.name = "test.PDF"
        assert analyzers.fileformatvaliditycheck([file]) is True


class TestBuildIndex:
    """Tests for build_index() function"""

    @patch('helper_functions.analyzers.SimpleVectorStore')
    @patch('helper_functions.analyzers.chunk_text')
    @patch('helper_functions.analyzers.read_documents_from_directory')
    def test_build_index_with_documents(self, mock_read_docs, mock_chunk_text,
                                       mock_vector_store, temp_upload_folder,
                                       temp_vector_folder, temp_summary_folder, monkeypatch):
        """Test building index with documents"""
        monkeypatch.setattr(analyzers, 'UPLOAD_FOLDER', temp_upload_folder)
        monkeypatch.setattr(analyzers, 'VECTOR_FOLDER', temp_vector_folder)
        monkeypatch.setattr(analyzers, 'SUMMARY_FOLDER', temp_summary_folder)
        mock_client = Mock()
        monkeypatch.setattr(analyzers, '_get_default_client', lambda: mock_client)

        # Mock document loading - return Document-like objects with text and metadata
        mock_doc1 = Mock()
        mock_doc1.text = "Document one content"
        mock_doc1.metadata = {"source": "file1.txt"}
        mock_doc2 = Mock()
        mock_doc2.text = "Document two content"
        mock_doc2.metadata = {"source": "file2.txt"}
        mock_read_docs.return_value = [mock_doc1, mock_doc2]

        # Mock chunk_text to return simple chunks
        mock_chunk_text.return_value = ["chunk1", "chunk2"]

        # Mock vector store creation
        mock_store = Mock()
        mock_vector_store.from_documents.return_value = mock_store

        analyzers.build_index()

        # Verify read_documents_from_directory was called with UPLOAD_FOLDER
        mock_read_docs.assert_called_once_with(temp_upload_folder)

        # Verify chunk_text was called for each document
        assert mock_chunk_text.call_count == 2

        # Verify SimpleVectorStore.from_documents was called
        mock_vector_store.from_documents.assert_called_once()

        # Verify full_text.txt was written to SUMMARY_FOLDER
        full_text_path = os.path.join(temp_summary_folder, "full_text.txt")
        assert os.path.exists(full_text_path)
        with open(full_text_path, "r") as f:
            content = f.read()
        assert "Document one content" in content
        assert "Document two content" in content

    @patch('helper_functions.analyzers.SimpleVectorStore')
    @patch('helper_functions.analyzers.read_documents_from_directory')
    def test_build_index_with_empty_folder(self, mock_read_docs, mock_vector_store,
                                           temp_upload_folder, temp_vector_folder,
                                           temp_summary_folder, monkeypatch):
        """Test building index with empty folder"""
        monkeypatch.setattr(analyzers, 'UPLOAD_FOLDER', temp_upload_folder)
        monkeypatch.setattr(analyzers, 'VECTOR_FOLDER', temp_vector_folder)
        monkeypatch.setattr(analyzers, 'SUMMARY_FOLDER', temp_summary_folder)
        mock_client = Mock()
        monkeypatch.setattr(analyzers, '_get_default_client', lambda: mock_client)
        mock_read_docs.return_value = []
        mock_vector_store.from_documents.return_value = Mock()

        # Should not raise exception
        try:
            analyzers.build_index()
        except Exception as e:
            pytest.fail(f"build_index raised exception: {e}")


class TestSummaryGenerator:
    """Tests for summary_generator() function"""
    
    @patch('helper_functions.analyzers.ask_fromfullcontext')
    def test_summary_generator_success(self, mock_ask):
        """Test successful summary generation"""
        mock_ask.return_value = "This is a generated summary."
        result = analyzers.summary_generator()
        assert result == "This is a generated summary."
        mock_ask.assert_called_once()
    
    @patch('helper_functions.analyzers.ask_fromfullcontext')
    def test_summary_generator_exception(self, mock_ask):
        """Test summary generation with exception"""
        mock_ask.side_effect = Exception("Test error")
        result = analyzers.summary_generator()
        assert result == "Summary not available"


class TestExampleGenerator:
    """Tests for example_generator() function"""
    
    @patch('helper_functions.analyzers.ask_fromfullcontext')
    def test_example_generator_success(self, mock_ask):
        """Test successful example generation"""
        mock_ask.return_value = '["Question 1?", "Question 2?", "Question 3?"]'
        result = analyzers.example_generator()
        assert isinstance(result, list)
        assert len(result) == 3
    
    @patch('helper_functions.analyzers.ask_fromfullcontext')
    def test_example_generator_with_code_block(self, mock_ask):
        """Test example generation with code block wrapper"""
        mock_ask.return_value = '```python\n["Q1?", "Q2?"]\n```'
        result = analyzers.example_generator()
        assert isinstance(result, list)
        assert len(result) == 2
    
    @patch('helper_functions.analyzers.ask_fromfullcontext')
    def test_example_generator_malformed_response(self, mock_ask):
        """Test example generation with malformed response"""
        mock_ask.return_value = "Not a valid list"
        result = analyzers.example_generator()
        # Should return default examples
        assert isinstance(result, list)
        assert len(result) > 0
    
    @patch('helper_functions.analyzers.ask_fromfullcontext')
    def test_example_generator_exception(self, mock_ask):
        """Test example generation with exception"""
        mock_ask.side_effect = Exception("Test error")
        result = analyzers.example_generator()
        # Should return default examples
        assert isinstance(result, list)


class TestAskFromFullContext:
    """Tests for ask_fromfullcontext() function"""

    def test_ask_fromfullcontext_valid_question(self, temp_summary_folder, monkeypatch):
        """Test asking a valid question"""
        monkeypatch.setattr(analyzers, 'SUMMARY_FOLDER', temp_summary_folder)

        # Create full_text.txt in the summary folder
        full_text_path = os.path.join(temp_summary_folder, "full_text.txt")
        with open(full_text_path, "w") as f:
            f.write("This is the document context for testing.")

        # Mock the _get_default_client() to return our mock client
        mock_client = Mock()
        mock_client.chat_completion.return_value = "This is the answer"
        monkeypatch.setattr(analyzers, '_get_default_client', lambda: mock_client)

        # Use a template string with {context_str} and {query_str} placeholders
        template = "Context: {context_str}\nQuestion: {query_str}"

        result = analyzers.ask_fromfullcontext("Test question", template)
        assert result == "This is the answer"

        # Verify chat_completion was called with the formatted prompt
        mock_client.chat_completion.assert_called_once()
        call_args = mock_client.chat_completion.call_args
        _, kwargs = call_args
        messages = kwargs.get('messages') or call_args[0][0]
        prompt_content = messages[0]['content']
        assert "This is the document context for testing." in prompt_content
        assert "Test question" in prompt_content

    def test_ask_fromfullcontext_no_index(self, temp_summary_folder, monkeypatch):
        """Test asking when no documents have been indexed (no full_text.txt)"""
        monkeypatch.setattr(analyzers, 'SUMMARY_FOLDER', temp_summary_folder)

        # Don't create full_text.txt - simulate no indexed documents
        result = analyzers.ask_fromfullcontext("Test question", "Template {context_str} {query_str}")
        assert result == "No documents indexed yet."

    def test_ask_fromfullcontext_empty_response(self, temp_summary_folder, monkeypatch):
        """Test when LLM returns empty response"""
        monkeypatch.setattr(analyzers, 'SUMMARY_FOLDER', temp_summary_folder)

        # Create full_text.txt
        full_text_path = os.path.join(temp_summary_folder, "full_text.txt")
        with open(full_text_path, "w") as f:
            f.write("Some document text.")

        # Mock the _get_default_client() to return mock with empty response
        mock_client = Mock()
        mock_client.chat_completion.return_value = ""
        monkeypatch.setattr(analyzers, '_get_default_client', lambda: mock_client)

        template = "Context: {context_str}\nQuestion: {query_str}"
        result = analyzers.ask_fromfullcontext("Test question", template)
        assert result == ""


class TestExtractVideoId:
    """Tests for extract_video_id() function"""
    
    def test_extract_video_id_standard_url(self):
        """Test extracting video ID from standard YouTube URL"""
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        result = analyzers.extract_video_id(url)
        assert result == "dQw4w9WgXcQ"
    
    def test_extract_video_id_short_url(self):
        """Test extracting video ID from youtu.be URL"""
        url = "https://youtu.be/dQw4w9WgXcQ"
        result = analyzers.extract_video_id(url)
        assert result == "dQw4w9WgXcQ"
    
    def test_extract_video_id_with_parameters(self):
        """Test extracting video ID with additional parameters"""
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=10s"
        result = analyzers.extract_video_id(url)
        assert result == "dQw4w9WgXcQ"
    
    def test_extract_video_id_invalid_url(self):
        """Test with invalid URL format"""
        url = "https://www.example.com/video"
        result = analyzers.extract_video_id(url)
        assert result == url  # Returns original URL if no match


class TestGetVideoTitle:
    """Tests for get_video_title() function"""
    
    @patch('helper_functions.analyzers.yt_dlp.YoutubeDL')
    def test_get_video_title_success(self, mock_ydl_class):
        """Test getting video title successfully"""
        mock_ydl = Mock()
        mock_ydl.extract_info.return_value = {'title': "Test Video Title"}
        mock_ydl_class.return_value.__enter__.return_value = mock_ydl
        
        result = analyzers.get_video_title("https://youtube.com/watch?v=test", "test")
        assert result == "Test Video Title"
    
    @patch('helper_functions.analyzers.yt_dlp.YoutubeDL')
    def test_get_video_title_error(self, mock_ydl_class):
        """Test getting video title with error"""
        mock_ydl_class.return_value.__enter__.side_effect = Exception("Video unavailable")
        
        result = analyzers.get_video_title("https://youtube.com/watch?v=test", "test_id")
        assert result == "test_id"


class TestTranscriptExtractor:
    """Tests for transcript_extractor() function"""
    
    @patch('helper_functions.analyzers.YouTubeTranscriptApi')
    def test_transcript_extractor_success(self, mock_api_class, temp_upload_folder, monkeypatch):
        """Test successful transcript extraction"""
        monkeypatch.setattr(analyzers, 'UPLOAD_FOLDER', temp_upload_folder)
        
        mock_api = Mock()
        mock_snippet = Mock()
        mock_snippet.text = "Hello World"
        mock_transcript_obj = Mock()
        mock_transcript_obj.snippets = [mock_snippet]
        mock_api.fetch.return_value = mock_transcript_obj
        mock_api_class.return_value = mock_api
        
        result = analyzers.transcript_extractor("test_video_id")
        assert result is True
        
        # Check if file was created
        transcript_file = os.path.join(temp_upload_folder, "transcript.txt")
        assert os.path.exists(transcript_file)
    
    @patch('helper_functions.analyzers.YouTubeTranscriptApi')
    def test_transcript_extractor_no_transcript(self, mock_api_class):
        """Test when transcript is not available"""
        mock_api = Mock()
        mock_api.fetch.side_effect = Exception("No transcript available")
        mock_api_class.return_value = mock_api
        
        result = analyzers.transcript_extractor("test_video_id")
        assert result is False


class TestVideoDownloader:
    """Tests for video_downloader() function"""
    
    @patch('helper_functions.analyzers.yt_dlp.YoutubeDL')
    def test_video_downloader_success(self, mock_ydl_class, temp_upload_folder, monkeypatch):
        """Test successful video download"""
        monkeypatch.setattr(analyzers, 'UPLOAD_FOLDER', temp_upload_folder)
        
        mock_ydl = Mock()
        mock_ydl_class.return_value.__enter__.return_value = mock_ydl
        
        analyzers.video_downloader("https://youtube.com/watch?v=test")
        mock_ydl.download.assert_called_once()
    
    @patch('helper_functions.analyzers.yt_dlp.YoutubeDL')
    def test_video_downloader_error(self, mock_ydl_class):
        """Test video download with error"""
        mock_ydl_class.return_value.__enter__.side_effect = Exception("Video unavailable")
        
        with pytest.raises(Exception):
             analyzers.video_downloader("https://youtube.com/watch?v=test")


class TestProcessVideo:
    """Tests for process_video() function"""
    
    @patch('helper_functions.analyzers.get_video_title', return_value="Video")
    @patch('helper_functions.analyzers.transcript_extractor')
    @patch('helper_functions.analyzers.extract_video_id')
    @patch('helper_functions.analyzers.build_index')
    @patch('helper_functions.analyzers.summary_generator')
    @patch('helper_functions.analyzers.example_generator')
    def test_process_video_with_transcript(self, mock_example, mock_summary, mock_build,
                                          mock_extract_id, mock_transcript, mock_title):
        """Test processing video with available transcript"""
        mock_extract_id.return_value = "video_id"
        mock_transcript.return_value = True
        mock_summary.return_value = "Summary"
        mock_example.return_value = ["Q1?", "Q2?"]
        
        result = analyzers.process_video("https://youtube.com/watch?v=test", False)
        
        assert result[0] == "Youtube transcript downloaded and Index built successfully!"
        assert result[1] == "Summary"
        assert result[2] == ["Q1?", "Q2?"]
    
    @patch('helper_functions.analyzers.get_video_title', return_value="Video")
    @patch('helper_functions.analyzers.transcript_extractor')
    @patch('helper_functions.analyzers.video_downloader')
    @patch('helper_functions.analyzers.transcribe_media_file')
    @patch('helper_functions.analyzers.extract_video_id')
    @patch('helper_functions.analyzers.build_index')
    @patch('helper_functions.analyzers.summary_generator')
    @patch('helper_functions.analyzers.example_generator')
    def test_process_video_without_transcript_transcribes_audio(
        self, mock_example, mock_summary, mock_build, mock_extract_id,
        mock_transcribe, mock_download, mock_transcript, mock_title
    ):
        """Without a transcript the downloaded video is transcribed before indexing"""
        mock_extract_id.return_value = "video_id"
        mock_transcript.return_value = False
        mock_summary.return_value = "Summary"
        mock_example.return_value = ["Q1?", "Q2?"]

        manager = Mock()
        manager.attach_mock(mock_transcribe, "transcribe")
        manager.attach_mock(mock_build, "build")

        result = analyzers.process_video("https://youtube.com/watch?v=test", False)

        mock_download.assert_called_once()
        mock_transcribe.assert_called_once_with("video.mp4", "video_transcript.txt")
        assert [c[0] for c in manager.mock_calls] == ["transcribe", "build"]
        assert "transcribed" in result[0]

    @patch('helper_functions.analyzers.get_video_title', return_value="Video")
    @patch('helper_functions.analyzers.transcript_extractor', return_value=False)
    @patch('helper_functions.analyzers.video_downloader')
    @patch('helper_functions.analyzers.transcribe_media_file', side_effect=ImportError("openai-whisper is not installed"))
    @patch('helper_functions.analyzers.build_index')
    def test_process_video_transcription_failure_skips_index(
        self, mock_build, mock_transcribe, mock_download, mock_transcript, mock_title
    ):
        """A failed transcription must not index the raw video file"""
        result = analyzers.process_video("https://youtube.com/watch?v=test", False)

        mock_build.assert_not_called()
        assert "Failed to download or transcribe video" in result[0]
        assert result[1] is None

    @patch('helper_functions.analyzers.get_video_title', return_value="Video")
    @patch('helper_functions.analyzers.transcript_extractor', return_value=True)
    @patch('helper_functions.analyzers.build_index')
    @patch('helper_functions.analyzers.summary_generator', return_value="Summary")
    @patch('helper_functions.analyzers.example_generator', return_value=[])
    def test_process_video_passes_selected_model(self, mock_example, mock_summary, mock_build,
                                                 mock_transcript, mock_title):
        """The model picked in the UI drives summary and example generation"""
        analyzers.process_video("https://youtube.com/watch?v=test", False, "LITELLM:test-model")

        mock_summary.assert_called_once_with("LITELLM:test-model")
        mock_example.assert_called_once_with("LITELLM:test-model")


class TestAnalyzeYTVideo:
    """Tests for analyze_ytvideo() function"""
    
    @patch('helper_functions.analyzers.process_video')
    @patch('helper_functions.analyzers.get_video_title')
    @patch('helper_functions.analyzers.extract_video_id')
    @patch('helper_functions.analyzers.clearallfiles')
    def test_analyze_ytvideo_valid_url(self, mock_clear, mock_extract, mock_title, mock_process):
        """Test analyzing a valid YouTube URL"""
        mock_extract.return_value = "video_id"
        mock_title.return_value = "Test Video"
        mock_process.return_value = ("Success", "Summary", ["Q1?"], "Test Video")
        
        result = analyzers.analyze_ytvideo("https://youtube.com/watch?v=test", False)
        
        assert result["message"] == "Success"
        assert result["summary"] == "Summary"
        assert result["video_title"] == "Test Video"
        mock_clear.assert_called_once()
    
    def test_analyze_ytvideo_invalid_url(self):
        """Test analyzing an invalid URL"""
        result = analyzers.analyze_ytvideo("", False)
        assert "Please enter a valid Youtube URL" in result["message"]
    
    def test_analyze_ytvideo_non_youtube_url(self):
        """Test analyzing a non-YouTube URL"""
        result = analyzers.analyze_ytvideo("https://example.com", False)
        assert "Please enter a valid Youtube URL" in result["message"]


class TestSaveToDisk:
    """Tests for savetodisk() function"""
    
    def test_savetodisk_single_file(self, temp_upload_folder, monkeypatch):
        """Test saving a single file to disk"""
        monkeypatch.setattr(analyzers, 'UPLOAD_FOLDER', temp_upload_folder)
        
        # Create a mock file
        mock_file = Mock()
        test_file_path = os.path.join(temp_upload_folder, "source.txt")
        with open(test_file_path, "w") as f:
            f.write("test content")
        mock_file.name = test_file_path
        
        result = analyzers.savetodisk([mock_file])
        assert len(result) == 1
        assert "source.txt" in result[0]
    
    def test_savetodisk_multiple_files(self, temp_upload_folder, monkeypatch):
        """Test saving multiple files to disk"""
        monkeypatch.setattr(analyzers, 'UPLOAD_FOLDER', temp_upload_folder)
        
        files = []
        for i in range(3):
            mock_file = Mock()
            test_file_path = os.path.join(temp_upload_folder, f"source{i}.txt")
            with open(test_file_path, "w") as f:
                f.write(f"test content {i}")
            mock_file.name = test_file_path
            files.append(mock_file)
        
        result = analyzers.savetodisk(files)
        assert len(result) == 3


class TestProcessFiles:
    """Tests for process_files() function"""
    
    @patch('helper_functions.analyzers.fileformatvaliditycheck')
    @patch('helper_functions.analyzers.savetodisk')
    @patch('helper_functions.analyzers.build_index')
    @patch('helper_functions.analyzers.summary_generator')
    @patch('helper_functions.analyzers.example_generator')
    def test_process_files_valid(self, mock_example, mock_summary, mock_build, 
                                 mock_save, mock_check):
        """Test processing valid files"""
        mock_check.return_value = True
        mock_save.return_value = ["file1.pdf"]
        mock_summary.return_value = "Summary"
        mock_example.return_value = ["Q1?", "Q2?"]
        
        files = [Mock()]
        result = analyzers.process_files(files, False)
        
        # Should return success message
        assert "Files uploaded and Index built successfully!" in result[0]
        assert result[1] == "Summary"
        assert result[2] == ["Q1?", "Q2?"]
    
    @patch('helper_functions.analyzers.fileformatvaliditycheck')
    def test_process_files_invalid(self, mock_check):
        """Test processing invalid files"""
        mock_check.return_value = False
        
        files = [Mock()]
        result = analyzers.process_files(files, False)
        
        assert "Please upload documents" in result[0]


class TestAnalyzeFile:
    """Tests for analyze_file() function"""
    
    @patch('helper_functions.analyzers.process_files')
    @patch('helper_functions.analyzers.clearallfiles')
    def test_analyze_file_with_files(self, mock_clear, mock_process):
        """Test analyzing files"""
        mock_process.return_value = ("Success", "Summary", ["Q1?"], "Files")
        
        files = [Mock()]
        result = analyzers.analyze_file(files, False)
        
        assert result["message"] == "Success"
        assert result["summary"] == "Summary"
        mock_clear.assert_called_once()
    
    def test_analyze_file_without_files(self):
        """Test analyzing without files"""
        result = analyzers.analyze_file([], False)
        assert "Please upload a file" in result["message"]


class TestFetchArticle:
    """fetch_article() must go through the SSRF-safe link ingestion downloader."""

    @patch('helper_functions.link_ingestion.scrape_public_article')
    def test_fetch_article_uses_validated_downloader(self, mock_scrape):
        scraped = Mock(content="word " * 100, word_count=100, title="T")
        mock_scrape.return_value = scraped
        assert analyzers.fetch_article("https://example.com/a") is scraped
        mock_scrape.assert_called_once_with("https://example.com/a")

    @patch('helper_functions.link_ingestion.scrape_public_article')
    def test_fetch_article_rejects_private_redirects(self, mock_scrape):
        from helper_functions.link_ingestion import LinkIngestionError
        mock_scrape.side_effect = LinkIngestionError("Private or local-network links are not supported.")
        assert analyzers.fetch_article("https://example.com/redirects-to-10.0.0.1") is None

    @patch('helper_functions.link_ingestion.scrape_public_article')
    def test_fetch_article_handles_unexpected_errors(self, mock_scrape):
        mock_scrape.side_effect = RuntimeError("boom")
        assert analyzers.fetch_article("https://example.com/a") is None


class TestSaveArticleText:
    """Tests for save_article_text() function"""
    
    def test_save_article_text(self, temp_upload_folder, monkeypatch):
        """Test saving article text"""
        monkeypatch.setattr(analyzers, 'UPLOAD_FOLDER', temp_upload_folder)
        
        text = "This is article text with unicode: café ñ"
        analyzers.save_article_text(text)
        
        article_file = os.path.join(temp_upload_folder, "article.txt")
        assert os.path.exists(article_file)
        
        with open(article_file, "r", encoding="utf-8") as f:
            content = f.read()
            assert text in content


class TestProcessArticle:
    """Tests for process_article() function"""

    @patch('helper_functions.analyzers.fetch_article')
    @patch('helper_functions.analyzers.save_article_text')
    @patch('helper_functions.analyzers.build_index')
    @patch('helper_functions.analyzers.summary_generator')
    @patch('helper_functions.analyzers.example_generator')
    def test_process_article_success(self, mock_example, mock_summary, mock_build,
                                     mock_save, mock_fetch):
        mock_fetch.return_value = Mock(title="Test Article", content="word " * 100, word_count=100)
        mock_summary.return_value = "Summary"
        mock_example.return_value = ["Q1?", "Q2?"]

        result = analyzers.process_article("https://example.com/article", False)

        assert "Article downloaded" in result[0]
        assert result[1] == "Summary"
        assert result[3] == "Test Article"
        mock_save.assert_called_once_with("word " * 100)

    @patch('helper_functions.analyzers.fetch_article')
    @patch('helper_functions.analyzers.build_index')
    def test_process_article_too_short(self, mock_build, mock_fetch):
        mock_fetch.return_value = Mock(title="T", content="Short", word_count=1)
        result = analyzers.process_article("https://example.com/article", False)
        assert "Failed to download" in result[0]
        mock_build.assert_not_called()

    @patch('helper_functions.analyzers.fetch_article')
    def test_process_article_failed(self, mock_fetch):
        mock_fetch.return_value = None
        result = analyzers.process_article("https://example.com/article", False)
        assert "Failed to download" in result[0]


class TestAnalyzeArticle:
    """Tests for analyze_article() function"""
    
    @patch('helper_functions.analyzers.process_article')
    @patch('helper_functions.analyzers.clearallfiles')
    def test_analyze_article_valid_url(self, mock_clear, mock_process):
        """Test analyzing a valid article URL"""
        mock_process.return_value = ("Success", "Summary", ["Q1?"], "Article Title")
        
        result = analyzers.analyze_article("https://example.com/article", False)
        
        assert result["message"] == "Success"
        assert result["article_title"] == "Article Title"
        mock_clear.assert_called_once()
    
    def test_analyze_article_empty_url(self):
        """Test analyzing with empty URL"""
        result = analyzers.analyze_article("", False)
        assert "Please enter a valid URL" in result["message"]


class TestExtractMediaUrlFromOvercast:
    """Tests for extract_media_url_from_overcast() function"""
    
    @patch('helper_functions.analyzers.requests.get')
    def test_extract_media_url_success(self, mock_get):
        """Test successful media URL extraction"""
        mock_response = Mock()
        mock_response.content = b'<html><audio src="https://example.com/audio.mp3"></audio></html>'
        mock_get.return_value = mock_response
        
        result = analyzers.extract_media_url_from_overcast("https://overcast.fm/+test")
        assert result == "https://example.com/audio.mp3"
    
    @patch('helper_functions.analyzers.requests.get')
    def test_extract_media_url_no_audio(self, mock_get):
        """Test with no audio tag"""
        mock_response = Mock()
        mock_response.content = b'<html><body>No audio here</body></html>'
        mock_get.return_value = mock_response
        
        # Should raise error or return None? Implementation raises AttributeError if not found
        # let's expect exception
        with pytest.raises(Exception):
            analyzers.extract_media_url_from_overcast("https://overcast.fm/+test")


class TestDownloadMediaFile:
    """Tests for download_media_file() function"""
    
    @patch('helper_functions.analyzers.wget.download')
    def test_download_media_file_success(self, mock_wget, temp_upload_folder, monkeypatch):
        """Test successful media file download"""
        monkeypatch.setattr(analyzers, 'UPLOAD_FOLDER', temp_upload_folder)
        mock_wget.return_value = os.path.join(temp_upload_folder, "audio.mp3")
        
        result = analyzers.download_media_file("https://example.com/audio.mp3")
        assert "audio.mp3" in result


class TestRenameAndExtractAudio:
    """Tests for rename_and_extract_audio() function"""
    
    @patch('helper_functions.analyzers.ffmpeg_extract_audio')
    def test_rename_and_extract_audio_file(self, mock_ffmpeg, temp_upload_folder, monkeypatch):
        """Test renaming and extracting audio from audio file"""
        monkeypatch.setattr(analyzers, 'UPLOAD_FOLDER', temp_upload_folder)
        
        # Create a test audio file
        test_file = os.path.join(temp_upload_folder, "test.m4a")
        with open(test_file, "w") as f:
            f.write("fake audio data")
        
        analyzers.rename_and_extract_audio("test.m4a")
        
        # Check if renamed to audio.mp3 (function renames to audio.mp3, not m4a)
        assert os.path.exists(os.path.join(temp_upload_folder, "audio.mp3"))
    
    @patch('helper_functions.analyzers.ffmpeg_extract_audio')
    def test_rename_and_extract_video_file(self, mock_ffmpeg, temp_upload_folder, monkeypatch):
        """Test extracting audio from video file"""
        monkeypatch.setattr(analyzers, 'UPLOAD_FOLDER', temp_upload_folder)
        
        # Create a test video file
        test_file = os.path.join(temp_upload_folder, "test.mp4")
        with open(test_file, "w") as f:
            f.write("fake video data")
        
        analyzers.rename_and_extract_audio("test.mp4")
        
        mock_ffmpeg.assert_called_once()


class TestTranscribeAudioWithWhisper:
    """Tests for transcribe_audio_with_whisper() function"""
    
    @patch('helper_functions.analyzers.whisper.load_model')
    def test_transcribe_audio_with_whisper(self, mock_load_model, temp_upload_folder, monkeypatch):
        """Test transcribe_audio_with_whisper with mocked whisper model"""
        monkeypatch.setattr(analyzers, 'UPLOAD_FOLDER', temp_upload_folder)
        monkeypatch.setattr(analyzers.config, "whisper_model_name", "base", raising=False)
        
        # Create dummy audio file
        audio_path = os.path.join(temp_upload_folder, "audio.mp3")
        with open(audio_path, "w") as f:
            f.write("dummy audio content")

        # Mock whisper model and transcribe method
        mock_model = Mock()
        mock_model.transcribe.return_value = {"text": "This is a test transcription"}
        mock_load_model.return_value = mock_model

        result = analyzers.transcribe_audio_with_whisper()

        # Assertions
        mock_load_model.assert_called_once_with("base")
        mock_model.transcribe.assert_called_once_with(audio_path)
        assert result == {"text": "This is a test transcription"}


class TestSaveTranscript:
    """Tests for save_transcript() function"""
    
    def test_save_transcript(self, temp_upload_folder, monkeypatch):
        """Test saving transcript"""
        monkeypatch.setattr(analyzers, 'UPLOAD_FOLDER', temp_upload_folder)
        
        text = "This is a transcript with unicode: café"
        analyzers.save_transcript(text)
        
        transcript_file = os.path.join(temp_upload_folder, "media_transcript.txt")
        assert os.path.exists(transcript_file)


class TestProcessMedia:
    """Tests for process_media() function"""
    
    @patch('helper_functions.analyzers.extract_media_url_from_overcast')
    @patch('helper_functions.analyzers.download_media_file')
    @patch('helper_functions.analyzers.rename_and_extract_audio')
    @patch('helper_functions.analyzers.transcribe_audio_with_whisper')
    @patch('helper_functions.analyzers.save_transcript')
    @patch('helper_functions.analyzers.build_index')
    @patch('helper_functions.analyzers.summary_generator')
    @patch('helper_functions.analyzers.example_generator')
    def test_process_media_direct_url(self, mock_example, mock_summary, mock_build,
                                     mock_save_transcript, mock_transcribe, 
                                     mock_rename, mock_download, mock_extract, temp_upload_folder, monkeypatch):
        """Test processing media from direct URL"""
        monkeypatch.setattr(analyzers, 'UPLOAD_FOLDER', temp_upload_folder)
        
        mock_extract.return_value = None  # Not an overcast URL
        mock_download.return_value = "audio.mp3"
        mock_transcribe.return_value = {"text": "Transcription"}
        mock_summary.return_value = "Summary"
        mock_example.return_value = ["Q1?"]
        
        # Must mock os.remove because process_media removes the file
        with patch('os.remove'):
            result = analyzers.process_media("https://example.com/audio.mp3", False)
        
        assert "Media downloaded" in result[0]
    
    @patch('helper_functions.analyzers.extract_media_url_from_overcast')
    @patch('helper_functions.analyzers.download_media_file')
    def test_process_media_download_failed(self, mock_download, mock_extract):
        """Test processing media with download failure"""
        mock_extract.return_value = None
        mock_download.side_effect = Exception("Download failed")
        
        result = analyzers.process_media("https://example.com/audio.mp3", False)
        
        assert "Failed to download" in result[0]


class TestAnalyzeMedia:
    """Tests for analyze_media() function"""
    
    @patch('helper_functions.analyzers.process_media')
    @patch('helper_functions.analyzers.clearallfiles')
    def test_analyze_media_valid_url(self, mock_clear, mock_process):
        """Test analyzing a valid media URL"""
        mock_process.return_value = ("Success", "Summary", ["Q1?"], "Media Title")
        
        result = analyzers.analyze_media("https://example.com/audio.mp3", False)
        
        assert result["message"] == "Success"
        assert result["media_title"] == "Media Title"
        mock_clear.assert_called_once()
    
    def test_analyze_media_empty_url(self):
        """Test analyzing with empty URL"""
        result = analyzers.analyze_media("", False)
        assert "Please enter a valid media URL" in result["message"]


class TestExtractVideoIdVariants:
    """Regression tests for URL shapes the old regex/split parser mishandled."""

    @pytest.mark.parametrize("url", [
        "https://youtu.be/dQw4w9WgXcQ?si=tracking123",
        "https://youtu.be/dQw4w9WgXcQ?t=42",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ?feature=share",
        "https://www.youtube.com/live/dQw4w9WgXcQ?si=abc",
        "https://www.youtube.com/embed/dQw4w9WgXcQ",
        "https://m.youtube.com/watch?feature=share&v=dQw4w9WgXcQ",
        "youtube.com/watch?v=dQw4w9WgXcQ",
    ])
    def test_extracts_clean_id(self, url):
        assert analyzers.extract_video_id(url) == "dQw4w9WgXcQ"

    def test_youtube_url_without_id_returns_input(self):
        url = "https://www.youtube.com/feed/subscriptions"
        assert analyzers.extract_video_id(url) == url


class TestExampleGeneratorCodeFence:
    @patch('helper_functions.analyzers.ask_fromfullcontext')
    def test_python_fenced_list_parses_intact(self, mock_ask):
        mock_ask.return_value = '```python\n[["python tips?"], ["how?"]]\n```'
        assert analyzers.example_generator() == [["python tips?"], ["how?"]]

    @patch('helper_functions.analyzers.ask_fromfullcontext')
    def test_plain_fence_is_stripped(self, mock_ask):
        """Plain ``` fences used to skip stripping and fall back to the default questions"""
        mock_ask.return_value = '```\n[["What changed?"]]\n```'
        assert analyzers.example_generator() == [["What changed?"]]

    def test_strip_code_fence_helper(self):
        assert analyzers._strip_code_fence('```\n["a"]\n```') == '["a"]'
        assert analyzers._strip_code_fence('["a"]') == '["a"]'


class TestAskFromFullContextBudget:
    def test_context_truncated_by_tokens_not_max_input_size(self, temp_summary_folder, monkeypatch):
        """Long documents keep far more than the old 4096-char cut, but stay within budget"""
        monkeypatch.setattr(analyzers, 'SUMMARY_FOLDER', temp_summary_folder)
        monkeypatch.setattr(analyzers, '_context_token_budget', lambda: 2000)
        long_text = "word " * 10000
        with open(os.path.join(temp_summary_folder, "full_text.txt"), "w") as f:
            f.write(long_text)
        mock_client = Mock()
        mock_client.chat_completion.return_value = "ok"
        monkeypatch.setattr(analyzers, '_get_default_client', lambda: mock_client)

        analyzers.ask_fromfullcontext("Q", "{context_str}|{query_str}")

        prompt = mock_client.chat_completion.call_args.kwargs["messages"][0]["content"]
        context = prompt.split("|")[0]
        assert len(context) > 4096
        encoder = analyzers._get_token_encoder()
        if encoder is not None:
            assert len(encoder.encode(context)) <= 2000
        else:
            assert len(context) <= 2000 * 4

    def test_budget_uses_llm_context_window(self, monkeypatch):
        monkeypatch.setattr(analyzers.config, "llm_context_window", 50000, raising=False)
        monkeypatch.setattr(analyzers, "max_tokens", 4000)
        assert analyzers._context_token_budget() == 50000 - 4000 - analyzers._PROMPT_OVERHEAD_TOKENS

    def test_truncate_without_tiktoken_falls_back_to_chars(self, monkeypatch):
        monkeypatch.setattr(analyzers, "_get_token_encoder", lambda: None)
        assert analyzers.truncate_to_token_budget("x" * 100, 10) == "x" * 40

    def test_selected_model_is_used_for_chat(self, temp_summary_folder, monkeypatch):
        monkeypatch.setattr(analyzers, 'SUMMARY_FOLDER', temp_summary_folder)
        with open(os.path.join(temp_summary_folder, "full_text.txt"), "w") as f:
            f.write("doc")
        default_client = Mock()
        monkeypatch.setattr(analyzers, '_get_default_client', lambda: default_client)
        selected_client = Mock()
        selected_client.chat_completion.return_value = "from selected"

        with patch('helper_functions.analyzers.get_client', return_value=selected_client) as mock_get_client:
            result = analyzers.ask_fromfullcontext("Q", "{context_str}{query_str}", model_name="OLLAMA:test-model")

        assert result == "from selected"
        mock_get_client.assert_called_once_with(provider="ollama", model_tier="smart", model_name="test-model")
        default_client.chat_completion.assert_not_called()


class TestBinaryUploadsNeverIndexed:
    @patch('helper_functions.analyzers.SimpleVectorStore')
    def test_build_index_skips_media_and_images(self, mock_store, temp_upload_folder,
                                                temp_vector_folder, temp_summary_folder, monkeypatch):
        monkeypatch.setattr(analyzers, 'UPLOAD_FOLDER', temp_upload_folder)
        monkeypatch.setattr(analyzers, 'VECTOR_FOLDER', temp_vector_folder)
        monkeypatch.setattr(analyzers, 'SUMMARY_FOLDER', temp_summary_folder)
        monkeypatch.setattr(analyzers, '_get_default_client', lambda: Mock())
        with open(os.path.join(temp_upload_folder, "notes.txt"), "w") as f:
            f.write("Readable notes.")
        for name in ("video.mp4", "audio.mp3", "photo.png"):
            with open(os.path.join(temp_upload_folder, name), "wb") as f:
                f.write(b"\x00\x01binary-noise\xff")

        analyzers.build_index()

        docs = mock_store.from_documents.call_args.args[0]
        assert {d.metadata["filename"] for d in docs} == {"notes.txt"}
        with open(os.path.join(temp_summary_folder, "full_text.txt")) as f:
            assert "binary-noise" not in f.read()

    @patch('helper_functions.analyzers.example_generator', return_value=[])
    @patch('helper_functions.analyzers.summary_generator', return_value="Summary")
    @patch('helper_functions.analyzers.build_index')
    @patch('helper_functions.analyzers.transcribe_media_file')
    def test_audio_upload_is_transcribed_before_indexing(self, mock_transcribe, mock_build,
                                                          mock_summary, mock_example,
                                                          temp_upload_folder, tmp_path, monkeypatch):
        monkeypatch.setattr(analyzers, 'UPLOAD_FOLDER', temp_upload_folder)
        source = tmp_path / "talk.mp3"
        source.write_bytes(b"ID3fake")
        upload = Mock()
        upload.name = str(source)

        result = analyzers.process_files([upload], False, "LITELLM:test-model")

        mock_transcribe.assert_called_once_with("talk.mp3", "talk_transcript.txt")
        mock_build.assert_called_once()
        mock_summary.assert_called_once_with("LITELLM:test-model")
        assert result[0] == "Files uploaded and Index built successfully!"


class TestWhisperModelConfig:
    @patch('helper_functions.analyzers.whisper.load_model')
    def test_whisper_model_name_comes_from_config(self, mock_load_model, temp_upload_folder, monkeypatch):
        monkeypatch.setattr(analyzers, 'UPLOAD_FOLDER', temp_upload_folder)
        monkeypatch.setattr(analyzers.config, "whisper_model_name", "test-whisper-model", raising=False)
        mock_load_model.return_value = Mock(transcribe=Mock(return_value={"text": "t"}))

        analyzers.transcribe_audio_with_whisper()

        mock_load_model.assert_called_once_with("test-whisper-model")

    @patch('helper_functions.analyzers.whisper.load_model')
    def test_whisper_defaults_to_base(self, mock_load_model, temp_upload_folder, monkeypatch):
        monkeypatch.setattr(analyzers, 'UPLOAD_FOLDER', temp_upload_folder)
        monkeypatch.setattr(analyzers.config, "whisper_model_name", None, raising=False)
        mock_load_model.return_value = Mock(transcribe=Mock(return_value={"text": "t"}))

        analyzers.transcribe_audio_with_whisper()

        mock_load_model.assert_called_once_with("base")


class TestMemoryModelThreading:
    @patch('helper_functions.analyzers.save_memory', return_value="Saved")
    @patch('helper_functions.analyzers.process_video', return_value=("ok", "Summary", [], "Title"))
    @patch('helper_functions.analyzers.clearallfiles')
    def test_selected_model_is_used_for_memory_save(self, mock_clear, mock_process, mock_save):
        analyzers.analyze_ytvideo("https://youtu.be/abc", True, model_name="OLLAMA:test-model")

        mock_process.assert_called_once_with("https://youtu.be/abc", True, "OLLAMA:test-model")
        assert mock_save.call_args.kwargs["model_name"] == "OLLAMA:test-model"

    @patch('helper_functions.analyzers.save_memory', return_value="Saved")
    @patch('helper_functions.analyzers.process_media', return_value=("ok", "Summary", [], "Title"))
    @patch('helper_functions.analyzers.clearallfiles')
    def test_memory_save_without_model_uses_config_default(self, mock_clear, mock_process, mock_save, monkeypatch):
        monkeypatch.setattr(analyzers.config, "default_memory_model_name", "test-memory-model", raising=False)

        analyzers.analyze_media("https://example.com/a.mp3", True)

        assert mock_save.call_args.kwargs["model_name"] == "test-memory-model"
