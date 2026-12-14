import pytest
from unittest.mock import patch
from helper_functions import query_supabasememory

class TestMain:
    """Tests for main execution"""
    
    @pytest.mark.asyncio
    @patch('helper_functions.query_supabasememory.query_memorypalace_stream')
    @patch('sys.argv', ['script.py', '--query', 'test query'])
    @patch('helper_functions.query_supabasememory.asyncio.run')
    async def test_main_with_provided_query(self, mock_run, mock_query):
        """Test main with provided query"""
        from helper_functions.query_supabasememory import main
        
        # When main calls run_query(), it's inside main() closure.
        # We need to ensure main() runs without error.
        # We can't easily execute the inner coroutine unless we capture it from mock_run.call_args
        
        main()
        mock_run.assert_called_once()

    @pytest.mark.asyncio
    @patch('helper_functions.query_supabasememory.query_memorypalace_stream')
    @patch('sys.argv', ['script.py', '--debug'])
    @patch('helper_functions.query_supabasememory.asyncio.run')
    async def test_main_with_debug_flag(self, mock_run, mock_query):
        """Test main with debug flag"""
        from helper_functions.query_supabasememory import main
        
        main()
        mock_run.assert_called_once()


class TestUnifiedClientRouting:
    """Chat calls must go through get_client(); embeddings stay on the index's Azure deployment."""

    @patch('helper_functions.query_supabasememory.get_client')
    def test_enhance_query_uses_unified_client(self, mock_get_client):
        mock_get_client.return_value.chat_completion.return_value = "  expanded query  "

        assert query_supabasememory.enhance_query_with_llm("q") == "expanded query"
        mock_get_client.return_value.chat_completion.assert_called_once()

    @patch('helper_functions.query_supabasememory.get_client')
    def test_enhance_query_falls_back_to_original_on_empty(self, mock_get_client):
        mock_get_client.return_value.chat_completion.return_value = ""

        assert query_supabasememory.enhance_query_with_llm("q") == "q"

    @pytest.mark.asyncio
    @patch('helper_functions.query_supabasememory.get_client')
    @patch('helper_functions.query_supabasememory.generate_embeddings', return_value=[0.1, 0.2])
    @patch('helper_functions.query_supabasememory.supabase')
    async def test_stream_accumulates_unified_client_chunks(self, mock_supabase, mock_embed, mock_get_client):
        chat_client = mock_get_client.return_value
        chat_client.chat_completion.return_value = "expanded"
        chat_client.stream_chat_completion.return_value = iter(["Hello", " world"])
        rpc = mock_supabase.Client.return_value.rpc.return_value.execute.return_value
        rpc.data = [{"id": 1, "content": "lesson", "similarity": 0.9}]

        outputs = [chunk async for chunk in query_supabasememory.query_memorypalace_stream("q")]

        assert outputs == ["Hello", "Hello world"]
        mock_embed.assert_called_once_with("expanded")
