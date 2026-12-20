"""Tests for helper_functions/knowledge_archive_processor.py."""
from unittest.mock import Mock, patch

from helper_functions.knowledge_archive_processor import _generate_tags


@patch("helper_functions.knowledge_archive_processor.get_client")
def test_generate_tags_degrades_to_empty_when_llm_call_raises(mock_get_client):
    """Regression: the except block read `response` before assignment (UnboundLocalError)."""
    client = Mock()
    client.chat_completion.side_effect = RuntimeError("gateway down")
    mock_get_client.return_value = client

    assert _generate_tags("summary", "takeaways", "litellm", "fast") == []


@patch("helper_functions.knowledge_archive_processor.get_client")
def test_generate_tags_parses_json_list(mock_get_client):
    client = Mock()
    client.chat_completion.return_value = '["AI", "startups", "technology"]'
    mock_get_client.return_value = client

    assert _generate_tags("summary", "takeaways", "litellm", "fast") == ["ai", "startups", "technology"]


@patch("helper_functions.knowledge_archive_processor.get_client")
def test_generate_tags_salvages_truncated_response(mock_get_client):
    client = Mock()
    client.chat_completion.return_value = '["ai", "machine-learning", "scie'
    mock_get_client.return_value = client

    assert _generate_tags("summary", "takeaways", "litellm", "fast")[:2] == ["ai", "machine-learning"]
