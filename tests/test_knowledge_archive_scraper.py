"""Tests for helper_functions/knowledge_archive_scraper.py."""
from unittest.mock import Mock, patch

from helper_functions.knowledge_archive_scraper import parse_article_html, scrape_article

ARTICLE_HTML = (
    "<html><head><title>Durable Systems</title><script>var x = 1;</script></head>"
    "<body><nav>Home About</nav><article><p>"
    + "Resilient systems keep slack in reserve for surprises. " * 20
    + "</p></article></body></html>"
)


def test_parse_article_html_extracts_text_without_network():
    with patch("helper_functions.knowledge_archive_scraper.requests.get") as mock_get:
        content, title = parse_article_html(ARTICLE_HTML, "https://example.com/a")
    mock_get.assert_not_called()
    assert "Resilient systems" in content
    assert "var x" not in content
    assert title == "Durable Systems"


def test_scrape_article_with_html_does_not_fetch():
    with patch("helper_functions.knowledge_archive_scraper.extract_web_content") as mock_extract, \
            patch("helper_functions.knowledge_archive_scraper.requests.get") as mock_get:
        scraped = scrape_article("https://example.com/a", html=ARTICLE_HTML)
    mock_extract.assert_not_called()
    mock_get.assert_not_called()
    assert scraped is not None
    assert scraped.used_archive_org is False
    assert scraped.word_count > 75


def test_scrape_article_archive_fallback_uses_supplied_fetcher():
    """The Archive.org snapshot is fetched through fetch_html, never directly."""
    availability = Mock(status_code=200)
    availability.json.return_value = {
        "archived_snapshots": {
            "closest": {"available": True, "url": "https://web.archive.org/web/1/https://example.com/a"}
        }
    }
    fetcher = Mock(return_value=ARTICLE_HTML)
    with patch("helper_functions.knowledge_archive_scraper.extract_web_content") as mock_extract, \
            patch("helper_functions.knowledge_archive_scraper.requests.get", return_value=availability):
        scraped = scrape_article("https://example.com/a", html="<html>too short</html>", fetch_html=fetcher)

    mock_extract.assert_not_called()
    fetcher.assert_called_once_with("https://web.archive.org/web/1/https://example.com/a")
    assert scraped is not None and scraped.used_archive_org is True


def test_scrape_article_default_path_still_uses_extract_web_content():
    with patch(
        "helper_functions.knowledge_archive_scraper.extract_web_content",
        return_value=("word " * 100, "Title Here"),
    ) as mock_extract:
        scraped = scrape_article("https://example.com/a")
    mock_extract.assert_called_once()
    assert scraped.title == "Title Here"
