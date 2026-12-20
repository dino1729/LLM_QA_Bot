"""Offline tests for scripts/batch_archive_articles.py retry logic."""
from unittest.mock import Mock

import pytest

from scripts import batch_archive_articles as baa


@pytest.fixture(autouse=True)
def no_network_or_sleep(monkeypatch):
    monkeypatch.setattr(baa, "check_internet_connection", lambda *a, **k: True)
    clock = {"now": 0.0}

    def fake_sleep(seconds):
        clock["now"] += max(seconds, 0.001)

    monkeypatch.setattr(baa.time, "time", lambda: clock["now"])
    monkeypatch.setattr(baa.time, "sleep", fake_sleep)
    monkeypatch.setattr(baa, "shutdown_requested", False)


def test_none_result_is_retried_until_content(monkeypatch):
    """Regression: scrape_article returns None on failure; that must trigger a retry."""
    scraped = Mock(word_count=900)
    mock_scrape = Mock(side_effect=[None, None, scraped])
    monkeypatch.setattr(baa, "scrape_article", mock_scrape)
    tracker = Mock()
    stats = {}

    result = baa.scrape_with_retry(
        "https://example.com/a", max_retries=3, base_delay=0, tracker=tracker, stats=stats
    )

    assert result is scraped
    assert mock_scrape.call_count == 3
    assert stats["attempts"] == 3
    assert tracker.increment_retries.call_count == 2


def test_all_none_results_report_real_attempts(monkeypatch):
    mock_scrape = Mock(return_value=None)
    monkeypatch.setattr(baa, "scrape_article", mock_scrape)
    stats = {}

    result = baa.scrape_with_retry("https://example.com/a", max_retries=2, base_delay=0, stats=stats)

    assert result is None
    assert mock_scrape.call_count == 3
    assert stats["attempts"] == 3
    assert "no content" in stats["error"].lower()


def test_archive_batch_records_actual_scrape_attempts(monkeypatch):
    monkeypatch.setattr(baa, "scrape_article", Mock(return_value=None))
    db = Mock()
    db.url_exists.return_value = False
    monkeypatch.setattr(baa, "KnowledgeArchiveDB", Mock(return_value=db))

    report = baa.archive_batch_robust(
        ["https://example.com/a"], model_tier="fast", delay_seconds=0, max_retries=1
    )

    assert report["failed_scrape"] == 1
    entry = report["entries"][0]
    assert entry["attempts"] == 2
    assert "no content" in entry["error"].lower()
