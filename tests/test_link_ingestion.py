"""
Tests for shared link ingestion helpers.
"""
import json
from unittest.mock import Mock, patch

import pytest

from helper_functions.link_ingestion import (
    ExtractedContent,
    InputType,
    LinkIngestionError,
    LinkPreview,
    ProposedLesson,
    _download_public_url,
    _normalize_proposed_lesson,
    extract_article,
    curate_proposed_lessons,
    detect_input_type,
    extract_pdf_url,
    filter_duplicate_lessons,
    prepare_link_preview,
    save_link_preview,
    select_lesson_count,
    upload_to_edith,
    validate_public_url,
)
from helper_functions.memory_palace_db import LessonDistillationResult


def sample_content():
    return ExtractedContent(
        text="This is a long enough sample text. " * 50,
        title="Test Content Title",
        source_type="article",
        source_ref="https://example.com/article",
        word_count=350,
    )


@patch("helper_functions.link_ingestion.curate_proposed_lessons")
@patch("helper_functions.link_ingestion.extract_article")
@patch("helper_functions.link_ingestion.KnowledgeArchiveDB")
def test_prepare_link_preview_reextracts_full_source_when_already_archived(
    mock_db_class,
    mock_extract_article,
    mock_curate,
):
    content = sample_content()
    mock_extract_article.return_value = content
    proposed = ProposedLesson(
        distilled_text="Iteration exposes weak assumptions early enough for teams to correct them before they become expensive failures.",
        category="strategy",
        tags=["iteration"],
    )
    mock_curate.return_value = ([proposed], 2)

    mock_db = Mock()
    mock_db.url_exists.return_value = True
    mock_db_class.return_value = mock_db

    preview = prepare_link_preview(
        "https://example.com/article",
        num_takeaways=1,
        tier="fast",
    )

    assert preview.already_archived is True
    assert preview.content is content
    assert preview.proposed_lessons == [proposed]
    assert preview.chunk_count == 2
    mock_extract_article.assert_called_once()


@patch("helper_functions.link_ingestion.upload_to_knowledge_archive")
@patch("helper_functions.link_ingestion.upload_to_local_memory")
def test_save_link_preview_skips_archive_when_already_archived(
    mock_upload_to_local,
    mock_upload_to_archive,
):
    mock_upload_to_local.return_value = "Saved to Memory Palace"
    proposed = ProposedLesson(
        distilled_text="Iteration exposes weak assumptions early enough for teams to correct them before they become expensive failures.",
        category="strategy",
        tags=["iteration"],
    )
    preview = LinkPreview(
        content=sample_content(),
        takeaways=[proposed.distilled_text],
        proposed_lessons=[proposed],
        already_archived=True,
    )
    db = Mock()
    db.check_duplicate.return_value = None
    db.add_lessons.return_value = ["lesson-id"]

    result = save_link_preview(preview, save_archive=True, db=db)

    assert result.edith_count == 1
    assert result.local_memory_status == "Saved to Memory Palace"
    assert result.archive_status == "Already in Knowledge Archive (skipped)"
    mock_upload_to_archive.assert_not_called()


@patch("helper_functions.link_ingestion.upload_to_local_memory", return_value="saved")
def test_save_link_preview_without_lessons_stores_nothing_in_edith(_mock_local):
    db = Mock()
    preview = LinkPreview(content=sample_content(), takeaways=["raw takeaway text"])

    result = save_link_preview(preview, db=db)

    assert result.edith_count == 0
    db.add_lessons.assert_not_called()
    db.add_lesson.assert_not_called()


def test_adaptive_lesson_counts():
    assert select_lesson_count(2000) == 5
    assert select_lesson_count(2001) == 8
    assert select_lesson_count(5001) == 13
    assert select_lesson_count(10001) == 15


def test_normalize_proposed_lesson_enforces_length_and_fallback_tag():
    too_short = {
        "distilled_text": "Short lessons are rejected even when their underlying idea is otherwise valid.",
        "category": "strategy",
    }
    assert _normalize_proposed_lesson(too_short, "test-model") is None

    item = {
        "distilled_text": (
            "Testing assumptions early preserves enough time and resources to replace weak plans with stronger ones."
        ),
        "category": "strategy",
        "tags": [],
    }
    lesson = _normalize_proposed_lesson(item, "test-model")

    assert lesson is not None
    assert lesson.tags == ["strategy"]


@patch("helper_functions.link_ingestion.validate_public_url", side_effect=lambda url: url)
@patch("requests.get")
def test_download_ignores_malformed_content_length(mock_get, _mock_validate):
    response = Mock(
        status_code=200,
        headers={"Content-Length": "not-a-number", "Content-Type": "text/plain"},
        url="https://example.com/source",
    )
    response.iter_content.return_value = [b"complete payload"]
    mock_get.return_value = response

    payload, content_type, final_url = _download_public_url("https://example.com/source")

    assert payload == b"complete payload"
    assert content_type == "text/plain"
    assert final_url == "https://example.com/source"


@patch("helper_functions.link_ingestion._extract_pdf_bytes")
@patch("helper_functions.link_ingestion._download_public_url")
def test_direct_pdf_url_routes_download_to_pdf_extraction(mock_download, mock_extract):
    url = "https://example.com/guide.pdf"
    expected = ExtractedContent(
        text="Extracted PDF text",
        title="Guide",
        source_type="pdf",
        source_ref=url,
        word_count=3,
    )
    mock_download.return_value = (b"%PDF", "application/pdf", url)
    mock_extract.return_value = expected

    result = extract_pdf_url(url)

    assert detect_input_type(url) == InputType.PDF
    assert result is expected
    mock_extract.assert_called_once_with(b"%PDF", url)


def test_filter_duplicate_lessons_skips_exact_and_semantic_matches():
    first = ProposedLesson(
        distilled_text="Systems thinking becomes more valuable as automation absorbs routine implementation work.",
        category="engineering",
    )
    exact = ProposedLesson(
        distilled_text=first.distilled_text,
        category="engineering",
    )
    semantic = ProposedLesson(
        distilled_text="Reliable agent collaboration depends on precise human control over small changes.",
        category="technology",
    )
    mock_db = Mock()
    mock_db.check_duplicate.side_effect = [None, Mock()]

    unique, skipped = filter_duplicate_lessons([first, exact, semantic], mock_db)

    assert unique == [first]
    assert skipped == 2


@patch("helper_functions.link_ingestion.get_client")
@patch("helper_functions.link_ingestion.extract_takeaways")
@patch("helper_functions.link_ingestion._token_chunks")
def test_curate_proposed_lessons_covers_late_source_sections(
    mock_chunks,
    mock_extract,
    mock_get_client,
):
    mock_chunks.return_value = ["[00:00] opening", "[48:00] final section"]
    mock_extract.side_effect = [
        ["Early candidate with enough context to support a durable lesson."],
        ["Late candidate with enough context to support a durable lesson."],
    ]
    client = Mock(model="smart-model", last_model_used="smart-model")
    client.chat_completion.return_value = json.dumps(
        {
            "lessons": [
                {
                    "distilled_text": "Confronting a failed assumption early preserves enough time and resources to learn a stronger approach.",
                    "category": "leadership",
                    "tags": ["adaptability"],
                    "source_locator": "00:00-00:00",
                },
                {
                    "distilled_text": "Daily resilience turns intimidating long-term ambitions into a sequence of manageable problems that can be solved.",
                    "category": "leadership",
                    "tags": ["resilience"],
                    "source_locator": "48:00-48:00",
                },
            ]
        }
    )
    mock_get_client.return_value = client

    lessons, chunk_count = curate_proposed_lessons(sample_content(), target_count=2)

    assert chunk_count == 2
    assert len(lessons) == 2
    assert lessons[-1].source_locator == "48:00-48:00"


@patch("helper_functions.link_ingestion.get_client")
@patch("helper_functions.link_ingestion.extract_takeaways")
@patch("helper_functions.link_ingestion._token_chunks")
def test_curate_extracts_sections_concurrently_in_order(
    mock_chunks,
    mock_extract,
    mock_get_client,
):
    import threading

    sections = [f"section {i}" for i in range(4)]
    mock_chunks.return_value = sections
    barrier = threading.Barrier(len(sections), timeout=5)

    def extract(chunk_content, per_chunk, tier):
        # Every call must be in flight at once, or the barrier times out.
        barrier.wait()
        return [f"Candidate from {chunk_content.text} with enough detail to be useful."]

    mock_extract.side_effect = extract
    client = Mock(model="smart-model", last_model_used="smart-model")
    client.chat_completion.return_value = json.dumps({"lessons": []})
    mock_get_client.return_value = client

    with patch("helper_functions.link_ingestion.distill_lesson") as mock_distill, \
            patch("helper_functions.link_ingestion._config_value",
                  side_effect=lambda name, default: 4 if name == "max_parallel_requests" else default):
        mock_distill.return_value = LessonDistillationResult(
            distilled_text="short", suggested_category="strategy", suggested_tags=[]
        )
        curate_proposed_lessons(sample_content(), target_count=2)

    prompt = client.chat_completion.call_args.kwargs["messages"][0]["content"]
    positions = [prompt.index(f"section {i}") for i in range(4)]
    assert positions == sorted(positions)


def test_filter_duplicate_lessons_preserves_order_with_parallel_checks():
    lessons = [
        ProposedLesson(distilled_text=f"Lesson number {i} carries a distinct and durable idea.", category="strategy")
        for i in range(5)
    ]
    duplicates = {lessons[1].distilled_text, lessons[3].distilled_text}
    db = Mock()
    db.check_duplicate.side_effect = lambda text: Mock() if text in duplicates else None

    unique, skipped = filter_duplicate_lessons(lessons, db)

    assert unique == [lessons[0], lessons[2], lessons[4]]
    assert skipped == 2


def test_curate_rejects_sources_over_word_limit():
    content = sample_content()
    content.word_count = 50001
    with pytest.raises(LinkIngestionError, match="50,000"):
        curate_proposed_lessons(content)


@patch("helper_functions.link_ingestion.socket.getaddrinfo")
def test_validate_public_url_rejects_private_addresses(mock_getaddrinfo):
    mock_getaddrinfo.return_value = [(None, None, None, None, ("127.0.0.1", 0))]
    with pytest.raises(LinkIngestionError, match="Private or local-network"):
        validate_public_url("http://example.test/private")


@patch("helper_functions.link_ingestion.upload_to_knowledge_archive")
@patch("helper_functions.link_ingestion.upload_to_local_memory")
def test_save_final_preview_uses_active_db_and_preserves_provenance(
    mock_local,
    mock_archive,
):
    mock_local.return_value = "Saved complete source (1 chunks)"
    mock_archive.return_value = "Archived"
    content = sample_content()
    proposed = ProposedLesson(
        distilled_text="Systems thinking grows more valuable as automation absorbs routine implementation and exposes higher-level constraints.",
        category="engineering",
        tags=["systems-thinking"],
        source_locator="chunk 2/2",
        distilled_by_model="smart-model",
    )
    preview = LinkPreview(
        content=content,
        proposed_lessons=[proposed],
        takeaways=[proposed.distilled_text],
        target_count=1,
    )
    db = Mock()
    db.check_duplicate.return_value = None
    db.add_lessons.return_value = ["lesson-id"]

    result = save_link_preview(preview, save_archive=True, db=db)

    assert result.edith_count == 1
    lesson = db.add_lessons.call_args.args[0][0]
    assert lesson.metadata.source_ref == content.source_ref
    assert lesson.metadata.source_title == content.title
    assert lesson.metadata.source_locator == "chunk 2/2"
    assert lesson.metadata.source_type == "article"


@patch("helper_functions.link_ingestion.distill_lesson")
@patch("helper_functions.link_ingestion.MemoryPalaceDB")
def test_upload_to_edith_skips_placeholder_distillation(mock_db_class, mock_distill):
    """A placeholder distillation ('...') must never be stored.

    Regression guard for the 2026-06-09 bulk ingest that wrote 61 lessons with
    distilled_text='...' to the store, producing an empty newsletter section.
    """
    mock_db = Mock()
    mock_db.get_few_shot_examples.return_value = []
    mock_db_class.return_value = mock_db

    # Simulate the small model emitting a placeholder distillation.
    mock_distill.return_value = LessonDistillationResult(
        distilled_text="...",
        suggested_category="observations",
        suggested_tags=[],
    )

    stored = upload_to_edith(
        ["Mastery is forged in the dark hours through deliberate practice."],
        sample_content(),
        per_item_delay_seconds=0.0,
    )

    assert stored == 0
    mock_db.add_lesson.assert_not_called()


class _StreamingResponse:
    """Models requests.Response with stream=True: content is unreadable once drained."""

    def __init__(self, body=b"", status_code=200, headers=None, url="https://example.com/source"):
        self.status_code = status_code
        self.headers = headers or {}
        self.url = url
        self._body = body
        self._consumed = False
        self.closed = False

    def iter_content(self, chunk_size=1):
        self._consumed = True
        for start in range(0, len(self._body), chunk_size):
            yield self._body[start:start + chunk_size]

    @property
    def content(self):
        if self._consumed:
            raise RuntimeError("The content for this response was already consumed")
        return self._body

    def close(self):
        self.closed = True


@patch("helper_functions.link_ingestion.validate_public_url", side_effect=lambda url: url)
@patch("requests.get")
def test_download_empty_streamed_body_does_not_touch_consumed_content(mock_get, _mock_validate):
    """Regression: an empty body fell back to response.content after iter_content."""
    response = _StreamingResponse(b"", headers={"Content-Type": "text/html"})
    mock_get.return_value = response

    payload, content_type, _ = _download_public_url("https://example.com/source")

    assert payload == b""
    assert content_type == "text/html"
    assert response.closed


@patch("helper_functions.link_ingestion.socket.getaddrinfo")
@patch("requests.get")
def test_download_rejects_redirect_to_private_network(mock_get, mock_getaddrinfo):
    """Regression (SSRF): a public link redirecting to metadata IPs must not be fetched."""
    def resolve(host, *_args, **_kwargs):
        address = "169.254.169.254" if host == "169.254.169.254" else "93.184.216.34"
        return [(None, None, None, None, (address, 0))]

    mock_getaddrinfo.side_effect = resolve
    mock_get.return_value = _StreamingResponse(
        status_code=302,
        headers={"Location": "http://169.254.169.254/latest/meta-data/"},
    )

    with pytest.raises(LinkIngestionError, match="Private or local-network"):
        _download_public_url("https://example.com/redirect")
    assert mock_get.call_count == 1


@patch("helper_functions.link_ingestion.validate_public_url", side_effect=lambda url: url)
@patch("requests.get")
def test_download_enforces_size_cap_while_streaming(mock_get, _mock_validate):
    mock_get.return_value = _StreamingResponse(b"x" * (2 * 1024 * 1024), headers={"Content-Type": "text/html"})
    with patch(
        "helper_functions.link_ingestion._config_value",
        side_effect=lambda name, default: 1024 * 1024 if name == "max_download_bytes" else default,
    ):
        with pytest.raises(LinkIngestionError, match="download limit"):
            _download_public_url("https://example.com/big")


@patch("helper_functions.link_ingestion.validate_public_url", side_effect=lambda url: url)
@patch("helper_functions.link_ingestion._download_public_url")
def test_extract_article_never_lets_scraper_fetch_directly(mock_download, _mock_validate):
    """Regression (SSRF): extract_article used to hand the URL to a redirect-following scraper."""
    html = ("<html><head><title>Safe</title></head><body><p>" + "useful words " * 80 + "</p></body></html>").encode()
    mock_download.return_value = (html, "text/html", "https://example.com/final")

    with patch("helper_functions.perplexity_search.requests.get") as unsafe_get, \
            patch("helper_functions.knowledge_archive_scraper.requests.get") as archive_get:
        result = extract_article("https://example.com/article")

    unsafe_get.assert_not_called()
    archive_get.assert_not_called()
    assert result.source_type == "article"
    assert "useful words" in result.text
    mock_download.assert_called_once_with("https://example.com/article")


@patch("helper_functions.link_ingestion.validate_public_url", side_effect=lambda url: url)
@patch("helper_functions.link_ingestion._extract_pdf_bytes")
@patch("helper_functions.link_ingestion._download_public_url")
def test_extract_article_routes_suffixless_pdf_by_content_type(mock_download, mock_pdf, _mock_validate):
    """Regression: arxiv.org/pdf/<id> was parsed as HTML and stored garbage text."""
    url = "https://arxiv.org/pdf/2401.00001"
    mock_download.return_value = (b"%PDF-1.7 binary", "application/pdf", url)
    mock_pdf.return_value = Mock(source_type="pdf")

    result = extract_article(url)

    assert detect_input_type(url) == InputType.URL
    assert result is mock_pdf.return_value
    mock_pdf.assert_called_once_with(b"%PDF-1.7 binary", url)


@patch("helper_functions.link_ingestion.validate_public_url", side_effect=lambda url: url)
@patch("helper_functions.link_ingestion._download_public_url")
def test_extract_article_rejects_binary_content_types(mock_download, _mock_validate):
    mock_download.return_value = (b"PK\x03\x04", "application/zip", "https://example.com/file")
    with pytest.raises(LinkIngestionError, match="unsupported content"):
        extract_article("https://example.com/file")


@patch("helper_functions.link_ingestion.get_client")
@patch("helper_functions.link_ingestion.extract_takeaways")
@patch("helper_functions.link_ingestion._token_chunks")
def test_curate_stops_when_cancelled(mock_chunks, mock_extract, mock_get_client):
    """Regression: a timed-out analysis kept issuing LLM calls in its worker thread."""
    import threading

    cancel = threading.Event()
    mock_chunks.return_value = ["section 1", "section 2"]

    def extract(*_args, **_kwargs):
        cancel.set()  # the caller times out while the first section is in flight
        return ["Candidate with enough context to support a durable lesson."]

    mock_extract.side_effect = extract
    with patch("helper_functions.link_ingestion._config_value",
               side_effect=lambda name, default: 1 if name == "max_parallel_requests" else default):
        with pytest.raises(LinkIngestionError, match="cancelled"):
            curate_proposed_lessons(sample_content(), target_count=2, cancel_event=cancel)

    assert mock_extract.call_count == 1
    mock_get_client.assert_not_called()


def test_prepare_link_preview_checks_cancel_before_extraction():
    import threading

    cancel = threading.Event()
    cancel.set()
    with patch("helper_functions.link_ingestion.extract_article") as mock_extract:
        with pytest.raises(LinkIngestionError, match="cancelled"):
            prepare_link_preview("https://example.com/article", cancel_event=cancel)
    mock_extract.assert_not_called()


@patch("helper_functions.link_ingestion.validate_public_url", side_effect=lambda url: url)
@patch("helper_functions.link_ingestion._download_public_url")
def test_scrape_public_article_parses_validated_download(mock_download, _mock_validate):
    from helper_functions.link_ingestion import scrape_public_article

    html = ("<html><head><title>Archive Me</title></head><body><p>" + "durable words " * 80 + "</p></body></html>").encode()
    mock_download.return_value = (html, "text/html", "https://example.com/final")
    with patch("helper_functions.knowledge_archive_scraper.extract_web_content") as unsafe:
        scraped = scrape_public_article("https://example.com/a")
    unsafe.assert_not_called()
    assert scraped is not None and "durable words" in scraped.content


@patch("helper_functions.link_ingestion.validate_public_url", side_effect=lambda url: url)
@patch("helper_functions.link_ingestion._download_public_url")
def test_scrape_public_article_rejects_pdf(mock_download, _mock_validate):
    from helper_functions.link_ingestion import scrape_public_article

    mock_download.return_value = (b"%PDF-1.4", "application/pdf", "https://example.com/x")
    with pytest.raises(LinkIngestionError, match="only web pages"):
        scrape_public_article("https://example.com/x")


def test_suffixless_pdf_title_keeps_full_identifier():
    from helper_functions.link_ingestion import _extract_pdf_bytes

    page = Mock()
    page.extract_text.return_value = "Readable research text"
    with patch("pypdf.PdfReader", return_value=Mock(pages=[page])):
        result = _extract_pdf_bytes(b"%PDF-1.7", "https://arxiv.org/pdf/2401.00001")
    assert result.title == "2401.00001"
    assert result.source_type == "pdf"
