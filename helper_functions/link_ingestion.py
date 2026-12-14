"""
Shared link ingestion helpers for Memory Palace workflows.
"""

import hashlib
import io
import ipaddress
import json
import logging
import math
import os
import re
import socket
import threading
import time
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional
from urllib.parse import parse_qs, urljoin, urlparse, urlunparse

from config import config
from helper_functions.knowledge_archive_db import KnowledgeArchiveDB
from helper_functions.llm_client import get_client
from helper_functions.memory_palace_db import (
    Lesson,
    LessonCategory,
    LessonMetadata,
    MemoryPalaceDB,
    distill_lesson,
    is_meaningful_lesson_text,
    is_objective_lesson_text,
)
from helper_functions.memory_palace_local import save_source_copy

logger = logging.getLogger(__name__)


class InputType:
    YOUTUBE = "youtube"
    URL = "url"
    PDF = "pdf"
    FILE = "file"


class LinkIngestionError(RuntimeError):
    """User-facing failure raised by the link ingestion pipeline."""


ProgressCallback = Optional[Callable[[str], None]]


@dataclass
class ExtractedContent:
    """Unified extraction result from any source."""

    text: str
    title: str
    source_type: str
    source_ref: str
    word_count: int
    canonical_ref: str = ""
    content_hash: str = ""


@dataclass
class ProposedLesson:
    """A final, previewable lesson ready for persistence."""

    distilled_text: str
    category: str
    tags: List[str] = field(default_factory=list)
    source_locator: str = ""
    distilled_by_model: str = ""


@dataclass
class LinkPreview:
    """Preview state for a URL or file before saving."""

    content: ExtractedContent
    takeaways: List[str] = field(default_factory=list)
    already_archived: bool = False
    proposed_lessons: List[ProposedLesson] = field(default_factory=list)
    duplicate_count: int = 0
    target_count: int = 0
    chunk_count: int = 1
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


@dataclass
class LinkSaveResult:
    """Summary of save actions after user confirmation."""

    edith_count: int
    local_memory_status: str
    archive_status: str
    duplicate_count: int = 0


def _config_value(name: str, default):
    return getattr(config, f"link_ingestion_{name}", default)


def _report(progress: ProgressCallback, message: str) -> None:
    if progress:
        progress(message)


def _check_cancelled(cancel_event: Optional[threading.Event]) -> None:
    """Stop a background analysis once the caller has given up on it."""
    if cancel_event is not None and cancel_event.is_set():
        raise LinkIngestionError("Link analysis was cancelled.")


def _max_workers(item_count: int) -> int:
    """Bound concurrent LLM calls by config and by the amount of work."""
    configured = _config_value("max_parallel_requests", 6)
    if not isinstance(configured, int) or configured < 1:
        configured = 1
    return max(1, min(configured, item_count))


def canonicalize_url(url: str) -> str:
    """Return a stable HTTP(S) URL for provenance and deduplication."""
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise LinkIngestionError("Only public HTTP(S) links are supported.")
    if parsed.username or parsed.password:
        raise LinkIngestionError("Links containing embedded credentials are not supported.")
    host = parsed.hostname.lower()
    port = parsed.port
    netloc = host if port is None else f"{host}:{port}"
    path = parsed.path or "/"
    return urlunparse((parsed.scheme.lower(), netloc, path, "", parsed.query, ""))


def validate_public_url(url: str) -> str:
    """Reject URLs that resolve to loopback, private, or reserved networks."""
    canonical = canonicalize_url(url)
    hostname = urlparse(canonical).hostname
    try:
        addresses = {item[4][0] for item in socket.getaddrinfo(hostname, None)}
    except socket.gaierror as exc:
        raise LinkIngestionError(f"Could not resolve the link host: {hostname}") from exc
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if not ip.is_global:
            raise LinkIngestionError("Private or local-network links are not supported.")
    return canonical


def detect_input_type(source: str) -> str:
    """Detect whether input is a YouTube URL, article URL, or local file."""
    parsed = urlparse(source.strip())
    hostname = (parsed.hostname or "").lower()
    if hostname == "youtu.be" or hostname.endswith("youtube.com"):
        return InputType.YOUTUBE
    if parsed.scheme in {"http", "https"} and parsed.path.lower().endswith(".pdf"):
        return InputType.PDF
    if parsed.scheme in {"http", "https"}:
        return InputType.URL
    if os.path.exists(source):
        return InputType.FILE
    if "." in source and "/" in source:
        return InputType.URL
    raise ValueError(f"Cannot determine input type for: {source}")


def _extract_video_id(url: str) -> str:
    """Extract the video ID from a YouTube URL (watch, youtu.be, shorts, live, embed)."""
    parsed = urlparse(url.strip())
    hostname = (parsed.hostname or "").lower()
    segments = [segment for segment in parsed.path.split("/") if segment]
    if hostname == "youtu.be":
        if segments:
            return segments[0]
    elif hostname == "youtube.com" or hostname.endswith(".youtube.com"):
        video_ids = parse_qs(parsed.query).get("v")
        if video_ids and video_ids[0]:
            return video_ids[0]
        if len(segments) >= 2 and segments[0] in {"shorts", "live", "embed", "v", "e"}:
            return segments[1]
    return url


def _get_video_title(url: str, video_id: str) -> str:
    """Get YouTube video title via yt-dlp with graceful fallback."""
    try:
        import yt_dlp

        with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
            info = ydl.extract_info(url, download=False)
            return info.get("title", video_id)
    except Exception:
        return f"YouTube video {video_id}"


def extract_youtube(url: str) -> ExtractedContent:
    """Extract transcript from a YouTube video."""
    from youtube_transcript_api import YouTubeTranscriptApi

    canonical = validate_public_url(url)
    video_id = _extract_video_id(url)
    title = _get_video_title(url, video_id)

    try:
        api = YouTubeTranscriptApi()
        transcript = api.fetch(video_id, languages=["en-IN", "en"])
    except Exception as exc:
        raise LinkIngestionError(
            "This YouTube video does not expose usable English captions. "
            "Audio transcription is not enabled."
        ) from exc

    lines = []
    for snippet in transcript:
        raw_start = getattr(snippet, "start", 0)
        start_seconds = max(int(raw_start), 0) if isinstance(raw_start, (int, float)) else 0
        minutes, seconds = divmod(start_seconds, 60)
        lines.append(f"[{minutes:02d}:{seconds:02d}] {snippet.text}")
    text = "\n".join(lines)
    if not text.strip():
        raise LinkIngestionError("The YouTube transcript was empty.")

    return ExtractedContent(
        text=text,
        title=title,
        source_type="video",
        source_ref=canonical,
        word_count=len(text.split()),
        canonical_ref=canonical,
        content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def _normalize_extracted_text(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in (text or "").splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _download_public_url(url: str) -> tuple[bytes, str, str]:
    """Download a bounded public URL while validating every redirect target."""
    import requests

    current = validate_public_url(url)
    max_bytes = int(_config_value("max_download_bytes", 25 * 1024 * 1024))
    timeout = int(_config_value("request_timeout_seconds", 20))
    headers = {"User-Agent": "Mozilla/5.0 (compatible; EDITH-Memory-Palace/1.0)"}

    for _ in range(6):
        try:
            response = requests.get(
                current,
                timeout=timeout,
                headers=headers,
                stream=True,
                allow_redirects=False,
            )
        except requests.exceptions.Timeout as exc:
            raise LinkIngestionError("The source timed out while downloading.") from exc
        except requests.exceptions.RequestException as exc:
            raise LinkIngestionError(f"Could not download the source: {exc}") from exc
        try:
            return_value = _read_response(response, current, max_bytes)
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()
        if isinstance(return_value, str):
            current = return_value
            continue
        return return_value

    raise LinkIngestionError("The source redirected too many times.")


def _read_response(response, current: str, max_bytes: int):
    """Return the next redirect URL, or (body, content_type, final_url)."""
    raw_status = getattr(response, "status_code", 200)
    status = int(raw_status) if isinstance(raw_status, (int, float)) else 200
    response_headers = getattr(response, "headers", {})
    if not isinstance(response_headers, Mapping):
        response_headers = {}
    if status in {301, 302, 303, 307, 308}:
        location = response_headers.get("Location")
        if not location:
            raise LinkIngestionError("The source returned an invalid redirect.")
        return validate_public_url(urljoin(current, location))
    if status in {401, 403}:
        raise LinkIngestionError(
            "The source requires authentication or blocks automated access."
        )
    if status == 429:
        raise LinkIngestionError("The source rate-limited the request; try again later.")
    if status >= 400:
        raise LinkIngestionError(f"The source returned HTTP {status}.")

    declared = response_headers.get("Content-Length")
    try:
        declared_size = int(str(declared).strip()) if declared is not None else None
    except (TypeError, ValueError):
        declared_size = None
    if declared_size is not None and declared_size > max_bytes:
        raise LinkIngestionError(
            f"The source exceeds the {max_bytes // (1024 * 1024)} MB download limit."
        )
    # Stream the body; never touch response.content afterwards, because a
    # drained streaming response raises "content already consumed".
    body = bytearray()
    for piece in response.iter_content(chunk_size=64 * 1024):
        if not piece:
            continue
        body.extend(piece)
        if len(body) > max_bytes:
            raise LinkIngestionError(
                f"The source exceeds the {max_bytes // (1024 * 1024)} MB download limit."
            )
    content_type = response_headers.get("Content-Type", "").split(";", 1)[0].lower()
    response_url = getattr(response, "url", current)
    final_url = validate_public_url(response_url if isinstance(response_url, str) else current)
    return bytes(body), content_type, final_url


def _extract_pdf_bytes(payload: bytes, source_ref: str) -> ExtractedContent:
    import pypdf

    try:
        reader = pypdf.PdfReader(io.BytesIO(payload))
        text = _normalize_extracted_text(
            "\n".join(page.extract_text() or "" for page in reader.pages)
        )
    except Exception as exc:
        raise LinkIngestionError("The PDF could not be read.") from exc
    if not text:
        raise LinkIngestionError(
            "The PDF contains no extractable text; scanned-image OCR is not enabled."
        )
    path = Path(urlparse(source_ref).path)
    # Only drop a real .pdf suffix; "/pdf/2401.00001" must keep its full name.
    title = (path.stem if path.suffix.lower() == ".pdf" else path.name) or "PDF document"
    return ExtractedContent(
        text=text,
        title=title.replace("-", " ").replace("_", " ").strip().title(),
        source_type="pdf",
        source_ref=source_ref,
        word_count=len(text.split()),
        canonical_ref=source_ref,
        content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


_HTML_CONTENT_TYPES = {"text/html", "application/xhtml+xml", "application/xml", "text/xml"}
_PDF_CONTENT_TYPES = {"application/pdf", "application/x-pdf"}


def _is_pdf_payload(payload: bytes, content_type: str) -> bool:
    return content_type in _PDF_CONTENT_TYPES or payload.lstrip()[:5] == b"%PDF-"


def _decode_text(payload: bytes) -> str:
    """Decode downloaded markup using its declared or detected encoding."""
    from bs4 import UnicodeDammit

    decoded = UnicodeDammit(payload).unicode_markup
    return decoded if decoded is not None else payload.decode("utf-8", errors="replace")


def _fetch_public_html(url: str) -> Optional[str]:
    """Bounded, per-hop validated HTML fetch for the article scraper."""
    payload, content_type, _ = _download_public_url(url)
    if _is_pdf_payload(payload, content_type):
        return None
    if content_type and content_type not in _HTML_CONTENT_TYPES and not content_type.startswith("text/"):
        return None
    return _decode_text(payload)


def scrape_public_article(url: str):
    """Scrape an article for the Knowledge Archive without unvalidated fetches.

    Downloads through ``_download_public_url`` and lets the archive scraper
    parse that HTML (and fetch any Archive.org snapshot through the same
    validated downloader). Returns ``ScrapedContent`` or None.

    Raises:
        LinkIngestionError: the URL is private, blocked, too large, or not HTML.
    """
    from helper_functions.knowledge_archive_scraper import scrape_article

    canonical = validate_public_url(url)
    payload, content_type, final_url = _download_public_url(canonical)
    if _is_pdf_payload(payload, content_type) or (
        content_type and content_type not in _HTML_CONTENT_TYPES
    ):
        raise LinkIngestionError(
            f"The link returned {content_type or 'non-HTML content'}; only web pages can be archived."
        )
    return scrape_article(final_url, html=_decode_text(payload), fetch_html=_fetch_public_html)


def extract_pdf_url(url: str) -> ExtractedContent:
    payload, content_type, final_url = _download_public_url(url)
    if not _is_pdf_payload(payload, content_type):
        raise LinkIngestionError("The link did not return a PDF document.")
    return _extract_pdf_bytes(payload, final_url)


def _article_content(text: str, title: str, source_ref: str) -> ExtractedContent:
    return ExtractedContent(
        text=text,
        title=title,
        source_type="article",
        source_ref=source_ref,
        word_count=len(text.split()),
        canonical_ref=source_ref,
        content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def extract_article(url: str) -> ExtractedContent:
    """Extract readable text from a public article URL.

    The page is downloaded once through ``_download_public_url`` (every
    redirect hop validated, size capped) and the downloaded bytes are parsed
    locally, so no scraper ever fetches an unvalidated URL itself. PDFs served
    without a .pdf suffix are routed by content type.
    """
    canonical = validate_public_url(url)
    min_words = int(_config_value("min_word_count", 75))
    try:
        payload, content_type, final_url = _download_public_url(canonical)
        if _is_pdf_payload(payload, content_type):
            return _extract_pdf_bytes(payload, final_url)

        is_html = not content_type or content_type in _HTML_CONTENT_TYPES
        if not is_html and not content_type.startswith("text/"):
            raise LinkIngestionError(
                f"The link returned unsupported content ({content_type}); "
                "only web pages, plain text, and PDFs can be ingested."
            )
        markup = _decode_text(payload)

        if not is_html:
            text = _normalize_extracted_text(markup)
            if len(text.split()) < min_words:
                raise LinkIngestionError("The text document did not contain enough readable text.")
            title = Path(urlparse(final_url).path).name or final_url
            return _article_content(text, title, canonical)

        try:
            from helper_functions.knowledge_archive_scraper import scrape_article

            scraped = scrape_article(final_url, html=markup, fetch_html=_fetch_public_html)
            text = _normalize_extracted_text(scraped.content if scraped else "")
            if text and len(text.split()) >= min_words:
                return _article_content(text, scraped.title or canonical, canonical)
        except LinkIngestionError:
            raise
        except Exception as exc:
            logger.info("Article parser failed, falling back to plain HTML text: %s", exc)

        from bs4 import BeautifulSoup

        soup = BeautifulSoup(markup, "html.parser")
        for element in soup(["script", "style", "noscript", "svg"]):
            element.decompose()
        text = _normalize_extracted_text(soup.get_text(separator="\n", strip=True))
        if len(text.split()) < min_words:
            raise LinkIngestionError(
                "The page did not expose enough readable text; it may require JavaScript or authentication."
            )
        title = soup.title.get_text(" ", strip=True) if soup.title else final_url
        return _article_content(text, title or final_url, canonical)
    except LinkIngestionError:
        raise
    except Exception as exc:
        raise LinkIngestionError("All article extraction methods failed.") from exc


def extract_file(path: str) -> ExtractedContent:
    """Extract text from a local file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = file_path.suffix.lower()
    text = None

    if ext == ".pdf":
        import pypdf

        reader = pypdf.PdfReader(str(file_path))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif ext == ".docx":
        import docx

        doc = docx.Document(str(file_path))
        text = "\n".join(paragraph.text for paragraph in doc.paragraphs)
    elif ext in (".txt", ".md", ".csv"):
        text = file_path.read_text(errors="ignore")
    else:
        text = file_path.read_text(errors="ignore")

    text = _normalize_extracted_text(text or "")
    if not text:
        raise ValueError(f"No text content extracted from: {path}")

    resolved = str(file_path.resolve())

    return ExtractedContent(
        text=text,
        title=file_path.stem.replace("_", " ").replace("-", " ").title(),
        source_type="file",
        source_ref=resolved,
        word_count=len(text.split()),
        canonical_ref=resolved,
        content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def parse_takeaway_text(
    text: str,
    limit: Optional[int] = None,
    min_length: int = 40,
) -> List[str]:
    """Parse numbered takeaway text into a clean list."""
    if not text:
        return []

    numbered_prefix = re.compile(r"^\s*(?:[-*]\s*)?(?:\*\*)?\d+\s*[\.\)]\s*(?:\*\*)?\s*")
    takeaways: List[str] = []
    current = ""

    for line in text.strip().split("\n"):
        stripped = line.strip()
        if numbered_prefix.match(stripped):
            if current.strip():
                takeaways.append(current.strip())
            current = numbered_prefix.sub("", stripped, count=1).strip()
        elif current.strip() and stripped:
            current += " " + stripped

    if current.strip():
        takeaways.append(current.strip())

    if not takeaways:
        takeaways = [line.strip() for line in text.splitlines() if line.strip()]

    cleaned = []
    for takeaway in takeaways:
        cleaned_takeaway = takeaway.replace("**", "").strip()
        if cleaned_takeaway:
            cleaned.append(cleaned_takeaway)

    preamble_patterns = re.compile(
        r"^(here are|based on|the following|below are|key takeaways|takeaways from)",
        re.IGNORECASE,
    )
    filtered = [
        takeaway
        for takeaway in cleaned
        if len(takeaway) >= min_length and not preamble_patterns.search(takeaway)
    ]

    if limit is None:
        return filtered
    return filtered[:limit]


def extract_takeaways(
    content: ExtractedContent,
    num_takeaways: int,
    tier: str,
) -> List[str]:
    """Use an LLM to extract key takeaways from content."""
    client = get_client(provider="litellm", model_tier=tier)

    prompt = f"""You are analyzing content titled "{content.title}".

Extract exactly {num_takeaways} key takeaways. Each takeaway should be:
- A self-contained, actionable insight (2-3 sentences max)
- Specific enough to be useful, not generic platitudes
- Include reasoning, examples, or evidence where relevant

Format as a numbered list (1-{num_takeaways}). Each item starts with a bolded title phrase.

CONTENT:
{content.text}"""

    response = client.chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=3000,
    )

    return parse_takeaway_text(response, limit=num_takeaways)


def select_lesson_count(word_count: int) -> int:
    """Choose the configured adaptive lesson count for a source."""
    if word_count <= 2000:
        return 5
    if word_count <= 5000:
        return 8
    if word_count <= 10000:
        return 13
    return 15


def _token_chunks(text: str) -> List[str]:
    """Split complete source text into bounded, overlapping model chunks."""
    import tiktoken

    max_tokens = max(int(_config_value("chunk_tokens", 6000)), 500)
    overlap = max(0, min(int(_config_value("chunk_overlap_tokens", 300)), max_tokens - 1))
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
    except Exception:
        encoding = tiktoken.get_encoding("o200k_base")
    tokens = encoding.encode(text)
    if not tokens:
        return []
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        chunks.append(encoding.decode(tokens[start:end]))
        if end == len(tokens):
            break
        start = end - overlap
    return chunks


def _chunk_locator(chunk: str, index: int, total: int) -> str:
    timestamps = re.findall(r"\[(\d{1,3}:\d{2}(?::\d{2})?)\]", chunk)
    if timestamps:
        return f"{timestamps[0]}-{timestamps[-1]}"
    return f"chunk {index}/{total}"


def _extract_json_value(text: str):
    clean = (text or "").strip()
    if clean.startswith("```"):
        clean = re.sub(r"^```(?:json)?\s*", "", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\s*```$", "", clean)
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        starts = [position for position in (clean.find("{"), clean.find("[")) if position >= 0]
        if not starts:
            raise
        decoder = json.JSONDecoder()
        value, _ = decoder.raw_decode(clean[min(starts):])
        return value


def _chat_json(client, prompt: str, max_tokens: int) -> str:
    try:
        return client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
    except Exception:
        return client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=max_tokens,
        )


def _normalize_tags(value) -> List[str]:
    if not isinstance(value, list):
        return []
    tags = []
    for tag in value:
        normalized = re.sub(r"[^a-z0-9_-]+", "-", str(tag).strip().lower()).strip("-")
        if normalized and normalized not in tags:
            tags.append(normalized)
    return tags[:3]


def _normalize_proposed_lesson(item: dict, model_name: str) -> Optional[ProposedLesson]:
    text = re.sub(r"\s+", " ", str(item.get("distilled_text", ""))).strip()
    if len(text) > 220:
        text = text[:220].rsplit(" ", 1)[0].rstrip(" ,;:") + "."
    if len(text) < 90:
        return None
    meaningful, _ = is_meaningful_lesson_text(text)
    objective, _ = is_objective_lesson_text(text)
    if not meaningful or not objective:
        return None
    category = str(item.get("category", item.get("suggested_category", "observations"))).lower()
    valid_categories = {category_item.value for category_item in LessonCategory}
    if category not in valid_categories:
        category = "observations"
    tags = _normalize_tags(item.get("tags", item.get("suggested_tags", [])))
    if not tags:
        tags = [category]
    return ProposedLesson(
        distilled_text=text,
        category=category,
        tags=tags,
        source_locator=str(item.get("source_locator", "")).strip(),
        distilled_by_model=model_name,
    )


def curate_proposed_lessons(
    content: ExtractedContent,
    target_count: Optional[int] = None,
    map_tier: Optional[str] = None,
    reduce_tier: Optional[str] = None,
    progress: ProgressCallback = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[List[ProposedLesson], int]:
    """Map the entire source into candidates, then curate final lessons.

    When ``cancel_event`` is set, pending LLM calls are abandoned and
    ``LinkIngestionError`` is raised at the next checkpoint.
    """
    _check_cancelled(cancel_event)
    max_words = int(_config_value("max_words", 50000))
    if content.word_count > max_words:
        raise LinkIngestionError(
            f"The source has {content.word_count:,} words; the limit is {max_words:,}."
        )
    target = target_count or select_lesson_count(content.word_count)
    map_tier = map_tier or str(_config_value("map_tier", "fast"))
    reduce_tier = reduce_tier or str(_config_value("reduce_tier", "smart"))
    chunks = _token_chunks(content.text)
    if not chunks:
        raise LinkIngestionError("No readable source text was available for curation.")

    per_chunk = min(8, max(3, math.ceil((target * 1.5) / len(chunks))))
    total = len(chunks)

    def map_chunk(index: int, chunk: str) -> List[dict]:
        _check_cancelled(cancel_event)
        chunk_content = ExtractedContent(
            text=chunk,
            title=content.title,
            source_type=content.source_type,
            source_ref=content.source_ref,
            word_count=len(chunk.split()),
        )
        locator = _chunk_locator(chunk, index, total)
        return [
            {"text": takeaway, "source_locator": locator}
            for takeaway in extract_takeaways(chunk_content, per_chunk, map_tier)
        ]

    # Sections are independent, so extract them concurrently. Results are
    # collected in section order so candidate ordering stays deterministic.
    _report(progress, f"Extracting candidates from {total} section(s)")
    with ThreadPoolExecutor(max_workers=_max_workers(total)) as executor:
        futures: List[Future] = [
            executor.submit(map_chunk, index, chunk)
            for index, chunk in enumerate(chunks, 1)
        ]
        candidates = []
        try:
            for done, future in enumerate(futures, 1):
                _check_cancelled(cancel_event)
                candidates.extend(future.result())
                if total > 1:
                    _report(progress, f"Extracted candidates from {done}/{total} sections")
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    _check_cancelled(cancel_event)
    if not candidates:
        raise LinkIngestionError("No useful lesson candidates could be extracted.")

    _report(progress, f"Curating {target} final lessons from {len(candidates)} candidates")
    category_options = ", ".join(category.value for category in LessonCategory)
    prompt = f"""You curate durable lessons for a personal Memory Palace.

Select up to {target} distinct, high-value lessons from the candidate list below.
Cover the source broadly, including later sections. Return fewer only when the source
does not contain {target} genuinely distinct lessons.

Each lesson must:
- be one standalone sentence between 90 and 220 characters
- state durable knowledge without mentioning an author, speaker, article, video, or source
- use one category from: {category_options}
- include 1-3 lowercase hyphenated tags
- retain the candidate's source_locator

Return JSON only:
{{"lessons":[{{"distilled_text":"...","category":"strategy","tags":["tag"],"source_locator":"chunk 1/2"}}]}}

CANDIDATES:
{json.dumps(candidates, ensure_ascii=False)}"""
    _check_cancelled(cancel_event)
    client = get_client(provider="litellm", model_tier=reduce_tier)
    model_name = getattr(client, "model", "") or reduce_tier
    proposed = []
    try:
        response = _chat_json(client, prompt, max_tokens=4500)
        payload = _extract_json_value(response)
        raw_lessons = payload.get("lessons", []) if isinstance(payload, dict) else payload
        for item in raw_lessons if isinstance(raw_lessons, list) else []:
            if not isinstance(item, dict):
                continue
            lesson = _normalize_proposed_lesson(item, getattr(client, "last_model_used", None) or model_name)
            if lesson and lesson.distilled_text.lower() not in {
                existing.distilled_text.lower() for existing in proposed
            }:
                proposed.append(lesson)
            if len(proposed) >= target:
                break
    except Exception as exc:
        logger.warning("Final lesson curation failed; using per-candidate fallback: %s", exc)

    _check_cancelled(cancel_event)
    if len(proposed) < target:
        seen = {lesson.distilled_text.lower() for lesson in proposed}

        def distill_candidate(candidate: dict) -> Optional[ProposedLesson]:
            _check_cancelled(cancel_event)
            result = distill_lesson(candidate["text"], model_tier=reduce_tier)
            return _normalize_proposed_lesson(
                {
                    "distilled_text": result.distilled_text,
                    "category": result.suggested_category,
                    "tags": result.suggested_tags,
                    "source_locator": candidate["source_locator"],
                },
                model_name,
            )

        # Distill fallback candidates in parallel waves sized to the remaining
        # shortfall, so we never fire far more LLM calls than we can use.
        remaining = list(candidates)
        with ThreadPoolExecutor(max_workers=_max_workers(len(remaining))) as executor:
            while remaining and len(proposed) < target:
                _check_cancelled(cancel_event)
                wave_size = min(len(remaining), max(target - len(proposed), _max_workers(len(remaining))))
                wave, remaining = remaining[:wave_size], remaining[wave_size:]
                for lesson in executor.map(distill_candidate, wave):
                    if len(proposed) >= target:
                        break
                    if lesson and lesson.distilled_text.lower() not in seen:
                        proposed.append(lesson)
                        seen.add(lesson.distilled_text.lower())

    return proposed, len(chunks)


def upload_to_edith(
    takeaways: List[str],
    content: ExtractedContent,
    skip_distill: bool = False,
    per_item_delay_seconds: float = 0.3,
    db: Optional[MemoryPalaceDB] = None,
) -> int:
    """Distill raw takeaways and upload them to the lesson store.

    ``skip_distill`` is kept only for caller compatibility and must be False;
    raw, undistilled takeaways are no longer stored.
    """
    if skip_distill:
        raise ValueError("skip_distill is no longer supported; takeaways are always distilled.")
    db = db or MemoryPalaceDB()
    successes = 0

    for i, takeaway in enumerate(takeaways, 1):
        try:
            few_shot = db.get_few_shot_examples(count=3)
            result = distill_lesson(takeaway, few_shot_examples=few_shot)
            valid_result, _ = is_objective_lesson_text(result.distilled_text)
            if not valid_result:
                print(
                    f"  [{i}/{len(takeaways)}] SKIPPED: distillation output remained source-referential"
                )
                continue
            lesson = Lesson(
                distilled_text=result.distilled_text,
                metadata=LessonMetadata(
                    category=LessonCategory(result.suggested_category),
                    source="manual",
                    source_title=content.title,
                    source_ref=content.canonical_ref or content.source_ref,
                    source_type=content.source_type,
                    original_input=f"[{content.title}] {takeaway}",
                    distilled_by_model=config.memory_palace_primary_model or "unknown",
                    tags=result.suggested_tags + [content.source_type],
                ),
            )

            # Final guard: never persist placeholder/empty text. Prevents the '...' corruption
            # that produced empty newsletter Memory Palace sections.
            meaningful, reason = is_meaningful_lesson_text(lesson.distilled_text)
            if not meaningful:
                print(f"  [{i}/{len(takeaways)}] SKIPPED: non-meaningful lesson text ({reason})")
                continue

            db.add_lesson(lesson)
            label = lesson.distilled_text[:70]
            print(f"  [{i}/{len(takeaways)}] {label}...")
            successes += 1
            if per_item_delay_seconds > 0:
                time.sleep(per_item_delay_seconds)
        except Exception as exc:
            print(f"  [{i}/{len(takeaways)}] FAILED: {exc}")

    return successes


def upload_to_local_memory(content: ExtractedContent, takeaways: List[str]) -> str:
    """Upload the complete extracted source to local Memory Palace storage."""
    return save_source_copy(
        title=content.title,
        content=content.text,
        source_type=content.source_type,
        source_ref=content.canonical_ref or content.source_ref,
        model_name="LITELLM",
    )


def upload_to_knowledge_archive(content: ExtractedContent) -> str:
    """Upload a URL-backed content item to the Knowledge Archive."""
    from helper_functions.knowledge_archive_processor import process_article
    from helper_functions.knowledge_archive_scraper import ScrapedContent

    db = KnowledgeArchiveDB()
    source_ref = content.canonical_ref or content.source_ref
    if db.url_exists(source_ref):
        return "Already in Knowledge Archive (skipped)"

    scraped = ScrapedContent(
        content=content.text,
        title=content.title,
        author=None,
        publish_date=None,
        word_count=content.word_count,
    )

    entry = process_article(scraped, source_ref)
    db.add_entry(entry)
    tags_str = ", ".join(entry.metadata.tags) if entry.metadata.tags else "none"
    return f"Archived: {entry.metadata.title} (tags: {tags_str})"


def filter_duplicate_lessons(
    lessons: List[ProposedLesson],
    db: Optional[MemoryPalaceDB],
) -> tuple[List[ProposedLesson], int]:
    """Remove exact intra-batch and configured semantic store duplicates."""
    candidates = []
    skipped = 0
    seen = set()
    for lesson in lessons:
        normalized = " ".join(lesson.distilled_text.lower().split())
        if normalized in seen:
            skipped += 1
            continue
        seen.add(normalized)
        candidates.append(lesson)

    if db is None or not candidates:
        return candidates, skipped

    # Each semantic check is an embedding call plus a store scan; run them
    # concurrently and keep the original lesson order.
    with ThreadPoolExecutor(max_workers=_max_workers(len(candidates))) as executor:
        matches = list(
            executor.map(lambda item: db.check_duplicate(item.distilled_text), candidates)
        )
    unique = [lesson for lesson, match in zip(candidates, matches) if match is None]
    skipped += len(candidates) - len(unique)
    return unique, skipped


def prepare_link_preview(
    source: str,
    num_takeaways: Optional[int] = None,
    tier: Optional[str] = None,
    *,
    db: Optional[MemoryPalaceDB] = None,
    progress: ProgressCallback = None,
    cancel_event: Optional[threading.Event] = None,
) -> LinkPreview:
    """Extract a complete source and preview final, deduplicated lessons."""
    _check_cancelled(cancel_event)
    if "://" not in source and "." in source and "/" in source and not os.path.exists(source):
        source = f"https://{source}"
    input_type = detect_input_type(source)
    _report(progress, "Extracting complete source text")

    if input_type == InputType.YOUTUBE:
        content = extract_youtube(source)
    elif input_type == InputType.PDF:
        content = extract_pdf_url(source)
    elif input_type == InputType.URL:
        content = extract_article(source)
    else:
        content = extract_file(source)
    _check_cancelled(cancel_event)

    source_ref = content.canonical_ref or content.source_ref
    already_archived = False
    if input_type in {InputType.YOUTUBE, InputType.PDF, InputType.URL}:
        try:
            already_archived = KnowledgeArchiveDB().url_exists(source_ref)
        except Exception as exc:
            logger.warning("Could not check Knowledge Archive for %s: %s", source_ref, exc)

    target = num_takeaways or select_lesson_count(content.word_count)
    proposed, chunk_count = curate_proposed_lessons(
        content,
        target_count=target,
        map_tier=tier or str(_config_value("map_tier", "fast")),
        reduce_tier=str(_config_value("reduce_tier", "smart")),
        progress=progress,
        cancel_event=cancel_event,
    )
    _check_cancelled(cancel_event)
    _report(progress, "Checking the Memory Palace for duplicate lessons")
    proposed, duplicate_count = filter_duplicate_lessons(proposed, db)
    return LinkPreview(
        content=content,
        takeaways=[lesson.distilled_text for lesson in proposed],
        already_archived=already_archived,
        proposed_lessons=proposed,
        duplicate_count=duplicate_count,
        target_count=target,
        chunk_count=chunk_count,
    )


def save_link_preview(
    preview: LinkPreview,
    save_archive: bool = False,
    db: Optional[MemoryPalaceDB] = None,
) -> LinkSaveResult:
    """Persist a confirmed preview's curated lessons, source copy, and archive entry."""
    db = db or MemoryPalaceDB()
    save_time_duplicates = 0
    edith_count = 0
    if preview.proposed_lessons:
        proposed, save_time_duplicates = filter_duplicate_lessons(
            preview.proposed_lessons,
            db,
        )
        lessons = [
            Lesson(
                distilled_text=item.distilled_text,
                metadata=LessonMetadata(
                    category=LessonCategory(item.category),
                    source="link",
                    source_title=preview.content.title,
                    source_ref=preview.content.canonical_ref or preview.content.source_ref,
                    source_type=preview.content.source_type,
                    source_locator=item.source_locator,
                    original_input=(
                        f"[{preview.content.title} | {item.source_locator}] "
                        f"{item.distilled_text}"
                    ),
                    distilled_by_model=item.distilled_by_model or "unknown",
                    tags=list(dict.fromkeys([*item.tags, preview.content.source_type]))[:3],
                ),
            )
            for item in proposed
        ]
        edith_count = len(db.add_lessons(lessons))

    try:
        local_memory_status = upload_to_local_memory(preview.content, preview.takeaways)
    except Exception as exc:
        local_memory_status = f"Local Memory upload failed: {exc}"

    archive_status = "Archive skipped"
    if save_archive:
        if preview.already_archived:
            archive_status = "Already in Knowledge Archive (skipped)"
        else:
            try:
                archive_status = upload_to_knowledge_archive(preview.content)
            except Exception as exc:
                archive_status = f"Knowledge Archive failed: {exc}"

    return LinkSaveResult(
        edith_count=edith_count,
        local_memory_status=local_memory_status,
        archive_status=archive_status,
        duplicate_count=preview.duplicate_count + save_time_duplicates,
    )
