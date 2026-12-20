"""
Page Writer for the LLM Wiki.

Assembles and updates individual wiki pages. Handles YAML frontmatter
rendering, section manipulation, and XML diff application from the
chairman's update instructions. All file writes are atomic.
"""
import logging
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, List, Literal, Optional

import yaml

logger = logging.getLogger(__name__)

ConfidenceLevel = Literal["high", "medium", "low"]


@dataclass(frozen=True)
class PageMetadata:
    """YAML frontmatter for a wiki page."""

    title: str
    entity_type: Literal["concept", "person", "source", "analysis"]
    category: str
    tags: tuple = ()
    sources: int = 0
    people: tuple = ()
    last_updated: str = ""
    confidence: ConfidenceLevel = "low"
    wiki_version: int = 1
    created: str = ""


# Elements the chairman's XML diff may contain. Only these are treated as
# markup; everything else (e.g. "R&D", "<->") is escaped as text before parsing.
_XML_DIFF_TAGS = (
    "wiki_update",
    "update_frontmatter",
    "section",
    "subsection",
    "add_item",
    "sources",
    "last_updated",
    "people",
    "tags",
    "confidence",
    "wiki_version",
)
_XML_TAG_RE = re.compile(
    r"</?(?:" + "|".join(_XML_DIFF_TAGS) + r")(?:\s+[^<>]*?)?\s*/?>"
)
_BARE_AMP_RE = re.compile(r"&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);)")
_FENCE_RE = re.compile(r"^```[\w-]*[ \t]*\n(.*?)\n?```[ \t]*$", re.DOTALL)
_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---[ \t]*(?:\n|\Z)", re.DOTALL)
_ADD_PREFIX_RE = re.compile(r"^ADD\b\s*")
_CONFIDENCE_LEVELS = ("high", "medium", "low")


class PageWriter:
    """Assembles and updates individual wiki pages."""

    def __init__(self, vault_root: Path) -> None:
        self.vault_root = vault_root

    def create_page(
        self,
        page_path: Path,
        metadata: PageMetadata,
        content_markdown: str,
    ) -> None:
        """
        Create a new wiki page from chairman output.

        The content_markdown is the full page body (everything after frontmatter)
        as produced by the chairman. We prepend the rendered frontmatter.
        """
        frontmatter = self.render_frontmatter(metadata)
        full_content = f"{frontmatter}\n{content_markdown.strip()}\n"

        page_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(page_path, full_content)
        logger.info("Created wiki page: %s", page_path.name)

    def create_page_from_full_markdown(
        self,
        page_path: Path,
        full_markdown: str,
    ) -> None:
        """
        Write a complete page (frontmatter + body) as-is from chairman output.
        Used during migration where the chairman produces the complete page.
        """
        page_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(page_path, full_markdown.strip() + "\n")
        logger.info("Created wiki page (full): %s", page_path.name)

    @staticmethod
    def clean_chairman_page(raw_output: str) -> Optional[str]:
        """
        Normalize chairman page output and return the body without frontmatter.

        Strips a surrounding ```markdown fence and any frontmatter block the
        chairman wrote (callers render frontmatter from known values instead).
        Returns None when the output is empty or has no "## " sections.
        """
        text = (raw_output or "").strip()
        fence = _FENCE_RE.match(text)
        if fence:
            text = fence.group(1).strip()

        fm = _FRONTMATTER_RE.match(text)
        if fm:
            text = text[fm.end():].strip()

        if not text or not re.search(r"^##[ \t]+\S", text, re.MULTILINE):
            return None
        return text

    @staticmethod
    def ensure_source_link(body: str, source_slug: str) -> str:
        """Make sure the page body's ## Sources section links to source_slug."""
        if not source_slug:
            return body
        link = f"[[{source_slug}]]"
        if link in body:
            return body
        match = re.search(r"^## Sources[ \t]*$\n?", body, re.MULTILINE)
        if not match:
            return body.rstrip() + f"\n\n## Sources\n- {link}\n"
        start = match.end()
        next_section = re.search(r"^## ", body[start:], re.MULTILINE)
        end = start + next_section.start() if next_section else len(body)
        # Drop template placeholder links the chairman may have copied verbatim
        section = re.sub(r"^- \[\[source-slug-\d+\]\][ \t]*\n?", "", body[start:end], flags=re.MULTILINE)
        section = section.rstrip()
        section = (section + "\n" if section else "") + f"- {link}\n"
        tail = body[end:]
        return body[:start] + section + ("\n" + tail if tail else "")

    def update_page(
        self,
        page_path: Path,
        xml_diff: str,
    ) -> bool:
        """
        Apply an XML diff from the chairman to an existing page.

        The chairman produces structured XML describing what to add/change.
        This method parses that XML and applies changes surgically,
        preserving existing content.

        Returns True if changes were applied, False if parsing failed.
        """
        if not page_path.exists():
            logger.warning("Cannot update non-existent page: %s", page_path)
            return False

        existing = page_path.read_text(encoding="utf-8")

        try:
            updated = self._apply_xml_diff(existing, xml_diff)
        except (ET.ParseError, ValueError, TypeError):
            logger.exception("Failed to apply XML diff for %s", page_path.name)
            return False

        if updated != existing:
            _atomic_write(page_path, updated)
            logger.info("Updated wiki page: %s", page_path.name)
            return True

        return False

    def _apply_xml_diff(self, existing_md: str, xml_diff: str) -> str:
        """
        Parse the chairman's XML diff and apply it to the existing markdown.

        Handles: frontmatter updates, section item additions, subsection additions.
        """
        # Extract the <wiki_update> block from potentially mixed content
        match = re.search(r"<wiki_update>(.*?)</wiki_update>", xml_diff, re.DOTALL)
        if not match:
            logger.warning("No <wiki_update> block found in chairman output")
            return existing_md

        xml_content = _escape_xml_text(f"<wiki_update>{match.group(1)}</wiki_update>")
        root = ET.fromstring(xml_content)

        result = existing_md

        # Apply section updates first so the frontmatter source count can be
        # reconciled against the resulting ## Sources list.
        for section_elem in root.findall("section"):
            section_name = (section_elem.get("name", "") or "").strip()
            if section_name:
                result = self._update_section(result, section_name, section_elem)

        fm_elem = root.find("update_frontmatter")
        if fm_elem is not None:
            result = self._update_frontmatter(result, fm_elem)

        return result

    def _update_frontmatter(self, md: str, fm_elem: ET.Element) -> str:
        """Update YAML frontmatter fields based on XML instructions."""
        fm_match = re.match(r"^---\n(.*?)\n---", md, re.DOTALL)
        if not fm_match:
            return md

        fm_text = fm_match.group(1)
        try:
            fm_data = yaml.safe_load(fm_text) or {}
        except yaml.YAMLError:
            return md
        if not isinstance(fm_data, dict):
            return md

        # Process each frontmatter instruction
        for child in fm_elem:
            tag = child.tag
            text = (child.text or "").strip()

            if tag == "sources" and "INCREMENT" in text:
                raw_sources = fm_data.get("sources", 0)
                if isinstance(raw_sources, list):
                    # List form tracks source slugs; the Sources section gets the
                    # new link, so leave the list for lint to reconcile.
                    continue
                listed = _count_sources_section(md[fm_match.end():])
                # Match the ## Sources list (what lint enforces); a duplicate
                # source link that was deduped must not inflate the count.
                fm_data["sources"] = listed if listed else _coerce_int(raw_sources) + 1
            elif tag == "last_updated":
                fm_data["last_updated"] = text or date.today().isoformat()
            elif tag in ("people", "tags") and text.startswith("ADD"):
                additions = [
                    item.strip()
                    for item in _ADD_PREFIX_RE.sub("", text).split(",")
                    if item.strip()
                ]
                existing = _coerce_str_list(fm_data.get(tag))
                fm_data[tag] = list(dict.fromkeys(existing + additions))
            elif tag == "confidence":
                if text.lower() in _CONFIDENCE_LEVELS:
                    fm_data["confidence"] = text.lower()
            elif tag == "wiki_version":
                fm_data["wiki_version"] = _coerce_int(fm_data.get("wiki_version"), 1) + 1

        # Rebuild frontmatter
        new_fm = yaml.dump(fm_data, default_flow_style=False, allow_unicode=True, sort_keys=False)
        return f"---\n{new_fm.strip()}\n---{md[fm_match.end():]}"

    def _update_section(self, md: str, section_name: str, section_elem: ET.Element) -> str:
        """Add items to a named section in the markdown."""
        section_re = re.compile(rf"^## {re.escape(section_name)}[ \t]*$\n?", re.MULTILINE)
        section_match = section_re.search(md)
        if not section_match:
            # Section doesn't exist - insert it before ## Sources, else append
            sources_match = re.search(r"^## Sources[ \t]*$", md, re.MULTILINE)
            new_section = f"## {section_name}\n"
            if sources_match:
                md = md[:sources_match.start()] + new_section + "\n" + md[sources_match.start():]
            else:
                md = md.rstrip("\n") + "\n\n" + new_section
            section_match = section_re.search(md)

        if not section_match:
            return md

        # Find the end of this section (next "## " heading or end of file)
        section_start = section_match.end()
        if not md[section_match.start():section_start].endswith("\n"):
            md = md[:section_start] + "\n" + md[section_start:]
            section_start += 1
        next_section = re.search(r"^## ", md[section_start:], re.MULTILINE)
        section_end = section_start + next_section.start() if next_section else len(md)

        section_content = md[section_start:section_end]

        # Process subsections
        for subsection_elem in section_elem.findall("subsection"):
            sub_name = (subsection_elem.get("name", "") or "").strip()
            if not sub_name:
                continue

            new_items = ""
            for item in subsection_elem.findall("add_item"):
                item_text = (item.text or "").strip()
                if item_text and item_text not in section_content and item_text not in new_items:
                    new_items += f"- {item_text}\n"
            if not new_items:
                continue

            sub_re = re.compile(rf"^### {re.escape(sub_name)}[ \t]*$\n?", re.MULTILINE)
            sub_match = sub_re.search(section_content)
            if sub_match:
                sub_start = sub_match.end()
                next_sub = re.search(r"^#{1,3} ", section_content[sub_start:], re.MULTILINE)
                sub_end = sub_start + next_sub.start() if next_sub else len(section_content)
                before = section_content[:sub_end].rstrip()
                after = section_content[sub_end:]
                section_content = before + "\n" + new_items + ("\n" if after else "") + after
            else:
                # Missing subsection: create it at the end of the section
                body = section_content.rstrip()
                prefix = body + "\n\n" if body else "\n"
                section_content = prefix + f"### {sub_name}\n" + new_items

        # Process direct add_item children (not in subsections)
        new_items = ""
        for item in section_elem.findall("add_item"):
            item_text = (item.text or "").strip()
            if item_text and item_text not in section_content and item_text not in new_items:
                new_items += f"- {item_text}\n"

        if new_items:
            body = section_content.rstrip()
            section_content = (body + "\n" if body else "") + new_items

        tail = md[section_end:]
        if tail and not section_content.endswith("\n\n"):
            section_content = section_content.rstrip("\n") + "\n\n"
        return md[:section_start] + section_content + tail

    def render_frontmatter(self, metadata: PageMetadata) -> str:
        """Render YAML frontmatter from PageMetadata."""
        today = date.today().isoformat()
        fm = {
            "title": metadata.title,
            "type": metadata.entity_type,
            "category": metadata.category,
            "tags": list(metadata.tags),
            "sources": metadata.sources,
            "people": list(metadata.people),
            "created": metadata.created or metadata.last_updated or today,
            "last_updated": metadata.last_updated or today,
            "confidence": metadata.confidence,
            "wiki_version": metadata.wiki_version,
        }
        rendered = yaml.dump(fm, default_flow_style=False, allow_unicode=True, sort_keys=False)
        return f"---\n{rendered.strip()}\n---\n"

    def read_page_metadata(self, page_path: Path) -> Optional[PageMetadata]:
        """Read and parse frontmatter from an existing page.

        Returns None if the frontmatter is missing, unparseable, or not a
        mapping. Field types are coerced so callers can rely on str/tuple/int.
        """
        if not page_path.exists():
            return None

        text = page_path.read_text(encoding="utf-8")
        fm_match = re.match(r"^---\n(.*?)\n---", text, re.DOTALL)
        if not fm_match:
            return None

        try:
            data = yaml.safe_load(fm_match.group(1)) or {}
            if not isinstance(data, dict):
                logger.warning("Frontmatter is not a mapping: %s", page_path)
                return None

            raw_sources = data.get("sources", 0)
            if isinstance(raw_sources, list):
                source_count = len(raw_sources)
            elif isinstance(raw_sources, bool):
                source_count = int(raw_sources)
            elif isinstance(raw_sources, int):
                source_count = max(0, raw_sources)
            elif raw_sources:
                source_count = 1
            else:
                source_count = 0

            raw_type = _coerce_str(data.get("type")) or "concept"
            entity_type = {
                "entity": "person",
                "summary": "source",
            }.get(raw_type, raw_type)

            confidence = _coerce_str(data.get("confidence")).lower() or "low"

            return PageMetadata(
                title=_coerce_str(data.get("title")) or page_path.stem,
                entity_type=entity_type,
                category=_coerce_str(data.get("category")),
                tags=tuple(_coerce_str_list(data.get("tags"))),
                sources=source_count,
                people=tuple(_coerce_str_list(data.get("people"))),
                last_updated=_coerce_str(data.get("last_updated") or data.get("updated")),
                confidence=confidence,
                wiki_version=_coerce_int(data.get("wiki_version"), 1),
                created=_coerce_str(data.get("created")),
            )
        except (yaml.YAMLError, TypeError, ValueError):
            logger.exception("Failed to parse frontmatter: %s", page_path)
            return None

    def read_page_body(self, page_path: Path) -> str:
        """Read page content without frontmatter."""
        if not page_path.exists():
            return ""

        text = page_path.read_text(encoding="utf-8")
        fm_match = re.match(r"^---\n.*?\n---\n?", text, re.DOTALL)
        if fm_match:
            return text[fm_match.end():]
        return text

    def get_one_line_summary(self, page_path: Path) -> str:
        """Extract Core Idea section as a one-line summary for index.md."""
        body = self.read_page_body(page_path)
        # Find ## Core Idea section (anchored so "### Core Idea" does not match)
        match = re.search(
            r"^## Core Idea[ \t]*\n(.*?)(?=^## |\Z)", body, re.DOTALL | re.MULTILINE
        )
        if match:
            summary = match.group(1).strip()
            # Take first sentence
            first_sentence = summary.split(". ")[0].strip()
            if first_sentence and not first_sentence.endswith("."):
                first_sentence += "."
            if first_sentence:
                return first_sentence[:200]
        return page_path.stem.replace("-", " ").title()


def _count_sources_section(body: str) -> int:
    """Count list items in the top-level ## Sources section (0 if absent)."""
    match = re.search(r"^## Sources[ \t]*\n(.*?)(?=^## |\Z)", body, re.DOTALL | re.MULTILINE)
    if not match:
        return 0
    return sum(1 for line in match.group(1).split("\n") if line.strip().startswith("-"))


def _escape_xml_text(xml_content: str) -> str:
    """Escape text between known diff elements so stray & or < cannot break parsing."""
    parts: List[str] = []
    pos = 0
    for tag in _XML_TAG_RE.finditer(xml_content):
        parts.append(_escape_text(xml_content[pos:tag.start()]))
        parts.append(_BARE_AMP_RE.sub("&amp;", tag.group(0)))
        pos = tag.end()
    parts.append(_escape_text(xml_content[pos:]))
    return "".join(parts)


def _escape_text(text: str) -> str:
    text = _BARE_AMP_RE.sub("&amp;", text)
    return text.replace("<", "&lt;").replace(">", "&gt;")


def _coerce_str(value: Any) -> str:
    """Coerce a YAML scalar to a stripped string ('' for None)."""
    if value is None:
        return ""
    if isinstance(value, (date, datetime)):
        return value.isoformat()[:10]
    return str(value).strip()


def _coerce_str_list(value: Any) -> List[str]:
    """Coerce a YAML value to a list of non-empty strings (None -> [])."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        items = value
    elif isinstance(value, str):
        items = value.split(",") if "," in value else [value]
    else:
        items = [value]
    return [s for s in (_coerce_str(v) for v in items if not isinstance(v, (dict, list))) if s]


def _coerce_int(value: Any, default: int = 0) -> int:
    """Coerce a YAML value to int, falling back to default."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def _atomic_write(path: Path, content: str) -> None:
    """Write content to file atomically via a unique temp file + rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
