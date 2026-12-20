"""
Wiki Linter - periodic health checks for the wiki vault.

Checks: frontmatter completeness, wikilink validity, orphan pages,
source count consistency, confidence upgrades, stale tensions,
entity registry consistency.

Run weekly alongside newsletter cron, or on-demand via /lint.
"""
import logging
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional, Tuple

import yaml

from wiki.entities import EntityRegistry
from wiki.page_writer import PageWriter, _atomic_write, _count_sources_section

logger = logging.getLogger(__name__)

# Frontmatter schema (llm-wiki skill): title, type, created, updated, sources,
# tags, plus category for this vault. The pipeline writes the "updated" date
# as `last_updated`; skill-generated pages use `updated`. Either satisfies it.
REQUIRED_FRONTMATTER = {"title", "type", "category", "created", "sources", "tags"}
UPDATED_FIELDS = ("last_updated", "updated")
_AUTO_FIXABLE_FIELDS = {"created", "last_updated"}

_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---", re.DOTALL)
_SOURCES_SECTION_RE = re.compile(r"^## Sources[ \t]*\n(.*?)(?=^## |\Z)", re.DOTALL | re.MULTILINE)


def _count_source_lines(body: str) -> Optional[int]:
    """Count list items in the top-level ## Sources section (None if absent)."""
    if not _SOURCES_SECTION_RE.search(body):
        return None
    return _count_sources_section(body)


def _sub_in_frontmatter(
    text: str,
    pattern: str,
    repl: "str | Callable[[re.Match], str]",
) -> Tuple[str, int]:
    """Apply a single MULTILINE substitution inside the frontmatter block only."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return text, 0
    fm_new, n = re.subn(pattern, repl, match.group(1), count=1, flags=re.MULTILINE)
    if n == 0:
        return text, 0
    return text[:match.start(1)] + fm_new + text[match.end(1):], n


def _default_min_sources_medium() -> int:
    try:
        from config import wiki_config
        return int(getattr(wiki_config, "wiki_lint_min_sources_medium_confidence", 2))
    except Exception:
        return 2


@dataclass
class LintIssue:
    """A single lint finding."""

    page: str
    severity: Literal["high", "medium", "low"]
    category: str
    message: str
    auto_fixable: bool = False
    fixed: bool = False
    field_name: str = ""


@dataclass
class LintReport:
    """Complete lint report."""

    issues: List[LintIssue] = field(default_factory=list)
    pages_checked: int = 0
    auto_fixed: int = 0
    needs_review: List[str] = field(default_factory=list)

    @property
    def issue_count(self) -> int:
        return len(self.issues)

    @property
    def high_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "high")

    @property
    def medium_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "medium")


class WikiLinter:
    """
    Full wiki health checker.

    7 check categories:
    1. Frontmatter completeness
    2. Wikilink validity
    3. Orphan detection (0 inbound links)
    4. Source count consistency
    5. Confidence upgrades (low->medium when sources >= min_sources_medium)
    6. Stale tensions (>30 days unresolved) [placeholder for future]
    7. Entity registry consistency
    """

    def __init__(
        self,
        vault_root: Path,
        registry: EntityRegistry,
        page_writer: Optional[PageWriter] = None,
        min_sources_medium: Optional[int] = None,
    ) -> None:
        self.vault_root = vault_root
        self.registry = registry
        self.page_writer = page_writer or PageWriter(vault_root)
        self.min_sources_medium = (
            min_sources_medium if min_sources_medium is not None else _default_min_sources_medium()
        )

    def run(self, auto_fix: bool = True) -> LintReport:
        """Run all lint checks. Returns a report."""
        report = LintReport()

        pages = self._scan_all_pages()
        report.pages_checked = len(pages)

        for page_path in pages:
            report.issues.extend(self._check_frontmatter(page_path))
            report.issues.extend(self._check_source_count(page_path))
            report.issues.extend(self._check_confidence_upgrade(page_path))

        report.issues.extend(self._check_wikilinks(pages))
        report.issues.extend(self._detect_orphans(pages))
        report.issues.extend(self._check_registry_consistency(pages))

        if auto_fix:
            for issue in report.issues:
                if issue.auto_fixable and not issue.fixed:
                    self._auto_fix(issue)
                    if issue.fixed:
                        report.auto_fixed += 1

        report.needs_review = [
            i.page for i in report.issues
            if not i.auto_fixable and i.severity in ("high", "medium")
        ]

        logger.info(
            "Lint complete: %d pages, %d issues (%d auto-fixed, %d need review)",
            report.pages_checked,
            report.issue_count,
            report.auto_fixed,
            len(report.needs_review),
        )
        return report

    def _check_frontmatter(self, page_path: Path) -> List[LintIssue]:
        """Check that all required frontmatter fields are present."""
        issues = []
        metadata = self.page_writer.read_page_metadata(page_path)

        if metadata is None:
            issues.append(LintIssue(
                page=page_path.stem,
                severity="high",
                category="frontmatter",
                message="Missing or unparseable frontmatter",
            ))
            return issues

        # Check required fields
        text = page_path.read_text(encoding="utf-8")
        fm_match = _FRONTMATTER_RE.match(text)
        if fm_match:
            try:
                data = yaml.safe_load(fm_match.group(1)) or {}
            except yaml.YAMLError:
                data = {}
            if isinstance(data, dict):
                missing = sorted(REQUIRED_FRONTMATTER - set(data.keys()))
                if not any(f in data for f in UPDATED_FIELDS):
                    missing.append("last_updated")
                for field_name in missing:
                    issues.append(LintIssue(
                        page=page_path.stem,
                        severity="medium",
                        category="frontmatter",
                        message=f"Missing frontmatter field: {field_name}",
                        auto_fixable=field_name in _AUTO_FIXABLE_FIELDS,
                        field_name=field_name,
                    ))

        return issues

    def _check_wikilinks(self, pages: List[Path]) -> List[LintIssue]:
        """Check that all wikilinks resolve to existing pages."""
        issues = []
        wikilink_pattern = re.compile(r"\[\[([^\]|]+?)(?:\|[^\]]+?)?\]\]")

        # Build set of known page slugs
        known_slugs = set()
        for page in pages:
            known_slugs.add(page.stem)
            try:
                known_slugs.add(str(page.relative_to(self.vault_root / "wiki").with_suffix("")))
            except ValueError:
                pass
            # Also add display-name-style references
            known_slugs.add(page.stem.replace("-", " ").lower())

        for page_path in pages:
            content = page_path.read_text(encoding="utf-8")
            for match in wikilink_pattern.finditer(content):
                target = match.group(1).strip()
                target_slug = target.lower().replace(" ", "-")
                target_lower = target.lower()

                if target_slug not in known_slugs and target_lower not in known_slugs and target not in known_slugs:
                    issues.append(LintIssue(
                        page=page_path.stem,
                        severity="low",
                        category="wikilink",
                        message=f"Broken wikilink: [[{target}]]",
                    ))

        return issues

    def _detect_orphans(self, pages: List[Path]) -> List[LintIssue]:
        """Find pages with zero inbound wikilinks."""
        issues = []
        wikilink_pattern = re.compile(r"\[\[([^\]|]+?)(?:\|[^\]]+?)?\]\]")

        # Count inbound links per page
        inbound_counts: Dict[str, int] = {p.stem: 0 for p in pages}

        # Also scan navigation files at wiki/ root (e.g., index.md). These link
        # to every page but are not themselves candidates for orphan status.
        nav_files = [p for p in (self.vault_root / "wiki").glob("*.md") if p.is_file()]
        sources = list(pages) + nav_files

        for page_path in sources:
            content = page_path.read_text(encoding="utf-8")
            for match in wikilink_pattern.finditer(content):
                target = match.group(1).strip().lower().replace(" ", "-")
                if "/" in target:
                    target = Path(target).stem
                if target in inbound_counts and target != page_path.stem:
                    inbound_counts[target] += 1

        for slug, count in inbound_counts.items():
            if count == 0:
                issues.append(LintIssue(
                    page=slug,
                    severity="low",
                    category="orphan",
                    message="Orphan page: no inbound wikilinks",
                ))

        return issues

    def _check_source_count(self, page_path: Path) -> List[LintIssue]:
        """Verify sources count in frontmatter matches actual source list."""
        issues = []
        metadata = self.page_writer.read_page_metadata(page_path)
        if metadata is None:
            return issues

        body = self.page_writer.read_page_body(page_path)
        # Count source entries in the top-level ## Sources section
        actual_count = _count_source_lines(body)
        if actual_count is not None:
            if actual_count != metadata.sources and actual_count > 0:
                issues.append(LintIssue(
                    page=page_path.stem,
                    severity="low",
                    category="source_count",
                    message=f"Source count mismatch: frontmatter says {metadata.sources}, "
                            f"actual list has {actual_count}",
                    auto_fixable=True,
                ))

        return issues

    def _check_confidence_upgrade(self, page_path: Path) -> List[LintIssue]:
        """Check if low-confidence pages can be upgraded."""
        issues = []
        metadata = self.page_writer.read_page_metadata(page_path)
        if metadata is None:
            return issues

        text = page_path.read_text(encoding="utf-8")
        fm_match = re.match(r"^---\n(.*?)\n---", text, re.DOTALL)
        has_confidence = bool(fm_match and re.search(r"^confidence:", fm_match.group(1), re.MULTILINE))
        if not has_confidence:
            return issues

        if metadata.confidence == "low" and metadata.sources >= self.min_sources_medium:
            issues.append(LintIssue(
                page=page_path.stem,
                severity="low",
                category="confidence",
                message=f"Eligible for upgrade: {metadata.sources} sources, still confidence=low",
                auto_fixable=True,
            ))

        return issues

    def _check_registry_consistency(self, pages: List[Path]) -> List[LintIssue]:
        """Check that all pages have matching registry entries."""
        issues = []
        registered_slugs = set(self.registry.get_all_slugs())

        for page_path in pages:
            if page_path.stem not in registered_slugs:
                issues.append(LintIssue(
                    page=page_path.stem,
                    severity="medium",
                    category="registry",
                    message="Page exists but has no entity registry entry",
                ))

        return issues

    def _auto_fix(self, issue: LintIssue) -> None:
        """Attempt to auto-fix a lint issue."""
        if issue.category == "source_count":
            self._fix_source_count(issue)
        elif issue.category == "confidence":
            self._fix_confidence_upgrade(issue)
        elif issue.category == "frontmatter" and issue.field_name in _AUTO_FIXABLE_FIELDS:
            self._fix_missing_date_field(issue)

    def _fix_source_count(self, issue: LintIssue) -> None:
        """Fix source count mismatch in frontmatter.

        Handles both int (`sources: 1`) and inline list (`sources: []`,
        `sources: ["x"]`) frontmatter formats. PageWriter writes the int form;
        older skill-generated pages use the list form. Only the frontmatter is
        edited, never body text.
        """
        page_path = self._find_page(issue.page)
        if not page_path:
            return

        text = page_path.read_text(encoding="utf-8")
        body = self.page_writer.read_page_body(page_path)

        actual_count = _count_source_lines(body)
        if actual_count is None:
            return

        # Try int form first (sources: N), then inline list form (sources: [...])
        new_text, n = _sub_in_frontmatter(
            text, r"^sources:[ \t]*\d+[ \t]*$", f"sources: {actual_count}"
        )
        if n == 0:
            new_text, n = _sub_in_frontmatter(
                text, r"^sources:[ \t]*\[.*?\][ \t]*$", f"sources: {actual_count}"
            )
        if n > 0:
            _atomic_write(page_path, new_text)
            issue.fixed = True

    def _fix_confidence_upgrade(self, issue: LintIssue) -> None:
        """Upgrade confidence from low to medium (frontmatter only)."""
        page_path = self._find_page(issue.page)
        if not page_path:
            return

        text = page_path.read_text(encoding="utf-8")
        new_text, n = _sub_in_frontmatter(
            text, r"^(confidence:[ \t]*)['\"]?low['\"]?[ \t]*$", r"\g<1>medium"
        )
        if n > 0:
            _atomic_write(page_path, new_text)
            issue.fixed = True

    def _fix_missing_date_field(self, issue: LintIssue) -> None:
        """Add a missing `created` or `last_updated` date to the frontmatter."""
        page_path = self._find_page(issue.page)
        if not page_path:
            return

        text = page_path.read_text(encoding="utf-8")
        match = _FRONTMATTER_RE.match(text)
        if not match:
            return

        value = date.today().isoformat()
        if issue.field_name == "created":
            # Best available creation date is the last update date, if any
            metadata = self.page_writer.read_page_metadata(page_path)
            if metadata and metadata.last_updated:
                value = metadata.last_updated
        elif issue.field_name != "last_updated":
            return

        fm_text = match.group(1)
        if re.search(rf"^{re.escape(issue.field_name)}:", fm_text, re.MULTILINE):
            return
        new_fm = fm_text.rstrip("\n") + f"\n{issue.field_name}: '{value}'"
        _atomic_write(page_path, text[:match.start(1)] + new_fm + text[match.end(1):])
        issue.fixed = True

    def _find_page(self, slug: str) -> Optional[Path]:
        """Find a page path by slug across all wiki directories."""
        for subdir in ["concepts", "entities", "summaries"]:
            page_path = self.vault_root / "wiki" / subdir / f"{slug}.md"
            if page_path.exists():
                return page_path
        return None

    def _scan_all_pages(self) -> List[Path]:
        """Find all wiki pages."""
        pages = []
        for subdir in ["concepts", "entities", "summaries"]:
            dir_path = self.vault_root / "wiki" / subdir
            if dir_path.exists():
                pages.extend(dir_path.rglob("*.md"))
        return pages


def format_lint_telegram(report: LintReport) -> str:
    """Format lint report for Telegram message."""
    lines = [
        "Wiki Lint Report",
        f"  Pages checked: {report.pages_checked}",
        f"  Issues found: {report.issue_count}",
        f"  Auto-fixed: {report.auto_fixed}",
        f"  Needs review: {len(report.needs_review)}",
    ]

    if report.high_count > 0:
        lines.append(f"  HIGH severity: {report.high_count}")

    if report.needs_review:
        lines.append("")
        lines.append("Pages needing review:")
        for page in report.needs_review[:10]:
            lines.append(f"  - {page}")

    return "\n".join(lines)
