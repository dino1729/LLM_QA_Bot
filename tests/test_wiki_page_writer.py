"""Tests for wiki.page_writer - PageWriter and page operations."""
import pytest

from wiki.page_writer import PageMetadata, PageWriter, _atomic_write


SAMPLE_PAGE = """---
title: Compound Interest
type: concept
category: wealth-and-investing
tags: [finance, patience]
sources: 3
people: [Warren Buffett]
last_updated: '2026-04-14'
confidence: medium
wiki_version: 1
---

# Compound Interest

## Core Idea
The exponential growth of returns reinvested over time.

## Key Insights
- [[Warren Buffett]]: Time in the market beats timing the market
- Compounding works in knowledge too, not just finance

## Connections

### Related
- [[Long-Term Thinking]] - patience enables compounding

### Tensions
- [[Active Trading]] - argues for market timing

### Applied In
- Dollar cost averaging

## Sources
- [[src-sahil-bloom-2026-03]]
- [[src-fs-brain-food-2026-02]]
- [[src-nzs-2026-01]]
"""


class TestPageMetadata:
    def test_frozen_dataclass(self):
        meta = PageMetadata(
            title="Test", entity_type="concept", category="test"
        )
        with pytest.raises(AttributeError):
            meta.title = "Changed"  # type: ignore


class TestPageWriter:
    @pytest.fixture
    def vault(self, tmp_path):
        vault = tmp_path / "vault"
        vault.mkdir()
        (vault / "wiki" / "concepts").mkdir(parents=True)
        return vault

    @pytest.fixture
    def writer(self, vault):
        return PageWriter(vault)

    def test_create_page(self, writer, vault):
        metadata = PageMetadata(
            title="Test Concept",
            entity_type="concept",
            category="strategy",
            tags=("strategy", "test"),
            sources=1,
            last_updated="2026-04-14",
            confidence="low",
        )
        page_path = vault / "wiki" / "concepts" / "test-concept.md"
        writer.create_page(page_path, metadata, "# Test Concept\n\n## Core Idea\nA test.")

        assert page_path.exists()
        content = page_path.read_text()
        assert "title: Test Concept" in content
        assert "type: concept" in content
        assert "## Core Idea" in content

    def test_create_page_from_full_markdown(self, writer, vault):
        page_path = vault / "wiki" / "concepts" / "full.md"
        writer.create_page_from_full_markdown(page_path, SAMPLE_PAGE)

        assert page_path.exists()
        content = page_path.read_text()
        assert "Compound Interest" in content

    def test_read_page_metadata(self, writer, vault):
        page_path = vault / "wiki" / "concepts" / "test.md"
        page_path.write_text(SAMPLE_PAGE)

        metadata = writer.read_page_metadata(page_path)
        assert metadata is not None
        assert metadata.title == "Compound Interest"
        assert metadata.entity_type == "concept"
        assert metadata.sources == 3
        assert metadata.confidence == "medium"
        assert "Warren Buffett" in metadata.people

    def test_read_page_body(self, writer, vault):
        page_path = vault / "wiki" / "concepts" / "test.md"
        page_path.write_text(SAMPLE_PAGE)

        body = writer.read_page_body(page_path)
        assert "## Core Idea" in body
        assert "---" not in body  # Frontmatter stripped

    def test_get_one_line_summary(self, writer, vault):
        page_path = vault / "wiki" / "concepts" / "test.md"
        page_path.write_text(SAMPLE_PAGE)

        summary = writer.get_one_line_summary(page_path)
        assert "exponential growth" in summary.lower()
        assert len(summary) <= 200

    def test_read_nonexistent_page(self, writer, vault):
        assert writer.read_page_metadata(vault / "nope.md") is None
        assert writer.read_page_body(vault / "nope.md") == ""

    def test_update_page_with_xml_diff(self, writer, vault):
        page_path = vault / "wiki" / "concepts" / "test.md"
        page_path.write_text(SAMPLE_PAGE)

        xml_diff = """
        <wiki_update>
          <update_frontmatter>
            <sources>INCREMENT by 1</sources>
            <last_updated>2026-04-15</last_updated>
          </update_frontmatter>
          <section name="Key Insights">
            <add_item>New insight about [[Patience]] from latest article</add_item>
          </section>
          <section name="Sources">
            <add_item>[[src-new-source-2026-04]]</add_item>
          </section>
        </wiki_update>
        """

        result = writer.update_page(page_path, xml_diff)
        assert result is True

        updated = page_path.read_text()
        assert "sources: 4" in updated  # Incremented from 3
        assert "New insight about [[Patience]]" in updated
        assert "[[src-new-source-2026-04]]" in updated

    def test_update_page_no_xml_block(self, writer, vault):
        page_path = vault / "wiki" / "concepts" / "test.md"
        page_path.write_text(SAMPLE_PAGE)

        result = writer.update_page(page_path, "no xml here")
        assert result is False  # No changes

    def test_update_page_nonexistent(self, writer, vault):
        result = writer.update_page(vault / "nope.md", "<wiki_update></wiki_update>")
        assert result is False

    def test_render_frontmatter(self, writer):
        metadata = PageMetadata(
            title="Test",
            entity_type="concept",
            category="strategy",
            tags=("a", "b"),
            sources=2,
            last_updated="2026-04-14",
            confidence="high",
        )
        fm = writer.render_frontmatter(metadata)
        assert fm.startswith("---\n")
        assert fm.endswith("---\n")
        assert "title: Test" in fm


class TestAtomicWrite:
    def test_writes_content(self, tmp_path):
        path = tmp_path / "test.md"
        _atomic_write(path, "hello world")
        assert path.read_text() == "hello world"

    def test_no_tmp_file_remains(self, tmp_path):
        path = tmp_path / "test.md"
        _atomic_write(path, "hello")
        assert not (tmp_path / "test.tmp").exists()


class TestXmlDiffEscaping:
    @pytest.fixture
    def page(self, tmp_path):
        path = tmp_path / "page.md"
        path.write_text(SAMPLE_PAGE)
        return path

    @pytest.mark.parametrize("item", ["R&D spending drives growth", "[[a|A]] <-> [[b|B]]: analogy"])
    def test_special_chars_in_items_do_not_break_parse(self, tmp_path, page, item):
        writer = PageWriter(tmp_path)
        diff = (
            "<wiki_update><section name=\"Key Insights\">"
            f"<add_item>{item}</add_item></section></wiki_update>"
        )
        assert writer.update_page(page, diff) is True
        assert f"- {item}" in page.read_text()

    def test_ampersand_in_section_attribute(self, tmp_path, page):
        writer = PageWriter(tmp_path)
        diff = '<wiki_update><section name="R&D Notes"><add_item>x</add_item></section></wiki_update>'
        assert writer.update_page(page, diff) is True
        assert "## R&D Notes" in page.read_text()


class TestSectionAnchoring:
    def test_subsection_named_sources_is_not_the_sources_section(self, tmp_path):
        md = (
            "---\ntitle: X\nsources: 1\n---\n# X\n\n## Connections\n\n### Sources\n- inner\n\n"
            "## Sources\n- [[src-a]]\n"
        )
        path = tmp_path / "x.md"
        path.write_text(md)
        writer = PageWriter(tmp_path)
        diff = '<wiki_update><section name="Sources"><add_item>[[src-b]]</add_item></section></wiki_update>'
        writer.update_page(path, diff)
        text = path.read_text()
        sources_section = text.split("\n## Sources\n", 1)[1]
        assert "[[src-b]]" in sources_section
        assert text.index("[[src-b]]") > text.index("\n## Sources\n")

    def test_section_end_found_without_blank_line(self, tmp_path):
        md = "---\ntitle: X\n---\n# X\n\n## Key Insights\n## Sources\n- [[src-a]]\n"
        path = tmp_path / "x.md"
        path.write_text(md)
        writer = PageWriter(tmp_path)
        diff = '<wiki_update><section name="Key Insights"><add_item>new</add_item></section></wiki_update>'
        writer.update_page(path, diff)
        text = path.read_text()
        insights = text.split("## Key Insights\n", 1)[1].split("## Sources", 1)[0]
        assert "- new" in insights
        assert "- [[src-a]]\n" == text.split("## Sources\n", 1)[1]

    def test_missing_subsection_is_created(self, tmp_path):
        path = tmp_path / "x.md"
        path.write_text(SAMPLE_PAGE.replace("### Tensions\n- [[Active Trading]] - argues for market timing\n\n", ""))
        writer = PageWriter(tmp_path)
        diff = (
            '<wiki_update><section name="Connections"><subsection name="Tensions">'
            "<add_item>[[x|X]] - pulls the other way</add_item></subsection></section></wiki_update>"
        )
        assert writer.update_page(path, diff) is True
        text = path.read_text()
        connections = text.split("## Connections\n", 1)[1].split("\n## Sources", 1)[0]
        assert "### Tensions\n- [[x|X]] - pulls the other way" in connections

    def test_core_idea_summary_ignores_h3(self, tmp_path):
        path = tmp_path / "x.md"
        path.write_text("---\ntitle: X\n---\n### Core Idea\nwrong.\n\n## Core Idea\nRight one. More.\n")
        assert PageWriter(tmp_path).get_one_line_summary(path) == "Right one."


class TestFrontmatterTypeNormalization:
    def _write(self, tmp_path, fm):
        path = tmp_path / "x.md"
        path.write_text(f"---\n{fm}\n---\n# X\n\n## Sources\n- [[a]]\n- [[b]]\n")
        return path

    def test_list_sources_and_scalar_tags(self, tmp_path):
        path = self._write(tmp_path, "title: X\nsources: [a]\ntags: ai\npeople: Ada Lovelace")
        writer = PageWriter(tmp_path)
        diff = (
            "<wiki_update><update_frontmatter><sources>INCREMENT by 1</sources>"
            "<tags>ADD ml</tags><people>ADD Addison Lee</people></update_frontmatter></wiki_update>"
        )
        assert writer.update_page(path, diff) is True
        meta = writer.read_page_metadata(path)
        assert meta.tags == ("ai", "ml")
        assert meta.people == ("Ada Lovelace", "Addison Lee")

    def test_increment_matches_sources_section(self, tmp_path):
        path = self._write(tmp_path, "title: X\nsources: 5")
        writer = PageWriter(tmp_path)
        diff = "<wiki_update><update_frontmatter><sources>INCREMENT by 1</sources></update_frontmatter></wiki_update>"
        writer.update_page(path, diff)
        assert writer.read_page_metadata(path).sources == 2


class TestReadPageMetadataMalformed:
    @pytest.mark.parametrize(
        "fm",
        [
            "title: X\ntags:",
            "title: 1984\ntype: concept",
            "title: Yes",
            "title: Null",
            "title: X\ntags: [ai, 2024]",
            "title: X\nsources: many",
            "title: X\ncategory: 2024\nwiki_version: two",
        ],
    )
    def test_coerces_types(self, tmp_path, fm):
        path = tmp_path / "page.md"
        path.write_text(f"---\n{fm}\n---\n# Body\n")
        meta = PageWriter(tmp_path).read_page_metadata(path)
        assert meta is not None
        assert isinstance(meta.title, str) and meta.title
        assert isinstance(meta.category, str)
        assert all(isinstance(t, str) for t in meta.tags)
        assert isinstance(meta.sources, int)
        assert isinstance(meta.wiki_version, int)

    def test_numeric_tags_become_strings(self, tmp_path):
        path = tmp_path / "page.md"
        path.write_text("---\ntitle: X\ntags: [ai, 2024]\n---\n")
        assert PageWriter(tmp_path).read_page_metadata(path).tags == ("ai", "2024")

    def test_null_title_falls_back_to_stem(self, tmp_path):
        path = tmp_path / "my-page.md"
        path.write_text("---\ntitle: Null\n---\n")
        assert PageWriter(tmp_path).read_page_metadata(path).title == "my-page"

    @pytest.mark.parametrize("fm", ["just a string", "- a\n- b"])
    def test_non_mapping_frontmatter_returns_none(self, tmp_path, fm):
        path = tmp_path / "page.md"
        path.write_text(f"---\n{fm}\n---\n# Body\n")
        assert PageWriter(tmp_path).read_page_metadata(path) is None


class TestCleanChairmanPage:
    def test_strips_fence_and_frontmatter(self):
        body = PageWriter.clean_chairman_page(
            "```markdown\n---\ntitle: A: B\n---\n# A\n\n## Core Idea\nX.\n```"
        )
        assert body == "# A\n\n## Core Idea\nX."

    @pytest.mark.parametrize("raw", ["", "\n", "# Title only", "```\n```"])
    def test_rejects_empty_or_sectionless(self, raw):
        assert PageWriter.clean_chairman_page(raw) is None

    def test_render_frontmatter_quotes_colon_titles(self, tmp_path):
        import yaml
        fm = PageWriter(tmp_path).render_frontmatter(
            PageMetadata(title="Thinking: Fast and Slow", entity_type="concept", category="psychology")
        )
        data = yaml.safe_load(fm.strip().strip("-"))
        assert data["title"] == "Thinking: Fast and Slow"
        assert data["created"] and data["last_updated"]


class TestAtomicWriteConcurrency:
    def test_concurrent_writers_do_not_collide(self, tmp_path):
        import threading
        path = tmp_path / "page.md"
        errors = []

        def worker(i):
            try:
                for _ in range(50):
                    _atomic_write(path, f"writer {i}\n")
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        assert path.read_text().startswith("writer ")
        assert not list(tmp_path.glob("*.tmp"))
