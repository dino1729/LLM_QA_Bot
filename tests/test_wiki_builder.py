"""Tests for wiki.builder - WikiBuilder pipeline (council fully mocked, offline)."""
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml

from wiki.builder import WikiBuilder
from wiki.council import CouncilOutput, CouncilRole, CouncilSession


EXISTING_PAGE = """---
title: Game Theory
type: concept
category: strategy
tags: []
sources: 1
people: []
created: '2026-04-01'
last_updated: '2026-04-01'
confidence: medium
wiki_version: 1
---

# Game Theory

## Core Idea
Strategic interaction.

## Sources
- [[older-source-deadbeef]]
"""


def _session(entities, people=None):
    session = CouncilSession(source_content="x", source_metadata={})
    session.outputs.append(
        CouncilOutput(
            role=CouncilRole.ENTITY_EXTRACTOR,
            model_name="m",
            content="{}",
            parsed={"entities": entities, "people_mentioned": people or []},
        )
    )
    return session


def _update_diff(source_slug):
    return (
        "<wiki_update><update_frontmatter><sources>INCREMENT by 1</sources>"
        "</update_frontmatter><section name=\"Sources\">"
        f"<add_item>[[{source_slug}]]</add_item></section></wiki_update>"
    )


@pytest.fixture
def builder(tmp_path):
    vault = tmp_path / "vault"
    config = SimpleNamespace(wiki_rate_limits={}, wiki_auto_file_citation_threshold=3)
    b = WikiBuilder(vault_root=vault, config=config)
    b.council = MagicMock()
    return b


def _source(title="Some Article", ref="https://example.com/a", text="Body text about game theory."):
    return {"text": text, "title": title, "source_type": "article", "source_ref": ref}


class TestVaultStructure:
    def test_does_not_create_legacy_root_folders(self, builder):
        root = builder.vault_root
        for legacy in ["concepts", "people", "sources", "analyses", "schema"]:
            assert not (root / legacy).exists(), legacy
        assert (root / "wiki" / "concepts").is_dir()
        assert (root / "raw" / "articles").is_dir()


class TestSourceSlugs:
    def test_update_uses_source_slug_matching_raw_file(self, builder):
        page = builder.vault_root / "wiki" / "concepts" / "game-theory.md"
        page.write_text(EXISTING_PAGE)
        builder.registry.resolve("Game Theory")

        builder.council.convene.return_value = _session([{"name": "Game Theory", "type": "concept"}])
        captured = {}

        def fake_update(**kwargs):
            captured["slug"] = kwargs["source_slug"]
            return _update_diff(kwargs["source_slug"])

        builder.council.call_chairman_update.side_effect = fake_update

        result = builder.process_ingest(_source())
        assert result.pages_updated == ["game-theory"]

        slug = captured["slug"]
        assert slug != "src-game-theory"
        assert slug.startswith("some-article-")
        assert (builder.vault_root / "raw" / "articles" / f"{slug}.md").exists()
        text = page.read_text()
        assert f"[[{slug}]]" in text
        assert "sources: 2" in text

    def test_two_sources_produce_two_distinct_links(self, builder):
        page = builder.vault_root / "wiki" / "concepts" / "game-theory.md"
        page.write_text(EXISTING_PAGE)
        builder.registry.resolve("Game Theory")
        builder.council.convene.return_value = _session([{"name": "Game Theory"}])
        builder.council.call_chairman_update.side_effect = lambda **kw: _update_diff(kw["source_slug"])

        builder.process_ingest(_source(ref="https://example.com/a"))
        builder.process_ingest(_source(ref="https://example.com/b"))

        text = page.read_text()
        fm = yaml.safe_load(text.split("---")[1])
        assert fm["sources"] == 3
        assert text.count("[[some-article-") == 2

    def test_same_titled_sources_keep_separate_raw_files(self, builder):
        builder.council.convene.return_value = _session([])
        builder.process_ingest({"text": "first body", "title": "Unknown"})
        builder.process_ingest({"text": "second body", "title": "Unknown"})

        raw_files = sorted((builder.vault_root / "raw" / "articles").glob("*.md"))
        assert len(raw_files) == 2
        bodies = "".join(p.read_text() for p in raw_files)
        assert "first body" in bodies and "second body" in bodies

    def test_raw_frontmatter_is_valid_yaml_for_colon_titles(self, builder):
        builder.council.convene.return_value = _session([])
        builder.process_ingest(_source(title="Thinking: Fast and Slow"))
        raw = next((builder.vault_root / "raw" / "articles").glob("*.md")).read_text()
        fm = yaml.safe_load(raw.split("---")[1])
        assert fm["title"] == "Thinking: Fast and Slow"


class TestCreatePage:
    def _create(self, builder, chairman_output, name="Thinking: Fast and Slow"):
        builder.council.convene.return_value = _session([{"name": name, "type": "concept"}])
        builder.council.call_chairman_create.return_value = chairman_output
        return builder.process_ingest(_source())

    def test_frontmatter_rendered_from_known_values(self, builder):
        output = (
            "```markdown\n---\ntitle: Thinking: Fast and Slow\ntype: concept\n---\n\n"
            "# Thinking: Fast and Slow\n\n## Core Idea\nTwo systems.\n\n## Sources\n"
            "- [[source-slug-1]]\n```"
        )
        result = self._create(builder, output)
        assert len(result.pages_created) == 1
        page = next((builder.vault_root / "wiki" / "concepts").glob("*.md"))
        text = page.read_text()
        assert "```" not in text
        meta = builder.page_writer.read_page_metadata(page)
        assert meta is not None
        assert meta.title == "Thinking: Fast and Slow"
        assert meta.created
        assert meta.sources == 1
        assert "[[source-slug-1]]" not in text
        assert "[[some-article-" in text

    @pytest.mark.parametrize("output", ["", "   \n", "Sorry, I cannot help with that."])
    def test_empty_or_sectionless_output_is_rejected(self, builder, output):
        result = self._create(builder, output)
        assert result.pages_created == []
        assert any("no usable page content" in e for e in result.errors)
        assert not list((builder.vault_root / "wiki" / "concepts").glob("*.md"))


class TestEntityParsing:
    def test_non_dict_entities_skipped_and_slugs_deduped(self, builder):
        builder.council.convene.return_value = _session(
            ["just a string", None, {"name": "Game Theory"}, {"name": "game theory"}, {"name": ""}]
        )
        builder.council.call_chairman_create.return_value = "# Game Theory\n\n## Core Idea\nX.\n"
        result = builder.process_ingest(_source())
        assert result.pages_created == ["game-theory"]
        assert builder.council.call_chairman_create.call_count == 1


class TestAutoFiledAnswers:
    def test_auto_filed_answer_appears_in_index(self, builder):
        result = builder.process_answer(
            "What is compound interest?", "It compounds.", ["a", "b", "c"]
        )
        assert result is not None
        index = (builder.vault_root / "wiki" / "index.md").read_text()
        assert "[[outputs/queries/what-is-compound-interest|What is compound interest?]]" in index
        assert "## Queries" in index


class TestPipelineLock:
    def test_concurrent_ingests_are_serialized(self, builder):
        active = []
        overlap = []
        gate = threading.Lock()

        def slow_convene(**kwargs):
            with gate:
                active.append(1)
                if len(active) > 1:
                    overlap.append(True)
            threading.Event().wait(0.05)
            with gate:
                active.pop()
            return _session([])

        builder.council.convene.side_effect = slow_convene
        threads = [
            threading.Thread(target=builder.process_ingest, args=({"text": f"t{i}", "title": f"T{i}"},))
            for i in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not overlap
