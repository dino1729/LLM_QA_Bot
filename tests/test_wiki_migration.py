"""Tests for wiki.migration - BulkMigrator state handling and loaders (offline)."""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from wiki.migration import BulkMigrator


@pytest.fixture
def builder(tmp_path):
    b = MagicMock()
    b.vault_root = tmp_path / "vault"
    b.config = SimpleNamespace(
        wiki_migration_archive_batch_size=2,
        wiki_migration_lessons_batch_size=3,
        wiki_migration_link_memory_batch_size=4,
        wiki_migration_council_mode="migration",
    )
    b.process_ingest.return_value = SimpleNamespace(pages_created=["x"], pages_updated=[], errors=[])
    return b


def _write_store(folder, entries):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "vector_store.json").write_text(json.dumps(entries))


ARCHIVE = {
    "id1": {"text": "a1", "metadata": {"title": "A1", "url": "https://a/1", "source_domain": "a.com"}, "embedding": [0.1]},
    "id2": {"text": "a2", "metadata": {"title": "A2", "url": "https://a/2", "source_domain": "a.com"}, "embedding": [0.1]},
    "id3": {"text": "b1", "metadata": {"title": "B1", "url": "https://b/1", "source_domain": "b.com"}, "embedding": None},
}


def _patch_folders(tmp_path):
    cfg = SimpleNamespace(
        memory_palace_index_folder=str(tmp_path / "lessons_index"),
        knowledge_archive_index_folder=str(tmp_path / "archive_index"),
    )
    return patch("config.config", cfg, create=True)


class TestLoaders:
    def test_archive_reads_vector_store_from_config_folder(self, builder, tmp_path):
        _write_store(tmp_path / "archive_index", ARCHIVE)
        with _patch_folders(tmp_path):
            by_domain = BulkMigrator(builder)._load_archive_entries()
        assert sorted(by_domain) == ["a.com", "b.com"]
        assert by_domain["a.com"][0]["source_ref"].startswith("https://a/")
        assert by_domain["b.com"][0]["title"] == "B1"

    def test_lessons_read_vector_store_and_skip_forgotten(self, builder, tmp_path):
        _write_store(tmp_path / "lessons_index", {
            "l1": {"text": "Lesson one", "metadata": {"category": "strategy", "tags": "a,b", "source": "tg"}},
            "l2": {"text": "Gone", "metadata": {"category": "strategy", "is_forgotten": True}},
            "l3": {"text": "Lesson three", "metadata": {"category": "history"}},
        })
        with _patch_folders(tmp_path):
            lessons = BulkMigrator(builder)._load_lessons()
        assert sorted(lessons) == ["history", "strategy"]
        assert lessons["strategy"][0]["tags"] == ["a", "b"]
        assert len(lessons["strategy"]) == 1

    def test_lessons_fall_back_to_seed_json(self, builder, tmp_path):
        (tmp_path / "seed.json").write_text(json.dumps({"categories": {"science": ["Gravity wins"]}}))
        with _patch_folders(tmp_path):
            lessons = BulkMigrator(builder)._load_lessons()
        assert lessons["science"][0]["distilled_text"] == "Gravity wins"


class TestMigrationState:
    def test_dry_run_does_not_mark_completed(self, builder, tmp_path):
        _write_store(tmp_path / "archive_index", ARCHIVE)
        with _patch_folders(tmp_path):
            migrator = BulkMigrator(builder)
            report = migrator.migrate_archive(dry_run=True)
            assert report.batches_processed == 2  # a.com: 2 items / batch 2, b.com: 1
            assert not migrator.migration_log_path.exists()

            real = BulkMigrator(builder).migrate_archive()
        assert builder.process_ingest.call_count == 3
        assert real.pages_created == 3

    def test_errors_prevent_completion(self, builder, tmp_path):
        _write_store(tmp_path / "archive_index", ARCHIVE)
        builder.process_ingest.side_effect = [
            RuntimeError("boom"),
            SimpleNamespace(pages_created=[], pages_updated=[], errors=[]),
            SimpleNamespace(pages_created=[], pages_updated=[], errors=[]),
        ]
        with _patch_folders(tmp_path):
            migrator = BulkMigrator(builder)
            migrator.migrate_archive()
        state = json.loads(migrator.migration_log_path.read_text())
        assert "archive:a.com" not in state
        assert state["archive:b.com"]["completed"] is True

    def test_link_memories_dry_run_keeps_state_clean(self, builder, tmp_path):
        migrator = BulkMigrator(builder)
        with patch.object(migrator, "_load_link_memories", return_value=[{"text": "t", "title": "T"}]):
            migrator.migrate_link_memories(dry_run=True)
        assert not migrator.migration_log_path.exists()

    def test_batch_size_defaults_from_config(self, builder, tmp_path):
        migrator = BulkMigrator(builder)
        assert migrator._batch_size(None, "wiki_migration_archive_batch_size", 5) == 2
        assert migrator._batch_size(7, "wiki_migration_archive_batch_size", 5) == 7
        assert migrator._batch_size(None, "missing_key", 5) == 5
