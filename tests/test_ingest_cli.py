"""Tests for the shared Memory Palace ingestion CLI."""

import sys
from unittest.mock import Mock, patch

from helper_functions.link_ingestion import ExtractedContent, LinkPreview, LinkSaveResult
from scripts import ingest_to_memory


def test_cli_uses_adaptive_defaults_and_same_db_for_preview_and_save(
    tmp_path,
    monkeypatch,
):
    source = tmp_path / "transcript.md"
    source.write_text("A useful source sentence. " * 100)
    content = ExtractedContent(
        text=source.read_text(),
        title="Transcript",
        source_type="file",
        source_ref=str(source),
        word_count=500,
    )
    preview = LinkPreview(
        content=content,
        takeaways=[
            "Testing assumptions early preserves enough time and resources to replace weak plans with stronger ones."
        ],
    )
    result = LinkSaveResult(
        edith_count=1,
        local_memory_status="Saved complete source (1 chunks)",
        archive_status="Archive skipped",
    )
    db = Mock()
    monkeypatch.setattr(
        sys,
        "argv",
        ["ingest_to_memory.py", str(source), "--auto"],
    )

    with patch.object(ingest_to_memory, "MemoryPalaceDB", return_value=db), patch.object(
        ingest_to_memory,
        "prepare_link_preview",
        return_value=preview,
    ) as mock_prepare, patch.object(
        ingest_to_memory,
        "save_link_preview",
        return_value=result,
    ) as mock_save:
        ingest_to_memory.main()

    mock_prepare.assert_called_once_with(
        str(source),
        num_takeaways=None,
        tier=None,
        db=db,
    )
    mock_save.assert_called_once_with(
        preview,
        save_archive=False,
        skip_distill=False,
        edith_delay_seconds=0.0,
        db=db,
    )
