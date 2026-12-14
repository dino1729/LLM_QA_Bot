"""
Tests for the Memory Palace Database module.

Tests cover:
- Pydantic model validation
- SimpleVectorStore CRUD operations
- Duplicate detection
- Recency tracking
- LLM distillation
"""
import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from helper_functions.memory_palace_db import (
    CATEGORIES,
    Lesson,
    LessonCategory,
    LessonDistillationResult,
    LessonMetadata,
    MemoryPalaceDB,
    SimilarLesson,
    distill_lesson,
    is_meaningful_lesson_text,
    is_objective_lesson_text,
    rewrite_to_objective_lesson,
    suggest_category,
)


class TestLessonCategory:
    """Tests for the LessonCategory enum."""

    def test_all_categories_exist(self):
        """Verify all 10 categories are defined."""
        expected = {
            "strategy", "psychology", "history", "science", "technology",
            "economics", "engineering", "biology", "leadership", "observations"
        }
        actual = {c.value for c in LessonCategory}
        assert actual == expected

    def test_category_enum_values(self):
        """Test enum value access."""
        assert LessonCategory.STRATEGY.value == "strategy"
        assert LessonCategory.PSYCHOLOGY.value == "psychology"

    def test_category_from_string(self):
        """Test creating category from string."""
        assert LessonCategory("strategy") == LessonCategory.STRATEGY
        with pytest.raises(ValueError):
            LessonCategory("invalid_category")


class TestCategoriesDict:
    """Tests for the CATEGORIES metadata dictionary."""

    def test_all_categories_have_metadata(self):
        """Verify all enum categories have metadata entries."""
        for category in LessonCategory:
            assert category.value in CATEGORIES
            assert "display" in CATEGORIES[category.value]
            assert "keywords" in CATEGORIES[category.value]

    def test_category_display_names(self):
        """Test display name format."""
        assert CATEGORIES["strategy"]["display"] == "Strategy & Decision Making"
        assert CATEGORIES["psychology"]["display"] == "Psychology & Cognitive Science"

    def test_category_keywords_not_empty(self):
        """Verify all categories have keywords."""
        for category, meta in CATEGORIES.items():
            assert len(meta["keywords"]) > 0, f"Category {category} has no keywords"


class TestLessonMetadata:
    """Tests for LessonMetadata Pydantic model."""

    def test_default_values(self):
        """Test default field values."""
        meta = LessonMetadata(
            category=LessonCategory.STRATEGY,
            original_input="test input",
            distilled_by_model="test-model"
        )
        assert meta.source == "telegram"
        assert meta.tags == []
        assert isinstance(meta.created_at, datetime)

    def test_custom_values(self):
        """Test custom field values."""
        custom_time = datetime(2024, 1, 1, 12, 0, 0)
        meta = LessonMetadata(
            category=LessonCategory.ECONOMICS,
            created_at=custom_time,
            source="migration",
            original_input="original",
            distilled_by_model="gpt-4",
            tags=["finance", "investing"]
        )
        assert meta.category == LessonCategory.ECONOMICS
        assert meta.created_at == custom_time
        assert meta.source == "migration"
        assert "finance" in meta.tags


class TestLesson:
    """Tests for Lesson Pydantic model."""

    def test_auto_generated_id(self):
        """Test that ID is auto-generated."""
        lesson = Lesson(
            distilled_text="Test insight",
            metadata=LessonMetadata(
                category=LessonCategory.HISTORY,
                original_input="original",
                distilled_by_model="test"
            )
        )
        assert lesson.id is not None
        assert len(lesson.id) == 36  # UUID format

    def test_custom_id(self):
        """Test custom ID assignment."""
        custom_id = "custom-lesson-id-123"
        lesson = Lesson(
            id=custom_id,
            distilled_text="Test insight",
            metadata=LessonMetadata(
                category=LessonCategory.SCIENCE,
                original_input="original",
                distilled_by_model="test"
            )
        )
        assert lesson.id == custom_id


class TestSimilarLesson:
    """Tests for SimilarLesson model."""

    def test_similar_lesson_creation(self):
        """Test creating a SimilarLesson with score."""
        lesson = Lesson(
            distilled_text="Test",
            metadata=LessonMetadata(
                category=LessonCategory.BIOLOGY,
                original_input="test",
                distilled_by_model="test"
            )
        )
        similar = SimilarLesson(lesson=lesson, similarity_score=0.85)
        assert similar.lesson.distilled_text == "Test"
        assert similar.similarity_score == 0.85


class TestSuggestCategory:
    """Tests for keyword-based category suggestion."""

    def test_strategy_keywords(self):
        """Test strategy category detection."""
        assert suggest_category("game theory and negotiation tactics") == "strategy"
        assert suggest_category("OODA loop decision making") == "strategy"

    def test_psychology_keywords(self):
        """Test psychology category detection."""
        assert suggest_category("cognitive bias and heuristics") == "psychology"
        assert suggest_category("Dunning-Kruger effect") == "psychology"

    def test_technology_keywords(self):
        """Test technology category detection."""
        assert suggest_category("AI algorithms and computing") == "technology"

    def test_fallback_to_observations(self):
        """Test fallback when no keywords match."""
        assert suggest_category("random unrelated text xyz") == "observations"

    def test_case_insensitive(self):
        """Test case-insensitive matching."""
        assert suggest_category("GAME THEORY STRATEGY") == "strategy"


class TestObjectiveLessonValidation:
    """Tests for objective lesson style validation and rewriting."""

    def test_rejects_author_reference(self):
        ok, reasons = is_objective_lesson_text(
            "The author predicts that domain-specific chatbots will emerge as a game-changing technology."
        )
        assert ok is False
        assert "author_reference" in reasons

    def test_accepts_objective_statement(self):
        ok, reasons = is_objective_lesson_text(
            "Domain-specific chatbots can become a game-changing technology in narrow workflows."
        )
        assert ok is True
        assert reasons == []

    def test_deterministic_rewrite_for_author_prefix(self):
        rewritten = rewrite_to_objective_lesson(
            "The author predicts that domain-specific chatbots will emerge as a game-changing technology."
        )
        ok, reasons = is_objective_lesson_text(rewritten)
        assert ok is True
        assert reasons == []
        assert rewritten.startswith("Domain-specific chatbots")


class TestMeaningfulLessonValidation:
    """Tests for the meaningful-text guard that rejects placeholder distillations.

    Background: a bulk ingest on 2026-06-09 stored 61 lessons whose distilled_text
    was the literal placeholder '...' (the small distill model returned it verbatim).
    These rendered as an empty Memory Palace section in the daily newsletter.
    """

    @pytest.mark.parametrize(
        "placeholder",
        ["...", "..", ".", "", "   ", "…", "-", "--", "\n\t", "***", "n/a", "N/A", "tbd", "TODO"],
    )
    def test_rejects_placeholder_and_empty_text(self, placeholder):
        ok, reason = is_meaningful_lesson_text(placeholder)
        assert ok is False
        assert reason  # a non-empty reason string is returned

    @pytest.mark.parametrize(
        "sentinel",
        [
            "No lesson content provided.",
            "no lesson content provided",
            "No content",
            "No content.",
        ],
    )
    def test_rejects_fallback_sentinel_phrases(self, sentinel):
        # _build_fallback_distilled_text() emits "No lesson content provided." when
        # raw_input is empty. That is a placeholder dressed as a sentence and must
        # not pass, or a model returning "..." with empty source would store junk.
        ok, reason = is_meaningful_lesson_text(sentinel)
        assert ok is False, f"sentinel wrongly accepted: {sentinel!r}"
        assert reason

    @pytest.mark.parametrize(
        "non_english",
        [
            "領導力需要信任與耐心。",          # Chinese: leadership needs trust and patience
            "Le leadership exige de la confiance.",  # French (accented)
            "Liderazgo requiere confianza diaria.",  # Spanish
        ],
    )
    def test_accepts_non_english_lessons(self, non_english):
        # Unicode-aware word detection: legitimate non-English lessons must pass.
        ok, reason = is_meaningful_lesson_text(non_english)
        assert ok is True, f"rejected valid non-English lesson ({reason}): {non_english}"

    def test_rejects_none(self):
        ok, reason = is_meaningful_lesson_text(None)
        assert ok is False
        assert reason

    def test_rejects_single_word(self):
        # A lone word is not a standalone insight.
        ok, _ = is_meaningful_lesson_text("Simplicity.")
        assert ok is False

    @pytest.mark.parametrize(
        "valid",
        [
            "Simplicity is prerequisite for reliability.",
            "Consumer spending accounts for nearly 70% of the US economy.",
            "The programmer is accountable for their work, not the machine.",
            "If you want the rainbow, you must be willing to endure the rain.",
        ],
    )
    def test_accepts_real_short_lessons(self, valid):
        # These are the shortest genuine lessons currently in the store; they must pass.
        ok, reason = is_meaningful_lesson_text(valid)
        assert ok is True, f"rejected valid lesson ({reason}): {valid}"

    def test_accepts_text_with_two_real_words(self):
        ok, _ = is_meaningful_lesson_text("Compound growth.")
        assert ok is True


def _make_lesson(text: str, category=LessonCategory.OBSERVATIONS) -> Lesson:
    """Build a Lesson with the given distilled text for retrieval tests."""
    return Lesson(
        distilled_text=text,
        metadata=LessonMetadata(
            category=category,
            original_input="raw source input for the lesson",
            distilled_by_model="test-model",
        ),
    )


@pytest.fixture
def temp_db_dir():
    """Create a temporary directory for test database."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def mock_config(temp_db_dir):
    """Mock config module with test paths and LLM client."""
    with patch("helper_functions.memory_palace_db.config") as mock_cfg:
        mock_cfg.memory_palace_provider = "litellm"
        mock_cfg.memory_palace_model_tier = "fast"
        mock_cfg.memory_palace_primary_model = "test-model"
        mock_cfg.memory_palace_fallback_model = "fallback-model"
        mock_cfg.memory_palace_similarity_threshold = 0.75
        mock_cfg.memory_palace_recency_window_days = 30
        mock_cfg.memory_palace_index_folder = os.path.join(temp_db_dir, "lessons_index")
        mock_cfg.MEMORY_PALACE_FOLDER = temp_db_dir

        # Mock get_client to return a mock client with get_embedding
        with patch("helper_functions.memory_palace_db.get_client") as mock_get_client:
            mock_client = Mock()
            mock_client.get_embedding.return_value = [0.1] * 1536
            mock_get_client.return_value = mock_client
            yield mock_cfg


class TestMemoryPalaceDB:
    """Tests for MemoryPalaceDB class."""

    def test_init_creates_index_folder(self, mock_config, temp_db_dir):
        """Test that initialization creates the index folder."""
        index_path = os.path.join(temp_db_dir, "lessons_index")
        assert not os.path.exists(index_path)

        db = MemoryPalaceDB()
        assert os.path.exists(index_path)

    def test_add_and_retrieve_lesson(self, mock_config):
        """Test adding and retrieving a lesson."""
        db = MemoryPalaceDB()

        lesson = Lesson(
            distilled_text="The Tit-for-Tat strategy balances cooperation and retaliation.",
            metadata=LessonMetadata(
                category=LessonCategory.STRATEGY,
                original_input="Long text about game theory...",
                distilled_by_model="test-model"
            )
        )

        lesson_id = db.add_lesson(lesson)
        assert lesson_id == lesson.id

        # Verify retrieval
        all_lessons = db.get_all_lessons()
        assert len(all_lessons) == 1
        assert all_lessons[0].distilled_text == lesson.distilled_text

    def test_add_lessons_persists_provenance_as_one_batch(self, mock_config):
        db = MemoryPalaceDB()
        lessons = [
            Lesson(
                distilled_text=f"A durable systems lesson number {index} preserves context across future retrieval and review.",
                metadata=LessonMetadata(
                    category=LessonCategory.ENGINEERING,
                    source="link",
                    source_title="Test Source",
                    source_ref="https://example.com/source",
                    source_type="article",
                    source_locator=f"chunk {index}/2",
                    original_input="raw source",
                    distilled_by_model="smart-model",
                ),
            )
            for index in (1, 2)
        ]

        ids = db.add_lessons(lessons)
        reloaded = MemoryPalaceDB().get_all_lessons()

        assert ids == [lesson.id for lesson in lessons]
        assert len(reloaded) == 2
        assert reloaded[1].metadata.source_ref == "https://example.com/source"
        assert reloaded[1].metadata.source_locator == "chunk 2/2"

    @pytest.mark.parametrize("bad_text", ["...", "   ", "No lesson content provided.", "Simplicity."])
    def test_add_lesson_rejects_placeholder_at_chokepoint(self, mock_config, bad_text):
        """add_lesson is the persistence chokepoint; it must refuse placeholder text.

        Direct callers (EDITH Telegram bot, migration importer) bypass the
        ingestion-level guards, so the chokepoint itself must reject meaningless
        text. Otherwise a user-approved "..." would be stored, reproducing the
        original empty-newsletter bug.
        """
        db = MemoryPalaceDB()
        lesson = Lesson(
            distilled_text=bad_text,
            metadata=LessonMetadata(
                category=LessonCategory.OBSERVATIONS,
                original_input="raw source",
                distilled_by_model="test-model",
            ),
        )

        with pytest.raises(ValueError):
            db.add_lesson(lesson)

        # Nothing should have been persisted.
        assert db.get_all_lessons(include_forgotten=True, exclude_placeholders=False) == []

    def test_get_lesson_by_id(self, mock_config):
        """Test direct lesson lookup by ID."""
        db = MemoryPalaceDB()
        lesson = Lesson(
            distilled_text="Initial lesson text for direct lookup.",
            metadata=LessonMetadata(
                category=LessonCategory.OBSERVATIONS,
                original_input="Raw input",
                distilled_by_model="test-model",
            ),
        )
        db.add_lesson(lesson)

        fetched = db.get_lesson_by_id(lesson.id)
        assert fetched is not None
        assert fetched.id == lesson.id
        assert fetched.distilled_text == lesson.distilled_text

    def test_update_lesson_text_preserves_identity_and_metadata(self, mock_config):
        """Test update API rewrites text without changing lesson identity."""
        db = MemoryPalaceDB()
        lesson = Lesson(
            distilled_text="The author observes that an abundance of resources often naturally leads to wastage.",
            metadata=LessonMetadata(
                category=LessonCategory.PSYCHOLOGY,
                source="migration:Little Observations.pdf",
                original_input="Original raw lesson input",
                distilled_by_model="migration",
                tags=["philosophy_and_psychology"],
            ),
        )
        db.add_lesson(lesson)

        updated = db.update_lesson_text(
            lesson.id,
            "Abundant resources often increase wastage unless incentives enforce disciplined use.",
            rewritten_by_model="cleanup-model",
            append_tags=["auto-cleanup"],
        )
        assert updated is True

        refreshed = db.get_lesson_by_id(lesson.id)
        assert refreshed is not None
        assert refreshed.id == lesson.id
        assert refreshed.metadata.category == lesson.metadata.category
        assert refreshed.metadata.source == lesson.metadata.source
        assert refreshed.metadata.original_input == lesson.metadata.original_input
        assert refreshed.metadata.distilled_by_model == "cleanup-model"
        assert "auto-cleanup" in refreshed.metadata.tags
        ok, reasons = is_objective_lesson_text(refreshed.distilled_text)
        assert ok is True, reasons

    def test_deferred_rewrite_does_not_resurrect_forgotten_lesson(self, mock_config):
        """Regression: an audit batch flush brought back a lesson the bot forgot meanwhile."""
        audit_db = MemoryPalaceDB()
        lesson = Lesson(
            distilled_text="The author observes that an abundance of resources often naturally leads to wastage.",
            metadata=LessonMetadata(
                category=LessonCategory.PSYCHOLOGY,
                original_input="raw",
                distilled_by_model="migration",
            ),
        )
        audit_db.add_lesson(lesson)
        assert audit_db.get_lesson_by_id(lesson.id) is not None

        bot_db = MemoryPalaceDB()
        assert bot_db._mark_forgotten(lesson.id) is True

        assert audit_db.update_lesson_text(
            lesson.id,
            "Abundant resources often increase wastage unless incentives enforce disciplined use.",
            rewritten_by_model="cleanup-model",
            persist=False,
        )
        audit_db.persist()

        final = MemoryPalaceDB().get_lesson_by_id(lesson.id, include_forgotten=True)
        assert final.metadata.is_forgotten is True
        assert final.distilled_text.startswith("Abundant resources")

    def test_insert_does_not_swallow_embedding_type_errors(self, mock_config):
        """Regression: a TypeError from the embed fn was retried as a persisting insert."""
        db = MemoryPalaceDB()
        db._store.embed_fn = Mock(side_effect=TypeError("bad embedding input"))
        lesson = Lesson(
            distilled_text="Abundant resources often increase wastage unless incentives enforce disciplined use.",
            metadata=LessonMetadata(
                category=LessonCategory.PSYCHOLOGY, original_input="raw", distilled_by_model="m",
            ),
        )
        with pytest.raises(TypeError, match="bad embedding input"):
            db._insert_lesson(lesson, persist=False)
        assert db._store.embed_fn.call_count == 1

    @pytest.mark.parametrize("bad_text", ["...", "No lesson content provided.", "Simplicity."])
    def test_update_lesson_text_rejects_placeholder(self, mock_config, bad_text):
        """update_lesson_text must not turn a valid lesson into a placeholder.

        A cleanup/rewrite flow that produced "..." would otherwise reintroduce
        the empty-newsletter bug. The original text must be preserved.
        """
        original = "Abundant resources increase wastage unless incentives enforce disciplined use."
        db = MemoryPalaceDB()
        lesson = Lesson(
            distilled_text=original,
            metadata=LessonMetadata(
                category=LessonCategory.PSYCHOLOGY,
                source="migration",
                original_input="raw",
                distilled_by_model="m",
            ),
        )
        db.add_lesson(lesson)

        result = db.update_lesson_text(lesson.id, bad_text, rewritten_by_model="cleanup-model")
        assert result is False

        # Original text must be unchanged.
        refreshed = db.get_lesson_by_id(lesson.id)
        assert refreshed.distilled_text == original

    def test_get_lesson_count(self, mock_config):
        """Test lesson counting."""
        db = MemoryPalaceDB()
        assert db.get_lesson_count() == 0

        for i in range(3):
            lesson = Lesson(
                distilled_text=f"Historical empires fell when lesson number {i} was ignored.",
                metadata=LessonMetadata(
                    category=LessonCategory.HISTORY,
                    original_input=f"Input {i}",
                    distilled_by_model="test"
                )
            )
            db.add_lesson(lesson)

        assert db.get_lesson_count() == 3

    def test_get_lessons_by_category(self, mock_config):
        """Test filtering by category."""
        db = MemoryPalaceDB()

        # Add lessons in different categories
        categories = [LessonCategory.STRATEGY, LessonCategory.PSYCHOLOGY, LessonCategory.STRATEGY]
        for i, cat in enumerate(categories):
            lesson = Lesson(
                distilled_text=f"Distinct standalone lesson number {i} about decision making.",
                metadata=LessonMetadata(
                    category=cat,
                    original_input=f"Input {i}",
                    distilled_by_model="test"
                )
            )
            db.add_lesson(lesson)

        strategy_lessons = db.get_lessons_by_category(LessonCategory.STRATEGY)
        assert len(strategy_lessons) == 2

        psychology_lessons = db.get_lessons_by_category(LessonCategory.PSYCHOLOGY)
        assert len(psychology_lessons) == 1

    def test_get_category_stats(self, mock_config):
        """Test category statistics."""
        db = MemoryPalaceDB()

        # Add lessons
        for cat in [LessonCategory.STRATEGY, LessonCategory.STRATEGY, LessonCategory.HISTORY]:
            lesson = Lesson(
                distilled_text="A meaningful test lesson with several real words.",
                metadata=LessonMetadata(
                    category=cat,
                    original_input="test",
                    distilled_by_model="test"
                )
            )
            db.add_lesson(lesson)

        stats = db.get_category_stats()
        assert stats.get("strategy") == 2
        assert stats.get("history") == 1

    def test_find_similar_empty_db(self, mock_config):
        """Test similarity search on empty database."""
        db = MemoryPalaceDB()
        results = db.find_similar("test query")
        assert results == []

    def test_check_duplicate_below_threshold(self, mock_config):
        """Test duplicate check when similarity is below threshold."""
        db = MemoryPalaceDB()

        lesson = Lesson(
            distilled_text="Compound interest is powerful for wealth building.",
            metadata=LessonMetadata(
                category=LessonCategory.ECONOMICS,
                original_input="original",
                distilled_by_model="test"
            )
        )
        db.add_lesson(lesson)

        # Mock find_similar to force a low similarity score (below 0.75 threshold)
        # because the test embedding mock returns constant vectors, making all
        # similarity scores 1.0
        with patch.object(db, 'find_similar') as mock_find_similar:
            mock_find_similar.return_value = [
                SimilarLesson(lesson=lesson, similarity_score=0.4)
            ]
            result = db.check_duplicate("Quantum physics explains particle behavior.")
            assert result is None

    def test_check_duplicate_above_threshold(self, mock_config):
        """Test duplicate check when similarity is above threshold."""
        db = MemoryPalaceDB()

        lesson = Lesson(
            distilled_text="Compound interest is powerful for wealth building.",
            metadata=LessonMetadata(
                category=LessonCategory.ECONOMICS,
                original_input="original",
                distilled_by_model="test"
            )
        )
        db.add_lesson(lesson)

        # Mock find_similar to return high similarity (above 0.75 threshold)
        with patch.object(db, 'find_similar') as mock_find_similar:
            mock_find_similar.return_value = [
                SimilarLesson(lesson=lesson, similarity_score=0.85)
            ]
            result = db.check_duplicate("Compound interest accelerates wealth.")
            assert result is not None
            assert result.similarity_score == 0.85
            assert result.lesson.id == lesson.id

    def test_get_random_lesson_empty_db(self, mock_config):
        """Test random selection on empty database."""
        db = MemoryPalaceDB()
        result = db.get_random_lesson()
        assert result is None

    def test_get_random_lesson(self, mock_config):
        """Test random lesson selection."""
        db = MemoryPalaceDB()

        lessons = []
        for i in range(5):
            lesson = Lesson(
                distilled_text=f"Leadership grows when you delegate task number {i} with trust.",
                metadata=LessonMetadata(
                    category=LessonCategory.LEADERSHIP,
                    original_input=f"Input {i}",
                    distilled_by_model="test"
                )
            )
            db.add_lesson(lesson)
            lessons.append(lesson)

        random_lesson = db.get_random_lesson(exclude_recent=False)
        assert random_lesson is not None
        assert random_lesson.distilled_text in [l.distilled_text for l in lessons]

    def test_get_few_shot_examples_empty_db(self, mock_config):
        """Test few-shot examples fallback on empty database."""
        db = MemoryPalaceDB()
        examples = db.get_few_shot_examples()
        assert len(examples) == 3  # Default fallback examples
        assert any("Tit-for-Tat" in ex for ex in examples)


class TestRetrievalFiltersPlaceholders:
    """Retrieval must never surface stored placeholder lessons (e.g. '...').

    Even though ingestion is now gated, the store already contains corrupt rows
    from past ingests. Retrieval is the last line of defense for the newsletter.
    """

    def _insert_raw(self, db, text):
        """Insert a lesson via the low-level path to simulate pre-existing corruption."""
        db._insert_lesson(_make_lesson(text), persist=True)

    def test_get_all_lessons_excludes_placeholder(self, mock_config):
        db = MemoryPalaceDB()
        db.add_lesson(_make_lesson("Compound interest accelerates wealth over decades."))
        self._insert_raw(db, "...")

        texts = [l.distilled_text for l in db.get_all_lessons()]
        assert "..." not in texts
        assert "Compound interest accelerates wealth over decades." in texts

    def test_get_random_lesson_never_returns_placeholder(self, mock_config):
        db = MemoryPalaceDB()
        # One real lesson, many placeholders: random draw must always be the real one.
        db.add_lesson(_make_lesson("Simplicity is prerequisite for reliability."))
        for _ in range(20):
            self._insert_raw(db, "...")

        for _ in range(15):
            lesson = db.get_random_lesson(exclude_recent=False)
            assert lesson is not None
            assert lesson.distilled_text == "Simplicity is prerequisite for reliability."

    def test_get_random_lesson_returns_none_when_only_placeholders(self, mock_config):
        db = MemoryPalaceDB()
        for _ in range(5):
            self._insert_raw(db, "...")
        assert db.get_random_lesson(exclude_recent=False) is None


class TestShownHistory:
    """Tests for recency tracking functionality."""

    def test_mark_as_shown_creates_file(self, mock_config, temp_db_dir):
        """Test that marking as shown creates the history file."""
        db = MemoryPalaceDB()
        history_file = Path(temp_db_dir) / "shown_history.json"

        assert not history_file.exists()
        db.mark_as_shown("test-lesson-id")
        assert history_file.exists()

    def test_shown_history_format(self, mock_config, temp_db_dir):
        """Test the format of shown history entries."""
        db = MemoryPalaceDB()
        db.mark_as_shown("lesson-123")

        history_file = Path(temp_db_dir) / "shown_history.json"
        with open(history_file) as f:
            history = json.load(f)

        assert len(history) == 1
        assert history[0]["id"] == "lesson-123"
        assert "shown_at" in history[0]

    def test_recent_shown_ids(self, mock_config, temp_db_dir):
        """Test filtering recent shown IDs."""
        db = MemoryPalaceDB()

        # Mark some lessons as shown
        db.mark_as_shown("recent-1")
        db.mark_as_shown("recent-2")

        recent_ids = db._get_recent_shown_ids()
        assert "recent-1" in recent_ids
        assert "recent-2" in recent_ids

    def test_mark_as_shown_concurrent_writers_keep_every_entry(self, mock_config, temp_db_dir):
        """Bot and newsletter processes append concurrently without losing entries."""
        import threading

        dbs = [MemoryPalaceDB() for _ in range(4)]
        threads = [
            threading.Thread(target=lambda d=d, n=n: [d.mark_as_shown(f"{n}-{i}") for i in range(10)])
            for n, d in enumerate(dbs)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        history = json.loads((Path(temp_db_dir) / "shown_history.json").read_text())
        assert len(history) == 40

    def test_reset_shown_history(self, mock_config, temp_db_dir):
        """Test resetting shown history."""
        db = MemoryPalaceDB()
        history_file = Path(temp_db_dir) / "shown_history.json"

        db.mark_as_shown("test-id")
        assert history_file.exists()

        db._reset_shown_history()
        assert not history_file.exists()

    def test_random_lesson_excludes_recent(self, mock_config):
        """Test that random selection excludes recently shown lessons."""
        db = MemoryPalaceDB()

        # Add lessons
        lesson_ids = []
        for i in range(3):
            lesson = Lesson(
                distilled_text=f"Unique lesson text {i}",
                metadata=LessonMetadata(
                    category=LessonCategory.TECHNOLOGY,
                    original_input=f"Input {i}",
                    distilled_by_model="test"
                )
            )
            db.add_lesson(lesson)
            lesson_ids.append(lesson.id)

        # Mark first two as shown
        db.mark_as_shown(lesson_ids[0])
        db.mark_as_shown(lesson_ids[1])

        # Random should return the unshown one
        random_lesson = db.get_random_lesson(exclude_recent=True)
        assert random_lesson is not None
        assert random_lesson.id == lesson_ids[2]


class TestDistillLesson:
    """Tests for LLM-based lesson distillation."""

    @patch("helper_functions.memory_palace_db.get_client")
    @patch("helper_functions.memory_palace_db.config")
    def test_distill_lesson_success(self, mock_config, mock_get_client):
        """Test successful lesson distillation."""
        mock_config.memory_palace_provider = "litellm"
        mock_config.memory_palace_model_tier = "fast"
        mock_config.memory_palace_primary_model = "test-model"

        mock_client = Mock()
        mock_client.chat_completion.return_value = json.dumps({
            "distilled_text": "Compound interest accelerates wealth accumulation exponentially.",
            "suggested_category": "economics",
            "suggested_tags": ["finance", "investing"]
        })
        mock_get_client.return_value = mock_client

        result = distill_lesson("Long text about compound interest and its effects on wealth...")

        assert isinstance(result, LessonDistillationResult)
        assert "Compound interest" in result.distilled_text
        assert result.suggested_category == "economics"
        assert "finance" in result.suggested_tags

    @patch("helper_functions.memory_palace_db.get_client")
    @patch("helper_functions.memory_palace_db.config")
    def test_distill_lesson_rewrites_source_referential_output(self, mock_config, mock_get_client):
        """Test distillation normalizes source-referential phrasing."""
        mock_config.memory_palace_provider = "litellm"
        mock_config.memory_palace_model_tier = "fast"
        mock_config.memory_palace_primary_model = "test-model"

        mock_client = Mock()
        mock_client.chat_completion.return_value = json.dumps({
            "distilled_text": "The author predicts that domain-specific chatbots will emerge as a game-changing technology.",
            "suggested_category": "technology",
            "suggested_tags": ["ai"],
        })
        mock_get_client.return_value = mock_client

        result = distill_lesson("Raw source text")
        assert "author" not in result.distilled_text.lower()
        ok, reasons = is_objective_lesson_text(result.distilled_text)
        assert ok is True, reasons

    @patch("helper_functions.memory_palace_db.get_client")
    @patch("helper_functions.memory_palace_db.config")
    def test_distill_lesson_rejects_placeholder_output(self, mock_config, mock_get_client):
        """A model returning the literal '...' must not be stored verbatim.

        Regression test for the 2026-06-09 bulk ingest that wrote 61 lessons
        with distilled_text='...', producing an empty newsletter section.
        """
        mock_config.memory_palace_provider = "litellm"
        mock_config.memory_palace_model_tier = "fast"
        mock_config.memory_palace_primary_model = "test-model"
        mock_config.memory_palace_fallback_model = None

        mock_client = Mock()
        # Every call (primary + repair) returns the placeholder.
        mock_client.chat_completion.return_value = json.dumps({
            "distilled_text": "...",
            "suggested_category": "observations",
            "suggested_tags": [],
        })
        mock_get_client.return_value = mock_client

        raw_input = (
            "Mastery is forged in the dark hours; skill is not a gift but the "
            "result of solitary, deliberate experimentation over many years."
        )
        result = distill_lesson(raw_input)

        ok, reason = is_meaningful_lesson_text(result.distilled_text)
        assert ok is True, f"placeholder leaked through distillation ({reason}): {result.distilled_text!r}"
        assert result.distilled_text != "..."

    @patch("helper_functions.memory_palace_db.get_client")
    @patch("helper_functions.memory_palace_db.config")
    def test_distill_lesson_invalid_category_fallback(self, mock_config, mock_get_client):
        """Test fallback when LLM suggests invalid category."""
        mock_config.memory_palace_provider = "litellm"
        mock_config.memory_palace_model_tier = "fast"
        mock_config.memory_palace_primary_model = "test-model"

        mock_client = Mock()
        mock_client.chat_completion.return_value = json.dumps({
            "distilled_text": "Test insight",
            "suggested_category": "invalid_category",
            "suggested_tags": []
        })
        mock_get_client.return_value = mock_client

        result = distill_lesson("Test input")

        assert result.suggested_category == "observations"  # Fallback

    @patch("helper_functions.memory_palace_db.get_client")
    @patch("helper_functions.memory_palace_db.config")
    def test_distill_lesson_json_parse_error_fallback(self, mock_config, mock_get_client):
        """Test fallback when LLM returns invalid JSON."""
        mock_config.memory_palace_provider = "litellm"
        mock_config.memory_palace_model_tier = "fast"
        mock_config.memory_palace_primary_model = "test-model"

        mock_client = Mock()
        mock_client.chat_completion.return_value = "This is not valid JSON"
        mock_get_client.return_value = mock_client

        result = distill_lesson("Test input text")

        assert isinstance(result, LessonDistillationResult)
        assert result.suggested_category == "observations"
        assert result.distilled_text == "Test input text"

    @patch("helper_functions.memory_palace_db.get_client")
    @patch("helper_functions.memory_palace_db.config")
    def test_distill_lesson_json_parse_error_long_input_not_hard_cut(
        self, mock_config, mock_get_client
    ):
        """Test fallback avoids hard 200-char clipping for long input."""
        mock_config.memory_palace_provider = "litellm"
        mock_config.memory_palace_model_tier = "fast"
        mock_config.memory_palace_primary_model = "test-model"

        mock_client = Mock()
        mock_client.chat_completion.return_value = "Definitely not JSON"
        mock_get_client.return_value = mock_client

        long_input = "A" * 1200
        result = distill_lesson(long_input)

        assert isinstance(result, LessonDistillationResult)
        assert result.suggested_category == "observations"
        assert len(result.distilled_text) > 200
        assert len(result.distilled_text) <= 400

    @patch("helper_functions.memory_palace_db.get_client")
    @patch("helper_functions.memory_palace_db.config")
    def test_distill_lesson_handles_json_with_preface_text(
        self, mock_config, mock_get_client
    ):
        """Test handling JSON preceded by non-JSON text."""
        mock_config.memory_palace_provider = "litellm"
        mock_config.memory_palace_model_tier = "fast"
        mock_config.memory_palace_primary_model = "test-model"

        mock_client = Mock()
        mock_client.chat_completion.return_value = (
            "Sure - here is the structured output:\n"
            '{"distilled_text":"Bayesian updates improve judgment under uncertainty.",'
            '"suggested_category":"science","suggested_tags":["bayes","reasoning"]}'
        )
        mock_get_client.return_value = mock_client

        result = distill_lesson("Long Bayes text")

        assert result.distilled_text == "Bayesian updates improve judgment under uncertainty."
        assert result.suggested_category == "science"
        assert result.suggested_tags == ["bayes", "reasoning"]

    @patch("helper_functions.memory_palace_db.get_client")
    @patch("helper_functions.memory_palace_db.config")
    def test_distill_lesson_missing_distilled_text_uses_smart_fallback(
        self, mock_config, mock_get_client
    ):
        """Test parsed JSON without distilled_text uses smart fallback."""
        mock_config.memory_palace_provider = "litellm"
        mock_config.memory_palace_model_tier = "fast"
        mock_config.memory_palace_primary_model = "test-model"

        mock_client = Mock()
        mock_client.chat_completion.return_value = json.dumps({
            "suggested_category": "science",
            "suggested_tags": ["bayes"]
        })
        mock_get_client.return_value = mock_client

        long_input = "A" * 1200
        result = distill_lesson(long_input)

        assert isinstance(result, LessonDistillationResult)
        assert result.suggested_category == "science"
        assert len(result.distilled_text) > 200
        assert len(result.distilled_text) <= 400

    @patch("helper_functions.memory_palace_db.get_client")
    @patch("helper_functions.memory_palace_db.config")
    def test_distill_lesson_with_few_shot(self, mock_config, mock_get_client):
        """Test distillation with custom few-shot examples."""
        mock_config.memory_palace_provider = "litellm"
        mock_config.memory_palace_model_tier = "fast"
        mock_config.memory_palace_primary_model = "test-model"

        mock_client = Mock()
        mock_client.chat_completion.return_value = json.dumps({
            "distilled_text": "Test insight matching examples",
            "suggested_category": "strategy",
            "suggested_tags": ["example"]
        })
        mock_get_client.return_value = mock_client

        custom_examples = ["Custom example 1", "Custom example 2"]
        result = distill_lesson("Input", few_shot_examples=custom_examples)

        # Verify the prompt included custom examples
        call_args = mock_client.chat_completion.call_args
        prompt = call_args[1]["messages"][0]["content"]
        assert "Custom example 1" in prompt
        assert "Custom example 2" in prompt

    @patch("helper_functions.memory_palace_db.get_client")
    @patch("helper_functions.memory_palace_db.config")
    def test_distill_lesson_handles_markdown_code_block(self, mock_config, mock_get_client):
        """Test handling of JSON wrapped in markdown code blocks."""
        mock_config.memory_palace_provider = "litellm"
        mock_config.memory_palace_model_tier = "fast"
        mock_config.memory_palace_primary_model = "test-model"

        mock_client = Mock()
        mock_client.chat_completion.return_value = """```json
{"distilled_text": "Test insight", "suggested_category": "history", "suggested_tags": ["test"]}
```"""
        mock_get_client.return_value = mock_client

        result = distill_lesson("Test input")

        assert result.distilled_text == "Test insight"
        assert result.suggested_category == "history"

    @patch("helper_functions.memory_palace_db.get_client")
    @patch("helper_functions.memory_palace_db.config")
    def test_distill_lesson_repair_attempt_after_invalid_json(self, mock_config, mock_get_client):
        """Test repair attempt converts invalid JSON response into valid output."""
        mock_config.memory_palace_provider = "litellm"
        mock_config.memory_palace_model_tier = "fast"
        mock_config.memory_palace_primary_model = "test-model"
        mock_config.memory_palace_fallback_model = "fallback-model"

        mock_client = Mock()
        mock_client.chat_completion.side_effect = [
            "not-json",
            json.dumps({
                "distilled_text": "Rapid feedback loops expose weak assumptions before they become expensive mistakes.",
                "suggested_category": "strategy",
                "suggested_tags": ["decision making", "feedback loops"],
            }),
        ]
        mock_get_client.return_value = mock_client

        result = distill_lesson("Test input")

        assert result.suggested_category == "strategy"
        assert result.distilled_text.startswith("Rapid feedback loops")
        assert result.suggested_tags == ["decision-making", "feedback-loops"]
        assert mock_client.chat_completion.call_count == 2

    @patch("helper_functions.memory_palace_db.get_client")
    @patch("helper_functions.memory_palace_db.config")
    def test_distill_lesson_uses_fallback_model_when_primary_and_repair_fail(
        self, mock_config, mock_get_client
    ):
        """Test configured fallback model is used after primary + repair parse failures."""
        mock_config.memory_palace_provider = "litellm"
        mock_config.memory_palace_model_tier = "fast"
        mock_config.memory_palace_primary_model = "primary-model"
        mock_config.memory_palace_fallback_model = "fallback-model"

        primary_client = Mock()
        primary_client.chat_completion.side_effect = [
            "not-json",
            "still-not-json",
        ]
        fallback_client = Mock()
        fallback_client.chat_completion.return_value = json.dumps({
            "distilled_text": "Compounding discipline beats bursts of motivation over long time horizons.",
            "suggested_category": "psychology",
            "suggested_tags": ["discipline", "habits"],
        })

        mock_get_client.side_effect = [primary_client, fallback_client]

        result = distill_lesson("Test input")

        assert result.suggested_category == "psychology"
        assert result.distilled_text.startswith("Compounding discipline")
        assert result.suggested_tags == ["discipline", "habits"]
        assert mock_get_client.call_count == 2


class TestLessonDistillationResult:
    """Tests for LessonDistillationResult model."""

    def test_creation(self):
        """Test basic creation."""
        result = LessonDistillationResult(
            distilled_text="Test insight",
            suggested_category="strategy",
            suggested_tags=["tag1"]
        )
        assert result.distilled_text == "Test insight"
        assert result.suggested_category == "strategy"
        assert result.suggested_tags == ["tag1"]

    def test_default_tags(self):
        """Test default empty tags."""
        result = LessonDistillationResult(
            distilled_text="Test",
            suggested_category="history"
        )
        assert result.suggested_tags == []
