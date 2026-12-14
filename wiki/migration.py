"""
Bulk migrator for converting existing Memory Palace entries into wiki pages.

Processes 575 entries (164 lessons + 325 archive + 86 link memories)
in category-grouped batches. Uses migration council mode (entity extractor
+ chairman only) to reduce cost. Pages marked confidence: low for later upgrade.
"""
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_PAGE_BREAK = "===PAGE_BREAK==="


@dataclass
class MigrationReport:
    """Report from a migration run."""

    source: str  # "lessons" | "archive" | "link_memories"
    total_entries: int = 0
    batches_processed: int = 0
    pages_created: int = 0
    pages_updated: int = 0
    errors: List[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    resumed_from_batch: int = 0


class BulkMigrator:
    """
    Processes existing Memory Palace data into wiki pages.

    Migration order:
    1. lessons_index (164 entries) - grouped by 10 categories
    2. archive_index (325 articles) - grouped by source domain
    3. link memories (86 entries) - grouped by source_type

    Uses migration council mode: entity_extractor + chairman only.
    """

    def __init__(self, builder: Any) -> None:
        self.builder = builder
        self.vault_root = builder.vault_root
        self.migration_log_path = self.vault_root / "raw" / "refs" / "legacy-schema" / "migration_log.json"
        self._migration_state = self._load_state()

    def _batch_size(self, explicit: Optional[int], config_key: str, default: int) -> int:
        """Explicit batch size wins; otherwise use the wiki config value."""
        value = explicit if explicit is not None else getattr(self.builder.config, config_key, default)
        try:
            return max(1, int(value))
        except (TypeError, ValueError):
            return default

    def _mark_completed(self, state_key: str, count: int, had_errors: bool, dry_run: bool) -> None:
        """Record a finished category. Dry runs and failed runs leave state untouched
        so a later real run (or retry) still processes the category."""
        if dry_run:
            return
        if had_errors:
            logger.warning("Not marking %s completed: errors occurred", state_key)
            return
        self._migration_state[state_key] = {
            "completed": True,
            "timestamp": date.today().isoformat(),
            "count": count,
        }
        self._save_state()

    def migrate_lessons(
        self,
        batch_size: Optional[int] = None,
        category_filter: Optional[str] = None,
        dry_run: bool = False,
    ) -> MigrationReport:
        """Migrate lessons from the Memory Palace lessons_index."""
        batch_size = self._batch_size(batch_size, "wiki_migration_lessons_batch_size", 10)
        report = MigrationReport(source="lessons")
        start = time.monotonic()

        try:
            lessons_by_category = self._load_lessons()
            if category_filter:
                lessons_by_category = {
                    k: v for k, v in lessons_by_category.items()
                    if k == category_filter
                }

            total = sum(len(v) for v in lessons_by_category.values())
            report.total_entries = total
            logger.info("Migrating %d lessons across %d categories",
                        total, len(lessons_by_category))

            for category, lessons in lessons_by_category.items():
                # Check if already migrated
                state_key = f"lessons:{category}"
                if self._migration_state.get(state_key, {}).get("completed"):
                    logger.info("Skipping already-migrated category: %s", category)
                    continue

                errors_before = len(report.errors)
                # Process in batches
                for i in range(0, len(lessons), batch_size):
                    batch = lessons[i:i + batch_size]
                    batch_num = i // batch_size + 1

                    if dry_run:
                        report.batches_processed += 1
                        report.pages_created += len(batch)
                        continue

                    try:
                        created, updated, errors = self._migrate_lesson_batch(
                            batch, category
                        )
                        report.pages_created += created
                        report.pages_updated += updated
                        report.errors.extend(errors)
                        report.batches_processed += 1

                        logger.info(
                            "Batch %d/%d for %s: %d created, %d updated",
                            batch_num,
                            (len(lessons) + batch_size - 1) // batch_size,
                            category,
                            created,
                            updated,
                        )
                    except Exception as e:
                        logger.exception("Batch %d failed for %s", batch_num, category)
                        report.errors.append(f"{category} batch {batch_num}: {e}")

                self._mark_completed(
                    state_key, len(lessons), len(report.errors) > errors_before, dry_run
                )

        except Exception as e:
            logger.exception("Lesson migration failed")
            report.errors.append(str(e))

        report.duration_seconds = time.monotonic() - start
        return report

    def migrate_archive(
        self,
        batch_size: Optional[int] = None,
        domain_filter: Optional[str] = None,
        dry_run: bool = False,
    ) -> MigrationReport:
        """Migrate articles from the Knowledge Archive."""
        batch_size = self._batch_size(batch_size, "wiki_migration_archive_batch_size", 5)
        report = MigrationReport(source="archive")
        start = time.monotonic()

        try:
            articles_by_domain = self._load_archive_entries()
            if domain_filter:
                articles_by_domain = {
                    k: v for k, v in articles_by_domain.items()
                    if k == domain_filter
                }

            total = sum(len(v) for v in articles_by_domain.values())
            report.total_entries = total
            logger.info("Migrating %d archive articles across %d domains",
                        total, len(articles_by_domain))

            for domain, articles in articles_by_domain.items():
                state_key = f"archive:{domain}"
                if self._migration_state.get(state_key, {}).get("completed"):
                    logger.info("Skipping already-migrated domain: %s", domain)
                    continue

                errors_before = len(report.errors)
                for i in range(0, len(articles), batch_size):
                    batch = articles[i:i + batch_size]

                    if dry_run:
                        report.batches_processed += 1
                        continue

                    for article in batch:
                        try:
                            result = self.builder.process_ingest(
                                content=article,
                                operation_type="migration_archive",
                            )
                            report.pages_created += len(result.pages_created)
                            report.pages_updated += len(result.pages_updated)
                            report.errors.extend(result.errors)
                        except Exception as e:
                            report.errors.append(f"archive {article.get('title', '?')}: {e}")
                    report.batches_processed += 1

                self._mark_completed(
                    state_key, len(articles), len(report.errors) > errors_before, dry_run
                )

        except Exception as e:
            logger.exception("Archive migration failed")
            report.errors.append(str(e))

        report.duration_seconds = time.monotonic() - start
        return report

    def migrate_link_memories(
        self,
        batch_size: Optional[int] = None,
        dry_run: bool = False,
    ) -> MigrationReport:
        """Migrate link memories from the litellm embedding store."""
        batch_size = self._batch_size(batch_size, "wiki_migration_link_memory_batch_size", 5)
        report = MigrationReport(source="link_memories")
        start = time.monotonic()

        try:
            memories = self._load_link_memories()
            report.total_entries = len(memories)
            logger.info("Migrating %d link memories", len(memories))

            state_key = "link_memories"
            if self._migration_state.get(state_key, {}).get("completed"):
                logger.info("Link memories already migrated")
                return report

            for i in range(0, len(memories), batch_size):
                batch = memories[i:i + batch_size]

                if dry_run:
                    report.batches_processed += 1
                    continue

                for memory in batch:
                    try:
                        result = self.builder.process_ingest(
                            content=memory,
                            operation_type="migration_link",
                        )
                        report.pages_created += len(result.pages_created)
                        report.pages_updated += len(result.pages_updated)
                        report.errors.extend(result.errors)
                    except Exception as e:
                        report.errors.append(f"link {memory.get('title', '?')}: {e}")
                report.batches_processed += 1

            self._mark_completed(state_key, len(memories), bool(report.errors), dry_run)

        except Exception as e:
            logger.exception("Link memory migration failed")
            report.errors.append(str(e))

        report.duration_seconds = time.monotonic() - start
        return report

    def _migrate_lesson_batch(
        self, lessons: List[Dict], category: str
    ) -> tuple:
        """
        Migrate a batch of lessons using migration council mode.

        Groups related lessons and asks the chairman to create concept pages.
        Returns (created_count, updated_count, errors).
        """
        created = 0
        updated = 0
        errors = []

        # Build the lessons text for the chairman
        lessons_text = ""
        for i, lesson in enumerate(lessons, 1):
            text = lesson.get("distilled_text", lesson.get("text", ""))
            source = lesson.get("source", "migration")
            lessons_text += f"{i}. {text} [source: {source}]\n"

        # Run entity extraction on the batch
        existing_slugs = self.builder.registry.get_all_slugs()
        session = self.builder.council.convene(
            source_content=lessons_text,
            source_metadata={"title": f"Lesson batch: {category}", "source_type": "lesson"},
            existing_entities=[
                self.builder.registry.get_entry(s).display_name
                for s in existing_slugs[:100]
                if self.builder.registry.get_entry(s)
            ],
            council_mode=getattr(self.builder.config, "wiki_migration_council_mode", "migration"),
        )

        # Ask chairman to create pages from the batch
        canonical_names = [
            self.builder.registry.get_entry(s).display_name
            for s in existing_slugs[:100]
            if self.builder.registry.get_entry(s)
        ]

        chairman_output = self.builder.council.call_chairman_migration(
            session=session,
            lessons_text=lessons_text,
            category=category,
            batch_size=len(lessons),
            canonical_entities=canonical_names,
        )

        # Parse the chairman's output into individual pages
        from wiki.page_writer import PageMetadata, PageWriter

        today = date.today().isoformat()
        created_paths: List[Path] = []
        pages = chairman_output.split(_PAGE_BREAK)
        for page_content in pages:
            page_content = page_content.strip()
            if not page_content:
                continue

            try:
                # Extract title from frontmatter or first heading
                title = self._extract_title(page_content)
                body = PageWriter.clean_chairman_page(page_content)
                if not title or body is None:
                    continue

                slug = self.builder.registry.resolve(
                    raw_name=title,
                    entity_type="concept",
                    category=category,
                )
                page_path = self.builder.registry.get_page_path(slug, self.vault_root)

                if page_path.exists():
                    # Page already exists from earlier batch - skip for now
                    updated += 1
                else:
                    entry = self.builder.registry.get_entry(slug)
                    metadata = PageMetadata(
                        title=entry.display_name if entry else title,
                        entity_type=entry.entity_type if entry else "concept",
                        category=category,
                        sources=len(lessons),
                        last_updated=today,
                        confidence="low",
                        created=today,
                    )
                    self.builder.page_writer.create_page(page_path, metadata, body)
                    created_paths.append(page_path)
                    created += 1

            except Exception as e:
                errors.append(f"Page creation failed: {e}")

        # Save registry after batch
        self.builder.registry.save()

        if created_paths:
            self.builder.indexer.update_index()

        return created, updated, errors

    def _extract_title(self, page_content: str) -> Optional[str]:
        """Extract title from page markdown (frontmatter or first heading)."""
        import re
        import yaml as yaml_mod

        page_content = page_content.strip()
        fence = re.match(r"^```[\w-]*[ \t]*\n(.*?)\n?```[ \t]*$", page_content, re.DOTALL)
        if fence:
            page_content = fence.group(1).strip()

        # Try frontmatter
        fm_match = re.match(r"^---\n(.*?)\n---", page_content, re.DOTALL)
        if fm_match:
            try:
                data = yaml_mod.safe_load(fm_match.group(1))
                if isinstance(data, dict) and data.get("title") is not None:
                    title = str(data["title"]).strip()
                    if title:
                        return title
            except Exception:
                pass

        # Try first heading
        heading_match = re.search(r"^#\s+(.+)$", page_content, re.MULTILINE)
        if heading_match:
            return heading_match.group(1).strip()

        return None

    @staticmethod
    def _read_vector_store(index_folder: str) -> Dict[str, Dict]:
        """Read a SimpleVectorStore vector_store.json ({id: {text, metadata, embedding}})."""
        store_path = Path(index_folder) / "vector_store.json"
        if not store_path.exists():
            logger.info("No vector store at %s", store_path)
            return {}
        try:
            data = json.loads(store_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            logger.exception("Failed to read vector store %s", store_path)
            return {}
        if not isinstance(data, dict):
            return {}
        return {
            doc_id: entry
            for doc_id, entry in data.items()
            if isinstance(entry, dict) and isinstance(entry.get("text"), str)
        }

    @staticmethod
    def _index_folder(attr: str, default: str) -> str:
        try:
            from config import config as app_config
            return getattr(app_config, attr, None) or default
        except Exception:
            return default

    def _load_lessons(self) -> Dict[str, List[Dict]]:
        """Load lessons from the Memory Palace vector store, grouped by category."""
        lessons_by_category: Dict[str, List[Dict]] = {}

        index_folder = self._index_folder(
            "memory_palace_index_folder", "./memory_palace/lessons_index"
        )
        for entry in self._read_vector_store(index_folder).values():
            metadata = entry.get("metadata") or {}
            if not isinstance(metadata, dict):
                metadata = {}
            is_forgotten = metadata.get("is_forgotten", False)
            if is_forgotten is True or str(is_forgotten).lower() == "true":
                continue
            category = metadata.get("category") or "observations"
            raw_tags = metadata.get("tags", [])
            if isinstance(raw_tags, str):
                raw_tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
            lessons_by_category.setdefault(category, []).append({
                "distilled_text": entry["text"],
                "source": metadata.get("source", "migration"),
                "category": category,
                "tags": raw_tags,
            })

        # Fallback: load from seed JSON files
        if not lessons_by_category:
            seed_root = Path(Path(index_folder).parent)
            for json_file in seed_root.glob("*.json"):
                if json_file.name in ("shown_history.json",):
                    continue
                try:
                    data = json.loads(json_file.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and isinstance(data.get("categories"), dict):
                        for cat, items in data["categories"].items():
                            for item in items:
                                lessons_by_category.setdefault(cat, []).append({
                                    "distilled_text": item if isinstance(item, str) else str(item),
                                    "source": data.get("source", json_file.stem),
                                    "category": cat,
                                })
                except (json.JSONDecodeError, KeyError, TypeError, OSError):
                    continue

        return lessons_by_category

    def _load_archive_entries(self) -> Dict[str, List[Dict]]:
        """Load Knowledge Archive entries grouped by source domain."""
        articles_by_domain: Dict[str, List[Dict]] = {}
        index_folder = self._index_folder(
            "knowledge_archive_index_folder", "./memory_palace/archive_index"
        )
        for entry in self._read_vector_store(index_folder).values():
            metadata = entry.get("metadata") or {}
            if not isinstance(metadata, dict):
                metadata = {}
            domain = metadata.get("source_domain") or "unknown"
            articles_by_domain.setdefault(domain, []).append({
                "text": entry["text"],
                "title": metadata.get("title") or "Unknown",
                "source_type": "article",
                "source_ref": metadata.get("url", ""),
            })

        return articles_by_domain

    def _load_link_memories(self) -> List[Dict]:
        """Load link memories from the SimpleVectorStore."""
        memories = []
        store_dir = Path("./memory_palace/litellm__text-embedding-3-large")

        if not store_dir.exists():
            return memories

        vector_store_path = store_dir / "vector_store.json"
        if vector_store_path.exists():
            data = json.loads(vector_store_path.read_text(encoding="utf-8"))
            # SimpleVectorStore format: {uuid: {text, metadata, embedding}}
            for entry_id, entry_data in data.items():
                if isinstance(entry_data, dict) and "text" in entry_data:
                    metadata = entry_data.get("metadata", {})
                    memories.append({
                        "text": entry_data["text"],
                        "title": metadata.get("source_title", "Unknown"),
                        "source_type": metadata.get("source_type", "article"),
                        "source_ref": metadata.get("source_ref", ""),
                    })

        return memories

    def _load_state(self) -> Dict:
        """Load migration state for resume capability."""
        if self.migration_log_path.exists():
            try:
                return json.loads(self.migration_log_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def _save_state(self) -> None:
        """Persist migration state."""
        self.migration_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.migration_log_path.write_text(
            json.dumps(self._migration_state, indent=2), encoding="utf-8"
        )
