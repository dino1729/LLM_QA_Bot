"""
Memory Palace Telegram Bot

A Telegram bot for adding, searching, and managing lessons in the Memory Palace.

Features:
- Natural language intent detection (NL agent routes to appropriate action)
- LLM-powered distillation into single-line insights
- Approve/Edit/Reject confirmation workflow
- Category suggestion with user override
- Duplicate detection with warning
- Search and random lesson retrieval
- Access control (single user ID)

Usage:
    # Discover your Telegram user ID
    python -m helper_functions.memory_palace_bot --discover

    # Run the bot (foreground)
    python -m helper_functions.memory_palace_bot

    # Run in background
    nohup python -m helper_functions.memory_palace_bot > mp_bot.log 2>&1 &
"""

import argparse
import asyncio
import json
import logging
import random
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import IntEnum, StrEnum, auto
from functools import wraps
from typing import Callable, Dict, List, Optional, TypeVar, ParamSpec

from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Update,
)
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    ConversationHandler,
    MessageHandler,
    filters,
)

from config import config
from helper_functions.llm_client import get_client
from helper_functions.memory_palace_db import (
    CATEGORIES,
    Lesson,
    LessonCategory,
    LessonMetadata,
    MemoryPalaceDB,
    distill_lesson,
    is_objective_lesson_text,
)
from helper_functions.web_knowledge_db import (
    ConfidenceTier,
    WebKnowledge,
    WebKnowledgeDB,
    WebKnowledgeMetadata,
    calculate_confidence_tier,
)
from helper_functions.memory_palace_answer import (
    AnswerEngine,
    SourceType,
    format_answer_for_telegram,
)
from helper_functions.knowledge_archive_db import KnowledgeArchiveDB
from helper_functions.link_ingestion import (
    InputType,
    LinkPreview,
    detect_input_type,
    prepare_link_preview,
    save_link_preview,
)

logger = logging.getLogger(__name__)
SUPPORTED_URL_PATTERN = re.compile(r"^https?://\S+$")


class UserIntent(StrEnum):
    """Possible user intents detected from natural language."""

    ADD_LESSON = "add_lesson"
    ANSWER_QUESTION = "answer_question"  # NEW: Ask EDITH a question
    GET_RANDOM = "get_random"
    SEARCH = "search"  # Explicit search request
    GET_STATS = "get_stats"
    HELP = "help"
    FORGET = "forget"  # NEW: Forget specific knowledge


@dataclass
class IntentResult:
    """Result of intent detection."""

    intent: UserIntent
    search_query: Optional[str] = None  # Extracted search query if intent is SEARCH
    confidence: float = 1.0


def detect_intent(user_message: str) -> IntentResult:
    """
    Use LLM to detect user intent from natural language message.

    This enables the bot to understand requests like:
    - "What is game theory?" -> ANSWER_QUESTION
    - "Tell me a random lesson" -> GET_RANDOM
    - "Find lessons about X" -> SEARCH
    - "Show me my stats" -> GET_STATS
    - "I learned that X today" -> ADD_LESSON
    - "Forget everything about X" -> FORGET

    Args:
        user_message: The user's raw message text

    Returns:
        IntentResult with detected intent and optional search query
    """
    provider = config.memory_palace_provider
    model_name = config.memory_palace_primary_model

    client = get_client(provider=provider, model_name=model_name)

    prompt = f"""You are an intent classifier for "EDITH", a personal knowledge assistant.

Classify the user's message into ONE of these intents:
- answer_question: User is ASKING A QUESTION to get an answer (What is X? How does Y work? Explain Z)
- add_lesson: User wants to SAVE a new insight, lesson, or wisdom they learned
- get_random: User wants to RETRIEVE a random lesson from their collection
- search: User wants to explicitly SEARCH/LIST lessons (Find lessons about X, Show me what I know about Y)
- get_stats: User wants to see STATISTICS about their lessons
- help: User is asking for HELP or how to use the bot
- forget: User wants to DELETE/FORGET specific knowledge (Forget about X, Delete X)

KEY DISTINCTIONS:
- Questions ending in "?" that ask for information = answer_question
- "What is X?" / "How does Y work?" / "Explain Z" = answer_question (ASKING)
- "Find lessons about X" / "Show me what I know about Y" = search (LISTING)
- "Tell me a lesson" / "Give me something I learned" = get_random (RANDOM RETRIEVAL)
- "I learned that X" / "Here's an insight: X" / "Save this: X" = add_lesson (SAVING)
- "Forget about X" / "Delete lessons about Y" = forget (DELETING)

Respond with JSON only:
{{"intent": "<intent>", "search_query": "<query if search/answer_question/forget, else null>"}}

User message: {user_message}"""

    try:
        response = client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )

        # Parse JSON response
        content = response.strip()
        # Handle markdown code blocks if present
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        content = content.strip()

        result = json.loads(content)
        intent_str = result.get("intent", "add_lesson").lower()
        search_query = result.get("search_query")

        # Map to enum
        intent_map = {
            "add_lesson": UserIntent.ADD_LESSON,
            "answer_question": UserIntent.ANSWER_QUESTION,
            "get_random": UserIntent.GET_RANDOM,
            "search": UserIntent.SEARCH,
            "get_stats": UserIntent.GET_STATS,
            "help": UserIntent.HELP,
            "forget": UserIntent.FORGET,
        }

        intent = intent_map.get(intent_str, UserIntent.ADD_LESSON)
        return IntentResult(intent=intent, search_query=search_query)

    except Exception as e:
        logger.warning(f"Intent detection failed: {e}, defaulting to ANSWER_QUESTION")
        return IntentResult(intent=UserIntent.ANSWER_QUESTION)

# Type hints for decorator
P = ParamSpec("P")
R = TypeVar("R")


class State(IntEnum):
    """Conversation states for the bot."""

    AWAITING_LESSON = auto()
    CONFIRMING_LINK_PREVIEW = auto()
    CONFIRMING_DISTILLED = auto()
    CONFIRMING_CATEGORY = auto()
    EDITING_LESSON = auto()
    CONFIRMING_DUPLICATE = auto()
    # New states for EDITH
    AWAITING_RESEARCH_CONFIRM = auto()  # User decides whether to research
    RESEARCHING = auto()                 # Progress updates during research
    RESOLVING_CONFLICT = auto()          # Memory vs web conflict
    AWAITING_SOCRATIC = auto()           # After Socratic question
    CONFIRMING_FORGET = auto()           # Confirm before forgetting


def authorized_only(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator to restrict access to authorized user only.

    Works with both standalone functions and instance methods by using
    duck typing to detect whether the first argument is an Update object.
    """

    @wraps(func)
    async def wrapper(*args, **kwargs):
        # Handle both methods (self, update, context) and functions (update, context)
        # by checking if first arg has 'effective_user' attribute (Update objects do)
        if args and hasattr(args[0], 'effective_user'):
            # Standalone function: (update, context, ...)
            update = args[0]
            remaining_args = args
        else:
            # Instance method: (self, update, context, ...)
            update = args[1] if len(args) > 1 else kwargs.get('update')
            remaining_args = args

        user_id = update.effective_user.id
        authorized_id = config.memory_palace_telegram_user_id

        if authorized_id is None:
            # Discovery mode - accept all users and show their ID
            await update.message.reply_text(
                f"Your Telegram User ID: {user_id}\n\n"
                "Add this to your config.yml under memory_palace.telegram_user_id "
                "to enable access control."
            )
            return ConversationHandler.END

        if user_id != authorized_id:
            logger.warning(f"Unauthorized access attempt from user {user_id}")
            await update.message.reply_text("You are not authorized to use this bot.")
            return ConversationHandler.END

        return await func(*remaining_args, **kwargs)

    return wrapper


class MemoryPalaceBot:
    """Telegram bot for Memory Palace interactions - powered by EDITH."""

    MAX_CONTEXT_TURNS = 10  # Session context window
    REMINDER_INTERVAL_HOURS = 8
    REMINDER_JOB_NAME = "memory_palace_random_reminder"

    def __init__(self):
        """Initialize the bot with triple knowledge stores and answer engine."""
        # Core databases (three rooms of the Memory Palace)
        self.db = MemoryPalaceDB()  # Lessons room - user wisdom
        self.web_knowledge_db = WebKnowledgeDB()  # Research room - web-learned knowledge
        self.archive_db = KnowledgeArchiveDB()  # Archive room - indexed articles

        # Answer engine for question handling
        self.answer_engine = AnswerEngine(
            wisdom_db=self.db,
            knowledge_db=self.web_knowledge_db,
            archive_db=self.archive_db,
        )

        # Session context tracking (in-memory, lost on restart)
        self.session_contexts: Dict[int, List[dict]] = {}
        self._reminder_task: Optional[asyncio.Task] = None
        self._lesson_write_lock = asyncio.Lock()

        # Telegram token
        self.token = config.telegram_bot_token

        if not self.token:
            raise ValueError("telegram_bot_token not set in config.yml")

    def _add_to_context(self, user_id: int, role: str, content: str):
        """Add a message to the session context."""
        if user_id not in self.session_contexts:
            self.session_contexts[user_id] = []

        self.session_contexts[user_id].append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
        })

        # Keep only last N turns (N*2 messages for user+assistant)
        max_messages = self.MAX_CONTEXT_TURNS * 2
        if len(self.session_contexts[user_id]) > max_messages:
            self.session_contexts[user_id] = self.session_contexts[user_id][-max_messages:]

    def _get_context(self, user_id: int) -> List[dict]:
        """Get the session context for a user."""
        return self.session_contexts.get(user_id, [])

    def _get_confirmation_keyboard(self) -> InlineKeyboardMarkup:
        """Get keyboard for distillation confirmation."""
        keyboard = [
            [
                InlineKeyboardButton("✅ Approve", callback_data="approve"),
                InlineKeyboardButton("✏️ Edit", callback_data="edit"),
            ],
            [InlineKeyboardButton("❌ Reject", callback_data="reject")],
        ]
        return InlineKeyboardMarkup(keyboard)

    def _get_category_keyboard(self) -> InlineKeyboardMarkup:
        """Get keyboard for category selection."""
        keyboard = []
        row = []

        for cat_value, cat_meta in CATEGORIES.items():
            btn = InlineKeyboardButton(
                cat_meta["display"],
                callback_data=f"cat_{cat_value}"
            )
            row.append(btn)

            if len(row) == 2:  # 2 buttons per row
                keyboard.append(row)
                row = []

        if row:  # Add remaining buttons
            keyboard.append(row)

        return InlineKeyboardMarkup(keyboard)

    def _get_duplicate_keyboard(self) -> InlineKeyboardMarkup:
        """Get keyboard for duplicate confirmation."""
        keyboard = [
            [
                InlineKeyboardButton("✅ Add Anyway", callback_data="add_anyway"),
                InlineKeyboardButton("❌ Cancel", callback_data="cancel_dup"),
            ],
        ]
        return InlineKeyboardMarkup(keyboard)

    def _get_research_keyboard(self) -> InlineKeyboardMarkup:
        """Get keyboard for research confirmation."""
        keyboard = [
            [
                InlineKeyboardButton("🔍 Research more", callback_data="research_yes"),
                InlineKeyboardButton("📚 Answer from memory", callback_data="research_no"),
            ],
        ]
        return InlineKeyboardMarkup(keyboard)

    def _get_conflict_keyboard(self) -> InlineKeyboardMarkup:
        """Get keyboard for conflict resolution."""
        keyboard = [
            [
                InlineKeyboardButton("Personal preference", callback_data="conflict_keep"),
                InlineKeyboardButton("Outdated fact", callback_data="conflict_update"),
            ],
        ]
        return InlineKeyboardMarkup(keyboard)

    def _get_forget_keyboard(self) -> InlineKeyboardMarkup:
        """Get keyboard for forget confirmation."""
        keyboard = [
            [
                InlineKeyboardButton("Yes, forget", callback_data="forget_yes"),
                InlineKeyboardButton("No, keep", callback_data="forget_no"),
            ],
        ]
        return InlineKeyboardMarkup(keyboard)

    def _get_link_preview_keyboard(self, include_archive: bool) -> InlineKeyboardMarkup:
        """Get keyboard for URL preview confirmation."""
        keyboard = [[InlineKeyboardButton("💾 Save to Memory Palace", callback_data="link_save")]]
        if include_archive:
            keyboard.append(
                [InlineKeyboardButton("📚 Save + Archive", callback_data="link_save_archive")]
            )
        keyboard.append([InlineKeyboardButton("⏭️ Skip", callback_data="link_skip")])
        return InlineKeyboardMarkup(keyboard)

    def _extract_supported_url(self, text: str) -> Optional[str]:
        """Return a pasted URL if the message is a standalone supported link."""
        stripped = (text or "").strip()
        if not SUPPORTED_URL_PATTERN.fullmatch(stripped):
            return None

        cleaned = stripped.rstrip(").,!?")
        try:
            input_type = detect_input_type(cleaned)
        except ValueError:
            return None

        if input_type in (InputType.YOUTUBE, InputType.URL, InputType.PDF):
            return cleaned
        return None

    def _store_link_preview(self, context: ContextTypes.DEFAULT_TYPE, preview: LinkPreview) -> None:
        """Store preview state for save/skip callbacks."""
        context.user_data["pending_link_preview"] = {
            "preview": preview,
            "source_url": preview.content.source_ref,
            "source_type": preview.content.source_type,
            "title": preview.content.title,
            "takeaways": list(preview.takeaways),
            "word_count": preview.content.word_count,
            "already_archived": preview.already_archived,
        }

    def _clear_link_preview(self, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Clear pending link preview state."""
        context.user_data.pop("pending_link_preview", None)

    def _format_link_preview_message(self, preview: LinkPreview) -> str:
        """Format extracted link insights for Telegram preview."""
        source_display = {
            "video": "YouTube",
            "article": "Article",
            "pdf": "PDF",
        }.get(preview.content.source_type, preview.content.source_type.title())
        lines = [
            f"🔗 {preview.content.title}",
            "",
            f"Type: {source_display}",
            f"Words: {preview.content.word_count:,}",
            f"Sections processed: {preview.chunk_count}",
            f"Target lessons: {preview.target_count}",
        ]

        if preview.already_archived:
            lines.append("Archive: already in Knowledge Archive")
        if preview.duplicate_count:
            lines.append(f"Existing duplicates skipped: {preview.duplicate_count}")
        lines.append("")

        lines.append("Proposed lessons:")
        lines.append("")
        proposed = preview.proposed_lessons
        if proposed:
            for i, lesson in enumerate(proposed, 1):
                lines.append(f"{i}. [{lesson.category}] {lesson.distilled_text}")
                lines.append("")
        else:
            for i, takeaway in enumerate(preview.takeaways, 1):
                lines.append(f"{i}. {takeaway}")
                lines.append("")
        if not proposed and not preview.takeaways:
            lines.append("No new lessons remain after duplicate filtering.")
            lines.append("")

        lines.append("Save these lessons and the complete source to your Memory Palace?")
        return "\n".join(lines)

    @staticmethod
    def _paginate_telegram_text(text: str, limit: int = 3900) -> List[str]:
        """Split long previews at paragraph boundaries."""
        if len(text) <= limit:
            return [text]

        def split_paragraph(paragraph: str) -> List[str]:
            pieces = []
            remaining = paragraph
            while len(remaining) > limit:
                split_at = max(
                    remaining.rfind("\n", 0, limit + 1),
                    remaining.rfind(" ", 0, limit + 1),
                )
                if split_at <= 0:
                    split_at = limit
                pieces.append(remaining[:split_at].rstrip())
                remaining = remaining[split_at:].lstrip()
            if remaining:
                pieces.append(remaining)
            return pieces

        pages = []
        current = ""
        for paragraph in text.split("\n\n"):
            for piece in split_paragraph(paragraph):
                addition = piece if not current else f"\n\n{piece}"
                if current and len(current) + len(addition) > limit:
                    pages.append(current)
                    current = piece
                else:
                    current += addition
        if current:
            pages.append(current)
        return pages

    async def _answer_callback_safely(self, query, text: Optional[str] = None) -> None:
        """Acknowledge a Telegram callback without blocking the main action."""
        try:
            kwargs = {"text": text} if text else {}
            await query.answer(**kwargs)
        except Exception as e:
            logger.warning("Failed to answer Telegram callback: %s", e)

    async def _edit_callback_message_safely(self, query, text: str) -> bool:
        """Edit the inline-keyboard message without making feedback failures fatal."""
        try:
            await query.edit_message_text(text)
            return True
        except Exception as e:
            logger.warning("Failed to edit Telegram callback message: %s", e)
            return False

    async def _send_progress_message_safely(self, query, text: str):
        """Send a visible progress message at the bottom of the chat."""
        message = getattr(query, "message", None)
        reply_text = getattr(message, "reply_text", None)
        if reply_text is None:
            return None

        try:
            return await reply_text(text)
        except Exception as e:
            logger.warning("Failed to send Telegram progress message: %s", e)
            return None

    async def _finish_progress_message_safely(self, query, progress_message, text: str) -> bool:
        """Turn the progress message into a final receipt, or send a fallback receipt."""
        edit_text = getattr(progress_message, "edit_text", None) if progress_message else None
        if edit_text is not None:
            try:
                await edit_text(text)
                return True
            except Exception as e:
                logger.warning("Failed to edit Telegram progress message: %s", e)

        message = getattr(query, "message", None)
        reply_text = getattr(message, "reply_text", None)
        if reply_text is not None:
            try:
                await reply_text(text)
                return True
            except Exception as e:
                logger.warning("Failed to send Telegram fallback receipt: %s", e)

        await self._edit_callback_message_safely(query, text)
        return False

    @authorized_only
    async def start_command(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> int:
        """Handle /start command."""
        stats = self.db.get_category_stats()
        total = sum(stats.values())

        await update.message.reply_text(
            f"Welcome to Memory Palace!\n\n"
            f"You have {total} lessons stored.\n\n"
            f"Commands:\n"
            f"/add - Add a new lesson\n"
            f"/search <query> - Search lessons\n"
            f"/random - Get a random lesson\n"
            f"/stats - View statistics\n"
            f"/cancel - Cancel current operation\n\n"
            f"Paste a YouTube or article link to preview insights, or send text to distill into a lesson."
        )
        return State.AWAITING_LESSON

    @authorized_only
    async def add_command(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> int:
        """Handle /add command."""
        await update.message.reply_text(
            "Send me the text you want to distill into a lesson.\n\n"
            "This can be a long paragraph, an observation, or any insight you want to remember."
        )
        return State.AWAITING_LESSON

    @authorized_only
    async def search_command(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> int:
        """Handle /search command."""
        query = " ".join(context.args) if context.args else ""

        if not query:
            await update.message.reply_text(
                "Usage: /search <query>\n\n"
                "Example: /search game theory strategy"
            )
            return State.AWAITING_LESSON

        results = self.db.find_similar(query, top_k=5)

        if not results:
            await update.message.reply_text("No lessons found matching your query.")
            return State.AWAITING_LESSON

        response = f"Found {len(results)} lessons:\n\n"
        for i, result in enumerate(results, 1):
            cat_display = CATEGORIES.get(
                result.lesson.metadata.category.value, {}
            ).get("display", result.lesson.metadata.category.value)
            response += (
                f"{i}. [{cat_display}]\n"
                f"   {result.lesson.distilled_text}\n"
                f"   (similarity: {result.similarity_score:.2f})\n\n"
            )

        await update.message.reply_text(response)
        return State.AWAITING_LESSON

    @authorized_only
    async def archive_command(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> int:
        """Handle /archive command - index article URL to Knowledge Archive."""
        url = " ".join(context.args) if context.args else ""

        if not url or not url.startswith("http"):
            await update.message.reply_text(
                "Usage: /archive <url>\n\n"
                "Example: /archive https://paulgraham.com/ds.html\n\n"
                "This will scrape, summarize, and index the article to your Knowledge Archive."
            )
            return State.AWAITING_LESSON

        # Import here to avoid circular imports
        from helper_functions.knowledge_archive_db import KnowledgeArchiveDB
        from helper_functions.knowledge_archive_processor import process_article
        from helper_functions.link_ingestion import LinkIngestionError, scrape_public_article

        db = KnowledgeArchiveDB()

        # Check for duplicate
        if db.url_exists(url):
            await update.message.reply_text(
                "This article is already in your Knowledge Archive."
            )
            return State.AWAITING_LESSON

        await update.message.reply_text(
            "Archiving article... This may take a moment."
        )

        # Scrape through the validated, size-capped downloader off the event loop.
        try:
            scraped = await asyncio.to_thread(scrape_public_article, url)
        except LinkIngestionError as e:
            await update.message.reply_text(f"Failed to archive: {e}")
            return State.AWAITING_LESSON
        if scraped is None:
            await update.message.reply_text(
                "Failed to archive: Could not scrape content from URL."
            )
            return State.AWAITING_LESSON

        min_word_count = getattr(config, "knowledge_archive_min_word_count", 75)
        if scraped.word_count < min_word_count:
            await update.message.reply_text(
                f"Failed to archive: Content too short ({scraped.word_count} words < {min_word_count})."
            )
            return State.AWAITING_LESSON

        # Process with LLM
        try:
            entry = process_article(scraped, url)
            db.add_entry(entry)

            # Format response
            tags_str = ", ".join(entry.metadata.tags) if entry.metadata.tags else "none"
            takeaway_preview = entry.takeaways[:500] + "..." if len(entry.takeaways) > 500 else entry.takeaways

            msg = (
                f"Archived to Knowledge Archive!\n\n"
                f"**{entry.metadata.title}**\n\n"
                f"**Summary:**\n{entry.summary}\n\n"
                f"**Key Takeaways:**\n{takeaway_preview}\n\n"
                f"Tags: {tags_str}"
            )
            await update.message.reply_text(msg, parse_mode="Markdown")

        except Exception as e:
            logger.error(f"Archive processing failed: {e}")
            await update.message.reply_text(f"Archive failed: {e}")

        return State.AWAITING_LESSON

    @authorized_only
    async def random_command(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> int:
        """Handle /random command."""
        lesson = self.db.get_random_lesson(exclude_recent=False)

        if not lesson:
            await update.message.reply_text("No lessons in the database yet!")
            return State.AWAITING_LESSON

        cat_display = CATEGORIES.get(
            lesson.metadata.category.value, {}
        ).get("display", lesson.metadata.category.value)

        await update.message.reply_text(
            f"📚 Random Lesson\n\n"
            f"Category: {cat_display}\n\n"
            f"{lesson.distilled_text}"
        )
        return State.AWAITING_LESSON

    @authorized_only
    async def stats_command(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> int:
        """Handle /stats command."""
        stats = self.db.get_category_stats()
        total = sum(stats.values())

        response = "📊 Memory Palace Statistics\n\n"
        response += f"Total lessons: {total}\n\n"
        response += "By category:\n"

        for cat_value, count in sorted(stats.items(), key=lambda x: -x[1]):
            cat_display = CATEGORIES.get(cat_value, {}).get("display", cat_value)
            pct = (count / total * 100) if total > 0 else 0
            response += f"  • {cat_display}: {count} ({pct:.1f}%)\n"

        await update.message.reply_text(response)
        return State.AWAITING_LESSON

    async def cancel_command(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> int:
        """Handle /cancel command."""
        context.user_data.clear()
        await update.message.reply_text(
            "Operation cancelled. Send /add to start again."
        )
        return ConversationHandler.END

    @authorized_only
    async def receive_lesson_text(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> int:
        """Handle incoming text with intent detection.

        Routes to appropriate handler based on detected intent:
        - ANSWER_QUESTION: Ask EDITH a question
        - ADD_LESSON: Distill and save a new lesson
        - GET_RANDOM: Return a random lesson
        - SEARCH: Search lessons by query
        - GET_STATS: Show statistics
        - HELP: Show help message
        - FORGET: Forget specific knowledge
        """
        text = update.message.text
        user_id = update.effective_user.id

        # Add user message to session context
        self._add_to_context(user_id, "user", text)

        supported_url = self._extract_supported_url(text)
        if supported_url:
            return await self._handle_link_message(update, context, supported_url)

        # Detect user intent
        logger.info(f"Detecting intent for: {text[:50]}...")
        intent_result = detect_intent(text)
        logger.info(f"Detected intent: {intent_result.intent}")

        # Route based on intent
        if intent_result.intent == UserIntent.ANSWER_QUESTION:
            query = intent_result.search_query or text
            return await self._handle_answer_question(update, context, query)

        elif intent_result.intent == UserIntent.GET_RANDOM:
            return await self._handle_get_random(update, context)

        elif intent_result.intent == UserIntent.SEARCH:
            query = intent_result.search_query or text
            return await self._handle_search(update, context, query)

        elif intent_result.intent == UserIntent.GET_STATS:
            return await self._handle_stats(update, context)

        elif intent_result.intent == UserIntent.HELP:
            return await self._handle_help(update, context)

        elif intent_result.intent == UserIntent.FORGET:
            query = intent_result.search_query or text
            return await self._handle_forget(update, context, query)

        # Default: ADD_LESSON - distill and save
        return await self._handle_add_lesson(update, context, text)

    async def _handle_link_message(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        url: str,
    ) -> int:
        """Extract a pasted URL and ask whether to save the insights."""
        progress_message = await update.message.reply_text(
            "Analyzing link... Extracting the complete source."
        )
        loop = asyncio.get_running_loop()
        # asyncio.wait_for cannot stop a to_thread worker, so the worker polls
        # this event and stops making LLM calls once analysis is abandoned.
        cancel_event = threading.Event()
        progress_tasks: set = set()

        def report_progress(status: str) -> None:
            if cancel_event.is_set():
                return

            async def edit_progress() -> None:
                if cancel_event.is_set():
                    return
                try:
                    await progress_message.edit_text(f"Analyzing link...\n\n{status}")
                except Exception as exc:
                    logger.debug("Could not update link progress message: %s", exc)

            def schedule() -> None:
                if cancel_event.is_set():
                    return
                task = loop.create_task(edit_progress())
                progress_tasks.add(task)
                task.add_done_callback(progress_tasks.discard)

            loop.call_soon_threadsafe(schedule)

        def stop_progress() -> None:
            """Stop the worker and drop progress edits so they cannot overwrite the result."""
            cancel_event.set()
            for task in list(progress_tasks):
                task.cancel()

        try:
            analysis_timeout = getattr(
                config, "link_ingestion_analysis_timeout_seconds", 900
            )
            if not isinstance(analysis_timeout, (int, float)):
                analysis_timeout = 900
            preview = await asyncio.wait_for(
                asyncio.to_thread(
                    prepare_link_preview,
                    url,
                    db=self.db,
                    progress=report_progress,
                    cancel_event=cancel_event,
                ),
                timeout=analysis_timeout,
            )
        except asyncio.TimeoutError:
            stop_progress()
            logger.error("Link analysis timed out for %s", url)
            await progress_message.edit_text(
                "Link analysis timed out before a complete preview was ready. Nothing was saved."
            )
            self._clear_link_preview(context)
            return State.AWAITING_LESSON
        except Exception as e:
            stop_progress()
            logger.error("Link preview failed for %s: %s", url, e)
            await progress_message.edit_text(f"Failed to analyze link: {e}")
            self._clear_link_preview(context)
            return State.AWAITING_LESSON
        finally:
            # Covers task cancellation (bot shutdown) as well as normal exits.
            stop_progress()

        self._store_link_preview(context, preview)
        include_archive = not preview.already_archived
        try:
            await progress_message.edit_text(
                f"Analysis complete: {preview.content.word_count:,} words across "
                f"{preview.chunk_count} section(s)."
            )
        except Exception:
            pass
        pages = self._paginate_telegram_text(self._format_link_preview_message(preview))
        for index, page in enumerate(pages):
            await update.message.reply_text(
                page,
                reply_markup=(
                    self._get_link_preview_keyboard(include_archive=include_archive)
                    if index == len(pages) - 1
                    else None
                ),
            )
        return State.CONFIRMING_LINK_PREVIEW

    async def _handle_get_random(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> int:
        """Handle get_random intent."""
        lesson = self.db.get_random_lesson(exclude_recent=False)

        if not lesson:
            await update.message.reply_text("No lessons in your Memory Palace yet!")
            return State.AWAITING_LESSON

        cat_display = CATEGORIES.get(
            lesson.metadata.category.value, {}
        ).get("display", lesson.metadata.category.value)

        await update.message.reply_text(
            f"📚 Here's a lesson from your Memory Palace:\n\n"
            f"[{cat_display}]\n"
            f"{lesson.distilled_text}"
        )
        return State.AWAITING_LESSON

    async def _handle_search(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE, query: str
    ) -> int:
        """Handle search intent - iterative search across all three rooms."""
        # Iterative thresholds: try high first, then progressively lower
        THRESHOLDS = [0.5, 0.4, 0.3]

        # Get all results first (we'll filter by threshold)
        all_lesson_results = self.db.find_similar(query, top_k=5)
        all_archive_results = self.archive_db.find_similar(query, top_k=3)
        all_web_results = self.web_knowledge_db.find_similar(query, top_k=3)

        # Try each threshold until we find results
        used_threshold = None
        lesson_results = []
        archive_results = []
        web_results = []

        for threshold in THRESHOLDS:
            lesson_results = [r for r in all_lesson_results if r.similarity_score >= threshold]
            archive_results = [r for r in all_archive_results if r.similarity_score >= threshold]
            web_results = [r for r in all_web_results if r.similarity_score >= threshold]

            total_found = len(lesson_results) + len(archive_results) + len(web_results)
            if total_found > 0:
                used_threshold = threshold
                break

        if used_threshold is None:
            # No results even at lowest threshold - show best available anyway
            best_results = []
            if all_lesson_results:
                best_results.append(("lesson", all_lesson_results[0]))
            if all_archive_results:
                best_results.append(("archive", all_archive_results[0]))
            if all_web_results:
                best_results.append(("web", all_web_results[0]))

            if best_results:
                # Sort by score and show the best one
                best_results.sort(key=lambda x: x[1].similarity_score, reverse=True)
                best_type, best = best_results[0]
                response = f"🔍 No strong matches for: {query}\n\n"
                response += f"Best available ({best.similarity_score:.0%} relevance):\n\n"

                if best_type == "archive":
                    entry = best.entry
                    response += f"📰 {entry.metadata.title} ({entry.metadata.source_domain})\n\n"
                    response += f"Summary: {entry.summary}\n\n"
                    response += f"Key Takeaways:\n{entry.takeaways}"
                elif best_type == "lesson":
                    response += f"📚 {best.lesson.distilled_text}"
                else:
                    response += f"🌐 {best.knowledge.distilled_text}"

                await update.message.reply_text(response)
            else:
                await update.message.reply_text(f"No knowledge found for: {query}")
            return State.AWAITING_LESSON

        # Build response with found results
        total_found = len(lesson_results) + len(archive_results) + len(web_results)
        confidence_label = "high" if used_threshold >= 0.5 else "moderate" if used_threshold >= 0.4 else "partial"
        response = f"🔍 Found {total_found} results ({confidence_label} relevance):\n\n"

        # Lessons room
        if lesson_results:
            response += f"📚 Lessons ({len(lesson_results)}):\n"
            for i, result in enumerate(lesson_results, 1):
                cat_display = CATEGORIES.get(
                    result.lesson.metadata.category.value, {}
                ).get("display", result.lesson.metadata.category.value)
                response += (
                    f"{i}. [{cat_display}] ({result.similarity_score:.0%})\n"
                    f"   {result.lesson.distilled_text}\n\n"
                )

        # Archive room - show full summary and takeaways
        if archive_results:
            response += f"📰 Archive ({len(archive_results)}):\n"
            for i, result in enumerate(archive_results, 1):
                entry = result.entry
                response += (
                    f"{i}. [{entry.metadata.source_domain}] ({result.similarity_score:.0%})\n"
                    f"   📄 {entry.metadata.title}\n\n"
                    f"   Summary:\n"
                    f"   {entry.summary}\n\n"
                    f"   Key Takeaways:\n"
                    f"   {entry.takeaways}\n\n"
                )

        # Research room
        if web_results:
            response += f"🌐 Research ({len(web_results)}):\n"
            for i, result in enumerate(web_results, 1):
                response += f"{i}. ({result.similarity_score:.0%}) {result.knowledge.distilled_text[:150]}...\n\n"

        await update.message.reply_text(response)
        return State.AWAITING_LESSON

    async def _handle_stats(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> int:
        """Handle get_stats intent."""
        stats = self.db.get_category_stats()
        total = sum(stats.values())

        response = "📊 Memory Palace Statistics\n\n"
        response += f"Total lessons: {total}\n\n"
        response += "By category:\n"

        for cat_value, count in sorted(stats.items(), key=lambda x: -x[1]):
            cat_display = CATEGORIES.get(cat_value, {}).get("display", cat_value)
            pct = (count / total * 100) if total > 0 else 0
            response += f"  {cat_display}: {count} ({pct:.1f}%)\n"

        await update.message.reply_text(response)
        return State.AWAITING_LESSON

    async def _handle_help(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> int:
        """Handle help intent."""
        await update.message.reply_text(
            "🏛️ EDITH - Your Knowledge Assistant\n\n"
            "I understand natural language! Try:\n\n"
            "🔗 To ingest a link:\n"
            '   "https://youtu.be/..." or "https://example.com/article"\n\n'
            "❓ To ask a question:\n"
            '   "What is game theory?"\n'
            '   "How does compound interest work?"\n\n'
            "📥 To add a lesson:\n"
            '   "I learned that X today"\n'
            '   "Here\'s an insight: X"\n\n'
            "🎲 To get a random lesson:\n"
            '   "Tell me something I learned"\n\n'
            "🔍 To search:\n"
            '   "Find lessons about Y"\n\n'
            "🗑️ To forget:\n"
            '   "Forget everything about X"\n\n'
            "Or use commands:\n"
            "/add - Add a lesson\n"
            "/random - Random lesson\n"
            "/search <query> - Search\n"
            "/stats - Statistics"
        )
        return State.AWAITING_LESSON

    async def _handle_answer_question(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE, question: str
    ) -> int:
        """Handle ANSWER_QUESTION intent - ask EDITH a question."""
        user_id = update.effective_user.id
        session_context = self._get_context(user_id)

        # Get answer from the engine
        result = self.answer_engine.answer(
            question=question,
            session_context=session_context,
        )

        # Store result for potential research follow-up
        context.user_data["last_question"] = question
        context.user_data["last_answer_result"] = result

        # Format and send response
        if result.source_type == SourceType.NONE:
            # No knowledge found - offer to research
            msg = (
                f"{result.reasoning_prefix}\n\n"
                "I don't have any knowledge about this topic."
            )
            if result.related_topics:
                msg += "\n\nRelated topics I know about:\n"
                for topic in result.related_topics:
                    msg += f"  - {topic}\n"
            msg += "\n\nWould you like me to research this?"

            await update.message.reply_text(
                msg,
                reply_markup=self._get_research_keyboard()
            )
            return State.AWAITING_RESEARCH_CONFIRM

        # We have an answer
        response = format_answer_for_telegram(result)

        # Add EDITH response to context
        self._add_to_context(user_id, "assistant", result.answer_text)

        # Check if we should offer to research more (partial match)
        if result.offer_to_research:
            response += "\n\nWould you like me to research this further?"
            await update.message.reply_text(
                response,
                reply_markup=self._get_research_keyboard()
            )
            return State.AWAITING_RESEARCH_CONFIRM

        # 50% chance of Socratic follow-up for good matches
        if result.confidence_tier == ConfidenceTier.VERY_CONFIDENT and random.random() < 0.5:
            response += "\n\nDoes this align with what you expected?"
            context.user_data["awaiting_socratic"] = True

        await update.message.reply_text(response)

        # Wiki auto-file: persist high-confidence multi-source answers
        if result.confidence_tier == ConfidenceTier.VERY_CONFIDENT:
            sources = []
            for m in result.wisdom_matches:
                sources.append(m.lesson.distilled_text[:60])
            for m in result.archive_matches:
                sources.append(getattr(m.entry.metadata, "title", "archive")[:60])
            for m in result.knowledge_matches:
                sources.append(getattr(m.knowledge.metadata, "original_query", "web")[:60])

            if len(sources) >= 3:
                try:
                    from wiki.telegram_commands import trigger_wiki_auto_file
                    chat_id = update.effective_chat.id if update.effective_chat else None
                    bot_send = context.bot.send_message if context.bot else None
                    asyncio.create_task(
                        asyncio.to_thread(
                            trigger_wiki_auto_file,
                            question,
                            result.answer_text,
                            sources,
                            bot_send,
                            chat_id,
                            loop=asyncio.get_running_loop(),
                        )
                    )
                except ImportError:
                    pass

        return State.AWAITING_LESSON

    async def _handle_forget(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE, query: str
    ) -> int:
        """Handle FORGET intent - soft delete knowledge."""
        # Find matching lessons
        similar = self.db.find_similar(query, top_k=5, include_forgotten=False)

        if not similar:
            await update.message.reply_text(
                "I couldn't find any lessons matching that topic."
            )
            return State.AWAITING_LESSON

        # Show what will be forgotten
        context.user_data["forget_query"] = query
        context.user_data["forget_matches"] = [s.lesson.id for s in similar if s.similarity_score >= 0.7]

        matching = [s for s in similar if s.similarity_score >= 0.7]
        if not matching:
            await update.message.reply_text(
                "I found some related lessons, but none are close enough matches:\n\n"
                + "\n".join([f"  - {s.lesson.distilled_text[:60]}..." for s in similar[:3]])
                + "\n\nBe more specific about what to forget."
            )
            return State.AWAITING_LESSON

        msg = f"I found {len(matching)} lessons to forget:\n\n"
        for s in matching[:5]:
            msg += f"  - {s.lesson.distilled_text[:80]}...\n"
        msg += "\nAre you sure you want to forget these?"

        await update.message.reply_text(
            msg,
            reply_markup=self._get_forget_keyboard()
        )
        return State.CONFIRMING_FORGET

    async def handle_link_preview_response(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> int:
        """Handle save or skip actions for a pasted-link preview."""
        query = update.callback_query

        pending = context.user_data.get("pending_link_preview")
        if not pending:
            await self._answer_callback_safely(query, text="That link preview expired.")
            await self._edit_callback_message_safely(
                query,
                "I've lost track of that link preview. Please paste the link again."
            )
            return State.AWAITING_LESSON

        if query.data == "link_skip":
            await self._answer_callback_safely(query, text="Skipped")
            title = pending.get("title", "that link")
            self._clear_link_preview(context)
            await self._edit_callback_message_safely(
                query,
                f"Skipped saving insights from {title}.",
            )
            return State.AWAITING_LESSON

        preview = pending.get("preview")
        if preview is None:
            await self._answer_callback_safely(query, text="Preview expired.")
            self._clear_link_preview(context)
            await self._edit_callback_message_safely(
                query,
                "I've lost the extracted preview state. Please paste the link again."
            )
            return State.AWAITING_LESSON

        created_at = getattr(preview, "created_at", None)
        ttl_minutes = getattr(config, "link_ingestion_preview_ttl_minutes", 30)
        if not isinstance(ttl_minutes, (int, float)):
            ttl_minutes = 30
        if isinstance(created_at, datetime):
            if created_at.tzinfo is None:
                created_at = created_at.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) - created_at > timedelta(minutes=ttl_minutes):
                await self._answer_callback_safely(query, text="Preview expired.")
                self._clear_link_preview(context)
                await self._edit_callback_message_safely(
                    query,
                    "That preview expired before it was saved. Please paste the link again.",
                )
                return State.AWAITING_LESSON

        save_archive = query.data == "link_save_archive"
        title = pending.get("title", "Untitled")
        await self._answer_callback_safely(query, text="Saving to Memory Palace...")
        await self._edit_callback_message_safely(
            query,
            f"Saving insights from {title}...\n\n"
            "I'll post a confirmation below when the database write finishes.",
        )
        progress_message = await self._send_progress_message_safely(
            query,
            f"Saving insights from {title}...\n"
            "I'll confirm when the Memory Palace write finishes.",
        )

        try:
            async with self._lesson_write_lock:
                result = await asyncio.to_thread(
                    save_link_preview,
                    preview,
                    save_archive=save_archive,
                    db=self.db,
                )
        except Exception as e:
            logger.error("Failed saving link preview for %s: %s", pending.get("source_url"), e)
            self._clear_link_preview(context)
            failure_text = f"Failed to save extracted insights from {title}: {e}"
            posted_below = await self._finish_progress_message_safely(
                query,
                progress_message,
                failure_text,
            )
            if posted_below:
                await self._edit_callback_message_safely(
                    query,
                    f"Save failed for {title}.\n\nDetails posted below.",
                )
            return State.AWAITING_LESSON

        archive_status = result.archive_status
        if pending.get("already_archived") and not save_archive:
            archive_status = "Already in Knowledge Archive (skipped)"

        self._clear_link_preview(context)
        receipt_text = (
            f"✅ Saved insights from {title}\n\n"
            f"Lessons saved: {result.edith_count}\n"
            f"Duplicates skipped: {result.duplicate_count}\n"
            f"Local Memory: {result.local_memory_status}\n"
            f"Archive: {archive_status}"
        )
        posted_below = await self._finish_progress_message_safely(
            query,
            progress_message,
            receipt_text,
        )
        if posted_below:
            await self._edit_callback_message_safely(
                query,
                f"Saved insights from {title}.\n\nConfirmation posted below.",
            )

        # Wiki hook: update wiki pages in background (non-blocking)
        if preview is not None:
            try:
                from wiki.telegram_commands import trigger_wiki_ingest
                asyncio.create_task(
                    asyncio.to_thread(
                        trigger_wiki_ingest,
                        preview.content,
                        "ingest_link",
                        loop=asyncio.get_running_loop(),
                    )
                )
            except ImportError:
                pass

        return State.AWAITING_LESSON

    async def handle_research_confirmation(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> int:
        """Handle research confirmation response."""
        query = update.callback_query
        await query.answer()

        if query.data == "research_no":
            # User doesn't want research - just acknowledge
            last_result = context.user_data.get("last_answer_result")
            if last_result and last_result.answer_text:
                await query.edit_message_text(
                    format_answer_for_telegram(last_result)
                )
            else:
                await query.edit_message_text("Understood. Let me know if you have other questions!")
            return State.AWAITING_LESSON

        # User wants research
        question = context.user_data.get("last_question", "")
        if not question:
            await query.edit_message_text("I've lost track of the question. Please ask again.")
            return State.AWAITING_LESSON

        await query.edit_message_text("🔍 Researching: Searching for sources...")

        # Do the research (this will be async in Phase 4)
        try:
            from helper_functions.web_researcher import conduct_web_research

            # Update progress
            await query.edit_message_text("🔍 Researching: Scraping sources...")

            report = conduct_web_research(
                query=question,
                provider=config.memory_palace_provider,
                max_sources=8,
            )

            await query.edit_message_text("🔍 Researching: Synthesizing answer...")

            # Distill the research into a single-line insight
            distilled = distill_lesson(report)

            # Calculate confidence based on report quality
            source_count = report.count("Source") if report else 0
            confidence = calculate_confidence_tier(source_count, sources_agree=True)

            # Save to web knowledge store
            knowledge = WebKnowledge(
                distilled_text=distilled.distilled_text,
                metadata=WebKnowledgeMetadata(
                    source_urls=[],  # Would be extracted from report
                    original_query=question,
                    created_at=datetime.now(),
                    expires_at=datetime.now() + timedelta(days=7),
                    confidence_tier=confidence,
                    distilled_by_model=config.memory_palace_primary_model or "unknown",
                    source_count=source_count,
                )
            )
            self.web_knowledge_db.add_knowledge(knowledge)

            # Check for conflict with stored user wisdom
            wisdom_matches = self.db.find_similar(question, top_k=1)

            if wisdom_matches and wisdom_matches[0].similarity_score >= 0.6:
                # Check if the research conflicts with stored wisdom
                best_wisdom = wisdom_matches[0]
                has_conflict = self.answer_engine.check_for_conflict(
                    best_wisdom, distilled.distilled_text
                )

                if has_conflict:
                    # Store conflict context for resolution
                    context.user_data["conflict_wisdom"] = best_wisdom
                    context.user_data["conflict_new_info"] = distilled.distilled_text
                    context.user_data["conflict_knowledge_id"] = knowledge.id

                    conflict_msg = (
                        "I found a potential conflict:\n\n"
                        f"**Your stored wisdom:**\n{best_wisdom.lesson.distilled_text}\n\n"
                        f"**New research:**\n{distilled.distilled_text}\n\n"
                        "Is your stored wisdom a personal preference (keep it) "
                        "or an outdated fact (update it)?"
                    )
                    await query.edit_message_text(
                        conflict_msg,
                        reply_markup=self._get_conflict_keyboard()
                    )
                    return State.RESOLVING_CONFLICT

            # Format the teaching response
            confidence_display = {
                ConfidenceTier.VERY_CONFIDENT: "Very confident",
                ConfidenceTier.FAIRLY_SURE: "Fairly sure",
                ConfidenceTier.UNCERTAIN: "Uncertain",
            }

            response = (
                f"EDITH learned something new!\n\n"
                f"[Researched: {confidence_display[confidence]}]\n\n"
                f"**Key Insight:**\n{distilled.distilled_text}\n\n"
            )

            # Add supporting context from the report (truncated)
            if len(report) > 500:
                response += f"**Summary:**\n{report[:400]}...\n\n"

            # 50% chance of Socratic follow-up
            if random.random() < 0.5:
                response += "Does this align with what you expected?"
                context.user_data["awaiting_socratic"] = True

            await query.edit_message_text(response)

        except Exception as e:
            logger.error(f"Research failed: {e}")
            await query.edit_message_text(
                f"Research failed: {e}\n\n"
                "I'll answer from what I know instead."
            )
            # Fallback to memory-only answer
            last_result = context.user_data.get("last_answer_result")
            if last_result and last_result.answer_text:
                await update.effective_message.reply_text(
                    format_answer_for_telegram(last_result)
                )

        return State.AWAITING_LESSON

    async def handle_forget_confirmation(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> int:
        """Handle forget confirmation response."""
        query = update.callback_query
        await query.answer()

        if query.data == "forget_no":
            context.user_data.pop("forget_query", None)
            context.user_data.pop("forget_matches", None)
            await query.edit_message_text("Cancelled. Your lessons are safe.")
            return State.AWAITING_LESSON

        # User confirmed forget
        forget_query = context.user_data.get("forget_query", "")
        count = self.db.forget_by_query(forget_query)

        context.user_data.pop("forget_query", None)
        context.user_data.pop("forget_matches", None)

        await query.edit_message_text(
            f"Done. Marked {count} lessons as forgotten.\n\n"
            "(They can be recovered if needed.)"
        )
        return State.AWAITING_LESSON

    async def handle_socratic_response(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> int:
        """Handle Socratic follow-up response (just acknowledge, don't store)."""
        _ = update.message.text  # Acknowledge but don't store
        context.user_data["awaiting_socratic"] = False

        # Thoughtful acknowledgment
        await update.message.reply_text(
            "That's a great reflection. These connections help solidify understanding."
        )
        return State.AWAITING_LESSON

    async def handle_conflict_resolution(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> int:
        """Handle conflict resolution response."""
        query = update.callback_query
        await query.answer()

        conflict_wisdom = context.user_data.get("conflict_wisdom")
        new_info = context.user_data.get("conflict_new_info")

        if not conflict_wisdom or not new_info:
            await query.edit_message_text(
                "I've lost track of the conflict context. Please continue."
            )
            return State.AWAITING_LESSON

        if query.data == "conflict_keep":
            # User says it's a personal preference - keep existing wisdom
            await query.edit_message_text(
                "Understood! I'll keep your stored wisdom as a personal preference.\n\n"
                f"**Your wisdom:** {conflict_wisdom.lesson.distilled_text}\n\n"
                "The new research has still been saved to my web knowledge store "
                "for reference, but your personal wisdom takes priority."
            )

        elif query.data == "conflict_update":
            # User says it's outdated - soft delete the old wisdom
            if conflict_wisdom.lesson.id:
                self.db._mark_forgotten(conflict_wisdom.lesson.id)
                await query.edit_message_text(
                    "Got it! I've marked your previous wisdom as outdated.\n\n"
                    f"**Old (forgotten):** {conflict_wisdom.lesson.distilled_text}\n\n"
                    f"**Updated:** {new_info}\n\n"
                    "The new research is now your primary reference for this topic."
                )
            else:
                await query.edit_message_text(
                    "I couldn't update the old wisdom, but the new research "
                    f"has been saved:\n\n{new_info}"
                )

        # Clean up conflict context
        context.user_data.pop("conflict_wisdom", None)
        context.user_data.pop("conflict_new_info", None)
        context.user_data.pop("conflict_knowledge_id", None)

        return State.AWAITING_LESSON

    async def _handle_add_lesson(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE, text: str
    ) -> int:
        """Handle add_lesson intent - distill and save."""
        context.user_data["original_input"] = text

        await update.message.reply_text("Distilling your insight... ✨")

        # Get few-shot examples from database
        few_shot_examples = self.db.get_few_shot_examples()

        # Distill the lesson
        try:
            result = distill_lesson(text, few_shot_examples=few_shot_examples)
        except Exception as e:
            logger.error(f"Distillation failed: {e}")
            await update.message.reply_text(
                f"Failed to distill: {e}\n\nPlease try again or rephrase."
            )
            return State.AWAITING_LESSON

        context.user_data["distilled_text"] = result.distilled_text
        context.user_data["suggested_category"] = result.suggested_category
        context.user_data["suggested_tags"] = result.suggested_tags

        # Check for duplicate
        duplicate = self.db.check_duplicate(result.distilled_text)
        if duplicate:
            context.user_data["duplicate_match"] = duplicate

            await update.message.reply_text(
                f"⚠️ Similar lesson found!\n\n"
                f"Existing:\n{duplicate.lesson.distilled_text}\n\n"
                f"Similarity: {duplicate.similarity_score:.2f}\n\n"
                f"New:\n{result.distilled_text}\n\n"
                f"Do you want to add anyway?",
                reply_markup=self._get_duplicate_keyboard()
            )
            return State.CONFIRMING_DUPLICATE

        # Show distilled result for confirmation
        cat_display = CATEGORIES.get(
            result.suggested_category, {}
        ).get("display", result.suggested_category)

        tags_str = ", ".join(result.suggested_tags) if result.suggested_tags else "none"

        await update.message.reply_text(
            f"📝 Distilled Lesson:\n\n"
            f"{result.distilled_text}\n\n"
            f"Suggested category: {cat_display}\n"
            f"Suggested tags: {tags_str}\n\n"
            f"Is this correct?",
            reply_markup=self._get_confirmation_keyboard()
        )
        return State.CONFIRMING_DISTILLED

    async def handle_duplicate_response(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> int:
        """Handle duplicate confirmation response."""
        query = update.callback_query
        await query.answer()

        if query.data == "cancel_dup":
            context.user_data.clear()
            await query.edit_message_text("Cancelled. Send /add to try again.")
            return ConversationHandler.END

        # User chose to add anyway
        cat_display = CATEGORIES.get(
            context.user_data["suggested_category"], {}
        ).get("display", context.user_data["suggested_category"])

        tags_str = ", ".join(context.user_data.get("suggested_tags", [])) or "none"

        await query.edit_message_text(
            f"📝 Distilled Lesson:\n\n"
            f"{context.user_data['distilled_text']}\n\n"
            f"Suggested category: {cat_display}\n"
            f"Suggested tags: {tags_str}\n\n"
            f"Is this correct?",
            reply_markup=self._get_confirmation_keyboard()
        )
        return State.CONFIRMING_DISTILLED

    async def handle_distillation_response(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> int:
        """Handle confirmation of distilled lesson."""
        query = update.callback_query
        await query.answer()

        if query.data == "reject":
            context.user_data.clear()
            await query.edit_message_text("Rejected. Send /add to try again.")
            return ConversationHandler.END

        if query.data == "edit":
            await query.edit_message_text(
                "Please provide feedback or a corrected version.\n\n"
                "I'll re-distill based on your input."
            )
            return State.EDITING_LESSON

        # Approved - proceed to category selection
        await query.edit_message_text(
            f"Great! Select a category for this lesson:\n\n"
            f"{context.user_data['distilled_text']}",
            reply_markup=self._get_category_keyboard()
        )
        return State.CONFIRMING_CATEGORY

    async def handle_category_selection(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> int:
        """Handle category selection."""
        query = update.callback_query
        await query.answer()

        category = query.data.replace("cat_", "")

        # Create and save the lesson
        try:
            lesson = Lesson(
                distilled_text=context.user_data["distilled_text"],
                metadata=LessonMetadata(
                    category=LessonCategory(category),
                    source="telegram",
                    original_input=context.user_data["original_input"],
                    distilled_by_model=config.memory_palace_primary_model or "unknown",
                    tags=context.user_data.get("suggested_tags", []),
                )
            )
            lesson_id = self.db.add_lesson(lesson)

            cat_display = CATEGORIES.get(category, {}).get("display", category)
            await query.edit_message_text(
                f"✅ Lesson saved!\n\n"
                f"Category: {cat_display}\n"
                f"ID: {lesson_id[:8]}...\n\n"
                f"Send /add to add another lesson."
            )

            # Wiki hook: update wiki pages in background (non-blocking)
            try:
                from wiki.telegram_commands import trigger_wiki_ingest
                asyncio.create_task(
                    asyncio.to_thread(
                        trigger_wiki_ingest,
                        lesson,
                        "ingest_lesson",
                        loop=asyncio.get_running_loop(),
                    )
                )
            except ImportError:
                pass

        except Exception as e:
            logger.error(f"Failed to save lesson: {e}")
            await query.edit_message_text(
                f"Failed to save: {e}\n\nPlease try again with /add"
            )

        context.user_data.clear()
        return ConversationHandler.END

    @authorized_only
    async def handle_edit_feedback(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> int:
        """Handle edit feedback and re-distill."""
        feedback = update.message.text
        original = context.user_data.get("original_input", "")

        await update.message.reply_text("Re-distilling with your feedback... ✨")

        # Combine original input with feedback for re-distillation
        combined = f"Original: {original}\n\nUser feedback/correction: {feedback}"

        try:
            few_shot_examples = self.db.get_few_shot_examples()
            result = distill_lesson(combined, few_shot_examples=few_shot_examples)
        except Exception as e:
            logger.error(f"Re-distillation failed: {e}")
            await update.message.reply_text(
                f"Failed: {e}\n\nPlease try again or send /cancel"
            )
            return State.EDITING_LESSON

        context.user_data["distilled_text"] = result.distilled_text
        context.user_data["suggested_category"] = result.suggested_category
        context.user_data["suggested_tags"] = result.suggested_tags

        cat_display = CATEGORIES.get(
            result.suggested_category, {}
        ).get("display", result.suggested_category)

        tags_str = ", ".join(result.suggested_tags) if result.suggested_tags else "none"

        await update.message.reply_text(
            f"📝 Updated Lesson:\n\n"
            f"{result.distilled_text}\n\n"
            f"Suggested category: {cat_display}\n"
            f"Suggested tags: {tags_str}\n\n"
            f"Is this correct?",
            reply_markup=self._get_confirmation_keyboard()
        )
        return State.CONFIRMING_DISTILLED

    async def _send_startup_message(self, application: Application) -> None:
        """Send a welcome message to the authorized user on bot startup."""
        self._schedule_memory_reminder(application)

        user_id = config.memory_palace_telegram_user_id
        if not user_id:
            logger.info("No telegram_user_id configured, skipping startup message")
            return

        try:
            stats = self.db.get_category_stats()
            lessons_total = sum(stats.values())
            web_stats = self.web_knowledge_db.get_stats()
            web_total = web_stats.get("valid", 0)
            archive_total = self.archive_db.get_entry_count()

            await application.bot.send_message(
                chat_id=user_id,
                text=(
                    f"EDITH is online!\n\n"
                    f"Your Memory Palace:\n"
                    f"  - Lessons room: {lessons_total} insights\n"
                    f"  - Archive room: {archive_total} articles\n"
                    f"  - Research room: {web_total} facts\n\n"
                    f"Ask me anything or send a lesson to save."
                ),
            )
            logger.info(f"Sent startup message to user {user_id}")
        except Exception as e:
            logger.warning(f"Failed to send startup message: {e}")

    def _schedule_memory_reminder(self, application: Application) -> None:
        """Schedule periodic random lesson reminders."""
        user_id = config.memory_palace_telegram_user_id
        if not user_id:
            logger.info("No telegram_user_id configured, skipping reminder scheduling")
            return

        interval = timedelta(hours=self.REMINDER_INTERVAL_HOURS)

        if application.job_queue is None:
            if self._reminder_task is not None and not self._reminder_task.done():
                logger.info("Async reminder loop already running")
                return
            self._reminder_task = asyncio.create_task(
                self._run_async_reminder_loop(application, user_id, interval),
                name=self.REMINDER_JOB_NAME,
            )
            logger.info(
                f"Job queue unavailable, using async reminder loop every {self.REMINDER_INTERVAL_HOURS} hours"
            )
            return

        # Ensure only one reminder job exists after restart/reload.
        existing_jobs = application.job_queue.get_jobs_by_name(self.REMINDER_JOB_NAME)
        for job in existing_jobs:
            job.schedule_removal()

        application.job_queue.run_repeating(
            callback=self._send_random_memory_reminder,
            interval=interval,
            first=interval,
            name=self.REMINDER_JOB_NAME,
            chat_id=user_id,
        )
        logger.info(
            f"Scheduled memory reminder every {self.REMINDER_INTERVAL_HOURS} hours"
        )

    async def _shutdown_background_tasks(self, application: Application) -> None:
        """Cancel fallback tasks that are not managed by PTB's job queue."""
        del application
        task = self._reminder_task
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        finally:
            self._reminder_task = None

    async def _run_async_reminder_loop(
        self,
        application: Application,
        chat_id: int,
        interval: timedelta,
    ) -> None:
        """Fallback reminder loop when PTB job queue is unavailable."""
        delay_seconds = interval.total_seconds()
        while True:
            try:
                await asyncio.sleep(delay_seconds)
                await self._send_random_memory_reminder_to_chat(
                    bot=application.bot,
                    chat_id=chat_id,
                )
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"Async reminder loop iteration failed: {e}")

    async def _send_random_memory_reminder(
        self, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Send a periodic memory reminder with recency-aware random selection."""
        chat_id = (
            getattr(getattr(context, "job", None), "chat_id", None)
            or config.memory_palace_telegram_user_id
        )
        if not chat_id:
            logger.info("No chat_id available for memory reminder")
            return

        await self._send_random_memory_reminder_to_chat(
            bot=context.bot,
            chat_id=chat_id,
        )

    async def _send_random_memory_reminder_to_chat(
        self,
        bot,
        chat_id: int,
    ) -> None:
        """Send one recency-aware random reminder message to a chat."""
        lesson = None
        attempted_ids = set()
        max_attempts = 5
        for _ in range(max_attempts):
            candidate = self.db.get_random_lesson(exclude_recent=True)
            if not candidate:
                break
            if candidate.id in attempted_ids:
                break
            attempted_ids.add(candidate.id)

            is_objective, reasons = is_objective_lesson_text(candidate.distilled_text)
            if is_objective:
                lesson = candidate
                break

            logger.info(
                "Skipping non-objective reminder lesson %s (%s)",
                candidate.id[:8],
                ",".join(reasons),
            )

        if not lesson:
            logger.info("No lessons available for periodic reminder")
            return

        category_value = (
            lesson.metadata.category.value
            if isinstance(lesson.metadata.category, LessonCategory)
            else str(lesson.metadata.category)
        )
        cat_display = CATEGORIES.get(category_value, {}).get("display", category_value)

        await bot.send_message(
            chat_id=chat_id,
            text=(
                "⏰ Memory reminder\n\n"
                f"[{cat_display}]\n"
                f"{lesson.distilled_text}"
            ),
        )

        try:
            self.db.mark_as_shown(lesson.id)
        except Exception as e:
            logger.warning(f"Failed to mark reminder lesson as shown: {e}")

    def build_application(self) -> Application:
        """Build the Telegram application with handlers."""
        application = (
            Application.builder()
            .token(self.token)
            .post_init(self._send_startup_message)
            .post_shutdown(self._shutdown_background_tasks)
            .build()
        )

        # Conversation handler for EDITH interactions
        conv_handler = ConversationHandler(
            entry_points=[
                CommandHandler("start", self.start_command),
                CommandHandler("add", self.add_command),
                MessageHandler(
                    filters.TEXT & ~filters.COMMAND,
                    self.receive_lesson_text
                ),
            ],
            states={
                State.AWAITING_LESSON: [
                    MessageHandler(
                        filters.TEXT & ~filters.COMMAND,
                        self.receive_lesson_text
                    ),
                ],
                State.CONFIRMING_LINK_PREVIEW: [
                    CallbackQueryHandler(
                        self.handle_link_preview_response,
                        pattern="^(link_save|link_save_archive|link_skip)$"
                    ),
                ],
                State.CONFIRMING_DUPLICATE: [
                    CallbackQueryHandler(
                        self.handle_duplicate_response,
                        pattern="^(add_anyway|cancel_dup)$"
                    ),
                ],
                State.CONFIRMING_DISTILLED: [
                    CallbackQueryHandler(
                        self.handle_distillation_response,
                        pattern="^(approve|edit|reject)$"
                    ),
                ],
                State.CONFIRMING_CATEGORY: [
                    CallbackQueryHandler(
                        self.handle_category_selection,
                        pattern="^cat_"
                    ),
                ],
                State.EDITING_LESSON: [
                    MessageHandler(
                        filters.TEXT & ~filters.COMMAND,
                        self.handle_edit_feedback
                    ),
                ],
                # New states for EDITH
                State.AWAITING_RESEARCH_CONFIRM: [
                    CallbackQueryHandler(
                        self.handle_research_confirmation,
                        pattern="^(research_yes|research_no)$"
                    ),
                ],
                State.CONFIRMING_FORGET: [
                    CallbackQueryHandler(
                        self.handle_forget_confirmation,
                        pattern="^(forget_yes|forget_no)$"
                    ),
                ],
                State.AWAITING_SOCRATIC: [
                    MessageHandler(
                        filters.TEXT & ~filters.COMMAND,
                        self.handle_socratic_response
                    ),
                ],
                State.RESOLVING_CONFLICT: [
                    CallbackQueryHandler(
                        self.handle_conflict_resolution,
                        pattern="^(conflict_keep|conflict_update)$"
                    ),
                ],
            },
            fallbacks=[
                CommandHandler("cancel", self.cancel_command),
            ],
            allow_reentry=True,
        )

        application.add_handler(conv_handler)

        # Standalone command handlers (outside conversation)
        application.add_handler(CommandHandler("search", self.search_command))
        application.add_handler(CommandHandler("random", self.random_command))
        application.add_handler(CommandHandler("stats", self.stats_command))
        application.add_handler(CommandHandler("archive", self.archive_command))

        # Wiki commands (registered only if wiki module is available)
        try:
            from wiki.telegram_commands import wiki_command, lint_command, wikistats_command
            application.add_handler(CommandHandler("wiki", authorized_only(wiki_command)))
            application.add_handler(CommandHandler("lint", authorized_only(lint_command)))
            application.add_handler(
                CommandHandler("wikistats", authorized_only(wikistats_command))
            )
            logger.info("Wiki commands registered: /wiki, /lint, /wikistats")
        except ImportError:
            logger.debug("Wiki module not available, skipping wiki commands")

        return application

    def run(self) -> None:
        """Run the bot using long-polling."""
        application = self.build_application()
        logger.info("Starting Memory Palace bot (long-polling mode)...")
        application.run_polling(allowed_updates=Update.ALL_TYPES)


def main():
    """CLI entry point for the bot."""
    parser = argparse.ArgumentParser(
        description="Memory Palace Telegram Bot"
    )
    parser.add_argument(
        "--discover",
        action="store_true",
        help="Run in discovery mode to find your Telegram user ID"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )

    args = parser.parse_args()

    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    # HTTP client INFO/DEBUG messages include the Telegram bot token in request
    # URLs. Keep transport logs quiet even when application logging is verbose.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    if args.discover:
        print("\n=== Discovery Mode ===")
        print("Bot will reply with your Telegram user ID when you message it.")
        print("After finding your ID, add it to config.yml:")
        print("  memory_palace:")
        print("    telegram_user_id: <your_id>")
        print("\nPress Ctrl+C to stop.\n")

    try:
        bot = MemoryPalaceBot()
        bot.run()
    except KeyboardInterrupt:
        print("\nBot stopped.")
    except Exception as e:
        logger.exception("Bot failed")
        print(f"\nBot failed: {e}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
