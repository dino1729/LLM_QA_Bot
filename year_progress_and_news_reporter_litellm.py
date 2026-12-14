"""
Year Progress and News Reporter (LiteLLM Version)
================================================

This script orchestrates the generation of a daily newsletter bundle. It performs the following tasks:
1. Calculates year and quarter progress.
2. Fetches weather data.
3. Selects a random personality and generates a motivational quote.
4. Generates a daily lesson using an LLM.
5. Gathers and aggregates news from Technology, Finance, and India categories.
6. Summarizes news into newsletter sections and a voice-friendly script.
7. (Optional) Generates a two-persona podcast dialogue based on the news briefing.
8. Persists all state into a versioned JSON bundle for caching and future reference.
9. Renders HTML reports and sends emails.
10. Generates high-quality TTS audio using NVIDIA Riva, VibeVoice, or Chatterbox (GPU).

CLI OPTIONS:
------------
--test, -t              Testing mode: use cache, skip email and audio.
--use-cache, -c         Use cached news data (raw source text) if available.
--full-cache            Use full bundle cache (skip all LLM generation including transcripts).
--refresh-cache         Force refresh of news cache even if valid cache exists.
--skip-email, -e        Skip sending emails.
--skip-audio, -a        Skip generating TTS audio.
--skip-news-audio       Skip generating news TTS audio only (still does progress audio).
--progress-only, -p     Run year progress flow only, skip all news generation.
--cache-info            Show cache status and exit.
--html-only             Only regenerate HTML from the latest bundle (no API calls).
--review                Review generated transcripts and wait for confirmation before audio synthesis.

TTS OPTIONS (Chatterbox is the default):
--riva-tts              Use NVIDIA Riva cloud TTS instead of default Chatterbox.
--local-tts             Use on-device VibeVoice TTS (local GPU) instead of Chatterbox.
--chatterbox-tts        Explicit Chatterbox TTS (default behavior, kept for compatibility).
                        LLM text generation includes paralinguistic tags
                        ([laugh], [chuckle], [cough]) for expressive speech synthesis.
--podcast               Transform the news briefing into a two-persona dialogue (Rick and Morty style).
--voice VOICE           VibeVoice preset for both progress and news audio with --local-tts
                        (default: en-frank_man for progress, en-mike_man for news).
--progress-voice VOICE  Voice for year progress report (Chatterbox mode).
                        Overrides config, randomization, and the voice recorded
                        in the bundle for --full-cache runs.
--news-voice VOICE      Voice for news briefing (Chatterbox mode).
--list-voices           List available VibeVoice voice presets and exit.
--list-chatterbox-voices List available Chatterbox voice files in voices/ folder and exit.

VOICE RANDOMIZATION:
Set 'newsletter_progress_voice_randomize: true' in config.yml to randomly select
a different voice from the voices/ folder for each run. CLI --progress-voice
overrides this setting. The news voice is never randomized. The voice chosen
for the persona text is the same one cloned for audio, and is recorded in the
bundle as meta.progress_voice_used so --full-cache reuses it.
"""

import argparse
import calendar
import logging
import random
from datetime import datetime
from pathlib import Path

# Helper functions for audio, email, and HTML rendering
from helper_functions.audio_processors import text_to_speech_nospeak
from helper_functions.email_utils import send_email
from helper_functions.html_templates import (
    render_newsletter_html_from_bundle,
    render_year_progress_html_from_bundle,
)
# Helper functions for lessons, personalities, and fallbacks
from helper_functions.lesson_utils import (
    get_random_lesson,
    get_random_personality,
    parse_lesson_to_dict,
)
# Cache management for news sources
from helper_functions.news_cache import (
    get_cache_info,
    load_news_cache,
    merge_and_save_news_cache,
)
from helper_functions.news_researcher import gather_daily_news
# LLM generation and parsing
from helper_functions.newsletter_generation import (
    generate_gpt_response,
    generate_gpt_response_voicebot,
    generate_newsletter_sections,
)
# State management and bundle building
from helper_functions.progress_bundle import (
    build_daily_bundle,
    load_bundle_json,
    save_to_output_dir,
    time_left_in_year,
    write_bundle_json,
)
from helper_functions.weather_utils import get_weather, get_weather_forecast, get_weather_location
from helper_functions.llm_client import get_client

# Memory Palace integration for curated lesson recall
try:
    from helper_functions.memory_palace_db import MemoryPalaceDB, CATEGORIES
    MEMORY_PALACE_AVAILABLE = True
except ImportError:
    MEMORY_PALACE_AVAILABLE = False

# VibeVoice TTS instances (lazy-loaded for --local-tts mode)
# Cache one TTS instance per voice for efficiency
_vibevoice_tts_cache = {}

NEWS_CATEGORIES = ("technology", "financial", "india")
DEFAULT_VIBEVOICE_PROGRESS_SPEAKER = "en-frank_man"
DEFAULT_VIBEVOICE_NEWS_SPEAKER = "en-mike_man"


def get_random_voice_from_folder(voices_folder: str = "voices") -> str:
    """Get a random voice name from the voices folder.
    
    Args:
        voices_folder: Path to the voices folder (default: "voices")
        
    Returns:
        Voice name without extension (e.g., "c3po", "morgan_freeman")
        Falls back to "c3po" if no voices found
    """
    voices_path = Path(voices_folder)
    if not voices_path.exists():
        logger.warning(f"Voices folder not found: {voices_path}")
        return "c3po"
    
    # Get all .wav files in the voices folder
    voice_files = list(voices_path.glob("*.wav"))
    if not voice_files:
        logger.warning(f"No voice files found in {voices_path}")
        return "c3po"
    
    # Pick a random voice and return name without extension
    random_voice = random.choice(voice_files)
    voice_name = random_voice.stem
    logger.info(f"🎲 Randomized progress voice: {voice_name}")
    return voice_name


def get_shared_chatterbox_tts():
    """
    Return the process-wide Chatterbox instance.

    Delegates to tts_chatterbox.get_chatterbox_tts so the reporter and the
    podcast orchestrator share one cached model (one copy in GPU memory).
    """
    from config import config
    from helper_functions.tts_chatterbox import get_chatterbox_tts

    return get_chatterbox_tts(
        model_type=config.chatterbox_tts_model_type,
        device=config.chatterbox_tts_device,
        cfg_weight=config.chatterbox_tts_cfg_weight,
        exaggeration=config.chatterbox_tts_exaggeration,
    )


def chatterbox_text_to_speech(
    text: str,
    output_path: str,
    voice_name: str = None,
    cfg_weight: float = None,
    exaggeration: float = None,
) -> bool:
    """
    Convert text to speech using Chatterbox TTS with voice cloning.
    Uses the shared split_text_for_chatterbox() function for sentence splitting.
    
    Args:
        text: The full transcript to synthesize.
        output_path: Path to save the resulting .wav file.
        voice_name: The voice file to clone (must exist in voices/{voice_name}.wav).
        cfg_weight: Classifier-free guidance weight (0.0-1.0).
        exaggeration: Speech exaggeration level (0.0-1.0).
    
    Returns:
        True if audio was successfully generated and saved, False otherwise.
    """
    from config import config
    from helper_functions.tts_chatterbox import split_text_for_chatterbox
    import numpy as np

    # The shared instance may have been created by another caller with
    # different defaults, so pass the configured values explicitly.
    if cfg_weight is None:
        cfg_weight = config.chatterbox_tts_cfg_weight
    if exaggeration is None:
        exaggeration = config.chatterbox_tts_exaggeration

    try:
        tts = get_shared_chatterbox_tts()

        # Use provided voice_name, or fall back to config defaults
        actual_voice = voice_name or config.newsletter_progress_voice or config.chatterbox_tts_default_voice
        if not actual_voice:
            raise ValueError(
                "No voice specified for Chatterbox TTS. Please provide one of:\n"
                "  1. --progress-voice or --news-voice CLI argument\n"
                "  2. 'newsletter_progress_voice' or 'newsletter_news_voice' in config.yml\n"
                "  3. 'chatterbox_tts_default_voice' in config.yml"
            )
        
        # Construct voice prompt path
        voice_path = Path(f"voices/{actual_voice}.wav")
        if not voice_path.exists():
            print(f"⚠ Voice file not found: {voice_path}")
            return False

        print(f"  Using Chatterbox voice: {actual_voice}")
        
        # Use shared sentence splitting function
        chunks = split_text_for_chatterbox(text, max_chars=300)
        if not chunks:
            print("⚠ Chatterbox: No text to synthesize after splitting")
            return False
        
        combined_audio = []
        print(f"  Synthesizing {len(chunks)} segments...")

        for chunk in chunks:
            # Each chunk is already properly sized by split_text_for_chatterbox
            audio_chunk = tts.synthesize(
                chunk,
                audio_prompt_path=str(voice_path),
                cfg_weight=cfg_weight,
                exaggeration=exaggeration,
            )
            
            if audio_chunk is not None and len(audio_chunk) > 0:
                combined_audio.append(audio_chunk)
                # Add a 0.1s silence buffer between segments for natural pacing
                silence = np.zeros(int(tts.sample_rate * 0.1), dtype=np.float32)
                combined_audio.append(silence)

        if not combined_audio:
            print("⚠ Chatterbox: No audio generated for any segments")
            return False

        # Concatenate all generated audio arrays
        final_audio = np.concatenate(combined_audio)

        # Ensure output is WAV (Chatterbox produces WAV directly)
        actual_output = str(output_path).replace('.mp3', '.wav')
        success = tts.save_audio(final_audio, actual_output)

        if success:
            duration = len(final_audio) / tts.sample_rate
            print(f"✓ Chatterbox: {duration:.1f}s audio saved to {actual_output} (voice: {actual_voice})")
            return True
        else:
            return False

    except Exception as e:
        print(f"⚠ Chatterbox error: {e}")
        return False


def get_vibevoice_tts(speaker: str = "wayne"):
    """
    Get or create a VibeVoice TTS instance for the specified speaker.
    Allows voice switching on the same instance for efficiency.
    """
    global _vibevoice_tts_cache

    speaker_key = speaker.lower()

    if speaker_key in _vibevoice_tts_cache:
        tts = _vibevoice_tts_cache[speaker_key]
        if tts.speaker != speaker_key:
            tts.speaker = speaker_key
            tts._load_voice_prompt()
        return tts

    from helper_functions.tts_vibevoice import VibeVoiceTTS
    tts = VibeVoiceTTS(speaker=speaker, use_gpu=True)
    _vibevoice_tts_cache[speaker_key] = tts
    return tts


def vibevoice_text_to_speech(
    text: str,
    output_path: str,
    speaker: str = "wayne",
    temperature: float = None,
    top_p: float = None,
    cfg_scale: float = None,
    excitement_level: str = "high",
    speed_multiplier: float = 1.15
) -> bool:
    """
    Convert text to speech using on-device VibeVoice TTS.
    Optimized for excitement and varied speed.

    temperature/top_p/cfg_scale default to the excitement preset; any value
    passed explicitly wins over the preset.
    """
    import soundfile as sf
    from scipy import signal

    # Excitement presets mapping
    excitement_presets = {
        "low": {"temperature": 0.7, "top_p": 0.85, "cfg_scale": 1.5},
        "medium": {"temperature": 0.9, "top_p": 0.9, "cfg_scale": 1.8},
        "high": {"temperature": 1.1, "top_p": 0.95, "cfg_scale": 2.0},
        "very_high": {"temperature": 1.3, "top_p": 0.98, "cfg_scale": 2.5},
    }

    preset = excitement_presets.get(excitement_level, excitement_presets["high"])
    if temperature is None:
        temperature = preset["temperature"]
    if top_p is None:
        top_p = preset["top_p"]
    if cfg_scale is None:
        cfg_scale = preset["cfg_scale"]

    try:
        tts = get_vibevoice_tts(speaker)
        formatted_text = text

        audio_data = tts.synthesize(
            formatted_text,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            cfg_scale=cfg_scale
        )

        if audio_data is None or len(audio_data) == 0:
            print("⚠ VibeVoice: No audio generated")
            return False

        # Apply time-stretching if multiplier is not 1.0
        if speed_multiplier != 1.0:
            try:
                import pyrubberband as pyrb
                audio_data = pyrb.time_stretch(audio_data, tts.sample_rate, speed_multiplier)
            except ImportError:
                try:
                    import librosa
                    audio_data = librosa.effects.time_stretch(y=audio_data, sr=tts.sample_rate, rate=speed_multiplier)
                except ImportError:
                    num_samples = int(len(audio_data) / speed_multiplier)
                    audio_data = signal.resample(audio_data, num_samples)

        actual_output = str(output_path).replace('.mp3', '.wav')
        sf.write(actual_output, audio_data, tts.sample_rate)

        duration = len(audio_data) / tts.sample_rate
        print(f"✓ VibeVoice: {duration:.1f}s audio saved to {actual_output}")
        return True

    except Exception as e:
        print(f"⚠ VibeVoice error: {e}")
        return False


# Logging configuration
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(funcName)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("newsletter_research_data")
LLM_PROVIDER = "litellm"


def generate_quote(random_personality, model_tier: str = "smart", model_name: str = None):
    """Wrapper for quote generation using the unified LLM client."""
    import helper_functions.quote_utils as qu
    original = qu.get_client
    qu.get_client = get_client
    try:
        return qu.generate_quote(random_personality, LLM_PROVIDER, model_tier=model_tier, model_name=model_name)
    finally:
        qu.get_client = original


def resolve_progress_voice(args, config) -> str | None:
    """Pick the progress voice: CLI > randomized (if enabled) > config."""
    if args.progress_voice:
        return args.progress_voice
    if config.newsletter_progress_voice_randomize:
        return get_random_voice_from_folder()
    return config.newsletter_progress_voice


def format_quote_for_prompt(quote_text: str, quote_author: str) -> str:
    """Return a single-quoted 'quote - author' line (generate_quote already adds quotes)."""
    text = (quote_text or "").strip()
    text = text.strip('"\u201c\u201d').strip()
    return f'"{text}" - {quote_author}'


def _usable_news(text) -> bool:
    """True for real gathered news (not None/empty or a legacy error string)."""
    return (
        isinstance(text, str)
        and bool(text.strip())
        and not text.lstrip().startswith("Unable to gather news")
    )


def _basic_news_fallback(category: str) -> str:
    return (
        f"Fresh {category} news could not be gathered for "
        f"{datetime.now().strftime('%B %d, %Y')}. Sources were unreachable during this run."
    )


def _load_same_day_bundle_news(output_dir: Path) -> dict:
    """Raw news sources from today's latest bundle, if one exists."""
    latest = output_dir / "daily_bundle_latest.json"
    if not latest.exists():
        return {}
    try:
        bundle = load_bundle_json(latest)
        if bundle.get("meta", {}).get("date_iso") != datetime.now().strftime("%Y-%m-%d"):
            return {}
        return bundle.get("news", {}).get("raw_sources") or {}
    except Exception as e:
        logger.warning("Could not read latest bundle for news fallback: %s", e)
        return {}


def gather_news_with_fallback(provider: str, output_dir: Path) -> dict:
    """
    Gather all news categories. Only successful categories are written to the
    cache (merged over today's existing cache). Failed categories are filled
    from today's cache or bundle when available, else from a short readable
    placeholder, so error text never reaches the cache or the prompts.
    """
    gathered = {cat: gather_daily_news(category=cat, provider=provider) for cat in NEWS_CATEGORIES}
    failed = [cat for cat, text in gathered.items() if not _usable_news(text)]

    previous = {}
    if failed:
        logger.warning("News gathering failed for: %s", ", ".join(failed))
        previous = load_news_cache(output_dir=output_dir) or {}
        bundle_news = _load_same_day_bundle_news(output_dir)
        for cat in failed:
            if not _usable_news(previous.get(cat)) and _usable_news(bundle_news.get(cat)):
                previous[cat] = bundle_news[cat]

    merge_and_save_news_cache(
        {cat: text for cat, text in gathered.items() if _usable_news(text)},
        output_dir=output_dir,
    )

    result = {}
    for cat in NEWS_CATEGORIES:
        if cat not in failed:
            result[cat] = gathered[cat]
        elif _usable_news(previous.get(cat)):
            logger.info("Using previously cached %s news", cat)
            result[cat] = previous[cat]
        else:
            result[cat] = _basic_news_fallback(cat)
    return result


def get_memory_palace_lesson(mark_shown: bool = True) -> dict | None:
    """
    Fetch a random lesson from the Memory Palace database with recency exclusion.

    Args:
        mark_shown: If True, marks the lesson as shown to prevent repeats.

    Returns:
        A dict with keys: topic, key_insight, category, source, id
        or None if Memory Palace is unavailable or empty.
    """
    if not MEMORY_PALACE_AVAILABLE:
        logger.info("Memory Palace not available, skipping")
        return None

    try:
        db = MemoryPalaceDB()
        lesson = db.get_random_lesson(exclude_recent=True)

        if not lesson:
            logger.info("No lessons available in Memory Palace (or all recently shown)")
            return None

        # Mark as shown for recency tracking
        if mark_shown:
            db.mark_as_shown(lesson.id)

        # Get category display name
        cat_value = lesson.metadata.category.value
        cat_display = CATEGORIES.get(cat_value, {}).get("display", cat_value)

        return {
            "topic": cat_display,
            "key_insight": lesson.distilled_text,
            "category": cat_value,
            "source": lesson.metadata.source or "Memory Palace",
            "id": lesson.id,
        }
    except Exception as e:
        logger.error(f"Failed to fetch Memory Palace lesson: {e}")
        return None


def parse_arguments():
    """Defines and parses CLI arguments for the reporter."""
    parser = argparse.ArgumentParser(
        description="Year Progress and News Reporter - Generate daily newsletters",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('--test', '-t', action='store_true', help='Testing mode: use cache, skip email/audio')
    parser.add_argument('--use-cache', '-c', action='store_true', help='Use cached news data if available')
    parser.add_argument('--full-cache', action='store_true', help='Use full bundle cache (skip all LLM generation)')
    parser.add_argument('--refresh-cache', action='store_true', help='Force refresh of news cache')
    parser.add_argument('--skip-email', '-e', action='store_true', help='Skip sending emails')
    parser.add_argument('--skip-audio', '-a', action='store_true', help='Skip generating TTS audio')
    parser.add_argument('--skip-news-audio', action='store_true', help='Skip news TTS audio only')
    parser.add_argument('--progress-only', '-p', action='store_true', help='Run year progress flow only, skip all news generation')
    parser.add_argument('--cache-info', action='store_true', help='Show cache status and exit')
    parser.add_argument('--html-only', action='store_true', help='Regenerate HTML from latest bundle')
    parser.add_argument('--review', action='store_true', help='Review transcripts before audio generation')
    parser.add_argument('--local-tts', action='store_true', help='Use VibeVoice local TTS')
    parser.add_argument('--chatterbox-tts', action='store_true', help='Use Chatterbox TTS (default, kept for compatibility)')
    parser.add_argument('--riva-tts', action='store_true', help='Use NVIDIA Riva cloud TTS instead of Chatterbox')
    parser.add_argument('--podcast', action='store_true', help='Generate two-persona news podcast dialogue')
    parser.add_argument('--voice', type=str, default=None, help='VibeVoice preset for --local-tts (progress and news)')
    parser.add_argument('--progress-voice', type=str, default=None, help='Chatterbox progress voice')
    parser.add_argument('--news-voice', type=str, default=None, help='Chatterbox news voice')
    parser.add_argument('--list-voices', action='store_true', help='List VibeVoice presets')
    parser.add_argument('--list-chatterbox-voices', action='store_true', help='List Chatterbox voices')
    parser.add_argument('--no-memory-palace', action='store_true', help='Skip Memory Palace lesson (use generated lesson only)')

    return parser.parse_args()


def main():
    args = parse_arguments()

    # Tests often pass a MagicMock args object with only a subset of flags set.
    # Normalize boolean CLI flags so unset attributes behave like False.
    boolean_flags = [
        "test",
        "use_cache",
        "full_cache",
        "refresh_cache",
        "skip_email",
        "skip_audio",
        "skip_news_audio",
        "progress_only",
        "cache_info",
        "html_only",
        "review",
        "local_tts",
        "chatterbox_tts",
        "riva_tts",
        "podcast",
        "list_voices",
        "list_chatterbox_voices",
        "no_memory_palace",
    ]
    for flag_name in boolean_flags:
        setattr(args, flag_name, getattr(args, flag_name, False) is True)

    if args.test:
        args.use_cache = True
        args.skip_email = True
        args.skip_audio = True

    # Chatterbox is now the default TTS - use_chatterbox is True unless riva-tts or local-tts is specified
    use_chatterbox = not args.riva_tts and not args.local_tts

    # Handle informational flags (these exit before any generation work)
    if args.list_voices:
        from helper_functions.tts_vibevoice import list_speakers

        print("\n" + "=" * 60 + "\nVIBEVOICE AVAILABLE VOICE PRESETS\n" + "=" * 60)
        speakers = list_speakers()
        if speakers:
            for name in speakers:
                print(f"    - {name}")
        else:
            print("  No VibeVoice presets found (set VIBEVOICE_PATH to your VibeVoice checkout)")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.cache_info:
        cache_info = get_cache_info(output_dir=OUTPUT_DIR)
        print("\n" + "=" * 60 + "\nNEWS CACHE STATUS\n" + "=" * 60)
        if not cache_info:
            print("  Status: No cache found")
        elif cache_info.get("error"):
            print(f"  Status: UNREADABLE ({cache_info['error']})")
        else:
            print(f"  Status: {'VALID' if cache_info.get('is_valid') else 'EXPIRED'}")
            print(f"  Age: {cache_info['age_hours']:.1f} hours")
        return

    if args.list_chatterbox_voices:
        print("\n" + "=" * 60 + "\nCHATTERBOX AVAILABLE VOICES\n" + "=" * 60)
        voices_dir = Path("voices")
        if voices_dir.exists():
            for v in sorted(voices_dir.glob("*.wav")):
                print(f"    - {v.stem}")
        return

    # Handle --html-only mode (No state generation, just rendering)
    if args.html_only:
        latest_bundle_path = OUTPUT_DIR / "daily_bundle_latest.json"
        if not latest_bundle_path.exists():
            print(f"ERROR: No bundle found at {latest_bundle_path}")
            return
        bundle = load_bundle_json(latest_bundle_path)
        year_progress_html = render_year_progress_html_from_bundle(bundle)
        save_to_output_dir(year_progress_html, "year_progress_report.html", OUTPUT_DIR)
        newsletter_html = render_newsletter_html_from_bundle(bundle)
        save_to_output_dir(newsletter_html, "news_newsletter_report.html", OUTPUT_DIR)
        print("✓ HTML regeneration complete!")
        return

    logger.info("=" * 80)
    logger.info("STARTING YEAR PROGRESS AND NEWS REPORTER")
    logger.info("=" * 80)

    # State variables
    quote_text = None
    quote_author = None
    lesson_dict = None
    lesson_raw = None
    news_raw_sources = None
    newsletter_sections = None
    voicebot_script = None
    year_progress_gpt_response = None
    podcast_turns = None
    cached_progress_voice = None

    # [CACHING] Load state from bundle if --full-cache is used
    if args.full_cache:
        print("\n" + "=" * 80 + "\nFULL CACHE MODE - Loading state\n" + "=" * 80)
        latest_bundle_path = OUTPUT_DIR / "daily_bundle_latest.json"
        if latest_bundle_path.exists():
            try:
                bundle = load_bundle_json(latest_bundle_path)
                quote_text = bundle["progress"]["quote"]["text"]
                quote_author = bundle["progress"]["quote"]["author"]
                lesson_dict = bundle["progress"]["lesson"]
                lesson_raw = str(lesson_dict)
                news_raw_sources = bundle["news"]["raw_sources"]
                newsletter_sections = bundle["news"]["newsletter"]["sections"]
                voicebot_script = bundle["news"]["newsletter"]["voicebot_script"]
                
                from helper_functions.dialogue_engine import DialogueTurn
                cached_turns = bundle["news"]["newsletter"].get("podcast_transcript", [])
                if cached_turns:
                    podcast_turns = [DialogueTurn.from_dict(t) for t in cached_turns]
                
                year_progress_gpt_response = bundle["progress"].get("year_progress_script", None)
                cached_progress_voice = bundle.get("meta", {}).get("progress_voice_used")
                print(f"✓ Loaded full state from {bundle['meta']['date_iso']}")
            except Exception as e:
                print(f"⚠ Failed to load full cache: {e}")

    # Core data fetching
    days_completed, weeks_completed, days_left, weeks_left, percent_days_left = time_left_in_year()
    temp, status = get_weather()
    forecast = get_weather_forecast()
    weather_data = {
        "temp_c": temp,
        "status": status,
        "location": get_weather_location(),
        "forecast": forecast,  # today/tomorrow outlook + alerts
    }

    # Import config early for accessing tier settings
    from config import config
    
    # Generate or use cached Quote & Lesson
    if not quote_text or not quote_author:
        random_personality = get_random_personality()
        quote_author = random_personality
        print(f"📝 Generating quote using model: {config.newsletter_model_quote or config.newsletter_progress_llm_tier}")
        quote_text = generate_quote(random_personality, model_tier=config.newsletter_progress_llm_tier, model_name=config.newsletter_model_quote)
    else:
        random_personality = quote_author

    if not lesson_dict:
        # Memory Palace lesson (curated insights from past learning). Only fetched
        # when a lesson is actually needed, and test runs do not consume it.
        mp_lesson = None
        if not args.no_memory_palace and MEMORY_PALACE_AVAILABLE:
            mp_lesson = get_memory_palace_lesson(mark_shown=not args.test)
            if mp_lesson:
                print(f"📚 Memory Palace lesson: [{mp_lesson['topic']}] {mp_lesson['key_insight'][:60]}...")

        # Blend strategy: if Memory Palace lesson exists and blend is enabled, use both
        # Otherwise, generate a new lesson from existing JSON files
        if mp_lesson and config.memory_palace_blend_with_generated:
            # Use Memory Palace lesson as primary, still generate for variety
            topic, lesson_raw = get_random_lesson(LLM_PROVIDER, model_tier=config.newsletter_progress_llm_tier, model_name=config.newsletter_model_lesson)
            lesson_dict = parse_lesson_to_dict(lesson_raw, topic)
            # Add Memory Palace insight as bonus key insight
            lesson_dict["mp_insight"] = mp_lesson["key_insight"]
            lesson_dict["mp_topic"] = mp_lesson["topic"]
        elif mp_lesson:
            # Memory Palace only (no blend)
            lesson_dict = {
                "topic": mp_lesson["topic"],
                "key_insight": mp_lesson["key_insight"],
                "mp_id": mp_lesson["id"],
            }
        else:
            # Fallback to generated lesson
            topic, lesson_raw = get_random_lesson(LLM_PROVIDER, model_tier=config.newsletter_progress_llm_tier, model_name=config.newsletter_model_lesson)
            lesson_dict = parse_lesson_to_dict(lesson_raw, topic)

    # [NEWS GENERATION] Skip entirely if --progress-only mode
    news_update_tech = ""
    news_update_financial = ""
    news_update_india = ""
    is_podcast = False

    if not args.progress_only:
        # [CACHING] Handle raw news sources
        if news_raw_sources is None:
            if args.use_cache and not args.refresh_cache:
                news_raw_sources = load_news_cache(output_dir=OUTPUT_DIR)

        if news_raw_sources is None:
            news_provider = "litellm" if LLM_PROVIDER == "litellm" else "ollama"
            news_raw_sources = gather_news_with_fallback(news_provider, OUTPUT_DIR)

        news_update_tech = news_raw_sources.get("technology", "")
        news_update_financial = news_raw_sources.get("financial", "")
        news_update_india = news_raw_sources.get("india", "")

        # [CACHING] Newsletter Sections Generation
        if not newsletter_sections:
            print(f"📝 Generating newsletter sections using model: {config.newsletter_model_newsletter_sections or config.newsletter_news_llm_tier}")
            newsletter_sections = generate_newsletter_sections(news_update_tech, news_update_financial, news_update_india, LLM_PROVIDER, config.newsletter_news_llm_tier, model_name=config.newsletter_model_newsletter_sections)

        # [CACHING] Voicebot script (Single Voice)
        if not voicebot_script:
            voicebot_prompt = f"Transform news into an anchor-style script:\n{news_update_tech}\n{news_update_financial}\n{news_update_india}"
            # Use CLI arg first, then config, for persona (voice cloning uses same persona for text generation)
            news_persona = (args.news_voice or config.newsletter_news_voice) if use_chatterbox else None
            print(f"📝 Generating news voicebot script using model: {config.newsletter_model_news_voicebot or config.newsletter_news_llm_tier}, persona: {news_persona}")
            voicebot_script = generate_gpt_response_voicebot(
                voicebot_prompt, LLM_PROVIDER, config.newsletter_news_llm_tier,
                voice_persona=news_persona,
                use_chatterbox=use_chatterbox,
                model_name=config.newsletter_model_news_voicebot
            )

        # [CACHING] Podcast Dialogue Generation (Two Personas)
        is_podcast = args.podcast or config.podcast_enabled

        if is_podcast and not podcast_turns:
            print("\n🎙️ Generating two-persona podcast dialogue...")
            from helper_functions.dialogue_engine import DialogueEngine
            engine = DialogueEngine(config, use_chatterbox=use_chatterbox)
            context = f"NEWS BRIEFING TRANSCRIPT:\n{voicebot_script}\n\nRAW DATA:\n{news_update_tech}\n{news_update_financial}\n{news_update_india}"
            topic = f"News Briefing for {datetime.now().strftime('%B %d, %Y')}"
            podcast_turns = engine.run_conversation(topic, context)
    else:
        print("\n📅 Progress-only mode: skipping news generation")

    # [CACHING] Year Progress script
    # The persona used for the script text is resolved exactly once and reused
    # for voice cloning, so randomization cannot pick two different voices.
    progress_persona = None
    if year_progress_gpt_response:
        # Script came from the bundle (--full-cache): keep the voice it was written for.
        if use_chatterbox:
            progress_persona = args.progress_voice or cached_progress_voice or resolve_progress_voice(args, config)
    else:
        if use_chatterbox:
            progress_persona = resolve_progress_voice(args, config)

        # Build comprehensive prompt with all progress data
        lesson_text = ""
        if lesson_dict:
            # Check if we have Memory Palace insight (blended mode)
            mp_insight = lesson_dict.get('mp_insight', '')
            mp_topic = lesson_dict.get('mp_topic', '')

            if mp_insight:
                # Blended mode: generated lesson + Memory Palace insight
                lesson_text = f"""
DAILY LESSON - Topic: {lesson_dict.get('topic', 'Leadership')}
Key Insight: {lesson_dict.get('key_insight', '')}
Historical Example: {lesson_dict.get('historical', '')}
Application: {lesson_dict.get('application', '')}

MEMORY PALACE WISDOM - Topic: {mp_topic}
Curated Insight: {mp_insight}
"""
            elif lesson_dict.get('mp_id'):
                # Memory Palace only mode
                lesson_text = f"""
MEMORY PALACE WISDOM - Topic: {lesson_dict.get('topic', 'Wisdom')}
Key Insight: {lesson_dict.get('key_insight', '')}
(From your curated Memory Palace collection)
"""
            else:
                # Standard generated lesson
                lesson_text = f"""
DAILY LESSON - Topic: {lesson_dict.get('topic', 'Leadership')}
Key Insight: {lesson_dict.get('key_insight', '')}
Historical Example: {lesson_dict.get('historical', '')}
Application: {lesson_dict.get('application', '')}
"""
        
        # Build weather forecast section for prompt
        forecast_text = ""
        forecast_data = weather_data.get("forecast", {})
        if forecast_data.get("outlook"):
            forecast_text = f"\nWEATHER OUTLOOK:\n{forecast_data['outlook']}"
            if forecast_data.get("alerts"):
                alert_names = [a["event"] for a in forecast_data["alerts"][:2]]
                forecast_text += f"\nActive Alerts: {', '.join(alert_names)}"
        
        progress_prompt = f"""Create a spoken year progress announcement that covers ALL of the following:

YEAR PROGRESS:
- Days completed: {days_completed} out of {366 if calendar.isleap(datetime.now().year) else 365}
- Days remaining: {days_left}
- Weeks completed: {weeks_completed}
- Percent complete: {round(100 - percent_days_left, 1)}%

CURRENT WEATHER:
- Location: {weather_data.get('location', 'Unknown')}
- Temperature: {weather_data.get('temp_c', 'N/A')}°C
- Conditions: {weather_data.get('status', 'Unknown')}
{forecast_text}

INSPIRATIONAL QUOTE:
{format_quote_for_prompt(quote_text, quote_author)}
{lesson_text}
YOU MUST include and discuss:
1. The year progress statistics (days completed, days left, percentage)
2. Today's weather conditions AND the forecast outlook for today and tomorrow (high/low temps, precipitation chances, any weather alerts)
3. The inspirational quote and its meaning
4. The daily lesson - explain the key insight, share the historical example (if provided), and describe how to apply it
5. If MEMORY PALACE WISDOM is included, weave it naturally into the discussion as a timeless piece of curated wisdom

Make it conversational, motivating, and tie everything together naturally. When discussing weather, give practical advice based on the forecast (e.g., dress warmly, bring an umbrella, etc.)."""
        
        print(f"📝 Generating year progress script using model: {config.newsletter_model_progress_voicebot or config.newsletter_progress_llm_tier}, persona: {progress_persona}")
        year_progress_gpt_response = generate_gpt_response(
            progress_prompt, LLM_PROVIDER, config.newsletter_progress_llm_tier,
            voice_persona=progress_persona,
            use_chatterbox=use_chatterbox,
            model_name=config.newsletter_model_progress_voicebot
        )

    # Build and Save the Daily Bundle (The primary cache source)
    podcast_transcript_dicts = [t.to_dict() for t in podcast_turns] if podcast_turns else []
    bundle = build_daily_bundle(
        days_completed, weeks_completed, days_left, weeks_left, percent_days_left,
        weather_data, quote_text, quote_author, lesson_dict, news_raw_sources, 
        newsletter_sections, voicebot_script, year_progress_gpt_response, podcast_transcript_dicts
    )
    
    # Add voice metadata to bundle for tracking (especially useful when randomization is enabled)
    if use_chatterbox and progress_persona:
        bundle.setdefault('meta', {})['progress_voice_used'] = progress_persona
    
    write_bundle_json(bundle, OUTPUT_DIR)

    # Render HTML
    year_progress_html = render_year_progress_html_from_bundle(bundle)
    save_to_output_dir(year_progress_html, "year_progress_report.html", OUTPUT_DIR)

    newsletter_html = None
    if not args.progress_only:
        newsletter_html = render_newsletter_html_from_bundle(bundle)
        save_to_output_dir(newsletter_html, "news_newsletter_report.html", OUTPUT_DIR)

    # [REVIEW] Handle transcript review before final steps
    if args.review:
        print("\n" + "=" * 80 + "\nTRANSCRIPT REVIEW\n" + "=" * 80)
        print(f"--- PROGRESS ---\n{year_progress_gpt_response}")
        if not args.progress_only and voicebot_script:
            print(f"\n--- NEWS ---\n{voicebot_script}")
            if podcast_turns:
                print("\n--- PODCAST ---\n" + "\n".join([f"[{t.character_id}]: {t.text}" for t in podcast_turns]))
        input("\nPress Enter to proceed with audio and email...")

    # Email reporting
    send_email("Year Progress Report 📅", year_progress_html, is_html=True, skip_send=args.skip_email)
    if not args.progress_only and newsletter_html:
        send_email("Your Daily News Briefing 📰", newsletter_html, is_html=True, skip_send=args.skip_email)

    # [TTS] Audio generation phase - Chatterbox is the default
    if not args.skip_audio:
        want_news_audio = not args.progress_only and not args.skip_news_audio
        if args.riva_tts:
            # NVIDIA Riva cloud TTS
            text_to_speech_nospeak(year_progress_gpt_response, str(OUTPUT_DIR / "year_progress_report.mp3"), speed=1.5)
            if want_news_audio and voicebot_script:
                text_to_speech_nospeak(voicebot_script, str(OUTPUT_DIR / "news_update_report.mp3"), speed=1.5)
        elif args.local_tts:
            # VibeVoice local TTS (--voice overrides both default speakers)
            progress_speaker = args.voice or DEFAULT_VIBEVOICE_PROGRESS_SPEAKER
            news_speaker = args.voice or DEFAULT_VIBEVOICE_NEWS_SPEAKER
            vibevoice_text_to_speech(year_progress_gpt_response, str(OUTPUT_DIR / "year_progress_report.wav"), speaker=progress_speaker)
            if want_news_audio and voicebot_script:
                vibevoice_text_to_speech(voicebot_script, str(OUTPUT_DIR / "news_update_report.wav"), speaker=news_speaker)
        else:
            # Chatterbox TTS (default) - GPU-accelerated voice cloning, using
            # the same voice the progress script persona was written for.
            chatterbox_text_to_speech(year_progress_gpt_response, str(OUTPUT_DIR / "year_progress_report.wav"), voice_name=progress_persona)

            # Generate News Audio (Podcast or Single) - skip if progress-only
            if want_news_audio:
                if is_podcast and podcast_turns:
                    from helper_functions.podcast_orchestrator import PodcastOrchestrator
                    orchestrator = PodcastOrchestrator(config, use_chatterbox=True)
                    context = f"Transcript:\n{voicebot_script}"
                    orchestrator.generate_podcast("News Podcast", context, output_filename="news_update_report.wav", pregenerated_turns=podcast_turns)
                elif voicebot_script:
                    news_voice = args.news_voice or config.newsletter_news_voice
                    chatterbox_text_to_speech(voicebot_script, str(OUTPUT_DIR / "news_update_report.wav"), voice_name=news_voice)

    print("\n" + "=" * 80 + "\n✓ ALL TASKS COMPLETED SUCCESSFULLY!\n" + "=" * 80)


if __name__ == "__main__":
    main()
