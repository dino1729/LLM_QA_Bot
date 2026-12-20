"""
Offline tests for year_progress_and_news_reporter_litellm.main().

Every network-facing dependency (LLM, weather, news, Memory Palace, email, TTS)
is patched, and the output directory points at tmp_path.
"""
import json
import sys
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

import year_progress_and_news_reporter_litellm as reporter
from config import config


GOOD_NEWS = {
    "technology": "Tech news body",
    "financial": "Financial news body",
    "india": "India news body",
}


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Patch all external effects; return a namespace of mocks."""
    monkeypatch.setattr(reporter, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(config, "newsletter_progress_voice", "config_voice", raising=False)
    monkeypatch.setattr(config, "newsletter_progress_voice_randomize", False, raising=False)
    monkeypatch.setattr(config, "newsletter_news_voice", "news_voice", raising=False)
    monkeypatch.setattr(config, "podcast_enabled", False, raising=False)
    monkeypatch.setattr(config, "memory_palace_blend_with_generated", True, raising=False)

    m = MagicMock()
    patches = {
        "get_weather": m.get_weather,
        "get_weather_forecast": m.get_weather_forecast,
        "get_weather_location": m.get_weather_location,
        "get_random_personality": m.get_random_personality,
        "generate_quote": m.generate_quote,
        "get_random_lesson": m.get_random_lesson,
        "get_memory_palace_lesson": m.get_memory_palace_lesson,
        "gather_daily_news": m.gather_daily_news,
        "generate_newsletter_sections": m.generate_newsletter_sections,
        "generate_gpt_response_voicebot": m.voicebot,
        "generate_gpt_response": m.progress,
        "send_email": m.send_email,
        "chatterbox_text_to_speech": m.chatterbox,
        "vibevoice_text_to_speech": m.vibevoice,
        "text_to_speech_nospeak": m.riva,
        "get_random_voice_from_folder": m.random_voice,
    }
    for name, mock in patches.items():
        monkeypatch.setattr(reporter, name, mock)
    monkeypatch.setattr(reporter, "MEMORY_PALACE_AVAILABLE", True)

    m.get_weather.return_value = (5, "clear")
    m.get_weather_forecast.return_value = {"outlook": "", "alerts": []}
    m.get_weather_location.return_value = "Portland"
    m.get_random_personality.return_value = "Ralph Waldo Emerson"
    m.generate_quote.return_value = '"Self-reliance is freedom."'
    m.get_random_lesson.return_value = (
        "Focus",
        "[KEY INSIGHT]\nK\n\n[HISTORICAL]\nH\n\n[APPLICATION]\nA",
    )
    m.get_memory_palace_lesson.return_value = None
    m.gather_daily_news.side_effect = lambda category, provider: GOOD_NEWS[category]
    m.generate_newsletter_sections.return_value = {"tech": [], "financial": [], "india": []}
    m.voicebot.return_value = "News script"
    m.progress.return_value = "Progress script"
    m.chatterbox.return_value = True
    m.vibevoice.return_value = True
    m.random_voice.side_effect = ["random_a", "random_b", "random_c"]
    m.tmp_path = tmp_path
    return m


def run_main(*argv):
    with patch.object(sys, "argv", ["reporter", *argv]):
        reporter.main()


def latest_bundle(tmp_path):
    return json.loads((tmp_path / "daily_bundle_latest.json").read_text())


# --- 1. randomized voice is resolved once ---------------------------------

def test_randomized_progress_voice_is_shared_by_persona_and_tts(env, monkeypatch):
    monkeypatch.setattr(config, "newsletter_progress_voice_randomize", True, raising=False)

    run_main("-p", "--chatterbox-tts", "--skip-email")

    assert env.random_voice.call_count == 1
    assert env.progress.call_args.kwargs["voice_persona"] == "random_a"
    assert env.chatterbox.call_args_list[0].kwargs["voice_name"] == "random_a"
    assert latest_bundle(env.tmp_path)["meta"]["progress_voice_used"] == "random_a"


def test_full_cache_reuses_bundle_voice(env, monkeypatch):
    monkeypatch.setattr(config, "newsletter_progress_voice_randomize", True, raising=False)
    run_main("-p", "--chatterbox-tts", "--skip-email")  # writes bundle with random_a
    env.progress.reset_mock()
    env.chatterbox.reset_mock()

    run_main("-p", "--full-cache", "--skip-email")

    env.progress.assert_not_called()
    assert env.random_voice.call_count == 1  # not re-randomized
    assert env.chatterbox.call_args_list[0].kwargs["voice_name"] == "random_a"


def test_cli_progress_voice_beats_bundle_voice_on_full_cache(env, monkeypatch):
    monkeypatch.setattr(config, "newsletter_progress_voice_randomize", True, raising=False)
    run_main("-p", "--skip-email")
    env.chatterbox.reset_mock()

    run_main("-p", "--full-cache", "--skip-email", "--progress-voice", "cli_voice")

    assert env.chatterbox.call_args_list[0].kwargs["voice_name"] == "cli_voice"


# --- 3. news failure handling ---------------------------------------------

def test_failed_category_uses_same_day_cache_and_is_not_overwritten(env):
    from helper_functions.news_cache import save_news_cache

    save_news_cache({"technology": "Old tech", "financial": "Old fin", "india": "Old india"}, env.tmp_path)
    env.gather_daily_news.side_effect = lambda category, provider: (
        None if category == "financial" else f"New {category}"
    )

    run_main("--skip-email", "--skip-audio")

    cached = json.loads((env.tmp_path / "news_cache.json").read_text())["news"]
    assert cached == {"technology": "New technology", "financial": "Old fin", "india": "New india"}
    raw = latest_bundle(env.tmp_path)["news"]["raw_sources"]
    assert raw["financial"] == "Old fin"
    prompt = env.voicebot.call_args.args[0]
    assert "Unable to gather news" not in prompt


def test_failed_category_without_cache_gets_readable_fallback(env):
    env.gather_daily_news.side_effect = lambda category, provider: None

    run_main("--skip-email", "--skip-audio")

    assert not (env.tmp_path / "news_cache.json").exists()
    raw = latest_bundle(env.tmp_path)["news"]["raw_sources"]
    for category in ("technology", "financial", "india"):
        assert "could not be gathered" in raw[category]


# --- 5. --list-voices / --voice -------------------------------------------

def test_list_voices_exits_before_any_work(env, capsys):
    with patch("helper_functions.tts_vibevoice.list_speakers", return_value=["en-davis_man"]):
        run_main("--list-voices")

    assert "en-davis_man" in capsys.readouterr().out
    env.send_email.assert_not_called()
    env.gather_daily_news.assert_not_called()
    env.get_weather.assert_not_called()
    env.progress.assert_not_called()


def test_voice_flag_reaches_vibevoice(env):
    run_main("--local-tts", "--voice", "en-carter_man", "--skip-email")

    speakers = [c.kwargs["speaker"] for c in env.vibevoice.call_args_list]
    assert speakers == ["en-carter_man", "en-carter_man"]


def test_local_tts_default_speakers_unchanged(env):
    run_main("--local-tts", "--skip-email")

    speakers = [c.kwargs["speaker"] for c in env.vibevoice.call_args_list]
    assert speakers == ["en-frank_man", "en-mike_man"]


# --- 11. Memory Palace consumption ----------------------------------------

def test_test_mode_does_not_mark_memory_palace_lesson_shown(env):
    run_main("--test")
    env.get_memory_palace_lesson.assert_called_once_with(mark_shown=False)


def test_production_run_marks_memory_palace_lesson_shown(env):
    run_main("-p", "--skip-email", "--skip-audio")
    env.get_memory_palace_lesson.assert_called_once_with(mark_shown=True)


def test_full_cache_does_not_fetch_memory_palace_lesson(env):
    run_main("-p", "--skip-email", "--skip-audio")
    env.get_memory_palace_lesson.reset_mock()

    run_main("-p", "--full-cache", "--skip-email", "--skip-audio")

    env.get_memory_palace_lesson.assert_not_called()


# --- 15/17. prompt formatting ---------------------------------------------

def test_progress_prompt_has_single_quoted_quote_and_real_year_length(env):
    run_main("-p", "--skip-email", "--skip-audio")

    prompt = env.progress.call_args.args[0]
    assert '"Self-reliance is freedom." - Ralph Waldo Emerson' in prompt
    assert '""' not in prompt
    year = datetime.now().year
    days = 366 if (year % 4 == 0 and year % 100 != 0) or year % 400 == 0 else 365
    assert f"out of {days}" in prompt


def test_format_quote_for_prompt_handles_unquoted_and_curly():
    assert reporter.format_quote_for_prompt("Be brave", "X") == '"Be brave" - X'
    assert reporter.format_quote_for_prompt("“Be brave”", "X") == '"Be brave" - X'


# --- 16. --skip-news-audio on every TTS path ------------------------------

@pytest.mark.parametrize(
    "flag,mock_name",
    [("--riva-tts", "riva"), ("--local-tts", "vibevoice"), ("--chatterbox-tts", "chatterbox")],
)
def test_skip_news_audio_respected_on_all_tts_paths(env, flag, mock_name):
    run_main(flag, "--skip-news-audio", "--skip-email")

    tts_mock = getattr(env, mock_name)
    assert tts_mock.call_count == 1  # progress audio only
    assert "Progress script" in tts_mock.call_args_list[0].args[0]


# --- 17. --cache-info ------------------------------------------------------

def test_cache_info_handles_error_entry(env, capsys):
    with patch.object(reporter, "get_cache_info", return_value={"exists": True, "error": "bad json"}):
        run_main("--cache-info")

    out = capsys.readouterr().out
    assert "UNREADABLE" in out and "bad json" in out
    env.send_email.assert_not_called()


# --- cron flags still parse --------------------------------------------------

def test_cron_flags_parse():
    with patch.object(sys, "argv", ["reporter", "-p", "--chatterbox-tts"]):
        args = reporter.parse_arguments()
    assert args.progress_only and args.chatterbox_tts and args.voice is None


# --- 12. shared Chatterbox cache -------------------------------------------

def test_reporter_uses_shared_chatterbox_cache(monkeypatch):
    import helper_functions.tts_chatterbox as tc

    monkeypatch.setattr(config, "chatterbox_tts_model_type", "turbo", raising=False)
    monkeypatch.setattr(config, "chatterbox_tts_device", "cpu", raising=False)
    monkeypatch.setattr(config, "chatterbox_tts_cfg_weight", 0.5, raising=False)
    monkeypatch.setattr(config, "chatterbox_tts_exaggeration", 0.5, raising=False)
    monkeypatch.setattr(tc, "_chatterbox_tts_cache", {})

    with patch.object(tc, "ChatterboxTTS") as mock_cls:
        first = reporter.get_shared_chatterbox_tts()
        second = tc.get_chatterbox_tts(model_type="turbo", device="cpu")

    assert first is second
    assert mock_cls.call_count == 1
    assert not hasattr(reporter, "_chatterbox_tts_cache")


# --- vibevoice: explicit args beat the excitement preset -----------------------

def test_vibevoice_explicit_args_override_preset():
    import numpy as np

    fake_tts = MagicMock()
    fake_tts.synthesize.return_value = np.ones(10, dtype=np.float32)
    fake_tts.sample_rate = 24000
    with patch.object(reporter, "get_vibevoice_tts", return_value=fake_tts), \
         patch("soundfile.write"):
        ok = reporter.vibevoice_text_to_speech(
            "hi", "/tmp/x.wav", temperature=0.5, excitement_level="very_high", speed_multiplier=1.0
        )

    assert ok
    kwargs = fake_tts.synthesize.call_args.kwargs
    assert kwargs["temperature"] == 0.5
    assert kwargs["top_p"] == 0.98
    assert kwargs["cfg_scale"] == 2.5
