from unittest.mock import MagicMock, patch

from helper_functions.lesson_utils import (
    _get_fallback_lesson,
    generate_lesson_response,
    get_random_lesson,
    parse_lesson_to_dict,
)


def test_lesson_generation_retries_with_tier_default_after_model_failure():
    """Explicit model failures should retry with the tier-default model."""
    prompt = """Topic: How does the Weber-Fechner Law explain our perception of price differences?

YOU MUST START YOUR RESPONSE WITH "[KEY INSIGHT]" - this is mandatory."""

    failing_client = MagicMock()
    failing_client.chat_completion.side_effect = Exception("410 Gone")

    fallback_client = MagicMock()
    fallback_client.chat_completion.return_value = """[KEY INSIGHT]
People perceive change proportionally, not absolutely, which means the same delta can feel massive or negligible depending on the baseline.

[HISTORICAL]
Nineteenth-century psychophysicists Ernst Weber and Gustav Fechner showed that perceived sensory change scales with relative difference, not raw magnitude. Their work became the foundation for modern thinking about thresholds, pricing perception, and human-centered measurement.

[APPLICATION]
In engineering and product leadership, evaluate system changes relative to the user's current baseline. Small absolute improvements can create major adoption gains when they cross a meaningful perception threshold."""

    with patch(
        "helper_functions.lesson_utils.get_client",
        side_effect=[failing_client, fallback_client],
    ) as mock_get_client:
        result = generate_lesson_response(
            prompt,
            "litellm",
            model_tier="fast",
            model_name="retired-model",
        )

    parsed = parse_lesson_to_dict(result, "Weber-Fechner")

    assert mock_get_client.call_count == 2
    assert mock_get_client.call_args_list[0].kwargs["model_name"] == "retired-model"
    assert mock_get_client.call_args_list[1].kwargs["model_name"] is None
    assert parsed["historical"]
    assert parsed["application"]


def test_fallback_lesson_is_structured_and_parseable():
    """Fallback lesson should preserve structured sections for rendering."""
    fallback = _get_fallback_lesson(
        "How does the Weber-Fechner Law explain our perception of price differences?"
    )
    parsed = parse_lesson_to_dict(fallback, "Weber-Fechner")

    assert "[KEY INSIGHT]" in fallback
    assert "[HISTORICAL]" in fallback
    assert "[APPLICATION]" in fallback
    assert parsed["key_insight"]
    assert parsed["historical"]
    assert parsed["application"]


def test_random_lesson_application_prompt_targets_visionary_technology_leadership():
    """Daily lesson applications should be aimed at visionary technology leadership."""
    with patch("helper_functions.lesson_utils.get_random_topic", return_value="Systems thinking"), patch(
        "helper_functions.lesson_utils.generate_lesson_response",
        return_value="[KEY INSIGHT]\nInsight.\n\n[HISTORICAL]\nHistory.\n\n[APPLICATION]\nApplication.",
    ) as mock_generate:
        topic, _ = get_random_lesson("litellm", model_tier="smart")

    prompt = mock_generate.call_args.args[0]

    assert topic == "Systems thinking"
    assert "visionary technology leader" in prompt.lower()
    assert "jensen huang" in prompt.lower()
    assert "semiconductor" not in prompt.lower()


def _lesson(body_insight, body_hist, body_app):
    return (
        f"[KEY INSIGHT]\n{body_insight}\n\n[HISTORICAL]\n{body_hist}\n\n[APPLICATION]\n{body_app}"
    )


def test_clean_lesson_response_preserves_words_containing_meta_patterns():
    """Regression: substrings like 'here is', 'generate', 'i will' must not be stripped from content."""
    from helper_functions.lesson_utils import _clean_lesson_response

    raw = _lesson(
        "There is no shortcut to mastery; leaders regenerate trust through consistent analysis of outcomes.",
        "Gandhi will forever be remembered for the Salt March, where he walked 240 miles based on conviction alone.",
        "We need to measure what matters. Here is the test: generate options, then let me see the data.",
    )
    cleaned = _clean_lesson_response(raw)

    assert cleaned is not None
    assert "There is no shortcut" in cleaned
    assert "regenerate trust" in cleaned
    assert "analysis of outcomes" in cleaned
    assert "Gandhi will forever" in cleaned
    assert "based on conviction" in cleaned
    assert "We need to measure" in cleaned
    assert "Here is the test: generate options, then let me see" in cleaned


def test_clean_lesson_response_strips_only_leading_meta_lines():
    from helper_functions.lesson_utils import _clean_lesson_response

    raw = "The user wants a lesson on focus.\nLet me provide it.\n\n" + _lesson(
        "Focus is a multiplier: the best builders say no to almost everything so they can say yes deeply.",
        "Isaac Newton spent months in isolation during the plague years and produced foundational work in calculus and optics.",
        "Protect long uninterrupted blocks for the hardest technical problems on your roadmap.",
    )
    cleaned = _clean_lesson_response(raw)

    assert cleaned.startswith("[KEY INSIGHT]")
    assert "The user wants" not in cleaned
    assert "Let me provide" not in cleaned


def test_clean_lesson_response_strips_meta_lines_when_marker_not_at_line_start():
    from helper_functions.lesson_utils import _clean_lesson_response

    raw = "Here is the lesson:\nSure. [KEY INSIGHT] " + _lesson(
        "Durable advantage comes from compounding small improvements over many years of practice.",
        "Toyota's kaizen culture turned incremental factory changes into a decades-long manufacturing lead.",
        "Set up feedback loops so each release improves the next one.",
    )[len("[KEY INSIGHT]\n"):].replace("[HISTORICAL]", "\n[HISTORICAL]", 1)
    cleaned = _clean_lesson_response(raw)

    assert cleaned is not None
    assert not cleaned.lower().startswith("here is the lesson")
    assert cleaned.startswith("Sure. [KEY INSIGHT]")
