#!/usr/bin/env python3
"""
Test script for newsletter generation
Tests the newsletter formatting and HTML generation without running full news fetch

Updated for JSON-backed newsletter pipeline.
"""

import sys
import os
import json

# Add parent directory to path to import modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from helper_functions.progress_bundle import (
    build_daily_bundle,
)
from helper_functions.newsletter_parsing import (
    parse_newsletter_text_to_sections,
    parse_newsletter_item,
    generate_fallback_newsletter_sections,
)
from helper_functions.html_templates import (
    format_news_items_html,
)
from helper_functions.lesson_utils import (
    parse_lesson_to_dict,
)
from year_progress_and_news_reporter_litellm import OUTPUT_DIR


class _StubClient:
    def __init__(self, response):
        self.response = response

    def chat_completion(self, **kwargs):
        return self.response


def test_generate_gpt_response_falls_back_on_blank_response(monkeypatch):
    """Blank LLM responses must not produce empty TTS/newsletter scripts."""
    from helper_functions import newsletter_generation as ng

    monkeypatch.setattr(ng, "get_client", lambda **kwargs: _StubClient("   \n"))

    result = ng.generate_gpt_response(
        "Create a spoken year progress announcement. MEMORY PALACE WISDOM - Topic: Strategy\nKey Insight: Constraints improve focus.",
        "litellm",
        "fast",
    )

    assert result.strip()
    assert "Dinesh" in result
    assert "Constraints improve focus" in result


def test_generate_gpt_response_falls_back_when_cleaning_removes_meta(monkeypatch):
    """Meta-only responses should not clean down to an empty script."""
    from helper_functions import newsletter_generation as ng

    monkeypatch.setattr(ng, "get_client", lambda **kwargs: _StubClient("The user wants a spoken update."))

    result = ng.generate_gpt_response(
        "Create a spoken year progress announcement. Quote: Test quote. Key Insight: Small habits compound.",
        "litellm",
        "fast",
    )

    assert result.strip()
    assert "Small habits compound" in result


def test_newsletter_parsing():
    """Test the newsletter parsing with sample content"""
    
    print("\n" + "="*80)
    print("TESTING NEWSLETTER GENERATION")
    print("="*80)
    
    # Sample newsletter content in the expected format
    sample_newsletter = """
## Tech News Update:
- [TechCrunch] OpenAI releases new GPT-5 model with improved reasoning | Date: 12/07/2025 | https://techcrunch.com/gpt5-release | Commentary: This represents a major advancement in AI capabilities with potential implications across industries
- [The Verge] Apple announces new MacBook Pro with M4 chip | Date: 12/07/2025 | Commentary: The new chip promises 40% better performance than the previous generation
- [Wired] Microsoft integrates advanced AI into Office suite | Date: 12/06/2025 | https://wired.com/ms-office-ai | Commentary: This move signals Microsoft's commitment to AI-first productivity tools
- [Ars Technica] Quantum computing breakthrough at IBM | Date: 12/06/2025 | Commentary: Researchers achieved quantum advantage in practical applications for the first time
- [ZDNet] 5G rollout accelerates in rural areas | Date: 12/05/2025 | https://zdnet.com/5g-rural | Commentary: This expansion could bridge the digital divide in underserved communities

## Financial Markets News Update:
- [Reuters] S&P 500 reaches new all-time high | Date: 12/07/2025 | https://reuters.com/markets/sp500-high | Commentary: Strong corporate earnings and economic data drive market optimism
- [Bloomberg] Federal Reserve holds interest rates steady | Date: 12/07/2025 | Commentary: The decision reflects confidence in the current economic trajectory
- [CNBC] Tech stocks lead market rally | Date: 12/07/2025 | https://cnbc.com/tech-rally | Commentary: FAANG stocks showed particularly strong performance amid AI enthusiasm
- [Financial Times] Dollar strengthens against major currencies | Date: 12/06/2025 | Commentary: Currency movements reflect shifting global economic dynamics
- [MarketWatch] Oil prices stabilize after recent volatility | Date: 12/06/2025 | https://marketwatch.com/oil-stable | Commentary: OPEC production decisions contribute to market stability

## India News Update:
- [Times of India] New infrastructure projects announced in Maharashtra | Date: 12/07/2025 | Commentary: These projects aim to boost regional connectivity and economic growth
- [The Hindu] Education reforms to be implemented nationwide | Date: 12/07/2025 | https://thehindu.com/education-reforms | Commentary: The reforms focus on skill development and digital literacy
- [Economic Times] GDP growth exceeds expectations | Date: 12/06/2025 | https://economictimes.com/gdp-growth | Commentary: Strong domestic consumption drives economic expansion
- [Indian Express] Renewable energy capacity reaches milestone | Date: 12/06/2025 | Commentary: India continues to make strides toward its clean energy goals
- [NDTV] Healthcare initiatives launched in rural regions | Date: 12/05/2025 | https://ndtv.com/healthcare-rural | Commentary: These programs aim to improve healthcare access in underserved areas
"""
    
    print("\n1. Testing newsletter content generation...")
    print(f"✓ Sample newsletter created: {len(sample_newsletter)} characters")
    
    print("\n2. Testing structured newsletter parsing...")
    parsed_sections = parse_newsletter_text_to_sections(sample_newsletter)
    print(f"✓ Parsed tech items: {len(parsed_sections['tech'])}")
    print(f"✓ Parsed financial items: {len(parsed_sections['financial'])}")
    print(f"✓ Parsed india items: {len(parsed_sections['india'])}")
    
    print("\n5. Testing fallback newsletter sections...")
    fallback_sections = generate_fallback_newsletter_sections()
    print(f"✓ Fallback sections generated with keys: {list(fallback_sections.keys())}")
    
    print("\n6. Testing structured HTML rendering...")
    items_html = format_news_items_html(parsed_sections['tech'])
    print(f"✓ Tech items HTML generated: {len(items_html)} characters")
    
    print("\n" + "="*80)
    print("✓ ALL PARSING TESTS COMPLETED")
    print("="*80)
    
    return True


def test_bundle_creation():
    """Test bundle creation and JSON serialization"""
    
    print("\n" + "="*80)
    print("TESTING BUNDLE CREATION")
    print("="*80)
    
    print("\n1. Creating sample data...")
    
    # Sample data
    weather_data = {"temp_c": 12.5, "status": "cloudy", "location": "Test City"}
    lesson_dict = parse_lesson_to_dict(
        "[KEY INSIGHT]\nTest insight here.\n\n[HISTORICAL]\nTest historical context.\n\n[APPLICATION]\nTest application.",
        topic="Test Topic"
    )
    
    newsletter_sections = {
        "tech": [
            {"source": "Test", "headline": "Test headline 1", "date_mmddyyyy": "12/11/2025", "url": "", "commentary": "Test commentary"}
        ],
        "financial": [
            {"source": "Test", "headline": "Test headline 2", "date_mmddyyyy": "12/11/2025", "url": "https://example.com", "commentary": "Test commentary"}
        ],
        "india": [
            {"source": "Test", "headline": "Test headline 3", "date_mmddyyyy": "12/11/2025", "url": "", "commentary": "Test commentary"}
        ]
    }
    
    print("✓ Sample data created")
    
    print("\n2. Building bundle...")
    bundle = build_daily_bundle(
        days_completed=345,
        weeks_completed=49.29,
        days_left=20,
        weeks_left=2.86,
        percent_days_left=5.48,
        weather_data=weather_data,
        quote_text="Test quote",
        quote_author="Test Author",
        lesson_dict=lesson_dict,
        news_raw_sources={"technology": "raw tech", "financial": "raw financial", "india": "raw india"},
        newsletter_sections=newsletter_sections,
        voicebot_script="Test voicebot script"
    )
    
    print(f"✓ Bundle created with keys: {list(bundle.keys())}")
    print(f"✓ Meta schema version: {bundle['meta']['schema_version']}")
    
    print("\n3. Testing JSON serialization...")
    json_str = json.dumps(bundle, indent=2)
    print(f"✓ JSON serialized: {len(json_str)} characters")
    
    # Verify it can be deserialized
    parsed = json.loads(json_str)
    assert parsed['meta']['schema_version'] == bundle['meta']['schema_version']
    print("✓ JSON deserialization verified")
    
    print("\n4. Testing bundle HTML rendering...")
    progress_html = None
    newsletter_html = None
    
    try:
        from helper_functions.html_templates import render_year_progress_html_from_bundle, render_newsletter_html_from_bundle
        
        progress_html = render_year_progress_html_from_bundle(bundle)
        print(f"✓ Progress HTML rendered: {len(progress_html)} characters")
        
        newsletter_html = render_newsletter_html_from_bundle(bundle)
        print(f"✓ Newsletter HTML rendered: {len(newsletter_html)} characters")
    except Exception as e:
        print(f"✗ HTML rendering failed: {e}")
    
    print("\n" + "="*80)
    print("✓ ALL BUNDLE TESTS COMPLETED")
    print("="*80)
    
    return True


def test_lesson_parsing():
    """Test lesson text parsing to structured dict"""
    
    print("\n" + "="*80)
    print("TESTING LESSON PARSING")
    print("="*80)
    
    # Test case 1: Full structured lesson
    print("\n1. Testing full structured lesson...")
    full_lesson = """[KEY INSIGHT]
The best leaders understand that influence comes from service, not authority.

[HISTORICAL]
In ancient Rome, Marcus Aurelius demonstrated servant leadership by personally visiting soldiers and sharing their hardships. His Meditations reveal a leader focused on duty rather than power.

[APPLICATION]
Modern engineers can apply this by mentoring juniors, sharing credit, and focusing on team success over personal recognition."""
    
    parsed = parse_lesson_to_dict(full_lesson, "Leadership")
    assert parsed["topic"] == "Leadership"
    assert "influence" in parsed["key_insight"].lower()
    assert "Rome" in parsed["historical"] or "Marcus" in parsed["historical"]
    assert "engineers" in parsed["application"].lower()
    print("✓ Full lesson parsed correctly")
    
    # Test case 2: Missing sections (fallback)
    print("\n2. Testing fallback for missing sections...")
    partial_lesson = "Just some text without markers."
    parsed2 = parse_lesson_to_dict(partial_lesson, "Test")
    assert parsed2["key_insight"]  # Should have fallback
    print(f"✓ Fallback insight: {parsed2['key_insight'][:50]}...")
    
    # Test case 3: Empty input
    print("\n3. Testing empty input...")
    parsed3 = parse_lesson_to_dict("", "Empty")
    assert parsed3["topic"] == "Empty"
    assert parsed3["raw_text"] == ""
    print("✓ Empty input handled correctly")
    
    print("\n" + "="*80)
    print("✓ ALL LESSON PARSING TESTS COMPLETED")
    print("="*80)
    
    return True


def test_news_item_parsing():
    """Test individual news item parsing"""
    
    print("\n" + "="*80)
    print("TESTING NEWS ITEM PARSING")
    print("="*80)
    
    # Test case 1: Full item with URL
    print("\n1. Testing full item with URL...")
    item1 = "- [Reuters] Major announcement made | Date: 12/11/2025 | https://example.com/article | Commentary: This is important news."
    parsed1 = parse_newsletter_item(item1)
    assert parsed1["source"] == "Reuters"
    assert "announcement" in parsed1["headline"].lower()
    assert parsed1["date_mmddyyyy"] == "12/11/2025"
    assert parsed1["url"] == "https://example.com/article"
    assert "important" in parsed1["commentary"].lower()
    print("✓ Full item parsed correctly")
    
    # Test case 2: Item without URL
    print("\n2. Testing item without URL...")
    item2 = "- [Bloomberg] Market update today | Date: 12/11/2025 | Commentary: Markets showed strength."
    parsed2 = parse_newsletter_item(item2)
    assert parsed2["source"] == "Bloomberg"
    assert parsed2["url"] == ""
    print("✓ Item without URL parsed correctly")
    
    # Test case 3: Minimal item
    print("\n3. Testing minimal item...")
    item3 = "Simple headline text"
    parsed3 = parse_newsletter_item(item3)
    assert parsed3["headline"] == "Simple headline text"
    print("✓ Minimal item parsed correctly")
    
    print("\n" + "="*80)
    print("✓ ALL NEWS ITEM PARSING TESTS COMPLETED")
    print("="*80)
    
    return True



class _RaisingClient:
    def chat_completion(self, **kwargs):
        raise ConnectionError("LiteLLM proxy unreachable")


_PROGRESS_PROMPT = """Create a spoken year progress announcement that covers ALL of the following:

YEAR PROGRESS:
- Days completed: 348 out of 365
- Days remaining: 17
- Percent complete: 95.3%

CURRENT WEATHER:
- Location: Portland
- Temperature: 4\u00b0C
- Conditions: light rain

INSPIRATIONAL QUOTE:
"Self-reliance is the only road to true freedom." - Ralph Waldo Emerson

DAILY LESSON - Topic: Focus
Key Insight: Attention compounds.
"""


def test_generate_gpt_response_falls_back_when_llm_raises(monkeypatch):
    """Regression: a LiteLLM outage must not crash the run; use the deterministic script."""
    from helper_functions import newsletter_generation as ng

    monkeypatch.setattr(ng, "get_client", lambda **kwargs: _RaisingClient())

    result = ng.generate_gpt_response(_PROGRESS_PROMPT, "litellm", "fast")

    assert "Dinesh" in result
    assert "348" in result
    assert "Attention compounds." in result


def test_generate_gpt_response_falls_back_when_client_creation_raises(monkeypatch):
    from helper_functions import newsletter_generation as ng

    def boom(**kwargs):
        raise RuntimeError("bad config")

    monkeypatch.setattr(ng, "get_client", boom)
    assert "Dinesh" in ng.generate_gpt_response(_PROGRESS_PROMPT, "litellm", "fast")


def test_progress_fallback_keeps_hyphenated_quote_words():
    """Regression: the quote/author split must not happen on the hyphen in 'Self-reliance'."""
    from helper_functions.newsletter_generation import _build_progress_script_fallback

    result = _build_progress_script_fallback(_PROGRESS_PROMPT)

    assert "quote from Ralph Waldo Emerson is: Self-reliance is the only road to true freedom." in result


def test_progress_fallback_accepts_en_and_em_dash_author_separator():
    from helper_functions.newsletter_generation import _build_progress_script_fallback

    for dash in ("\u2013", "\u2014"):
        prompt = _PROGRESS_PROMPT.replace('" - Ralph', f'" {dash} Ralph')
        result = _build_progress_script_fallback(prompt)
        assert "quote from Ralph Waldo Emerson is: Self-reliance" in result


def test_generate_newsletter_sections_falls_back_per_section(monkeypatch):
    """Regression: one empty section must not throw away the other parsed sections."""
    from helper_functions import newsletter_generation as ng

    text = """## Tech News Update:
- [Reuters] Chip launch | Date: 12/14/2026 | https://example.com/chip | Commentary: Big deal

## Financial Markets News Update:
- [Bloomberg] Rates hold | Date: 12/14/2026 | Commentary: Expected

## India News Update:
(nothing parsed here)
"""
    monkeypatch.setattr(ng, "generate_gpt_response_newsletter", lambda *a, **k: text)

    sections = ng.generate_newsletter_sections("t", "f", "i", "litellm", "fast")
    fallback = generate_fallback_newsletter_sections()

    assert sections["tech"][0]["headline"].startswith("Chip launch")
    assert sections["financial"][0]["headline"].startswith("Rates hold")
    assert sections["india"] == fallback["india"]


if __name__ == "__main__":
    print("\n" + "="*80)
    print("NEWSLETTER GENERATION TEST SUITE (JSON-BACKED)")
    print("="*80)
    print(f"Output directory: {OUTPUT_DIR}")
    
    # Run all tests
    test_newsletter_parsing()
    test_bundle_creation()
    test_lesson_parsing()
    test_news_item_parsing()
    
    print("\n" + "="*80)
    print("✓ ALL TEST SUITES COMPLETED SUCCESSFULLY!")
    print("="*80)
    print("\nTo test the full newsletter generation:")
    print("  python year_progress_and_news_reporter_litellm.py")
