"""Tests for wiki.council helpers (no LLM calls)."""
from wiki.council import _safe_parse_json


class TestSafeParseJson:
    def test_unbalanced_brace_inside_string(self):
        parsed = _safe_parse_json('{"entities": [{"name": "Set notation {", "type": "concept"}]}')
        assert parsed["entities"][0]["name"] == "Set notation {"

    def test_braces_inside_strings(self):
        text = 'Here you go: {"entities": [{"name": "Set notation {", "type": "concept"}], "x": "}"} trailing'
        parsed = _safe_parse_json(text)
        assert parsed["entities"][0]["name"] == "Set notation {"
        assert parsed["x"] == "}"

    def test_fenced_json(self):
        assert _safe_parse_json('```json\n{"a": 1}\n```') == {"a": 1}

    def test_skips_invalid_leading_brace(self):
        assert _safe_parse_json('{not json} then {"ok": true}') == {"ok": True}

    def test_no_object(self):
        assert _safe_parse_json("no json here") is None
        assert _safe_parse_json("[1, 2]") is None
