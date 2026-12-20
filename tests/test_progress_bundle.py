"""Tests for helper_functions/progress_bundle.py."""
from datetime import datetime
from unittest.mock import patch

import pytest

from helper_functions import progress_bundle
from helper_functions.html_templates import render_year_progress_html_from_bundle


class _FixedDatetime(datetime):
    """datetime subclass whose now() is pinned by the test."""

    fixed_now = datetime(2026, 1, 1)

    @classmethod
    def now(cls, tz=None):
        return cls.fixed_now


def _quarter_at(moment: datetime):
    _FixedDatetime.fixed_now = moment
    with patch("helper_functions.progress_bundle.datetime", _FixedDatetime):
        return progress_bundle.compute_quarter_progress()


class TestComputeQuarterProgress:
    def test_late_december_is_q4(self):
        q = _quarter_at(datetime(2026, 12, 30))
        assert q["current_quarter"] == 4

    def test_early_january_is_still_q4(self):
        """Regression: Jan 1 to Jan 23 belongs to the quarter that began Oct 24."""
        q = _quarter_at(datetime(2027, 1, 5))
        assert q["current_quarter"] == 4
        # Oct 24 2026 -> Jan 23 2027 is 91 days; Jan 5 is 73 days in.
        assert q["days_in_quarter"] == 91
        assert q["days_completed_in_quarter"] == 73
        assert q["days_left_in_quarter"] == 18

    def test_december_and_january_share_one_quarter(self):
        dec = _quarter_at(datetime(2026, 12, 30))
        jan = _quarter_at(datetime(2027, 1, 5))
        assert dec["days_in_quarter"] == jan["days_in_quarter"]
        assert jan["days_completed_in_quarter"] > dec["days_completed_in_quarter"]

    @pytest.mark.parametrize(
        "moment,expected",
        [
            (datetime(2026, 1, 23), 1),
            (datetime(2026, 4, 24), 1),
            (datetime(2026, 4, 25), 2),
            (datetime(2026, 7, 29), 3),
            (datetime(2026, 10, 24), 4),
        ],
    )
    def test_boundaries(self, moment, expected):
        assert _quarter_at(moment)["current_quarter"] == expected

    def test_january_html_counts_down_to_q1(self):
        _FixedDatetime.fixed_now = datetime(2027, 1, 5)
        with patch("helper_functions.progress_bundle.datetime", _FixedDatetime):
            bundle = progress_bundle.build_daily_bundle(
                5, 0.7, 361, 51.6, 98.9,
                {"temp_c": 5, "status": "clear", "location": "X", "forecast": {}},
                "Quote", "Author", {"topic": "T", "key_insight": "K"},
                {}, {}, "", "",
            )
        html = render_year_progress_html_from_bundle(bundle)
        assert "<strong>Q4</strong>" in html
        assert "days until Q1" in html


class TestTimeLeftInYear:
    def test_leap_year_uses_366_days(self):
        _FixedDatetime.fixed_now = datetime(2028, 12, 31)
        with patch("helper_functions.progress_bundle.datetime", _FixedDatetime):
            days_completed, _, days_left, _, percent_left = progress_bundle.time_left_in_year()
        assert days_completed == 366
        assert days_left == 1
        assert percent_left == pytest.approx(100 / 366)
