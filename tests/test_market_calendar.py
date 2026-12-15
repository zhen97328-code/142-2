"""Regression tests for official and exceptional Taiwan market closures."""
import unittest
from datetime import date

from market_calendar import (
    filter_session_dates,
    get_known_market_closures,
    is_market_closed,
    parse_twse_holiday_rows,
)


class MarketCalendarTests(unittest.TestCase):
    def test_2026_typhoon_closure_is_recognized_for_both_markets(self):
        self.assertTrue(is_market_closed(date(2026, 10, 23)))
        self.assertIn(date(2026, 10, 23), get_known_market_closures(2026))

    def test_session_filter_refills_window_after_closures(self):
        supplied = [
            date(2026, 10, 28), date(2026, 10, 27), date(2026, 10, 26),
            date(2026, 10, 23), date(2026, 10, 22), date(2026, 10, 21),
            date(2026, 10, 20),
        ]
        self.assertEqual(
            filter_session_dates(supplied, end=date(2026, 10, 28), limit=5),
            [
                date(2026, 10, 28), date(2026, 10, 27), date(2026, 10, 22),
                date(2026, 10, 21), date(2026, 10, 20),
            ],
        )

    def test_twse_calendar_does_not_mark_last_trading_day_closed(self):
        rows = [
            {
                "Date": "1160201",
                "Name": "農曆春節前最後交易日",
                "Description": "農曆春節前最後交易。2月2日及2月3日市場無交易。",
            },
            {
                "Date": "1160202",
                "Name": "市場無交易，僅辦理結算交割作業。",
                "Description": "",
            },
            {
                "Date": "1160204",
                "Name": "農曆除夕及春節",
                "Description": "依規定於2月4日至2月10日放假7日。",
            },
            {
                "Date": "1160211",
                "Name": "農曆春節後開始交易日",
                "Description": "農曆春節後開始交易。",
            },
        ]
        holidays = parse_twse_holiday_rows(rows, 2027)
        self.assertIsNotNone(holidays)
        self.assertNotIn(date(2027, 2, 1), holidays)
        self.assertIn(date(2027, 2, 2), holidays)
        self.assertIn(date(2027, 2, 4), holidays)
        self.assertNotIn(date(2027, 2, 11), holidays)

    def test_calendar_returns_none_when_requested_year_is_not_covered(self):
        rows = [{"Date": "1160101", "Name": "新年", "Description": "依規定放假1日。"}]
        self.assertIsNone(parse_twse_holiday_rows(rows, 2026))


if __name__ == "__main__":
    unittest.main()
