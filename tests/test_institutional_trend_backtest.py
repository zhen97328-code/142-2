"""Unit tests for the exploratory institutional trend backtest helpers."""
import unittest
from datetime import date

import pandas as pd

from market_calendar import filter_market_frame
from scripts.backtest_institutional_trend import (
    daily_institutional_score,
    forward_returns,
    technical_score,
    trend_shadow_score,
    _signal_dates,
    backtest_coverage,
    append_overall_summary,
    SAMPLE,
)


class InstitutionalTrendBacktestTests(unittest.TestCase):
    def test_daily_score_uses_same_single_day_thresholds(self):
        self.assertEqual(daily_institutional_score(40000, 1_000_000), 1)
        self.assertEqual(daily_institutional_score(500000, 1_000_000), 2)
        self.assertEqual(daily_institutional_score(-100000, 1_000_000), -1)
        self.assertEqual(daily_institutional_score(-10000, 1_000_000), 0)

    def test_trend_shadow_score_requires_complete_20_day_coverage(self):
        trend = {"total_20d_net": 800_000, "total_20d_coverage": 20}
        self.assertEqual(trend_shadow_score(trend, 1_000_000), 1)
        trend["total_20d_coverage"] = 19
        self.assertIsNone(trend_shadow_score(trend, 1_000_000))

    def test_trend_shadow_score_normalizes_by_turnover_volume(self):
        positive = {"total_20d_net": 800_000, "total_20d_coverage": 20}
        negative = {"total_20d_net": -2_000_000, "total_20d_coverage": 20}
        self.assertEqual(trend_shadow_score(positive, 1_000_000), 1)
        self.assertEqual(trend_shadow_score(negative, 1_000_000), -1)

    def test_forward_returns_use_only_future_trading_rows(self):
        index = pd.bdate_range("2026-01-01", periods=30)
        data = pd.DataFrame({"Close": [100.0 + i for i in range(30)]}, index=index)
        result = forward_returns(data, index[0].date())
        self.assertAlmostEqual(result["ret_5d"], 0.05)
        self.assertAlmostEqual(result["ret_10d"], 0.10)
        self.assertAlmostEqual(result["ret_20d"], 0.20)

    def test_sample_covers_twenty_stocks_across_both_markets(self):
        self.assertEqual(len(SAMPLE), 20)
        self.assertEqual(sum(1 for _, _, market in SAMPLE if market == "上市"), 10)
        self.assertEqual(sum(1 for _, _, market in SAMPLE if market == "上櫃"), 10)
        sample_markets = {code: market for code, _, market in SAMPLE}
        self.assertEqual(sample_markets["3374"], "上櫃")
        self.assertNotIn("3443", sample_markets)

    def test_signal_dates_select_eight_non_overlapping_20_session_windows(self):
        index = pd.bdate_range("2026-01-01", periods=200)
        data = pd.DataFrame({"Close": [100.0] * len(index)}, index=index)
        dates = _signal_dates([data])
        self.assertEqual(len(dates), 8)
        positions = [index.get_loc(pd.Timestamp(day)) for day in dates]
        self.assertEqual([b - a for a, b in zip(positions, positions[1:])], [20] * 7)
        self.assertEqual(positions[-1], len(index) - 21)
        self.assertGreaterEqual(positions[0], 24)

    def test_signal_dates_require_enough_history_for_all_windows(self):
        index = pd.bdate_range("2026-01-01", periods=184)
        data = pd.DataFrame({"Close": [100.0] * len(index)}, index=index)
        with self.assertRaisesRegex(RuntimeError, "185"):
            _signal_dates([data])

    def test_overall_summary_uses_all_selected_observations(self):
        rows = []
        for strategy in ("原始分數", "加入法人趨勢影子分數"):
            rows.extend([
                {
                    "date": "2026-01-01", "strategy": strategy, "selected": "A,B",
                    "avg_ret_5d": 0.10, "positive_rate_5d": 1.0, "sample_count_5d": 2,
                    "avg_ret_10d": 0.20, "positive_rate_10d": 1.0, "sample_count_10d": 2,
                    "avg_ret_20d": 0.30, "positive_rate_20d": 1.0, "sample_count_20d": 2,
                },
                {
                    "date": "2026-02-01", "strategy": strategy, "selected": "C,D",
                    "avg_ret_5d": -0.05, "positive_rate_5d": 0.0, "sample_count_5d": 2,
                    "avg_ret_10d": -0.10, "positive_rate_10d": 0.0, "sample_count_10d": 2,
                    "avg_ret_20d": -0.15, "positive_rate_20d": 0.0, "sample_count_20d": 2,
                },
            ])
        result = append_overall_summary(pd.DataFrame(rows))
        overall = result[result["date"] == "OVERALL"].iloc[0]
        self.assertEqual(overall["sample_count_5d"], 4)
        self.assertAlmostEqual(overall["avg_ret_5d"], 0.025)
        self.assertAlmostEqual(overall["positive_rate_5d"], 0.5)

    def test_backtest_coverage_requires_every_expected_stock_per_date(self):
        detail = pd.DataFrame([
            {"date": "2026-09-11", "code": "2330"},
            {"date": "2026-09-11", "code": "2317"},
            {"date": "2026-10-14", "code": "2330"},
        ])
        dates = [date(2026, 9, 11), date(2026, 10, 14)]
        coverage, incomplete = backtest_coverage(detail, dates, ["2330", "2317"])
        self.assertEqual(coverage["2026-09-11"]["ratio"], 1.0)
        self.assertEqual(coverage["2026-10-14"]["ratio"], 0.5)
        self.assertEqual(coverage["2026-10-14"]["missing_codes"], ["2317"])
        self.assertEqual(incomplete, ["2026-10-14"])

        index = pd.to_datetime([
            "2026-10-22", "2026-10-23", "2026-10-26", "2026-10-27",
        ])
        data = pd.DataFrame({"Close": [100, 999, 998, 101]}, index=index)
        filtered = filter_market_frame(data)
        self.assertEqual(
            [day.strftime("%Y-%m-%d") for day in filtered.index],
            ["2026-10-22", "2026-10-27"],
        )
        self.assertNotIn(999, filtered["Close"].tolist())
        self.assertNotIn(998, filtered["Close"].tolist())

    def test_technical_score_needs_minimum_history(self):
        index = pd.bdate_range("2026-01-01", periods=19)
        data = pd.DataFrame({
            "Open": [10.0] * 19, "High": [11.0] * 19,
            "Low": [9.0] * 19, "Close": [10.0] * 19,
            "Volume": [1_000_000] * 19,
        }, index=index)
        self.assertIsNone(technical_score(data))


if __name__ == "__main__":
    unittest.main()
