"""Objective scan filters: market, close-price range and average volume."""
import unittest
from datetime import datetime
from unittest.mock import patch

import numpy as np
import pandas as pd

import core

QUALITY_OK = {"status": "合格", "age_days": 0, "age_trading_days": 0,
              "calendar_status": "證交所行事曆", "warnings": []}


def scan_frame():
    df = pd.DataFrame([
        {"code": "2330", "market": "上市", "close": 1000.0, "avg_volume": 30_000_000, "score": 5, "date": "2026-12-15"},
        {"code": "2317", "market": "上市", "close": 200.0, "avg_volume": 20_000_000, "score": 5, "date": "2026-12-15"},
        {"code": "6488", "market": "上櫃", "close": 450.0, "avg_volume": 900_000, "score": 4, "date": "2026-12-15"},
        {"code": "3374", "market": "上櫃", "close": 90.0, "avg_volume": 600_000, "score": 4, "date": "2026-12-15"},
    ])
    df.attrs["scan_stats"] = {"requested": 10, "qualified": 4, "excluded": 5, "errors": 1,
                              "quality_warnings": 0}
    return df


def codes(df):
    return list(df["code"])


class ApplyScanFiltersTests(unittest.TestCase):
    def test_no_conditions_keeps_everything(self):
        out = core.apply_scan_filters(scan_frame(), {})
        self.assertEqual(codes(out), ["2330", "2317", "6488", "3374"])
        self.assertEqual(out.attrs["scan_stats"]["filtered_out"], 0)

    def test_market(self):
        self.assertEqual(codes(core.apply_scan_filters(scan_frame(), {"market": "上櫃"})), ["6488", "3374"])
        self.assertEqual(codes(core.apply_scan_filters(scan_frame(), {"market": "上市"})), ["2330", "2317"])
        self.assertEqual(len(core.apply_scan_filters(scan_frame(), {"market": "全部"})), 4)

    def test_price_range_is_inclusive_and_open_ended_when_zero(self):
        f = lambda **kw: codes(core.apply_scan_filters(scan_frame(), kw))
        self.assertEqual(f(min_price=200), ["2330", "2317", "6488"])
        self.assertEqual(f(max_price=200), ["2317", "3374"])
        self.assertEqual(f(min_price=90, max_price=450), ["2317", "6488", "3374"])
        self.assertEqual(f(min_price=0, max_price=0), ["2330", "2317", "6488", "3374"])

    def test_average_volume_is_entered_in_lots_of_1000_shares(self):
        out = core.apply_scan_filters(scan_frame(), {"min_avg_lots": 800})  # 800,000 shares
        self.assertEqual(codes(out), ["2330", "2317", "6488"])
        self.assertEqual(codes(core.apply_scan_filters(scan_frame(), {"min_avg_lots": 600})),
                         ["2330", "2317", "6488", "3374"])  # exactly 600,000 shares passes

    def test_conditions_combine_with_and(self):
        out = core.apply_scan_filters(scan_frame(), {"market": "上櫃", "min_price": 100, "min_avg_lots": 500})
        self.assertEqual(codes(out), ["6488"])

    def test_filtered_out_count_and_scan_stats_survive(self):
        out = core.apply_scan_filters(scan_frame(), {"market": "上櫃"})
        stats = out.attrs["scan_stats"]
        self.assertEqual(stats["filtered_out"], 2)
        self.assertEqual(stats["requested"], 10)
        self.assertEqual(list(out.index), [0, 1])

    def test_missing_values_are_excluded_not_assumed_to_match(self):
        df = scan_frame()
        df.loc[0, "close"] = np.nan
        df.loc[1, "avg_volume"] = np.nan
        self.assertNotIn("2330", codes(core.apply_scan_filters(df, {"min_price": 1})))
        self.assertNotIn("2317", codes(core.apply_scan_filters(df, {"min_avg_lots": 1})))
        # without a price/volume condition those rows are still fine
        self.assertEqual(len(core.apply_scan_filters(df, {})), 4)

    def test_frame_without_market_column_matches_nothing_for_a_market_filter(self):
        df = scan_frame().drop(columns="market")
        self.assertTrue(core.apply_scan_filters(df, {"market": "上市"}).empty)
        self.assertEqual(len(core.apply_scan_filters(df, {"market": "全部"})), 4)

    def test_empty_frame_passes_through(self):
        self.assertTrue(core.apply_scan_filters(pd.DataFrame(), {"market": "上市"}).empty)

    def test_does_not_modify_its_input(self):
        df = scan_frame()
        before = df.copy()
        core.apply_scan_filters(df, {"market": "上櫃"})
        pd.testing.assert_frame_equal(df, before)


class FilterValidationTests(unittest.TestCase):
    def test_contradictory_price_range_is_an_error_not_silently_ignored(self):
        self.assertIn("最低價不可高於最高價",
                      "；".join(core.validate_scan_filters({"min_price": 500, "max_price": 100})))
        with self.assertRaisesRegex(ValueError, "最低價不可高於最高價"):
            core.apply_scan_filters(scan_frame(), {"min_price": 500, "max_price": 100})

    def test_other_invalid_inputs(self):
        self.assertTrue(core.validate_scan_filters({"market": "興櫃"}))
        self.assertTrue(core.validate_scan_filters({"min_price": -1}))
        self.assertTrue(core.validate_scan_filters({"min_avg_lots": "abc"}))
        self.assertEqual(core.validate_scan_filters({}), [])
        self.assertEqual(core.validate_scan_filters({"min_price": 0, "max_price": 100}), [])

    def test_describe(self):
        self.assertEqual(core.describe_scan_filters({}), "")
        self.assertEqual(core.describe_scan_filters({"market": "全部", "min_price": 0}), "")
        self.assertEqual(
            core.describe_scan_filters({"market": "上櫃", "min_price": 50, "max_price": 300, "min_avg_lots": 800}),
            "上櫃、收盤價 50~300、20日均量 ≥ 800 張")
        self.assertEqual(core.describe_scan_filters({"max_price": 100}), "收盤價 ≤ 100")


class ScoreStockFactsTests(unittest.TestCase):
    @staticmethod
    def row(symbol):
        index = pd.bdate_range(end=pd.Timestamp(datetime.now(core.TZ).date()), periods=40)
        close = np.linspace(100, 110, 40)
        frame = pd.DataFrame({"Open": close - 0.2, "High": close + 1, "Low": close - 1,
                              "Close": close, "Volume": np.full(40, 1_234_567.0)}, index=index)
        with patch.object(core, "fetch_tw_stock_df", return_value=(frame, symbol)), \
             patch.object(core, "validate_price_history", return_value=dict(QUALITY_OK)), \
             patch.object(core.institutional, "fetch_institutional_snapshot",
                          return_value={"status": "資料不足", "warnings": []}):
            return core.score_stock("9999", "測試", 2.0)

    def test_market_comes_from_the_symbol_that_actually_returned_data(self):
        self.assertEqual(self.row("2330.TW")["market"], "上市")
        self.assertEqual(self.row("6488.TWO")["market"], "上櫃")

    def test_average_volume_is_reported_in_shares(self):
        self.assertEqual(self.row("2330.TW")["avg_volume"], 1_234_567)

    def test_symbol_market_helper(self):
        self.assertEqual(core.symbol_market("6488.two"), "上櫃")
        self.assertEqual(core.symbol_market(None), "上市")


class FrozenDateTime(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 12, 15, 14, 0, tzinfo=tz)  # Tuesday 14:00 -> closing window


class SchedulerFilterTests(unittest.TestCase):
    CFG = {"pool": "我的最愛", "top_n": 10, "multiplier": 2.0, "min_score": 4}

    def run_closing(self, filters):
        updates, pushed = [], []

        def fake_push(cfg, df, **kw):
            pushed.append(df)
            return df, ["測試 ✅"]

        class State(dict):
            pass

        state = {"closing_done": "", "pushed": {}, "watchlist": [], "settings": {}, "last_run": {}}
        with patch.object(core, "datetime", FrozenDateTime), \
             patch.object(core, "get_candidate_pool", return_value=[("2330", "x")]), \
             patch.object(core, "scan_pool", return_value=scan_frame()), \
             patch.object(core, "push_signals", side_effect=fake_push), \
             patch.object(core, "load_state", return_value=state), \
             patch.object(core, "update_state", side_effect=lambda fn, parts=None: updates.append(fn)):
            mode, summary = core.scheduled_run({**self.CFG, **filters})
        for fn in updates:
            fn(state)
        return mode, summary, pushed, state

    def test_pushed_rows_are_filtered_and_summary_states_the_condition(self):
        mode, summary, pushed, _ = self.run_closing({"market": "上櫃"})
        self.assertEqual(mode, "closing")
        self.assertEqual(codes(pushed[0]), ["6488", "3374"])
        self.assertIn("掃描 4 檔", summary)
        self.assertIn("篩選（上櫃）後 2 檔", summary)

    def test_no_condition_summary_is_unchanged(self):
        _, summary, _, _ = self.run_closing({})
        self.assertNotIn("篩選", summary)

    def test_closing_is_marked_done_even_if_the_filter_matches_nothing(self):
        """A strict filter must not look like "no data", or the closing run would retry all afternoon."""
        _, _, pushed, state = self.run_closing({"min_price": 5000})
        self.assertTrue(pushed[0].empty)
        self.assertEqual(state["closing_done"], "2026-12-15")


if __name__ == "__main__":
    unittest.main()
