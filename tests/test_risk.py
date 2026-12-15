"""Risk management maths: hand-computed oracles, invariants, and honest handling of missing data."""
import json
import math
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import core
import industry
import risk


def frame_from_closes(closes, spread=0.01, open_gap=0.0):
    closes = np.asarray(closes, dtype=float)
    index = pd.bdate_range("2026-01-05", periods=len(closes))
    opens = np.concatenate([[closes[0]], closes[:-1] * (1 + open_gap)])
    return pd.DataFrame({"Open": opens, "High": np.maximum(opens, closes) * (1 + spread),
                         "Low": np.minimum(opens, closes) * (1 - spread), "Close": closes, "Volume": 1e6}, index=index)


class MetricsTests(unittest.TestCase):
    def test_vol_matches_numpy_on_the_last_20_returns(self):
        rng = np.random.default_rng(3)
        closes = 100 * np.cumprod(1 + rng.normal(0, 0.02, 80))
        m = risk.risk_metrics(frame_from_closes(closes))
        returns = closes[1:] / closes[:-1] - 1
        self.assertAlmostEqual(m["vol20"], float(np.std(returns[-20:], ddof=1)), places=12)

    def test_alternating_one_percent_moves_have_known_vol(self):
        closes = [100.0]
        for i in range(40):
            closes.append(closes[-1] * (1.01 if i % 2 == 0 else 1 / 1.01))
        m = risk.risk_metrics(frame_from_closes(closes))
        self.assertAlmostEqual(m["vol20"], 0.01, delta=0.0006)

    def test_atr_oracle_with_constant_range(self):
        # flat closes, High-Low = 2 every day, no gaps → TR = 2 → ATR14 = 2
        n = 30
        idx = pd.bdate_range("2026-01-05", periods=n)
        df = pd.DataFrame({"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0, "Volume": 1}, index=idx)
        m = risk.risk_metrics(df)
        self.assertAlmostEqual(m["atr14"], 2.0)
        self.assertAlmostEqual(m["atr_pct"], 0.02)
        self.assertAlmostEqual(m["vol20"], 0.0)

    def test_atr_uses_gaps_through_the_previous_close(self):
        n = 30
        idx = pd.bdate_range("2026-01-05", periods=n)
        close = np.full(n, 100.0)
        close[-1] = 110.0
        df = pd.DataFrame({"Open": close.copy(), "High": close + 0.5, "Low": close - 0.5, "Close": close, "Volume": 1}, index=idx)
        # last bar: High=110.5, Low=109.5, prev close=100 → TR = 10.5 (a plain High-Low would say 1)
        m = risk.risk_metrics(df)
        self.assertAlmostEqual(m["atr14"], (13 * 1.0 + 10.5) / 14)

    def test_worst_day_gap_and_drawdown(self):
        closes = np.full(70, 100.0)
        closes[50] = 90.0     # -10% day
        closes[51:] = 90.0
        df = frame_from_closes(closes)
        df.loc[df.index[50], "Open"] = 92.0   # gap of -8%
        m = risk.risk_metrics(df)
        self.assertAlmostEqual(m["worst_1d"], -0.10)
        self.assertAlmostEqual(m["worst_gap"], -0.08)
        self.assertAlmostEqual(m["drawdown_60"], -0.10)

    def test_too_little_history_gives_none_never_zero(self):
        m = risk.risk_metrics(frame_from_closes(np.linspace(100, 110, 10)))
        self.assertIsNone(m["vol20"])
        self.assertIsNone(m["atr14"])
        self.assertIsNone(m["worst_1d"])
        self.assertEqual(risk.risk_level(m["vol20"]), "資料不足")

    def test_nan_rows_are_dropped_not_filled(self):
        rng = np.random.default_rng(1)
        df = frame_from_closes(100 * np.cumprod(1 + rng.normal(0, 0.01, 60)))
        dirty = df.copy()
        dirty.iloc[30, dirty.columns.get_loc("Close")] = np.nan
        self.assertEqual(risk.risk_metrics(dirty)["n_bars"], 59)

    def test_missing_columns_fail_loudly(self):
        with self.assertRaises(ValueError):
            risk.risk_metrics(pd.DataFrame({"Close": [1, 2, 3]}))

    def test_a_future_bar_does_not_change_earlier_windows(self):
        rng = np.random.default_rng(5)
        closes = 100 * np.cumprod(1 + rng.normal(0, 0.015, 90))
        before = risk.risk_metrics(frame_from_closes(closes[:80]))
        again = risk.risk_metrics(frame_from_closes(closes[:80]))
        self.assertEqual(before, again)
        after = risk.risk_metrics(frame_from_closes(closes))
        self.assertNotEqual(before["vol20"], after["vol20"])      # only the new window moves


class LevelAndStopTests(unittest.TestCase):
    def test_level_boundaries(self):
        self.assertEqual(risk.risk_level(0.0199), "低")
        self.assertEqual(risk.risk_level(0.02), "中")
        self.assertEqual(risk.risk_level(0.0349), "中")
        self.assertEqual(risk.risk_level(0.035), "高")
        self.assertEqual(risk.risk_level(None), "資料不足")
        self.assertEqual(risk.risk_level(float("nan")), "資料不足")

    def test_atr_stop(self):
        self.assertEqual(risk.atr_stop(100.0, 3.0), 94.0)
        self.assertEqual(risk.atr_stop(100.0, 3.0, 3.0), 91.0)
        self.assertIsNone(risk.atr_stop(100.0, None))
        self.assertIsNone(risk.atr_stop(5.0, 3.0), "a non-positive stop is not a stop")


class PositionSizeTests(unittest.TestCase):
    def test_hand_computed_case(self):
        p = risk.position_size(1_000_000, 0.01, 0.20, 100.0, 95.0)
        loss = 5 + 100 * risk.ROUND_TRIP_COST             # 5.78
        self.assertAlmostEqual(p["loss_per_share"], loss)
        self.assertEqual(p["shares"], math.floor(10_000 / loss))     # 1730
        self.assertEqual((p["lots"], p["odd_shares"]), (1, 730))
        self.assertEqual(p["binding"], "風險上限")
        self.assertLessEqual(p["planned_loss"], 10_000)

    def test_weight_cap_binds_when_the_stop_is_tight(self):
        p = risk.position_size(1_000_000, 0.01, 0.10, 100.0, 99.5)
        self.assertEqual(p["shares"], 1000)
        self.assertEqual(p["binding"], "單檔比重上限")
        self.assertAlmostEqual(p["weight"], 0.10)

    def test_invariants_on_random_inputs(self):
        rng = np.random.default_rng(0)
        for _ in range(500):
            capital = float(rng.uniform(1e5, 5e7))
            risk_pct = float(rng.uniform(0.001, 0.05))
            max_w = float(rng.uniform(0.02, 0.5))
            entry = float(rng.uniform(5, 2000))
            stop = entry * float(rng.uniform(0.7, 0.995))
            p = risk.position_size(capital, risk_pct, max_w, entry, stop)
            self.assertLessEqual(p["planned_loss"], capital * risk_pct + 1e-6)
            self.assertLessEqual(p["position_value"], capital * max_w + 1e-6)
            self.assertGreaterEqual(p["shares"], 0)
            self.assertEqual(p["lots"] * 1000 + p["odd_shares"], p["shares"])

    def test_costs_make_the_position_smaller(self):
        free = risk.position_size(1_000_000, 0.01, 0.5, 100.0, 95.0, cost_rate=0.0)
        paid = risk.position_size(1_000_000, 0.01, 0.5, 100.0, 95.0)
        self.assertLess(paid["shares"], free["shares"])

    def test_bad_inputs_raise(self):
        for args in ((0, 0.01, 0.2, 100, 95), (1e6, 0, 0.2, 100, 95), (1e6, 0.01, 0, 100, 95),
                     (1e6, 0.01, 0.2, 100, 100), (1e6, 0.01, 0.2, 100, 105), (1e6, 0.01, 0.2, 100, 0),
                     (1e6, 0.01, 0.2, 100, None), (1e6, 1.5, 0.2, 100, 95), (1e6, 0.01, 0.2, float("nan"), 95)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                risk.position_size(*args)

    def test_very_expensive_stock_can_be_zero_shares(self):
        p = risk.position_size(100_000, 0.01, 0.05, 2000.0, 1900.0)
        self.assertEqual(p["shares"], 2)  # limited by the 5% weight cap (5,000 / 2,000)


class ConcentrationTests(unittest.TestCase):
    MAP = {c: {"industry": ind} for c, ind in {"2330": "半導體業", "2303": "半導體業", "3105": "半導體業",
                                                "2317": "其他電子", "2603": "航運業"}.items()}

    def test_shares_and_warning(self):
        r = risk.concentration(["2330", "2303", "3105", "2317", "2603"], self.MAP)
        self.assertEqual(r["counts"]["半導體業"], 3)
        self.assertAlmostEqual(sum(r["shares"].values()), 1.0)
        self.assertEqual(r["top"], "半導體業")
        self.assertAlmostEqual(r["top_share"], 0.6)
        self.assertTrue(r["warning"])
        self.assertAlmostEqual(r["hhi"], 0.6 ** 2 + 0.2 ** 2 + 0.2 ** 2)

    def test_diversified_list_does_not_warn(self):
        r = risk.concentration(["2330", "2317", "2603"], self.MAP)
        self.assertFalse(r["warning"])

    def test_unknown_stocks_are_counted_separately_not_dropped(self):
        r = risk.concentration(["2330", "9999", "8888"], self.MAP)
        self.assertEqual((r["total"], r["known"], r["unknown"]), (3, 1, 2))
        self.assertFalse(r["warning"], "one known stock is too few to call concentration")

    def test_duplicates_counted_once_and_empty_is_safe(self):
        self.assertEqual(risk.concentration(["2330", "2330"], self.MAP)["total"], 1)
        empty = risk.concentration([], self.MAP)
        self.assertEqual((empty["total"], empty["top"], empty["warning"]), (0, None, False))

    def test_portfolio_summary(self):
        a = risk.position_size(1e6, 0.01, 0.2, 100, 95)
        b = risk.position_size(1e6, 0.01, 0.2, 50, 47)
        s = risk.portfolio_summary([a, b])
        self.assertAlmostEqual(s["total_planned_loss_pct"], a["planned_loss_pct"] + b["planned_loss_pct"])
        self.assertFalse(s["over_capital"])
        big = risk.portfolio_summary([{"weight": 0.6, "planned_loss_pct": 0.01}] * 2)
        self.assertTrue(big["over_capital"])


# Rows shaped like the real responses captured by scripts/probe_industry.py
TWSE_ROWS = [{"公司代號": "2330", "公司簡稱": "台積電", "產業別": "24"}, {"公司代號": "2317", "公司簡稱": "鴻海", "產業別": "31"},
             {"公司代號": "2603", "公司簡稱": "長榮", "產業別": "15"}, {"公司代號": "9103", "公司簡稱": "美德醫療-DR", "產業別": "91"}]
TPEX_ROWS = [{"SecuritiesCompanyCode": "6488", "CompanyAbbreviation": "環球晶", "SecuritiesIndustryCode": "24"},
             {"SecuritiesCompanyCode": "3105", "CompanyAbbreviation": "穩懋", "SecuritiesIndustryCode": "24"},
             {"SecuritiesCompanyCode": "1240", "CompanyAbbreviation": "茂生農經", "SecuritiesIndustryCode": "33"}]


class FakeResp:
    def __init__(self, rows, status=200):
        self.rows, self.status = rows, status

    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")

    def json(self):
        return self.rows


class IndustryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        patcher = patch.object(core, "DATA_DIR", self.tmp)
        patcher.start()
        self.addCleanup(patcher.stop)

    def getter(self, twse=TWSE_ROWS, tpex=TPEX_ROWS, twse_status=200, tpex_status=200):
        def get(url, **kw):
            if url == industry.TWSE_URL:
                return FakeResp(twse, twse_status)
            if url == industry.TPEX_URL:
                return FakeResp(tpex, tpex_status)
            raise AssertionError(url)
        return get

    def test_both_markets_parse_and_names_map(self):
        mapping, errors = industry.fetch_industry_map(self.getter())
        self.assertEqual(errors, [])
        self.assertEqual(mapping["2330"]["industry"], "半導體業")
        self.assertEqual(mapping["6488"]["industry"], "半導體業")
        self.assertEqual(mapping["2317"]["industry"], "其他電子")
        self.assertEqual(mapping["9103"]["industry"], "存託憑證")

    def test_unknown_code_is_shown_as_a_code_not_guessed(self):
        self.assertEqual(industry.industry_name("77"), "產業代碼 77")

    def test_changed_columns_are_rejected(self):
        with self.assertRaises(industry.IndustryError) as ctx:
            industry.parse_twse([{"code": "2330", "ind": "24"}])
        self.assertIn("欄位", str(ctx.exception))
        with self.assertRaises(industry.IndustryError):
            industry.parse_tpex([])

    def test_too_many_blank_industries_is_rejected(self):
        rows = [{"公司代號": str(1000 + i), "產業別": ""} for i in range(10)] + [{"公司代號": "2330", "產業別": "24"}]
        with self.assertRaises(industry.IndustryError):
            industry.parse_twse(rows)

    def test_one_market_failing_is_reported_and_partial_data_is_not_called_complete(self):
        mapping, errors = industry.fetch_industry_map(self.getter(tpex_status=500))
        self.assertTrue(any("上櫃" in e for e in errors))
        self.assertIn("2330", mapping)
        self.assertNotIn("6488", mapping)
        self.assertTrue(any("沒有可用的快取" in e for e in errors))

    def test_falls_back_to_a_recent_cache_and_says_so(self):
        industry.fetch_industry_map(self.getter(), now=1_000_000.0)
        mapping, errors = industry.fetch_industry_map(self.getter(tpex_status=500), now=1_000_000.0 + 3 * 86400)
        self.assertIn("6488", mapping)
        self.assertTrue(any("快取" in e and "3 天前" in e for e in errors))

    def test_a_stale_cache_is_not_used(self):
        industry.fetch_industry_map(self.getter(), now=1_000_000.0)
        with open(industry._cache_path(), encoding="utf-8") as f:
            data = json.load(f)
        data["saved_at"] = 1_000_000.0 - 40 * 86400
        json.dump(data, open(industry._cache_path(), "w", encoding="utf-8"))
        mapping, errors = industry.fetch_industry_map(self.getter(tpex_status=500), now=1_000_000.0)
        self.assertNotIn("6488", mapping)

    def test_network_exception_is_contained(self):
        def boom(url, **kw):
            raise ConnectionError("down")
        mapping, errors = industry.fetch_industry_map(boom)
        self.assertEqual(mapping, {})
        self.assertEqual(len([e for e in errors if "取得失敗" in e]), 2)


class RiskValidationLoaderTests(unittest.TestCase):
    def good(self):
        return json.load(open(core.RISK_VALIDATION_FILE, encoding="utf-8"))

    def load(self, data):
        with tempfile.TemporaryDirectory() as d:
            path = d + "/rv.json"
            json.dump(data, open(path, "w", encoding="utf-8"), ensure_ascii=False)
            return core.load_risk_validation(path)

    def test_committed_file_loads(self):
        self.assertIsNotNone(self.load(self.good()))

    def test_a_missing_number_is_rejected_not_shown_as_zero(self):
        for mutate in (lambda d: d["q2"].__setitem__("share_within_limit", None),
                       lambda d: d["q1"]["spearman"]["fwd_vol"].__setitem__("mean", None),
                       lambda d: d["q2"].pop("r_max"),
                       lambda d: d.__setitem__("q3", {"reason": "x"}),
                       lambda d: d.__setitem__("q3", None)):
            data = self.good()
            mutate(data)
            with self.subTest():
                self.assertIsNone(self.load(data))

    def test_non_dict_and_missing_file(self):
        self.assertIsNone(self.load([1, 2]))
        self.assertIsNone(core.load_risk_validation("/nonexistent/rv.json"))


if __name__ == "__main__":
    unittest.main()
