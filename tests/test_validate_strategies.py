"""End-to-end tests of the validation pipeline on synthetic data (no network)."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import institutional_history as history
from scripts import validate_strategies as v

N_DAYS = 130


def make_world(n_stocks=14, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2026-01-05", periods=N_DAYS)
    frames, meta = {}, {}
    for k in range(n_stocks):
        code = f"{2000 + k}"
        close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, N_DAYS)))
        opn = close * (1 + rng.normal(0, 0.005, N_DAYS))
        frames[code] = pd.DataFrame({
            "Open": opn, "High": np.maximum(opn, close) * 1.004,
            "Low": np.minimum(opn, close) * 0.996, "Close": close,
            "Volume": rng.integers(700_000, 1_400_000, N_DAYS).astype(float),
        }, index=index)
        meta[code] = {"market": "上市" if k % 2 == 0 else "上櫃", "symbol": code}
    cal = [d.date() for d in index]
    results = {m: {} for m in v.MARKETS}
    for market in v.MARKETS:
        for d in cal:
            records = {}
            for code, info in meta.items():
                if info["market"] != market:
                    continue
                f, t, dl = (int(x) for x in rng.integers(-60_000, 90_000, 3))
                records[code] = {"foreign": f, "trust": t, "dealer": dl, "total": f + t + dl}
            results[market][d] = {"ok": True, "records": records, "error": None}
    return frames, meta, cal, results


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.frames, self.meta, self.cal, self.results = make_world()
        self.signal_dates = v.choose_signal_dates(self.cal)

    def build(self, frames=None, results=None):
        return v.build_observations(frames or self.frames, self.meta, self.cal,
                                    self.signal_dates, results or self.results)

    def test_calendar_and_signal_windows(self):
        self.assertEqual(v.build_calendar(self.frames, self.meta), self.cal)
        self.assertGreaterEqual(len(self.signal_dates), 8)
        days = set(v.needed_days(self.cal, self.signal_dates))
        for t in self.signal_dates:
            i = self.cal.index(t)
            self.assertTrue(set(self.cal[i - 19:i + 1]) <= days)  # full 20-session window
            self.assertGreaterEqual(i, 19)
            self.assertLess(i + min(v.HORIZONS), len(self.cal))   # room for the shortest hold

    def test_pipeline_produces_observations_and_a_report(self):
        obs, exclusions, status = self.build()
        self.assertGreater(len(obs), 0)
        self.assertTrue({"tech", "daily_inst", "trend"} <= set(obs.columns))
        self.assertTrue((obs.groupby("date")["code"].count() >= v.MIN_ELIGIBLE_PER_DATE).all())
        result = v.evaluate(obs)
        self.assertEqual(set(result), set(v.CONFIGS))
        ctx = {
            "generated": "t", "universe_requested": 14, "universe_used": 14, "n_listed": 7,
            "n_otc": 7, "dropped_text": "無", "removed_text": "無",
            "n_signal_dates": obs["date"].nunique(), "n_obs": len(obs),
            "first_date": obs["date"].min(), "last_date": obs["date"].max(),
            "exclusions": dict(exclusions),
        }
        report = v.render_report(ctx, result)
        for needle in ("結論", "主要規格結果", "敏感度分析", "限制", "存活者"):
            self.assertIn(needle, report)
        self.assertNotIn("Traceback", report)

    def test_scores_never_depend_on_prices_after_the_signal_date(self):
        obs, _, _ = self.build()
        first = self.signal_dates[0]
        i = self.cal.index(first)
        tampered = {c: f.copy() for c, f in self.frames.items()}
        for f in tampered.values():
            future = len(f) - (i + 1)
            # every bar after the signal day, growing day by day, so even a one-bar
            # peek changes the data and the entry/exit ratio changes too
            factors = 1.0 + 0.4 * np.arange(1, future + 1)
            f.iloc[i + 1:, :] = f.iloc[i + 1:, :].to_numpy() * factors[:, None]
        obs2, _, _ = self.build(frames=tampered)
        cols = ["date", "code", "tech", "daily_inst", "trend"]
        a = obs[obs["date"] == first.isoformat()][cols].reset_index(drop=True)
        b = obs2[obs2["date"] == first.isoformat()][cols].reset_index(drop=True)
        self.assertGreater(len(a), 0)
        pd.testing.assert_frame_equal(a, b)
        # ...while the trade outcome does (it is allowed to look forward)
        net = v.cfg_col(10, None)
        self.assertFalse(np.allclose(
            obs[obs["date"] == first.isoformat()][net], obs2[obs2["date"] == first.isoformat()][net]))

    def test_scores_never_depend_on_institutional_reports_after_the_signal_date(self):
        obs, _, _ = self.build()
        first = self.signal_dates[0]
        tampered = {m: dict(days) for m, days in self.results.items()}
        for market, days in tampered.items():
            for d, res in list(days.items()):
                if d > first:  # every report published after the signal date
                    records = {c: {"foreign": 900_000, "trust": 90_000, "dealer": 9_000,
                                   "total": 999_000} for c in res["records"]}
                    days[d] = {"ok": True, "records": records, "error": None}
        obs2, _, _ = self.build(results=tampered)
        cols = ["date", "code", "tech", "daily_inst", "trend"]
        a = obs[obs["date"] == first.isoformat()][cols].reset_index(drop=True)
        b = obs2[obs2["date"] == first.isoformat()][cols].reset_index(drop=True)
        self.assertGreater(len(a), 0)
        pd.testing.assert_frame_equal(a, b)

    def test_missing_daily_record_is_excluded_and_counted_not_zero_filled(self):
        results = {m: dict(days) for m, days in self.results.items()}
        t = self.signal_dates[2]
        victim = "2000"
        market = self.meta[victim]["market"]
        records = dict(results[market][t]["records"])
        del records[victim]
        results[market][t] = {"ok": True, "records": records, "error": None}
        obs, exclusions, _ = self.build(results=results)
        self.assertEqual(exclusions["當日沒有法人資料列"], 1)
        self.assertEqual(len(obs[(obs["date"] == t.isoformat()) & (obs["code"] == victim)]), 0)

    def test_gap_inside_the_20_day_window_excludes_the_stock(self):
        results = {m: dict(days) for m, days in self.results.items()}
        t = self.signal_dates[3]
        i = self.cal.index(t)
        victim, gap_day = "2001", self.cal[i - 10]
        market = self.meta[victim]["market"]
        records = dict(results[market][gap_day]["records"])
        del records[victim]
        results[market][gap_day] = {"ok": True, "records": records, "error": None}
        obs, exclusions, _ = self.build(results=results)
        self.assertGreaterEqual(exclusions["20日法人資料不完整"], 1)
        self.assertEqual(len(obs[(obs["date"] == t.isoformat()) & (obs["code"] == victim)]), 0)

    def test_illiquid_stock_is_excluded_like_the_live_scan(self):
        frames = {c: f.copy() for c, f in self.frames.items()}
        frames["2002"]["Volume"] = 1_000.0
        obs, exclusions, _ = self.build(frames=frames)
        self.assertGreater(exclusions["流動性不足(均量<50萬股)"], 0)
        self.assertNotIn("2002", set(obs["code"]))

    def test_dates_with_too_few_eligible_stocks_are_dropped_and_reported(self):
        few = {c: f for c, f in list(self.frames.items())[:6]}
        obs, exclusions, _ = v.build_observations(
            few, self.meta, self.cal, self.signal_dates, self.results)
        self.assertTrue(obs.empty)
        self.assertTrue(any("合格股票少於" in k for k in exclusions))


class FetchInstitutionalTests(unittest.TestCase):
    def setUp(self):
        _, self.meta, self.cal, self.good = make_world()

    def run_fetch(self, failing):
        """failing: {(market, day): result}; every other day succeeds."""
        def fake(market, days, **_):
            return {d: failing.get((market, d), self.good[market][d]) for d in days}
        with patch.object(history, "fetch_market_days", side_effect=fake):
            return v.fetch_institutional(self.cal, list(v.MARKETS), repair_cooldown=0)

    @staticmethod
    def fail(retryable):
        return {"ok": False, "records": {}, "error": "沒有符合條件的資料", "retryable": retryable}

    def test_all_good(self):
        cal, signals, _, removed = self.run_fetch({})
        self.assertEqual(removed, [])
        self.assertEqual(cal, self.cal)
        self.assertGreater(len(signals), 0)

    def test_day_missing_from_both_exchanges_is_removed_from_calendar_and_reported(self):
        victim = self.cal[40]
        failing = {(m, victim): self.fail(False) for m in v.MARKETS}
        cal, _, _, removed = self.run_fetch(failing)
        self.assertEqual(removed, [victim])
        self.assertNotIn(victim, cal)

    def test_failure_on_only_one_exchange_aborts(self):
        victim = self.cal[40]
        with self.assertRaisesRegex(RuntimeError, "拒絕在不完整資料上回測"):
            self.run_fetch({("上櫃", victim): self.fail(False)})

    def test_transient_failure_that_never_recovered_aborts(self):
        victim = self.cal[40]
        failing = {(m, victim): self.fail(True) for m in v.MARKETS}
        with self.assertRaisesRegex(RuntimeError, "拒絕在不完整資料上回測"):
            self.run_fetch(failing)

    def test_too_many_suspected_closures_aborts(self):
        failing = {(m, self.cal[i]): self.fail(False)
                   for i in (30, 40, 50, 60, 70) for m in v.MARKETS}
        with self.assertRaises(RuntimeError):
            self.run_fetch(failing)


class VerdictTests(unittest.TestCase):
    @staticmethod
    def fake(ci_low, ci_high, wf_low):
        key = ("S2 S1+法人趨勢(權重1)", "S1 技術面+當日法人(現行)")
        box = {"n": 20, "mean": (ci_low + ci_high) / 2, "ci_low": ci_low, "ci_high": ci_high, "p_better": 0.5}
        wf = {"n": 10, "diff_vs_s1": {"n": 10, "mean": 0.0, "ci_low": wf_low, "ci_high": 1.0, "p_better": 0.5}}
        return {v.PRIMARY: {"pairs": {key: box}, "wf": wf}}

    def test_needs_both_primary_and_walk_forward(self):
        self.assertEqual(v.verdict(self.fake(0.001, 0.02, 0.001))[0], "有證據支持")
        self.assertEqual(v.verdict(self.fake(0.001, 0.02, -0.001))[0], "證據不足")
        self.assertEqual(v.verdict(self.fake(-0.01, 0.02, 0.001))[0], "證據不足")

    def test_clearly_worse_is_reported_as_worse(self):
        self.assertEqual(v.verdict(self.fake(-0.03, -0.005, -0.01))[0], "較差")

    def test_missing_walk_forward_cannot_support(self):
        result = self.fake(0.001, 0.02, 0.001)
        result[v.PRIMARY]["wf"] = None
        self.assertEqual(v.verdict(result)[0], "證據不足")


if __name__ == "__main__":
    unittest.main()
