"""Risk validation: oracles for the stop simulation, no look-ahead, and planted-effect checks for each question."""
import json
import unittest

import numpy as np
import pandas as pd

import risk
from scripts import validate_risk as R
from scripts import validate_technical_long as L

N = 60


def flat_frame(n=N, price=100.0, volume=1_000_000.0):
    idx = pd.bdate_range("2026-01-05", periods=n)
    return pd.DataFrame({"Open": price, "High": price + 1, "Low": price - 1, "Close": price, "Volume": volume}, index=idx)


def run(frames, signal_pos):
    first = next(iter(frames.values()))
    dates = [first.index[p] for p in signal_pos]
    return R.build_risk_observations(frames, dates, L.turnover_table(frames), top=10)


class StopOracleTests(unittest.TestCase):
    def setUp(self):
        self.signal = 30                   # flat world: ATR = 2, stop = 100 - 2*2 = 96, 1R = 4 + 100*0.0078

    def planned(self):
        return 4 + 100 * risk.ROUND_TRIP_COST

    def one(self, mutate):
        f = flat_frame()
        mutate(f)
        obs = run({"A": f}, [self.signal])
        self.assertEqual(len(obs), 1)
        return obs.iloc[0]

    def test_stop_hit_intraday_without_a_gap_loses_exactly_one_r(self):
        def m(f):
            f.iloc[self.signal + 2, f.columns.get_loc("Low")] = 95.0      # trades through 96, opens above it
        row = self.one(m)
        self.assertEqual(row["stop"], 96.0)
        self.assertTrue(row["stopped"])
        self.assertAlmostEqual(row["r_multiple"], 1.0)

    def test_gap_below_the_stop_fills_at_the_open_and_loses_more_than_one_r(self):
        def m(f):
            i = self.signal + 2
            f.iloc[i, f.columns.get_loc("Open")] = 90.0
            f.iloc[i, f.columns.get_loc("Low")] = 89.0
            f.iloc[i, f.columns.get_loc("High")] = 91.0
        row = self.one(m)
        self.assertTrue(row["stopped"])
        self.assertAlmostEqual(row["r_multiple"], (10 + 100 * risk.ROUND_TRIP_COST) / self.planned())

    def test_opening_below_the_stop_on_the_entry_day_is_never_an_entry(self):
        def m(f):
            i = self.signal + 1
            f.iloc[i, f.columns.get_loc("Open")] = 94.0
        row = self.one(m)
        self.assertTrue(row["gap_at_entry"])
        self.assertFalse(row["stopped"])
        self.assertTrue(np.isnan(row["r_multiple"]))

    def test_untouched_stop_is_not_stopped(self):
        row = self.one(lambda f: None)
        self.assertFalse(row["stopped"])
        self.assertFalse(row["gap_at_entry"])

    def test_future_bars_do_not_change_the_signal_time_metrics(self):
        a, b = flat_frame(), flat_frame()
        b.iloc[self.signal + 3:, b.columns.get_loc("Close")] = 50.0
        b.iloc[self.signal + 3:, b.columns.get_loc("Low")] = 49.0
        oa, ob = run({"A": a}, [self.signal]).iloc[0], run({"A": b}, [self.signal]).iloc[0]
        for key in ("vol20", "stop", "signal_close", "entry_open", "level"):
            self.assertEqual(oa[key], ob[key], key)
        self.assertNotEqual(oa["fwd_vol"], ob["fwd_vol"])

    def test_incomplete_forward_window_is_dropped_not_zeroed(self):
        obs = run({"A": flat_frame()}, [N - 3])
        self.assertTrue(obs.empty)

    def test_thin_volume_is_excluded(self):
        obs = run({"A": flat_frame(volume=100_000.0)}, [self.signal])
        self.assertTrue(obs.empty)


def vol_world(n_stocks=30, n=300, seed=0, planted=True):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-02", periods=n)
    frames = {}
    for k in range(n_stocks):
        sigma = (0.006 + 0.002 * k) if planted else 0.015
        close = 100 * np.cumprod(1 + rng.normal(0, sigma, n))
        opn = np.concatenate([[close[0]], close[:-1]]) * (1 + rng.normal(0, sigma / 4, n))
        frames[f"{2000 + k}"] = pd.DataFrame({"Open": opn, "High": np.maximum(opn, close) * (1 + sigma / 2),
                                              "Low": np.minimum(opn, close) * (1 - sigma / 2), "Close": close,
                                              "Volume": 1_000_000.0}, index=idx)
    return frames, idx


def signal_positions(n):
    return list(range(40, n - 12, 10))


class SpearmanTests(unittest.TestCase):
    def test_matches_a_hand_computed_value(self):
        a = pd.Series([1, 2, 3, 4, 5])
        self.assertAlmostEqual(R.spearman(a, pd.Series([10, 20, 30, 40, 50])), 1.0)
        self.assertAlmostEqual(R.spearman(a, pd.Series([5, 4, 3, 2, 1])), -1.0)
        # ranks (1,2,3,4,5) vs (2,1,4,3,5): d^2 = 1+1+1+1+0 = 4 -> 1 - 6*4/(5*24) = 0.8
        self.assertAlmostEqual(R.spearman(a, pd.Series([2, 1, 4, 3, 5])), 0.8)
        self.assertAlmostEqual(R.spearman(a, pd.Series([1, 100, 101, 102, 1000])), 1.0, msg="rank based, not linear")


class PersistenceTests(unittest.TestCase):
    def test_planted_persistent_volatility_is_detected(self):
        frames, idx = vol_world(planted=True)
        obs = run_many(frames, idx)
        q1 = R.persistence(obs)
        self.assertGreater(q1["spearman"]["fwd_vol"]["ci_low"], 0.3)
        self.assertTrue(q1["works"], q1)
        self.assertTrue(all(q1["monotone"].values()))

    def test_no_persistence_is_not_declared_effective(self):
        frames, idx = vol_world(planted=False, seed=7)
        q1 = R.persistence(run_many(frames, idx))
        self.assertFalse(q1["works"])
        self.assertLess(q1["spearman"]["fwd_vol"]["ci_low"], 0.2)

    def test_level_shares_sum_to_one_and_are_reported(self):
        frames, idx = vol_world()
        q1 = R.persistence(run_many(frames, idx))
        self.assertAlmostEqual(sum(s["share"] for s in q1["levels"].values()), 1.0)
        self.assertEqual(q1["unlabelled"], 0)


def crafted_obs(signs, level_order=("低", "中", "高"), n=21):
    """Observations built by hand: on each date fwd_vol rises (+1) or falls (-1) with vol20 almost perfectly."""
    rng = np.random.default_rng(0)
    rows = []
    for d, sign in enumerate(signs):
        for i in range(n):
            vol = 0.01 + 0.001 * i
            level = level_order[min(i // (n // 3), 2)]
            rows.append({"date": f"2026-01-{d + 1:02d}", "code": f"{i}", "vol20": vol, "level": level,
                         "fwd_vol": 0.02 + sign * 0.002 * i + 0.0001 * level_order.index(level) + rng.normal(0, 1e-5),
                         "mae": -(0.02 + sign * 0.002 * i + 0.0001 * level_order.index(level)) , "stopped": False,
                         "gap_at_entry": False, "stop": 1.0, "r_multiple": np.nan})
    return pd.DataFrame(rows)


class VerdictRuleTests(unittest.TestCase):
    def test_consistently_positive_and_monotone_is_effective(self):
        self.assertTrue(R.persistence(crafted_obs([1] * 8))["works"])

    def test_inverted_level_labels_are_not_effective_even_if_correlations_are_positive(self):
        q1 = R.persistence(crafted_obs([1] * 8, level_order=("高", "中", "低")))
        self.assertGreater(q1["spearman"]["fwd_vol"]["ci_low"], 0)
        self.assertFalse(all(q1["monotone"].values()))
        self.assertFalse(q1["works"], "levels must also rise with realised risk")

    def test_a_positive_mean_whose_interval_crosses_zero_is_not_effective(self):
        q1 = R.persistence(crafted_obs([1] * 6 + [-1] * 4))
        box = q1["spearman"]["fwd_vol"]
        self.assertGreater(box["mean"], 0, "precondition: mean is positive")
        self.assertLessEqual(box["ci_low"], 0, "precondition: interval crosses zero")
        self.assertTrue(all(q1["monotone"].values()), "precondition: groups rise")
        self.assertFalse(q1["works"])

    def test_unbalanced_levels_are_flagged(self):
        obs = crafted_obs([1] * 8)
        obs["level"] = "低"
        self.assertFalse(R.persistence(obs)["balanced"])


def run_many(frames, idx, top=30):
    dates = [idx[p] for p in signal_positions(len(idx))]
    return R.build_risk_observations(frames, dates, L.turnover_table(frames), top=top)


class StopRealismTests(unittest.TestCase):
    def table(self, r_values, gap=0, untouched=50):
        rows = [{"gap_at_entry": False, "stop": 95.0, "stopped": True, "r_multiple": r} for r in r_values]
        rows += [{"gap_at_entry": False, "stop": 95.0, "stopped": False, "r_multiple": np.nan}] * untouched
        rows += [{"gap_at_entry": True, "stop": 95.0, "stopped": False, "r_multiple": np.nan}] * gap
        return pd.DataFrame(rows)

    def test_holds_when_almost_all_stop_outs_are_near_one_r(self):
        q2 = R.stop_realism(self.table([1.0] * 95 + [2.0] * 5))
        self.assertTrue(q2["holds"])
        self.assertAlmostEqual(q2["share_within_limit"], 0.95)

    def test_fails_when_gaps_are_common(self):
        q2 = R.stop_realism(self.table([1.0] * 70 + [2.5] * 30))
        self.assertFalse(q2["holds"])

    def test_too_few_stop_outs_cannot_be_declared_to_hold(self):
        self.assertFalse(R.stop_realism(self.table([1.0] * 10))["holds"])

    def test_gap_at_entry_is_counted_separately(self):
        q2 = R.stop_realism(self.table([1.0] * 40, gap=10, untouched=10))
        self.assertEqual(q2["gap_at_entry"], 10)
        self.assertEqual(q2["n_stopped"], 40)


def industry_returns(structured, n_periods=80, n_stocks=24, seed=0):
    rng = np.random.default_rng(seed)
    codes = [f"{3000 + i}" for i in range(n_stocks)]
    groups = {c: f"產業{i % 4}" for i, c in enumerate(codes)}
    factors = {g: rng.normal(0, 0.03, n_periods) for g in set(groups.values())}
    data = {}
    for c in codes:
        noise = rng.normal(0, 0.03, n_periods)
        data[c] = (factors[groups[c]] if structured else 0) + noise
    idx = pd.bdate_range("2024-01-02", periods=n_periods, freq="10B")
    return pd.DataFrame(data, index=idx), {c: {"industry": groups[c]} for c in codes}


class CoMovementTests(unittest.TestCase):
    def test_planted_industry_factor_is_detected(self):
        rets, imap = industry_returns(True)
        q3 = R.industry_comovement(rets, imap, n_boot=200)
        self.assertTrue(q3["available"])
        self.assertGreater(q3["same_mean"], q3["cross_mean"] + 0.2)
        self.assertTrue(q3["holds"])

    def test_independent_stocks_do_not_show_an_industry_effect(self):
        rets, imap = industry_returns(False, seed=3)
        q3 = R.industry_comovement(rets, imap, n_boot=200)
        self.assertFalse(q3["holds"])

    def test_missing_industry_or_short_history_is_unavailable_not_false(self):
        rets, imap = industry_returns(True)
        self.assertFalse(R.industry_comovement(rets.iloc[:10], imap)["available"])
        self.assertFalse(R.industry_comovement(rets, {})["available"])

    def test_every_stock_alone_in_its_industry_is_unavailable(self):
        rets, _ = industry_returns(True)
        lonely = {c: {"industry": f"獨立{c}"} for c in rets.columns}
        self.assertFalse(R.industry_comovement(rets, lonely)["available"])


class ReportTests(unittest.TestCase):
    def test_report_and_payload_are_complete_and_strict_json(self):
        frames, idx = vol_world()
        obs = run_many(frames, idx)
        q1, q2 = R.persistence(obs), R.stop_realism(obs)
        rets, imap = industry_returns(True)
        q3 = R.industry_comovement(rets, imap, n_boot=100)
        ctx = {"generated": "2026-12-15", "candidates_used": 30, "candidates_requested": 30, "n_signal_dates": 10,
               "first_date": "a", "last_date": "b"}
        text = R.render_report(ctx, q1, q2, q3)
        for needle in ("風險管理功能驗證", "Q1", "Q2", "Q3", "存活者偏差", "事先固定"):
            self.assertIn(needle, text)
        json.dumps(R._j({"q1": q1, "q2": q2, "q3": q3}), allow_nan=False)

    def test_unavailable_q3_is_reported_as_unverifiable(self):
        frames, idx = vol_world()
        obs = run_many(frames, idx)
        ctx = {"generated": "x", "candidates_used": 1, "candidates_requested": 1, "n_signal_dates": 1, "first_date": "a", "last_date": "b"}
        text = R.render_report(ctx, R.persistence(obs), R.stop_realism(obs), {"available": False, "reason": "產業資料缺"})
        self.assertIn("無法驗證", text)
        self.assertIn("產業資料缺", text)


if __name__ == "__main__":
    unittest.main()
