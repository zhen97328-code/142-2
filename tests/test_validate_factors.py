import unittest

import numpy as np
import pandas as pd

import backtest_engine as be
from scripts import validate_factors as F


def make_frame(closes, start="2023-01-02", volume=2_000_000, opens=None):
    idx = pd.bdate_range(start, periods=len(closes))
    closes = np.asarray(closes, dtype=float)
    opens = closes if opens is None else np.asarray(opens, dtype=float)
    return pd.DataFrame({"Open": opens, "High": np.maximum(opens, closes) * 1.01, "Low": np.minimum(opens, closes) * 0.99,
                         "Close": closes, "Volume": float(volume)}, index=idx)


class ComputeFactorsTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.close = 100 * np.cumprod(1 + rng.normal(0, 0.02, 300))

    def test_oracle_values(self):
        c, pos = self.close, 200
        got = F.compute_factors(c, pos)
        self.assertAlmostEqual(got["REV5"], -(c[200] / c[195] - 1))
        self.assertAlmostEqual(got["MOM60"], c[195] / c[140] - 1)
        self.assertAlmostEqual(got["MOM120"], c[195] / c[80] - 1)
        daily = c[181:201] / c[180:200] - 1
        self.assertEqual(len(daily), 20)
        self.assertAlmostEqual(got["LOWVOL"], -np.std(daily, ddof=1))

    def test_no_look_ahead(self):
        pos = 200
        base = F.compute_factors(self.close, pos)
        future = self.close.copy()
        future[pos + 1:] *= 5
        future[pos + 1] = np.nan
        self.assertEqual(F.compute_factors(future, pos), base)

    def test_insufficient_history_is_none(self):
        self.assertIsNone(F.compute_factors(self.close, F.MIN_HISTORY - 1))
        self.assertIsNotNone(F.compute_factors(self.close, F.MIN_HISTORY))

    def test_missing_or_bad_price_is_none_not_filled(self):
        c = self.close.copy()
        c[150] = np.nan
        self.assertIsNone(F.compute_factors(c, 200))
        c = self.close.copy()
        c[199] = 0
        self.assertIsNone(F.compute_factors(c, 200))


def world(n_stocks=60, n_bars=700, effect=None, seed=0, volume=2_000_000):
    """Random-walk prices; ``effect(factor_values) -> next-day drift`` plants a real factor effect."""
    rng = np.random.default_rng(seed)
    frames = {}
    for k in range(n_stocks):
        code = f"{1000 + k}"
        vol = 0.01 + 0.03 * (k % 7) / 6
        closes = [100.0]
        for t in range(1, n_bars):
            drift = 0.0
            if effect is not None and t > F.MIN_HISTORY + 1:
                f = F.compute_factors(np.asarray(closes), t - 1)
                drift = effect(f) if f else 0.0
            closes.append(closes[-1] * (1 + drift + rng.normal(0, vol)))
        frames[code] = make_frame(closes, volume=volume)
    return frames


def run_world(frames, spacing=10):
    cal = list(next(iter(frames.values())).index)
    dates = [cal[i] for i in range(F.MIN_HISTORY + 1, len(cal) - F.HORIZON, spacing)]
    turnover = pd.DataFrame({c: (f["Close"] * f["Volume"]).rolling(20).mean() for c, f in frames.items()})
    return F.build_factor_observations(frames, dates, turnover)


class ObservationTests(unittest.TestCase):
    def test_uses_simulate_trade_net_return(self):
        frames = world(n_stocks=45, n_bars=200)
        obs = run_world(frames)
        row = obs.iloc[0]
        trade = be.simulate_trade(frames[row["code"]], pd.Timestamp(row["date"]), F.HORIZON, None, F.COST)
        self.assertAlmostEqual(row["net"], trade["net_return"])

    def test_universe_is_top_by_turnover_and_liquid(self):
        frames = world(n_stocks=60, n_bars=200)
        for k, code in enumerate(frames):
            if k < 10:
                frames[code]["Volume"] = 100_000.0   # big price? no: illiquid -> excluded
        obs = run_world(frames)
        self.assertFalse(obs["code"].isin(list(frames)[:10]).any())
        obs_small = F.build_factor_observations(frames, [next(iter(frames.values())).index[150]],
                                                pd.DataFrame({c: (f["Close"] * f["Volume"]).rolling(20).mean()
                                                              for c, f in frames.items()}), top=45)
        self.assertLessEqual(obs_small["rank"].max(), 45)

    def test_thin_dates_dropped(self):
        frames = world(n_stocks=30, n_bars=200)   # fewer than MIN_STOCKS_PER_DATE
        self.assertTrue(run_world(frames).empty)


class EvaluateTests(unittest.TestCase):
    def test_planted_reversal_passes_and_null_does_not(self):
        planted = run_world(world(effect=lambda f: 0.01 * np.sign(f["REV5"]), seed=3), spacing=5)
        res = F.evaluate(planted)
        self.assertTrue(res["factors"]["REV5"]["passed"], res["factors"]["REV5"]["primary"]["discovery"])
        null = run_world(world(seed=4), spacing=5)
        res0 = F.evaluate(null)
        self.assertFalse(any(res0["factors"][f]["passed"] for f in F.FACTORS))

    def test_planted_reversal_negative_effect_fails(self):
        obs = run_world(world(effect=lambda f: -0.01 * np.sign(f["REV5"]), seed=5), spacing=5)
        res = F.evaluate(obs)
        self.assertFalse(res["factors"]["REV5"]["passed"])
        self.assertLess(res["factors"]["REV5"]["primary"]["all"]["mean"], 0)

    def test_period_diffs_oracle(self):
        obs = pd.DataFrame({"date": ["d1"] * 4, "code": ["a", "b", "c", "d"], "REV5": [4, 3, 2, 1],
                            "net": [0.10, 0.0, 0.0, -0.02]})
        diffs = F.period_diffs(obs, "REV5", 2)
        self.assertAlmostEqual(diffs["d1"], 0.05 - 0.02)

    def test_split_is_chronological_two_thirds(self):
        disc, hold = F.split_dates([f"2024-01-{d:02d}" for d in range(30, 0, -1)])
        self.assertEqual(len(disc), 20)
        self.assertEqual(len(hold), 10)
        self.assertLess(disc[-1], hold[0])

    def test_bonferroni_level(self):
        obs = run_world(world(n_stocks=45, n_bars=400, seed=7))
        self.assertAlmostEqual(F.evaluate(obs)["bonferroni_level"], 1 - 0.05 / 4)


class VerdictRuleTests(unittest.TestCase):
    """The pass rule needs BOTH discovery and holdout lower bounds above zero."""

    def crafted(self, disc_mean, hold_mean, n_dates=60, noise=0.002):
        rng = np.random.default_rng(0)
        rows = []
        dates = [f"2024-{1 + i // 28:02d}-{1 + i % 28:02d}" for i in range(n_dates)]
        cut = int(round(n_dates * 2 / 3))
        for i, d in enumerate(dates):
            edge = disc_mean if i < cut else hold_mean
            for k in range(40):
                top = k < 20
                net = (edge if top else 0.0) + rng.normal(0, noise)
                rows.append({"date": d, "code": f"{k:04d}", "REV5": -k, "LOWVOL": -k, "MOM60": -k, "MOM120": -k,
                             "net": net})
        return pd.DataFrame(rows)

    def test_both_positive_passes(self):
        self.assertTrue(F.evaluate(self.crafted(0.01, 0.01))["factors"]["REV5"]["passed"])

    def test_holdout_fails(self):
        self.assertFalse(F.evaluate(self.crafted(0.01, -0.01))["factors"]["REV5"]["passed"])

    def test_discovery_fails(self):
        self.assertFalse(F.evaluate(self.crafted(-0.01, 0.01))["factors"]["REV5"]["passed"])

    def test_discovery_uses_wider_interval(self):
        res = F.evaluate(self.crafted(0.01, 0.01))["factors"]["REV5"]["primary"]
        self.assertAlmostEqual(res["discovery"]["level"], 0.9875)
        self.assertAlmostEqual(res["holdout"]["level"], 0.95)


class ReportTests(unittest.TestCase):
    def test_report_and_json(self):
        obs = run_world(world(n_stocks=45, n_bars=400, seed=8))
        obs["regime"] = np.where(obs.index % 2 == 0, "多頭", "弱勢")
        res = F.evaluate(obs)
        ctx = {"generated": "x", "candidates_used": 45, "candidates_requested": 45,
               "n_dates": int(obs["date"].nunique()), "n_obs": len(obs)}
        text = F.render_report(ctx, res)
        self.assertIn("事先登記", text)
        self.assertIn("沒有任何因子通過", text)
        import json
        json.dumps(F._j(res), allow_nan=False)


if __name__ == "__main__":
    unittest.main()
