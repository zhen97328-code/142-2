"""Tests for the cost-aware backtest engine. Pure data, no network."""
import math
import unittest

import numpy as np
import pandas as pd

import backtest_engine as be

NO_COST = be.ZERO_COST


def bars(rows, start="2026-03-02"):
    """rows: list of (open, high, low, close)."""
    index = pd.bdate_range(start, periods=len(rows))
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=index)


def flat(price=100.0, n=10):
    return [(price, price + 1, price - 1, price)] * n


class SimulateTradeTests(unittest.TestCase):
    def test_enters_next_open_not_signal_close_and_exits_at_horizon_close(self):
        # signal day close 100, next open 102, close on day t+3 is 110
        rows = [(100, 101, 99, 100), (102, 103, 101, 102), (102, 105, 101, 104),
                (104, 108, 103, 107), (107, 111, 106, 110), (110, 111, 109, 110)]
        frame = bars(rows)
        trade = be.simulate_trade(frame, frame.index[0], horizon=4, cost=NO_COST)
        self.assertEqual(trade["status"], "filled")
        self.assertEqual(trade["entry_price"], 102)  # next open, not the 100 close
        self.assertEqual(trade["exit_price"], 110)
        self.assertEqual(trade["exit_date"], frame.index[4])
        self.assertAlmostEqual(trade["gross_return"], 110 / 102 - 1)
        self.assertAlmostEqual(trade["net_return"], trade["gross_return"])
        self.assertEqual(trade["exit_reason"], "horizon")

    def test_costs_are_deducted_exactly(self):
        cost = be.CostModel(commission_rate=0.001, tax_rate=0.003, slippage_rate=0.002)
        frame = bars([(100, 100, 100, 100), (100, 100, 100, 100), (110, 110, 110, 110)])
        trade = be.simulate_trade(frame, frame.index[0], horizon=2, cost=cost)
        buy = 100 * 1.002 * 1.001
        sell = 110 * 0.998 * (1 - 0.001 - 0.003)
        self.assertAlmostEqual(trade["net_return"], sell / buy - 1, places=12)
        self.assertLess(trade["net_return"], trade["gross_return"])
        self.assertAlmostEqual(cost.round_trip_estimate(), 0.002 + 0.003 + 0.004)

    def test_flat_price_loses_exactly_the_cost(self):
        frame = bars(flat(n=6))
        trade = be.simulate_trade(frame, frame.index[0], horizon=3)
        self.assertLess(trade["net_return"], 0)
        self.assertAlmostEqual(trade["net_return"], -be.CostModel().round_trip_estimate(), delta=2e-4)

    def test_intraday_stop_fills_at_stop_price(self):
        rows = [(100, 100, 100, 100), (100, 101, 99, 100), (100, 100, 91, 95),
                (95, 96, 94, 95), (95, 96, 94, 95)]
        frame = bars(rows)
        trade = be.simulate_trade(frame, frame.index[0], horizon=4, stop_pct=0.08, cost=NO_COST)
        self.assertEqual(trade["exit_reason"], "stop")
        self.assertAlmostEqual(trade["exit_price"], 92.0)
        self.assertEqual(trade["exit_date"], frame.index[2])

    def test_gap_through_stop_fills_at_the_worse_open(self):
        rows = [(100, 100, 100, 100), (100, 101, 99, 100), (85, 86, 84, 85),
                (85, 86, 84, 85), (85, 86, 84, 85)]
        frame = bars(rows)
        trade = be.simulate_trade(frame, frame.index[0], horizon=4, stop_pct=0.08, cost=NO_COST)
        self.assertEqual(trade["exit_reason"], "stop")
        self.assertEqual(trade["exit_price"], 85)  # not the 92 stop level
        self.assertAlmostEqual(trade["gross_return"], -0.15)

    def test_stop_not_hit_keeps_horizon_exit(self):
        frame = bars(flat(n=8))
        trade = be.simulate_trade(frame, frame.index[0], horizon=5, stop_pct=0.08, cost=NO_COST)
        self.assertEqual(trade["exit_reason"], "horizon")

    def test_locked_limit_up_entry_is_unfillable(self):
        rows = [(100, 100, 100, 100), (110, 110, 110, 110), (110, 111, 109, 110),
                (110, 111, 109, 110)]
        frame = bars(rows)
        trade = be.simulate_trade(frame, frame.index[0], horizon=2, cost=NO_COST)
        self.assertEqual(trade["status"], "unfillable_limit_up")

    def test_big_gap_up_that_trades_normally_is_still_filled(self):
        rows = [(100, 100, 100, 100), (110, 112, 108, 111), (111, 112, 110, 111),
                (111, 112, 110, 111)]
        frame = bars(rows)
        self.assertEqual(be.simulate_trade(frame, frame.index[0], 2, cost=NO_COST)["status"], "filled")

    def test_incomplete_when_exit_session_is_not_available(self):
        frame = bars(flat(n=4))
        self.assertEqual(be.simulate_trade(frame, frame.index[0], horizon=5)["status"], "incomplete")
        # exactly enough bars is fine
        self.assertEqual(be.simulate_trade(frame, frame.index[0], horizon=3)["status"], "filled")

    def test_missing_signal_bar(self):
        frame = bars(flat(n=6))
        self.assertEqual(
            be.simulate_trade(frame, pd.Timestamp("2020-01-01"), horizon=2)["status"], "no_signal_bar")

    def test_timezone_aware_index_is_supported(self):
        frame = bars(flat(n=6))
        frame.index = frame.index.tz_localize("Asia/Taipei")
        trade = be.simulate_trade(frame, pd.Timestamp("2026-03-02"), horizon=2, cost=NO_COST)
        self.assertEqual(trade["status"], "filled")


class StatisticsTests(unittest.TestCase):
    def test_max_drawdown(self):
        self.assertAlmostEqual(be.max_drawdown([0.10, -0.20, 0.05]), 1.10 * 0.80 / 1.10 - 1)
        self.assertEqual(be.max_drawdown([0.1, 0.1, 0.1]), 0.0)
        self.assertEqual(be.max_drawdown([]), 0.0)
        # a loss on the very first period counts against the starting capital
        self.assertAlmostEqual(be.max_drawdown([-0.10]), -0.10)

    def test_summarize_periods(self):
        s = be.summarize_periods([0.10, -0.05, 0.02, float("nan")], periods_per_year=25)
        self.assertEqual(s["periods"], 3)
        self.assertAlmostEqual(s["mean"], (0.10 - 0.05 + 0.02) / 3)
        self.assertAlmostEqual(s["win_rate"], 2 / 3)
        self.assertAlmostEqual(s["profit_factor"], 0.12 / 0.05)
        self.assertEqual(be.summarize_periods([], 25)["periods"], 0)

    def test_paired_bootstrap_is_deterministic_and_flags_real_edges(self):
        edge = be.paired_bootstrap([0.02] * 15 + [0.03] * 15, seed=1)
        self.assertEqual(edge, be.paired_bootstrap([0.02] * 15 + [0.03] * 15, seed=1))
        self.assertGreater(edge["ci_low"], 0)
        noise = be.paired_bootstrap([0.05, -0.05, 0.04, -0.06, 0.03, -0.02], seed=1)
        self.assertLess(noise["ci_low"], 0)
        self.assertGreater(noise["ci_high"], 0)

    def test_paired_bootstrap_with_too_little_data_returns_nan_not_a_claim(self):
        out = be.paired_bootstrap([0.01])
        self.assertTrue(math.isnan(out["ci_low"]) and math.isnan(out["p_better"]))


def synthetic_observations(n_dates=12, per_date=6, trend_matters=True, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_dates):
        for k in range(per_date):
            trend = int(rng.integers(-1, 3))
            noise = rng.normal(0, 0.01)
            ret = (0.02 * trend if trend_matters else 0.0) + noise
            rows.append({"date": f"2026-{d + 1:02d}-01", "code": f"{1000 + k}",
                         "tech": int(rng.integers(0, 4)), "daily_inst": 0, "trend": trend,
                         "ret": ret})
    return pd.DataFrame(rows)


class WalkForwardTests(unittest.TestCase):
    WEIGHTS = (0, 1, 3)

    def test_learns_to_use_trend_when_it_really_predicts(self):
        wf = be.walk_forward_weights(synthetic_observations(trend_matters=True), "ret",
                                     self.WEIGHTS, n=2, min_train=5)
        self.assertEqual(len(wf), 7)  # 12 dates - 5 training dates
        self.assertGreater((wf["chosen_weight"] > 0).mean(), 0.7)

    def test_prefers_zero_weight_when_trend_is_pure_noise_ties(self):
        obs = synthetic_observations(trend_matters=False)
        obs["ret"] = 0.01  # identical returns for every pick -> exact ties everywhere
        wf = be.walk_forward_weights(obs, "ret", self.WEIGHTS, n=2, min_train=5)
        self.assertTrue((wf["chosen_weight"] == 0).all())

    def test_choice_never_uses_current_or_future_returns(self):
        """Plant a tempting trend-predicts-return pattern on exactly one date.

        Everywhere else all returns are equal, so a correct walk-forward keeps the
        smallest weight on every date. An implementation that peeks at the
        decision date's own (or later) returns would switch to the trend weight.
        """
        obs = synthetic_observations(trend_matters=False)
        obs["ret"] = 0.01
        dates = sorted(obs["date"].unique())
        target = dates[8]
        planted = obs["date"] >= target  # current AND future dates carry the lure
        obs.loc[planted, "ret"] = 5.0 * obs.loc[planted, "trend"]

        wf = be.walk_forward_weights(obs, "ret", self.WEIGHTS, n=2, min_train=5)
        decided = wf[wf["date"] <= target]
        self.assertGreaterEqual(len(decided), 1)
        self.assertTrue((decided["chosen_weight"] == 0).all(), decided[["date", "chosen_weight"]])
        # Sanity: once the lure is in the *past*, the method does learn from it.
        later = wf[wf["date"] > target]
        self.assertTrue((later["chosen_weight"] > 0).any())

    def test_top_n_is_deterministic_on_ties(self):
        group = pd.DataFrame({"code": ["3", "1", "2"], "x": [0, 0, 0]})
        picked = be.top_n(group, pd.Series([1, 1, 1], index=group.index), 2)
        self.assertEqual(list(picked["code"]), ["1", "2"])


if __name__ == "__main__":
    unittest.main()
