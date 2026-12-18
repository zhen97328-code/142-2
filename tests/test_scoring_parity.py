"""The backtest must evaluate exactly the rules the live scan applies.

If score_stock and the backtest ever diverge, the backtest would silently
validate a different strategy than the one users are shown.
"""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import core
from scripts.backtest_institutional_trend import technical_score

QUALITY_OK = {
    "status": "合格", "age_days": 0, "age_trading_days": 0,
    "calendar_status": "證交所行事曆", "warnings": [],
}
NO_INSTITUTIONAL = {"status": "資料不足", "warnings": []}


def random_frame(seed, rows, end=None):
    rng = np.random.default_rng(seed)
    end = end if end is not None else pd.Timestamp(core.datetime.now(core.TZ).date())
    index = pd.bdate_range(end=end, periods=rows)
    close = 100 * np.exp(np.cumsum(rng.normal(0.001, 0.02, rows)))
    opn = close * (1 + rng.normal(0, 0.008, rows))
    high = np.maximum(close, opn) * (1 + np.abs(rng.normal(0, 0.006, rows)))
    low = np.minimum(close, opn) * (1 - np.abs(rng.normal(0, 0.006, rows)))
    volume = rng.integers(800_000, 1_500_000, rows).astype(float)
    spikes = rng.random(rows) < 0.12
    volume[spikes] *= rng.uniform(2.1, 4, int(spikes.sum()))
    return pd.DataFrame(
        {"Open": opn, "High": high, "Low": low, "Close": close, "Volume": volume}, index=index
    )


def live_score(frame):
    with patch.object(core, "fetch_tw_stock_df", return_value=(frame, "9999.TW")), \
         patch.object(core, "validate_price_history", return_value=dict(QUALITY_OK)), \
         patch.object(core.institutional, "fetch_institutional_snapshot",
                      return_value=NO_INSTITUTIONAL):
        return core.score_stock("9999", "測試", 2.0)


class LiveVersusBacktestParityTests(unittest.TestCase):
    def test_technical_score_is_identical_on_many_random_series(self):
        compared = 0
        for seed in range(120):
            frame = random_frame(seed, rows=(25, 40, 60, 90, 120)[seed % 5])
            live, backtest = live_score(frame), technical_score(frame)
            self.assertEqual(live is None, backtest is None, f"seed {seed}")
            if live is None:
                continue
            compared += 1
            self.assertEqual(live["score"], backtest["score"], f"seed {seed}: {live['reasons']}")
        self.assertGreater(compared, 100)  # the comparison must actually have run

    def test_surge_exactly_30_days_ago_counts_the_same_at_any_time_of_day(self):
        """Live passes a clock time, the backtest a midnight date; the window is date-based."""
        today = pd.Timestamp("2026-12-16")
        frame = random_frame(7, rows=60, end=today)
        frame["Volume"] = 1_000_000.0
        frame["Close"] = frame["Open"]
        boundary = today - pd.Timedelta(days=30)
        self.assertIn(boundary, frame.index)
        frame.loc[boundary, "Volume"] = 9_000_000.0
        frame.loc[boundary, "Close"] = frame.loc[boundary, "Open"] * 1.03
        results = [
            len(core.compute_technical_analysis(frame, vol_multiplier=2.0, as_of=stamp)["recent_large_buy"])
            for stamp in (today, today + pd.Timedelta(hours=11, minutes=17), today + pd.Timedelta(hours=23, minutes=59))
        ]
        self.assertEqual(len(set(results)), 1, results)
        self.assertEqual(results[0], 1)

    def test_backtest_recent_surge_window_is_anchored_to_the_signal_date(self):
        """A historical signal day must count surges before *it*, not before today."""
        signal_day = pd.Timestamp("2026-04-22")
        frame = random_frame(7, rows=60, end=signal_day)
        frame.iloc[-3, frame.columns.get_loc("Volume")] = 9_000_000
        frame.iloc[-3, frame.columns.get_loc("Close")] = frame.iloc[-3]["Open"] * 1.03
        frame.iloc[-3, frame.columns.get_loc("High")] = frame.iloc[-3]["Close"] * 1.01

        as_of_signal = core.compute_technical_analysis(frame, vol_multiplier=2.0, as_of=signal_day)
        as_of_today = core.compute_technical_analysis(frame, vol_multiplier=2.0)

        self.assertGreaterEqual(len(as_of_signal["recent_large_buy"]), 1)
        # Anchored to "now" (months later) the same surge would fall outside 30 days.
        self.assertEqual(len(as_of_today["recent_large_buy"]), 0)

        with_window, _ = core.technical_signal_score(as_of_signal)
        without_window, _ = core.technical_signal_score(as_of_today)
        self.assertGreater(with_window, without_window)
        # ...and the backtest helper uses the signal-date anchoring.
        self.assertEqual(technical_score(frame)["score"], with_window)

    def test_default_as_of_keeps_live_behaviour(self):
        frame = random_frame(3, rows=60)
        default = core.compute_technical_analysis(frame, vol_multiplier=2.0)
        explicit = core.compute_technical_analysis(
            frame, vol_multiplier=2.0, as_of=pd.Timestamp(core.datetime.now(core.TZ).date()))
        self.assertEqual(len(default["recent_large_buy"]), len(explicit["recent_large_buy"]))

    def test_timezone_aware_as_of_is_accepted(self):
        frame = random_frame(5, rows=40)
        aware = pd.Timestamp(frame.index[-1]).tz_localize("Asia/Taipei")
        result = core.compute_technical_analysis(frame, vol_multiplier=2.0, as_of=aware)
        self.assertIn("recent_large_buy", result)


class InstitutionalThresholdTests(unittest.TestCase):
    VOL = 1_000_000

    def test_boundaries(self):
        cases = [
            (50_000, 2),    # exactly +5% of average volume
            (49_999, 1),
            (1, 1),
            (0, 0),
            (-1, 0),
            (-50_000, 0),   # exactly -5% is not yet a sell signal
            (-50_001, -1),
        ]
        for net, expected in cases:
            self.assertEqual(core.institutional_signal_score(net, self.VOL)[0], expected, net)

    def test_zero_average_volume_never_divides_or_scores(self):
        score, reason = core.institutional_signal_score(1_000_000, 0)
        self.assertEqual(score, 0)
        self.assertIsNone(reason)

    def test_reason_is_only_given_when_a_signal_exists(self):
        self.assertIsNone(core.institutional_signal_score(0, self.VOL)[1])
        self.assertIn("買超", core.institutional_signal_score(200_000, self.VOL)[1])
        self.assertIn("賣超", core.institutional_signal_score(-200_000, self.VOL)[1])


if __name__ == "__main__":
    unittest.main()
