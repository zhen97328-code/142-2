"""Regression tests for core market-data validation and signal semantics."""
import unittest

import pandas as pd

import core


def sample_prices(rows=30):
    index = pd.bdate_range("2026-01-01", periods=rows)
    close = [100.0 + i * 0.2 for i in range(rows)]
    data = pd.DataFrame(
        {
            "Open": [value - 0.3 for value in close],
            "High": [value + 0.8 for value in close],
            "Low": [value - 0.8 for value in close],
            "Close": close,
            "Volume": [1_000_000] * rows,
        },
        index=index,
    )
    return data


class TechnicalAnalysisValidationTests(unittest.TestCase):
    def test_valid_history_returns_20_day_average_and_volume_signal(self):
        data = sample_prices()
        data.iloc[-1, data.columns.get_loc("Volume")] = 3_000_000

        result = core.compute_technical_analysis(data, vol_multiplier=2.0)

        self.assertEqual(len(result["df"]), 30)
        self.assertGreater(result["latest_vol_ma20"], 0)
        self.assertTrue(result["is_volume_surge_up"])
        self.assertIn("recent_volume_surge", result)
        self.assertIn("Volume_Surge_Up", result["df"].columns)

    def test_insufficient_history_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "至少需要 20 筆"):
            core.compute_technical_analysis(sample_prices(19))

    def test_missing_required_column_is_rejected(self):
        data = sample_prices().drop(columns=["Volume"])
        with self.assertRaisesRegex(ValueError, "缺少必要欄位"):
            core.compute_technical_analysis(data)

    def test_negative_market_values_are_rejected(self):
        data = sample_prices()
        data.iloc[-1, data.columns.get_loc("Volume")] = -1
        with self.assertRaisesRegex(ValueError, "負值"):
            core.compute_technical_analysis(data)

    def test_legacy_signal_keys_remain_available_for_ui_compatibility(self):
        result = core.compute_technical_analysis(sample_prices())
        self.assertIn("is_today_large_buy", result)
        self.assertIn("recent_large_buy", result)
        self.assertFalse(any("主力資金積極進駐" in message for message in result["advice"]))


if __name__ == "__main__":
    unittest.main()
