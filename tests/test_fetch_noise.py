"""OTC stocks always 404 on the .TW probe; that must not flood logs, but real failures must stay visible."""
import logging
import unittest
from unittest.mock import patch

import pandas as pd

import core


class FakeTicker:
    levels_seen = {}

    def __init__(self, symbol):
        self.symbol = symbol

    def history(self, start, end):
        FakeTicker.levels_seen[self.symbol] = logging.getLogger("yfinance").level
        if self.symbol.endswith(".TW"):
            return pd.DataFrame()
        return pd.DataFrame({"Open": [1.0], "High": [1.0], "Low": [1.0], "Close": [1.0], "Volume": [1.0]},
                            index=pd.to_datetime(["2026-12-14"]))


class FetchNoiseTests(unittest.TestCase):
    def test_probe_is_quiet_but_final_attempt_and_level_are_untouched(self):
        yf_logger = logging.getLogger("yfinance")
        yf_logger.setLevel(logging.WARNING)
        FakeTicker.levels_seen = {}
        with patch.object(core.yf, "Ticker", FakeTicker):
            df, symbol = core.fetch_tw_stock_df("6488", "2026-12-01")
        self.assertEqual(symbol, "6488.TWO")
        self.assertFalse(df.empty)
        self.assertEqual(FakeTicker.levels_seen["6488.TW"], logging.CRITICAL)
        self.assertEqual(FakeTicker.levels_seen["6488.TWO"], logging.WARNING)
        self.assertEqual(yf_logger.level, logging.WARNING, "logger level must be restored")

    def test_explicit_suffix_is_never_silenced(self):
        FakeTicker.levels_seen = {}
        logging.getLogger("yfinance").setLevel(logging.WARNING)
        with patch.object(core.yf, "Ticker", FakeTicker):
            core.fetch_tw_stock_df("2330.TW", "2026-12-01")
        self.assertEqual(FakeTicker.levels_seen["2330.TW"], logging.WARNING)


if __name__ == "__main__":
    unittest.main()
