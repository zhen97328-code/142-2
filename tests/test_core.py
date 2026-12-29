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



class ScanDiagnosticsTests(unittest.TestCase):
    def test_turnover_amount_parser_handles_commas_and_invalid_values(self):
        self.assertEqual(core._parse_turnover_amount("1,234,567"), 1234567.0)
        self.assertEqual(core._parse_turnover_amount("--"), 0.0)
        self.assertEqual(core._parse_turnover_amount("not-a-number"), 0.0)

    def test_scan_pool_reports_qualified_excluded_and_error_counts(self):
        from unittest.mock import patch

        def fake_score(code, name, multiplier):
            if code == "1111":
                return {"code": code, "name": name, "score": 3, "vol_ratio": 1.2}
            if code == "2222":
                return None
            raise RuntimeError("synthetic test failure")

        candidates = [("1111", "A"), ("2222", "B"), ("3333", "C")]
        with patch.object(core, "score_stock", side_effect=fake_score):
            result = core.scan_pool(candidates, multiplier=2.0, workers=1)

        self.assertEqual(len(result), 1)
        self.assertEqual(
            result.attrs["scan_stats"],
            {"requested": 3, "qualified": 1, "excluded": 1, "errors": 1, "quality_warnings": 0},
        )


    def test_scan_pool_reports_progress_up_to_the_total(self):
        from unittest.mock import patch

        seen = []
        with patch.object(core, "score_stock", return_value=None):
            core.scan_pool([("1", "a"), ("2", "b"), ("3", "c")], 2.0, progress=lambda d, t: seen.append((d, t)))
        self.assertEqual(seen, [(1, 3), (2, 3), (3, 3)])


class PriceHistoryQualityTests(unittest.TestCase):
    def test_valid_history_returns_quality_metadata(self):
        data = sample_prices()
        result = core.validate_price_history(data, as_of=data.index[-1])
        self.assertEqual(result["status"], "合格")
        self.assertEqual(result["age_days"], 0)
        self.assertEqual(result["age_trading_days"], 0)
        self.assertEqual(result["valid_rows"], 30)

    def test_weekend_does_not_count_as_trading_day_delay(self):
        from unittest.mock import patch
        data = sample_prices()
        data.index = data.index[:-1].append(pd.DatetimeIndex([pd.Timestamp("2026-03-06")]))
        with patch.object(core, "_fetch_twse_holidays", return_value=set()):
            result = core.validate_price_history(data, as_of="2026-03-08")
        self.assertEqual(result["age_days"], 2)
        self.assertEqual(result["age_trading_days"], 0)
        self.assertEqual(result["calendar_status"], "證交所行事曆")

    def test_exchange_holiday_is_excluded_from_trading_day_age(self):
        from unittest.mock import patch
        data = sample_prices()
        data.index = data.index[:-1].append(pd.DatetimeIndex([pd.Timestamp("2026-03-06")]))
        holiday = pd.Timestamp("2026-03-09").date()
        with patch.object(core, "_fetch_twse_holidays", return_value={holiday}):
            result = core.validate_price_history(data, as_of="2026-03-09")
        self.assertEqual(result["age_trading_days"], 0)

    def test_stale_history_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "資料已過期"):
            core.validate_price_history(sample_prices(), as_of="2026-03-01")

    def test_invalid_ohlc_relationship_is_rejected(self):
        data = sample_prices()
        data.iloc[-1, data.columns.get_loc("High")] = 1
        with self.assertRaisesRegex(ValueError, "OHLC"):
            core.validate_price_history(data, as_of="2026-02-20")

    def test_duplicate_dates_are_rejected(self):
        data = sample_prices()
        data.index = pd.DatetimeIndex(list(data.index[:-1]) + [data.index[-2]])
        with self.assertRaisesRegex(ValueError, "日期重複"):
            core.validate_price_history(data, as_of="2026-02-20")


class MarketDataValidationTests(unittest.TestCase):
    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self.payload

    def test_market_turnover_parser_uses_official_market_fields(self):
        twse = [{"Code": "2330", "Name": "台積電", "TradeValue": "1,234,000"}]
        tpex = [{
            "SecuritiesCompanyCode": "6488",
            "CompanyName": "環球晶",
            "TransactionAmount": "987,000",
        }]

        self.assertEqual(
            core._parse_market_turnover_rows(twse, "TWSE"),
            [("2330", "台積電", 1234000.0)],
        )
        self.assertEqual(
            core._parse_market_turnover_rows(tpex, "TPEx"),
            [("6488", "環球晶", 987000.0)],
        )

    def test_top_turnover_refuses_partial_market_results_on_schema_mismatch(self):
        twse = self.FakeResponse([
            {"Code": "2330", "Name": "台積電", "TradeValue": "1,234,000"}
        ])
        # 非空資料，但 TPEx 欄位不符合官方 schema，必須拒絕只回傳上市排行。
        tpex = self.FakeResponse([
            {"Code": "6488", "Name": "環球晶", "TradeValue": "987,000"}
        ])

        from unittest.mock import patch
        with patch.object(core.requests, "get", side_effect=[twse, tpex]):
            self.assertEqual(core.get_top_turnover(10), [])

    def test_top_turnover_combines_and_sorts_both_markets(self):
        twse = self.FakeResponse([
            {"Code": "2330", "Name": "台積電", "TradeValue": "1,234,000"},
            {"Code": "2317", "Name": "鴻海", "TradeValue": "800,000"},
            {"Code": "0050", "Name": "元大台灣50", "TradeValue": "9,999,000"},
        ])
        tpex = self.FakeResponse([
            {"SecuritiesCompanyCode": "6488", "CompanyName": "環球晶",
             "TransactionAmount": "987,000"}
        ])

        from unittest.mock import patch
        with patch.object(core.requests, "get", side_effect=[twse, tpex]):
            result = core.get_top_turnover(10)

        self.assertEqual(result, [
            ("2330", "台積電"),
            ("6488", "環球晶"),
            ("2317", "鴻海"),
        ])


if __name__ == "__main__":
    unittest.main()
