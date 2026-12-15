"""Tests for historical institutional trend parsing and completeness."""
import unittest
from datetime import date, datetime, timedelta
from unittest.mock import patch

import institutional_history as history


class HistoricalInstitutionalTests(unittest.TestCase):
    def test_twse_history_parser_checks_date_and_total(self):
        fields = [
            "證券代號", "外陸資買賣超股數(不含外資自營商)",
            "投信買賣超股數", "自營商買賣超股數", "三大法人買賣超股數",
        ]
        payload = {
            "stat": "OK",
            "date": "20261211",
            "fields": fields,
            "data": [["2330", "1,000", "200", "-100", "1,100"]],
        }
        parsed = history.parse_twse_history(payload, date(2026, 12, 11))
        self.assertEqual(parsed["2330"]["total"], 1100)
        with self.assertRaises(ValueError):
            history.parse_twse_history(payload, date(2026, 12, 10))

    def test_twse_history_rejects_inconsistent_total(self):
        fields = [
            "證券代號", "外陸資買賣超股數(不含外資自營商)",
            "投信買賣超股數", "自營商買賣超股數", "三大法人買賣超股數",
        ]
        payload = {
            "stat": "OK", "date": "20261211", "fields": fields,
            "data": [["2330", "100", "100", "100", "999"]],
        }
        self.assertEqual(history.parse_twse_history(payload, date(2026, 12, 11)), {})

    def test_tpex_history_uses_positions_and_accounting_identities(self):
        row = ["2330"] + ["0"] * 23
        row[4] = "1,000"
        row[13] = "200"
        row[16] = "50"
        row[19] = "150"
        row[22] = "200"
        row[23] = "1,400"
        payload = {
            "date": "20261211", "stat": "ok",
            "tables": [{"data": [row]}],
        }
        parsed = history.parse_tpex_history(payload, date(2026, 12, 11))
        self.assertEqual(parsed["2330"], {
            "foreign": 1000, "trust": 200, "dealer": 200, "total": 1400,
        })

    def test_tpex_history_rejects_accounting_mismatch(self):
        row = ["2330"] + ["0"] * 23
        row[4] = "100"
        row[13] = "0"
        row[16] = "10"
        row[19] = "20"
        row[22] = "25"
        row[23] = "125"
        payload = {"date": "20261211", "stat": "ok", "tables": [{"data": [row]}]}
        self.assertEqual(history.parse_tpex_history(payload, date(2026, 12, 11)), {})

    def test_streak_stops_at_zero_negative_or_missing(self):
        self.assertEqual(history._streak([5, 3, 1, 0, 8]), 3)
        self.assertEqual(history._streak([5, 3, -1, 8]), 2)
        self.assertEqual(history._streak([5, None, 8]), 1)

    def test_window_totals_require_full_coverage(self):
        base = date(2026, 12, 11)
        data = {}
        for offset in range(5):
            day = base - timedelta(days=offset)
            data[day] = {"2330": {
                "foreign": 10, "trust": 2, "dealer": 3, "total": 15,
            }}
        result = history.summarize_trend(data, "2330")
        self.assertEqual(result["total_5d_net"], 75)
        self.assertEqual(result["total_5d_coverage"], 5)
        self.assertIsNone(result["total_10d_net"])
        self.assertEqual(result["total_10d_coverage"], 5)

    def test_fetch_trend_uses_supplied_exchange_sessions_only(self):
        days = [date(2026, 12, 11) - timedelta(days=i) for i in (0, 1, 2, 3, 4)]
        calls = []

        def fake_fetch(market, day):
            calls.append(day)
            return {"ok": True, "records": {"2330": {
                "foreign": 10, "trust": 2, "dealer": 3, "total": 15,
            }}, "error": None}

        with patch.object(history, "_fetch_day", side_effect=fake_fetch):
            result = history.fetch_institutional_trend(
                "2330", "上市", days=5, end_date=days[0],
                session_dates=days,
            )

        # Thread-pool request order is not defined; the fetched set and the
        # newest-first reported order are.
        self.assertEqual(sorted(calls, reverse=True), days)
        self.assertEqual(result["session_dates"], [d.isoformat() for d in days])
        self.assertEqual(result["market_sessions"], 5)
        self.assertEqual(result["requested_sessions"], 5)
        self.assertEqual(result["total_5d_net"], 75)
        self.assertEqual(result["status"], "合格")

    def test_fetch_trend_skips_confirmed_typhoon_closure_and_refills_window(self):
        sessions = [
            date(2026, 10, 28), date(2026, 10, 27), date(2026, 10, 26),
            date(2026, 10, 23), date(2026, 10, 22), date(2026, 10, 21),
            date(2026, 10, 20), date(2026, 10, 19),
        ]
        calls = []

        def fake_fetch(market, day):
            calls.append(day)
            return {"ok": True, "records": {"2330": {
                "foreign": 10, "trust": 2, "dealer": 3, "total": 15,
            }}, "error": None}

        with patch.object(history, "_fetch_day", side_effect=fake_fetch):
            result = history.fetch_institutional_trend(
                "2330", "上市", days=5, end_date=date(2026, 10, 28),
                session_dates=sessions,
            )

        expected = [
            date(2026, 10, 28), date(2026, 10, 27), date(2026, 10, 22),
            date(2026, 10, 21), date(2026, 10, 20),
        ]
        # Days are fetched by a thread pool, so request order is not defined;
        # which sessions are fetched and the reported order are.
        self.assertEqual(sorted(calls, reverse=True), expected)
        self.assertEqual(result["session_dates"], [d.isoformat() for d in expected])
        self.assertNotIn(date(2026, 10, 23), calls)
        self.assertNotIn(date(2026, 10, 26), calls)
        self.assertEqual(result["market_sessions"], 5)
        self.assertEqual(result["status"], "合格")

    def test_live_trend_defers_only_current_day_no_report(self):
        current_day = date(2026, 12, 14)
        calls = []

        class FrozenDateTime:
            @staticmethod
            def now(tz=None):
                return datetime(2026, 12, 14, 0, 11, tzinfo=tz)

        def fake_fetch(market, day):
            calls.append(day)
            if day == current_day:
                return {
                    "ok": False,
                    "records": {},
                    "error": "TWSE T86 stat 非 OK：很抱歉，沒有符合條件的資料!",
                }
            return {"ok": True, "records": {"2330": {
                "foreign": 10, "trust": 2, "dealer": 3, "total": 15,
            }}, "error": None}

        with patch.object(history, "datetime", FrozenDateTime):
            with patch.object(history, "_fetch_day", side_effect=fake_fetch):
                result = history.fetch_institutional_trend("2330", "上市", days=20)

        self.assertEqual(result["status"], "合格")
        self.assertEqual(result["market_sessions"], 20)
        self.assertNotIn(current_day, result["session_dates"])
        self.assertEqual(result["latest_date"], "2026-12-11")
        self.assertIn("當日法人報表尚未發布", result["warnings"][-1])
        self.assertEqual(calls[0], current_day)
        self.assertNotIn(current_day, result["session_dates"])

    def test_fetch_day_retries_transient_timeout_then_succeeds(self):
        day = date(2026, 12, 11)
        history.clear_history_cache()

        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "stat": "OK",
                    "date": "20261211",
                    "fields": [
                        "證券代號", "外陸資買賣超股數(不含外資自營商)",
                        "投信買賣超股數", "自營商買賣超股數",
                        "三大法人買賣超股數",
                    ],
                    "data": [["2330", "100", "20", "30", "150"]],
                }

        with patch.object(history.requests, "get",
                          side_effect=[history.requests.Timeout("timeout"),
                                       history.requests.Timeout("timeout"),
                                       FakeResponse()]) as mocked:
            with patch.object(history.time, "sleep"):
                result = history._fetch_day("上市", day)

        self.assertTrue(result["ok"])
        self.assertEqual(result["records"]["2330"]["total"], 150)
        self.assertEqual(mocked.call_count, 3)
        self.assertEqual(mocked.call_args.kwargs["timeout"], (8, 25))
        history.clear_history_cache()

    def test_fetch_day_retries_invalid_json_body_then_succeeds(self):
        day = date(2026, 12, 9)
        history.clear_history_cache()

        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "stat": "OK",
                    "date": "20261209",
                    "fields": [
                        "證券代號", "外陸資買賣超股數(不含外資自營商)",
                        "投信買賣超股數", "自營商買賣超股數",
                        "三大法人買賣超股數",
                    ],
                    "data": [["2330", "100", "20", "30", "150"]],
                }

        invalid_json = history.requests.exceptions.JSONDecodeError(
            "Expecting value", "", 0
        )
        with patch.object(
            history.requests, "get",
            side_effect=[invalid_json, FakeResponse()],
        ) as mocked:
            with patch.object(history.time, "sleep"):
                result = history._fetch_day("上市", day)

        self.assertTrue(result["ok"])
        self.assertEqual(result["records"]["2330"]["total"], 150)
        self.assertEqual(mocked.call_count, 2)
        history.clear_history_cache()

    def test_twse_history_reports_non_ok_status_clearly(self):
        payload = {"stat": "查無資料", "total": 0}
        with self.assertRaisesRegex(ValueError, "stat 非 OK"):
            history.parse_twse_history(payload, date(2026, 12, 11))

    def test_summary_requires_complete_per_stock_coverage(self):
        newest = date(2026, 12, 11)
        data = {}
        for offset in range(20):
            day = newest - timedelta(days=offset)
            data[day] = {} if offset == 7 else {"2330": {
                "foreign": 10, "trust": 2, "dealer": 3, "total": 15,
            }}
        result = history.summarize_trend(data, "2330")
        self.assertEqual(result["status"], "資料不足")
        self.assertEqual(result["total_20d_coverage"], 19)
        self.assertIsNone(result["total_20d_net"])
        self.assertIn("19/20", result["warnings"][0])

    def test_fetch_day_falls_back_to_all_when_twse_status_is_not_ok(self):
        day = date(2026, 12, 11)
        history.clear_history_cache()

        class FakeResponse:
            def __init__(self, payload):
                self.payload = payload

            def raise_for_status(self):
                return None

            def json(self):
                return self.payload

        valid = {
            "stat": "OK",
            "date": "20261211",
            "fields": [
                "證券代號", "外陸資買賣超股數(不含外資自營商)",
                "投信買賣超股數", "自營商買賣超股數",
                "三大法人買賣超股數",
            ],
            "data": [["2330", "100", "20", "30", "150"]],
        }
        with patch.object(
            history.requests, "get",
            side_effect=[FakeResponse({"stat": "查無資料", "total": 0}), FakeResponse(valid)],
        ) as mocked:
            result = history._fetch_day("上市", day)

        self.assertTrue(result["ok"])
        self.assertEqual(result["records"]["2330"]["total"], 150)
        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(mocked.call_args_list[0].kwargs["params"]["selectType"], "ALLBUT0999")
        self.assertEqual(mocked.call_args_list[1].kwargs["params"]["selectType"], "ALL")
        history.clear_history_cache()

    def test_fetch_day_does_not_retry_invalid_payload(self):
        day = date(2026, 12, 10)
        history.clear_history_cache()

        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {"stat": "OK", "date": "20261209", "fields": [], "data": []}

        with patch.object(history.requests, "get", return_value=FakeResponse()) as mocked:
            result = history._fetch_day("上市", day)

        self.assertFalse(result["ok"])
        self.assertIn("日期", result["error"])
        self.assertEqual(mocked.call_count, 1)
        history.clear_history_cache()

    def test_missing_stock_day_is_not_zero_and_breaks_streak(self):
        newest = date(2026, 12, 11)
        previous = newest - timedelta(days=1)
        data = {
            newest: {},
            previous: {"2330": {"foreign": 100, "trust": 0, "dealer": 0, "total": 100}},
        }
        result = history.summarize_trend(data, "2330")
        self.assertEqual(result["foreign_streak"], 0)
        self.assertEqual(result["status"], "資料不足")
        self.assertEqual(result["foreign_5d_coverage"], 1)
        self.assertIsNone(result["foreign_5d_net"])


if __name__ == "__main__":
    unittest.main()
