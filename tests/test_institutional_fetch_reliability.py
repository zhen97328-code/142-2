"""Reliability tests for historical institutional fetching.

Covers TPEx retry policy, the verified on-disk day cache and the repair pass
used by historical backtests. No test touches the network.
"""
import json
import os
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import institutional_history as history

DAY = date(2026, 12, 11)


def _tpex_payload(day=DAY, code="6488"):
    row = [code] + ["0"] * 23
    row[4] = "1,000"
    row[13] = "200"
    row[16] = "50"
    row[19] = "150"
    row[22] = "200"
    row[23] = "1,400"
    return {"date": day.strftime("%Y%m%d"), "stat": "ok", "tables": [{"data": [row]}]}


class FakeResponse:
    def __init__(self, payload=None, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.headers = {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise history.requests.HTTPError(f"{self.status_code} Server Error", response=self)

    def json(self):
        return self._payload


class TpexRetryPolicyTests(unittest.TestCase):
    def setUp(self):
        history.clear_history_cache()
        self.env = patch.dict(os.environ, {history.CACHE_DIR_ENV: ""})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        history.clear_history_cache()

    def test_tpex_retries_cloudflare_525_and_timeouts_then_succeeds(self):
        responses = [
            history.requests.Timeout("read timed out"),
            FakeResponse(status_code=525),
            history.requests.ConnectionError("handshake reset"),
            FakeResponse(_tpex_payload()),
        ]
        with patch.object(history.requests, "get", side_effect=responses) as mocked:
            with patch.object(history.time, "sleep"):
                result = history._fetch_day("上櫃", DAY)

        self.assertTrue(result["ok"])
        self.assertEqual(result["records"]["6488"]["total"], 1400)
        self.assertEqual(result["attempts"], 4)
        self.assertEqual(mocked.call_count, 4)
        self.assertEqual(mocked.call_args.kwargs["timeout"], (15, 30))

    def test_tpex_gives_up_after_policy_attempts_and_marks_retryable(self):
        attempts = history._REQUEST_POLICY["上櫃"]["attempts"]
        with patch.object(history.requests, "get",
                          side_effect=[history.requests.Timeout("t")] * attempts) as mocked:
            with patch.object(history.time, "sleep"):
                result = history._fetch_day("上櫃", DAY)

        self.assertFalse(result["ok"])
        self.assertTrue(result["retryable"])
        self.assertEqual(result["records"], {})
        self.assertEqual(mocked.call_count, attempts)

    def test_http_404_is_not_retried_and_not_retryable(self):
        with patch.object(history.requests, "get",
                          return_value=FakeResponse(status_code=404)) as mocked:
            with patch.object(history.time, "sleep"):
                result = history._fetch_day("上櫃", DAY)

        self.assertFalse(result["ok"])
        self.assertFalse(result["retryable"])
        self.assertEqual(mocked.call_count, 1)

    def test_backoff_is_capped(self):
        policy = history._REQUEST_POLICY["上櫃"]
        for attempt in range(10):
            delay = history._retry_delay(policy, attempt, Exception())
            self.assertLessEqual(delay, policy["max_backoff"] * 1.25)
            self.assertGreater(delay, 0)


class DiskCacheTests(unittest.TestCase):
    def setUp(self):
        history.clear_history_cache()
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {history.CACHE_DIR_ENV: self.tmp.name})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()
        history.clear_history_cache()

    def _cache_file(self, market="上櫃", day=DAY):
        return history._disk_cache_path(Path(self.tmp.name), market, day)

    def test_verified_past_day_is_cached_with_source_and_reused_without_network(self):
        with patch.object(history.requests, "get",
                          return_value=FakeResponse(_tpex_payload())) as mocked:
            with patch.object(history.time, "sleep"):
                first = history._fetch_day("上櫃", DAY)
        self.assertTrue(first["ok"])
        self.assertEqual(mocked.call_count, 1)

        entry = json.loads(self._cache_file().read_text(encoding="utf-8"))
        self.assertEqual(entry["market"], "上櫃")
        self.assertEqual(entry["date"], DAY.isoformat())
        self.assertEqual(entry["source_url"], history.TPEX_URL)
        self.assertEqual(entry["record_count"], 1)
        self.assertIn("fetched_at", entry)

        history.clear_history_cache()  # drop the in-memory copy only
        with patch.object(history.requests, "get") as mocked:
            second = history._fetch_day("上櫃", DAY)
        mocked.assert_not_called()
        self.assertTrue(second["ok"])
        self.assertEqual(second["source"], "disk_cache")
        self.assertEqual(second["records"], first["records"])

    def test_tampered_cache_entry_is_rejected_and_refetched(self):
        path = self._cache_file()
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({
            "version": history._DISK_CACHE_VERSION, "market": "上櫃",
            "date": DAY.isoformat(), "record_count": 1,
            # foreign + trust + dealer != total: must never be trusted.
            "records": {"6488": {"foreign": 1, "trust": 1, "dealer": 1, "total": 999}},
        }), encoding="utf-8")

        with patch.object(history.requests, "get",
                          return_value=FakeResponse(_tpex_payload())) as mocked:
            with patch.object(history.time, "sleep"):
                result = history._fetch_day("上櫃", DAY)

        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(result["source"], "network")
        self.assertEqual(result["records"]["6488"]["total"], 1400)
        rewritten = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(rewritten["records"]["6488"]["total"], 1400)

    def test_cache_entry_for_another_date_is_rejected(self):
        path = self._cache_file()
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({
            "version": history._DISK_CACHE_VERSION, "market": "上櫃",
            "date": (DAY - timedelta(days=1)).isoformat(), "record_count": 1,
            "records": {"6488": {"foreign": 1, "trust": 1, "dealer": 1, "total": 3}},
        }), encoding="utf-8")
        self.assertIsNone(history._load_disk_day("上櫃", DAY))

    def test_failures_and_current_day_are_never_written_to_disk(self):
        with patch.object(history.requests, "get",
                          side_effect=[history.requests.Timeout("t")] * 5):
            with patch.object(history.time, "sleep"):
                history._fetch_day("上櫃", DAY)
        self.assertFalse(self._cache_file().exists())

        today = history.datetime.now(history.TZ).date()
        history._store_disk_day("上櫃", today, {"6488": {
            "foreign": 1, "trust": 1, "dealer": 1, "total": 3}}, history.TPEX_URL, {})
        self.assertFalse(self._cache_file(day=today).exists())


class RepairPassTests(unittest.TestCase):
    DAYS = [DAY - timedelta(days=i) for i in (0, 1, 2, 3, 4)]
    GOOD = {"ok": True, "records": {"6488": {
        "foreign": 10, "trust": 2, "dealer": 3, "total": 15}}, "error": None}

    def setUp(self):
        history.clear_history_cache()

    def test_transient_failure_is_repaired_instead_of_dropping_the_stock(self):
        flaky_day = self.DAYS[2]
        calls = []

        def fake_fetch(market, day):
            calls.append(day)
            if day == flaky_day and calls.count(day) == 1:
                return {"ok": False, "records": {}, "error": "HTTP 525", "retryable": True}
            return self.GOOD

        with patch.object(history, "_fetch_day", side_effect=fake_fetch):
            with patch.object(history.time, "sleep") as slept:
                result = history.fetch_institutional_trend(
                    "6488", "上櫃", days=5, end_date=self.DAYS[0], session_dates=self.DAYS,
                )

        self.assertEqual(result["status"], "合格")
        self.assertEqual(result["market_sessions"], 5)
        self.assertEqual(calls.count(flaky_day), 2)
        slept.assert_called_once()

    def test_persistent_failure_stays_insufficient_and_is_reported(self):
        flaky_day = self.DAYS[2]

        def fake_fetch(market, day):
            if day == flaky_day:
                return {"ok": False, "records": {}, "error": "Read timed out", "retryable": True}
            return self.GOOD

        with patch.object(history, "_fetch_day", side_effect=fake_fetch) as mocked:
            with patch.object(history.time, "sleep"):
                result = history.fetch_institutional_trend(
                    "6488", "上櫃", days=5, end_date=self.DAYS[0], session_dates=self.DAYS,
                    repair_passes=2,
                )

        self.assertEqual(result["status"], "資料不足")
        self.assertIn(f"{flaky_day.isoformat()}：Read timed out", result["warnings"])
        # 5 initial fetches + 2 repair attempts on the one failing day.
        self.assertEqual(mocked.call_count, 7)
        self.assertNotIn(flaky_day.isoformat(), result["session_dates"])

    def test_non_retryable_failure_is_not_repaired(self):
        bad_day = self.DAYS[1]

        def fake_fetch(market, day):
            if day == bad_day:
                return {"ok": False, "records": {}, "error": "TPEx 歷史資料狀態不正確",
                        "retryable": False}
            return self.GOOD

        with patch.object(history, "_fetch_day", side_effect=fake_fetch) as mocked:
            with patch.object(history.time, "sleep") as slept:
                result = history.fetch_institutional_trend(
                    "6488", "上櫃", days=5, end_date=self.DAYS[0], session_dates=self.DAYS,
                )

        self.assertEqual(result["status"], "資料不足")
        self.assertEqual(mocked.call_count, 5)
        slept.assert_not_called()


if __name__ == "__main__":
    unittest.main()
