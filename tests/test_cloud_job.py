"""The GitHub Actions daily job: restore state from the cloud, run, write state back, fail loudly."""
import json
import os
import shutil
import tempfile
import unittest
from datetime import datetime
from unittest.mock import patch

import pandas as pd

import cloud_job
import core
import market_calendar
import remote_store
from tests.test_remote_state import FakeGitHub

TUESDAY = datetime(2026, 12, 15, 16, 30)     # inside the 13:40-18:00 closing window
LATE = datetime(2026, 12, 15, 19, 5)         # cron delayed past the window
SATURDAY = datetime(2026, 12, 19, 16, 30)
TODAY = "2026-12-15"


def frozen(moment):
    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return moment.replace(tzinfo=tz)
    return Frozen


def scan(date=TODAY, errors=0, rows=3, requested=10):
    data = [{"code": c, "name": f"股票{c}", "market": m, "close": 100.0 + i, "chg": 1.5, "score": 5,
             "reasons": "多頭排列", "breakout": 105.0, "stop": 95.0, "date": date, "vol_ratio": 2.0,
             "institutional_status": "合格", "avg_volume": 5_000_000, "data_warnings": ""}
            for i, (c, m) in enumerate([("2330", "上市"), ("2317", "上市"), ("6488", "上櫃")][:rows])]
    df = pd.DataFrame(data)
    df.attrs["scan_stats"] = {"requested": requested, "qualified": len(data), "excluded": 0,
                              "errors": errors, "quality_warnings": 0}
    return df


class CloudJobCase(unittest.TestCase):
    SECRETS = {"STATE_GITHUB_TOKEN": "ghs_TESTTOKEN", "STATE_GITHUB_REPO": "owner/repo",
               "LINE_CHANNEL_ACCESS_TOKEN": "line-token", "LINE_USER_ID": "Uabc"}

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.fake = FakeGitHub()
        self.secrets = dict(self.SECRETS)
        self.sent = []
        self.frame = scan()
        self.moment = TUESDAY
        self.transport = None
        core._REMOTE.update(state="unknown", error="", last_attempt=0.0, last_payload=None, config_error=False)

    def seed(self, config=None, runtime=None):
        files = {}
        if config is not None:
            files["config.json"] = json.dumps(config, ensure_ascii=False)
        if runtime is not None:
            files["runtime.json"] = json.dumps(runtime, ensure_ascii=False)
        self.fake.branches["app-data"] = files

    def cloud(self, name):
        text = self.fake.branches.get("app-data", {}).get(f"{name}.json")
        return json.loads(text) if text else None

    def run_job(self, force=False, dry_run=False, push_result=("LINE ✅",)):
        def send(text, cfg):
            if not (cfg.get("tg_token") or cfg.get("line_token") or cfg.get("discord")):
                return ["⚠️ 尚未設定任何推播管道"]     # same as the real push_message
            self.sent.append(text)
            return list(push_result)

        moment = frozen(self.moment)
        patches = [
            patch.object(core, "DATA_DIR", self.tmp),
            patch.object(remote_store, "_request", self.transport or self.fake),
            patch.object(remote_store.time, "sleep", lambda s: None),
            patch.object(core, "get_secret", side_effect=lambda n, d="": self.secrets.get(n, d)),
            patch.object(core, "REMOTE_RETRY_SECONDS", 0),
            patch.object(core, "datetime", moment),
            patch.object(cloud_job, "datetime", moment),
            patch.object(core, "get_candidate_pool", return_value=[("2330", "x")]),
            patch.object(core, "scan_pool", side_effect=lambda *a, **k: self.frame),
            patch.object(core, "push_message", side_effect=send),
        ]
        for p in patches:
            p.start()
        try:
            return cloud_job.run(force=force, dry_run=dry_run)
        finally:
            for p in reversed(patches):
                p.stop()


class HappyPathTests(CloudJobCase):
    def test_daily_run_pushes_and_writes_state_back(self):
        self.seed(config={"watchlist": [{"code": "2330", "name": "台積電"}],
                          "settings": {"min_score": 4, "top_n": 20}})
        self.assertEqual(self.run_job(), 0)
        self.assertEqual(len(self.sent), 1)
        self.assertIn("2330", self.sent[0])
        runtime = self.cloud("runtime")
        self.assertEqual(runtime["closing_done"], TODAY)
        self.assertEqual(runtime["last_run"]["status"], "ok")
        self.assertEqual(set(runtime["pushed"]), {"date", "codes"})

    def test_settings_from_the_cloud_are_applied(self):
        self.seed(config={"watchlist": [], "settings": {"market": "上櫃", "min_score": 4}})
        self.assertEqual(self.run_job(), 0)
        self.assertIn("6488", self.sent[0])
        self.assertNotIn("2330", self.sent[0])
        self.assertIn("篩選（上櫃）", self.cloud("runtime")["last_run"]["summary"])

    def test_favourites_from_the_cloud_are_starred(self):
        self.seed(config={"watchlist": [{"code": "2317", "name": "鴻海"}], "settings": {}})
        self.run_job()
        self.assertIn("⭐鴻海" if "⭐鴻海" in self.sent[0] else "⭐股票2317", self.sent[0])

    def test_second_run_on_the_same_day_does_not_push_again(self):
        self.seed(config={"watchlist": [], "settings": {}})
        self.assertEqual(self.run_job(), 0)
        self.sent.clear()
        shutil.rmtree(self.tmp); os.makedirs(self.tmp)       # a fresh runner: only the cloud remembers
        self.assertEqual(self.run_job(), 0)
        self.assertEqual(self.sent, [])

    def test_missing_cloud_config_uses_defaults_and_says_so(self):
        self.seed()
        self.assertEqual(self.run_job(), 0)
        self.assertEqual(self.cloud("runtime")["last_run"]["status"], "ok")

    def test_weekend_is_not_a_failure(self):
        self.moment = SATURDAY
        self.seed(config={"watchlist": [], "settings": {}})
        self.assertEqual(self.run_job(), 0)
        self.assertEqual(self.sent, [])

    def test_market_holiday_is_not_a_failure(self):
        self.frame = scan(date="2026-12-14")                  # no row for today
        self.seed(config={"watchlist": [], "settings": {}})
        with patch.object(market_calendar, "is_market_closed", return_value=True):
            self.assertEqual(self.run_job(), 0)
        self.assertEqual(self.sent, [])


class LoudFailureTests(CloudJobCase):
    def test_no_today_data_on_a_normal_day_fails(self):
        self.frame = scan(date="2026-12-14")
        self.seed(config={"watchlist": [], "settings": {}})
        self.assertEqual(self.run_job(), 1)
        self.assertEqual(self.cloud("runtime")["last_run"]["status"], "no_today_data")

    def test_empty_scan_fails(self):
        self.frame = pd.DataFrame()
        self.frame.attrs["scan_stats"] = {"requested": 10, "qualified": 0, "excluded": 0, "errors": 10,
                                          "quality_warnings": 0}
        self.seed(config={"watchlist": [], "settings": {}})
        self.assertEqual(self.run_job(), 1)
        self.assertEqual(self.cloud("runtime")["last_run"]["status"], "scan_failed")

    def test_half_the_stocks_failing_is_reported_as_degraded(self):
        self.frame = scan(errors=5, requested=10)
        self.seed(config={"watchlist": [], "settings": {}})
        self.assertEqual(self.run_job(), 1)
        self.assertEqual(self.cloud("runtime")["last_run"]["status"], "scan_degraded")

    def test_push_failure_fails_and_is_not_marked_pushed(self):
        self.seed(config={"watchlist": [], "settings": {}})
        self.assertEqual(self.run_job(push_result=("LINE ❌ 失敗",)), 1)
        runtime = self.cloud("runtime")
        self.assertEqual(runtime["last_run"]["status"], "push_failed")
        self.assertEqual(runtime["pushed"].get("codes", []), [])

    def test_no_channel_configured_fails(self):
        for k in ("LINE_CHANNEL_ACCESS_TOKEN", "LINE_USER_ID"):
            self.secrets.pop(k)
        self.seed(config={"watchlist": [], "settings": {}})
        self.assertEqual(self.run_job(), 1)
        self.assertEqual(self.cloud("runtime")["last_run"]["status"], "no_channel")

    def test_cron_delayed_past_the_window_fails_instead_of_silently_doing_nothing(self):
        self.moment = LATE
        self.seed(config={"watchlist": [], "settings": {}})
        self.assertEqual(self.run_job(), 1)
        self.assertEqual(self.sent, [])

    def test_unreadable_cloud_state_stops_before_scanning_or_pushing(self):
        self.seed(config={"watchlist": [], "settings": {}})
        self.fake.fail_next = [500] * 3
        self.assertEqual(self.run_job(), 1)
        self.assertEqual(self.sent, [])
        self.assertIsNone(self.cloud("runtime"))

    def test_corrupt_cloud_file_stops_the_job(self):
        self.fake.branches["app-data"] = {"config.json": "{{ not json"}
        self.assertEqual(self.run_job(), 1)
        self.assertEqual(self.sent, [])

    def test_missing_cloud_secrets_fail(self):
        self.secrets.pop("STATE_GITHUB_TOKEN")
        self.assertEqual(self.run_job(), 1)
        self.assertEqual(self.sent, [])

    def test_malformed_token_fails_without_a_request(self):
        self.secrets["STATE_GITHUB_TOKEN"] = "bad\ntoken"
        self.assertEqual(self.run_job(), 1)
        self.assertEqual(self.fake.calls, [])

    def test_runtime_write_failure_fails_the_job(self):
        self.seed(config={"watchlist": [], "settings": {}})

        def flaky(method, url, token, **kw):
            if method == "PUT" and url.endswith("contents/runtime.json"):
                raise remote_store.requests.ConnectionError("down")
            return self.fake(method, url, token, **kw)

        self.transport = flaky
        self.assertEqual(self.run_job(), 1)
        self.assertEqual(len(self.sent), 1, "the message itself was delivered; only the bookkeeping failed")

    def test_token_never_appears_in_output(self):
        import io
        from contextlib import redirect_stdout
        self.secrets["STATE_GITHUB_TOKEN"] = "ghs_TESTTOKEN"
        self.fake.fail_next = [500] * 3
        out = io.StringIO()
        with redirect_stdout(out):
            self.run_job()
        self.assertNotIn("ghs_TESTTOKEN", out.getvalue())


class DryRunTests(CloudJobCase):
    def test_dry_run_sends_nothing_and_writes_nothing_back(self):
        self.seed(config={"watchlist": [], "settings": {}})
        self.assertEqual(self.run_job(force=True, dry_run=True), 0)
        self.assertEqual(self.sent, [])
        self.assertIsNone(self.cloud("runtime"))

    def test_dry_run_still_fails_when_the_scan_is_bad(self):
        self.frame = pd.DataFrame()
        self.seed(config={"watchlist": [], "settings": {}})
        self.assertEqual(self.run_job(force=True, dry_run=True), 1)

    def test_force_ignores_the_time_window(self):
        self.moment = LATE
        self.seed(config={"watchlist": [], "settings": {}})
        self.assertEqual(self.run_job(force=True), 0)
        self.assertEqual(len(self.sent), 1)


if __name__ == "__main__":
    unittest.main()
