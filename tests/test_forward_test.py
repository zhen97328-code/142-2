"""Forward testing: record picks after the close, never rewrite them, evaluate against real later prices."""
import json
import os
import shutil
import tempfile
import unittest
from datetime import datetime
from unittest.mock import patch

import numpy as np
import pandas as pd

import core
import forward_test as ft
import remote_store
from tests.test_remote_state import FakeGitHub

AFTER_CLOSE = datetime(2026, 12, 15, 16, 0)      # Tuesday
INTRADAY = datetime(2026, 12, 15, 11, 0)
SATURDAY = datetime(2026, 12, 19, 10, 0)


def scan_df(date="2026-12-15", rows=None):
    rows = rows or [("2330", 5, "上市", 1000.0, 30_000_000), ("2317", 4, "上市", 200.0, 20_000_000),
                    ("6488", 2, "上櫃", 450.0, 900_000), ("3374", 6, "上櫃", 90.0, 600_000)]
    df = pd.DataFrame([{"code": c, "score": s, "market": m, "close": p, "avg_volume": v, "date": date}
                       for c, s, m, p, v in rows])
    df.attrs["scan_stats"] = {"requested": len(rows), "qualified": len(rows), "excluded": 0, "errors": 0}
    return df


NO_FILTERS = {"market": "全部", "min_price": 0.0, "max_price": 0.0, "min_avg_lots": 0}


class FinalBarTests(unittest.TestCase):
    def test_rules(self):
        self.assertFalse(ft.is_final_session_bar("2026-12-15", INTRADAY))
        self.assertTrue(ft.is_final_session_bar("2026-12-15", AFTER_CLOSE))
        self.assertTrue(ft.is_final_session_bar("2026-12-14", INTRADAY), "yesterday's bar is complete")
        self.assertTrue(ft.is_final_session_bar("2026-12-18", SATURDAY), "weekend scan of Friday's bar")
        self.assertFalse(ft.is_final_session_bar("2026-12-16", AFTER_CLOSE), "a future date can never be final")
        self.assertFalse(ft.is_final_session_bar("2026-12-19", datetime(2026, 12, 19, 16, 0)), "Saturday has no session")


class MakeEntryTests(unittest.TestCase):
    def test_entry_records_scanned_scores_and_picks(self):
        e = ft.make_entry(scan_df(), NO_FILTERS, 4, AFTER_CLOSE)
        self.assertEqual(e["date"], "2026-12-15")
        self.assertEqual(e["scanned"], {"2330": 5, "2317": 4, "6488": 2, "3374": 6})
        self.assertEqual(e["picks"], ["2317", "2330", "3374"])
        self.assertEqual(e["min_score"], 4)

    def test_filters_apply_to_both_the_baseline_and_the_picks(self):
        e = ft.make_entry(scan_df(), {**NO_FILTERS, "market": "上櫃"}, 4, AFTER_CLOSE)
        self.assertEqual(set(e["scanned"]), {"6488", "3374"})
        self.assertEqual(e["picks"], ["3374"])
        self.assertEqual(e["filters"]["market"], "上櫃")

    def test_stale_rows_with_another_date_are_left_out(self):
        df = scan_df()
        df.loc[df["code"] == "2317", "date"] = "2026-12-11"
        e = ft.make_entry(df, NO_FILTERS, 4, AFTER_CLOSE)
        self.assertNotIn("2317", e["scanned"])

    def test_nothing_to_record(self):
        self.assertIsNone(ft.make_entry(pd.DataFrame(), NO_FILTERS, 4, AFTER_CLOSE))
        self.assertIsNone(ft.make_entry(scan_df(), {**NO_FILTERS, "min_price": 99999}, 4, AFTER_CLOSE))


class MergeTests(unittest.TestCase):
    def entry(self, date, recorded, picks=("2330",)):
        return {"date": date, "recorded_at": recorded, "scanned": {"2330": 5}, "picks": list(picks)}

    def test_union_sorted_by_date(self):
        a = {"entries": [self.entry("2026-12-02", "t1")]}
        b = {"entries": [self.entry("2026-12-01", "t0"), self.entry("2026-12-03", "t2")]}
        self.assertEqual([e["date"] for e in ft.merge_logs(a, b)["entries"]], ["2026-12-01", "2026-12-02", "2026-12-03"])

    def test_first_recording_wins_and_cannot_be_overwritten(self):
        early = self.entry("2026-12-02", "2026-12-02T16:00:00", picks=("2330",))
        late = self.entry("2026-12-02", "2026-12-03T09:00:00", picks=("2317",))
        for a, b in ((early, late), (late, early)):
            merged = ft.merge_logs({"entries": [a]}, {"entries": [b]})
            self.assertEqual(len(merged["entries"]), 1)
            self.assertEqual(merged["entries"][0]["picks"], ["2330"])

    def test_idempotent_and_does_not_mutate_inputs(self):
        a = {"entries": [self.entry("2026-12-02", "t1")]}
        snapshot = json.dumps(a)
        once = ft.merge_logs(a, a)
        self.assertEqual(ft.merge_logs(once, a), once)
        self.assertEqual(json.dumps(a), snapshot)

    def test_none_inputs(self):
        self.assertEqual(ft.merge_logs(None, None)["entries"], [])


class StorageCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.fake = FakeGitHub()
        self.secrets = {"STATE_GITHUB_TOKEN": "ghs_TESTTOKEN", "STATE_GITHUB_REPO": "owner/repo"}
        for p in (patch.object(core, "DATA_DIR", self.tmp),
                  patch.object(remote_store, "_request", self.fake),
                  patch.object(remote_store.time, "sleep", lambda s: None),
                  patch.object(core, "get_secret", side_effect=lambda n, d="": self.secrets.get(n, d))):
            p.start()
            self.addCleanup(p.stop)
        core._REMOTE.update(state="unknown", error="", last_attempt=0.0, last_payload=None, config_error=False)

    def cloud(self):
        text = self.fake.branches.get("app-data", {}).get("forward_log.json")
        return json.loads(text) if text else None

    def wipe_local(self):
        if os.path.exists(ft.log_path()):
            os.remove(ft.log_path())


class RecordTests(StorageCase):
    def test_after_close_scan_is_recorded_locally_and_in_the_cloud(self):
        status, message = ft.record_scan(scan_df(), NO_FILTERS, 4, AFTER_CLOSE)
        self.assertEqual(status, "recorded", message)
        self.assertEqual(len(ft.load_local()["entries"]), 1)
        self.assertEqual(self.cloud()["entries"][0]["date"], "2026-12-15")

    def test_intraday_scan_is_not_recorded(self):
        status, _ = ft.record_scan(scan_df(), NO_FILTERS, 4, INTRADAY)
        self.assertEqual(status, "skipped")
        self.assertEqual(ft.load_local()["entries"], [])
        self.assertIsNone(self.cloud())

    def test_second_scan_the_same_day_does_not_overwrite(self):
        ft.record_scan(scan_df(), NO_FILTERS, 4, AFTER_CLOSE)
        different = scan_df(rows=[("2454", 9, "上市", 1200.0, 9_000_000)])
        status, _ = ft.record_scan(different, NO_FILTERS, 4, datetime(2026, 12, 15, 17, 0))
        self.assertEqual(status, "exists")
        self.assertEqual(ft.load_local()["entries"][0]["picks"], ["2317", "2330", "3374"])
        self.assertEqual(self.cloud()["entries"][0]["picks"], ["2317", "2330", "3374"])

    def test_history_survives_a_restart_and_merges_new_days(self):
        ft.record_scan(scan_df(date="2026-12-14"), NO_FILTERS, 4, AFTER_CLOSE)
        self.wipe_local()                                   # Streamlit restart
        status, _ = ft.record_scan(scan_df(date="2026-12-15"), NO_FILTERS, 4, AFTER_CLOSE)
        self.assertEqual(status, "recorded")
        self.assertEqual([e["date"] for e in ft.load_local()["entries"]], ["2026-12-14", "2026-12-15"])
        self.assertEqual([e["date"] for e in self.cloud()["entries"]], ["2026-12-14", "2026-12-15"])

    def test_cloud_failure_keeps_the_local_record_and_says_so(self):
        self.fake.fail_next = [403]
        status, message = ft.record_scan(scan_df(), NO_FILTERS, 4, AFTER_CLOSE)
        self.assertEqual(status, "local_only")
        self.assertEqual(len(ft.load_local()["entries"]), 1)
        self.assertIn("雲端", message)

    def test_a_later_successful_record_uploads_what_was_missed(self):
        self.fake.fail_next = [403]
        ft.record_scan(scan_df(date="2026-12-14"), NO_FILTERS, 4, AFTER_CLOSE)
        self.assertIsNone(self.cloud())
        status, _ = ft.record_scan(scan_df(date="2026-12-15"), NO_FILTERS, 4, AFTER_CLOSE)
        self.assertEqual(status, "recorded")
        self.assertEqual([e["date"] for e in self.cloud()["entries"]], ["2026-12-14", "2026-12-15"])

    def test_unreadable_cloud_never_loses_cloud_history(self):
        ft.record_scan(scan_df(date="2026-12-14"), NO_FILTERS, 4, AFTER_CLOSE)
        self.wipe_local()
        self.fake.fail_next = [500] * 3                      # cannot read the cloud log
        status, _ = ft.record_scan(scan_df(date="2026-12-15"), NO_FILTERS, 4, AFTER_CLOSE)
        self.assertEqual(status, "local_only")
        self.assertEqual([e["date"] for e in self.cloud()["entries"]], ["2026-12-14"], "cloud copy untouched")
        ft.record_scan(scan_df(date="2026-12-16"), NO_FILTERS, 4, datetime(2026, 12, 16, 16, 0))
        self.assertEqual([e["date"] for e in self.cloud()["entries"]], ["2026-12-14", "2026-12-15", "2026-12-16"])

    def test_local_only_mode_without_cloud_settings(self):
        self.secrets.clear()
        status, _ = ft.record_scan(scan_df(), NO_FILTERS, 4, AFTER_CLOSE)
        self.assertEqual(status, "recorded")
        self.assertEqual(self.fake.calls, [])

    def test_never_raises(self):
        with patch.object(ft, "make_entry", side_effect=RuntimeError("boom ghs_TESTTOKEN")):
            status, message = ft.record_scan(scan_df(), NO_FILTERS, 4, AFTER_CLOSE)
        self.assertEqual(status, "local_only")
        self.assertNotIn("ghs_TESTTOKEN", message)


# ---------------------------------------------------------------- evaluation
def frame(n=60, drift=0.0, start="2026-01-05", seed=0, jump_after=None, jump=0.0):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range(start, periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.004, n)))
    if jump_after is not None:
        close[jump_after:] *= (1 + jump)
    opn = close * (1 + rng.normal(0, 0.001, n))
    return pd.DataFrame({"Open": opn, "High": np.maximum(opn, close) * 1.002, "Low": np.minimum(opn, close) * 0.998,
                         "Close": close, "Volume": np.full(n, 1e6)}, index=index)


def make_log(dates, picks=("A",), scanned=("A", "B", "C", "D")):
    return {"entries": [{"date": d, "recorded_at": d, "min_score": 4, "scanned": {c: 5 if c in picks else 1 for c in scanned},
                         "picks": list(picks)} for d in dates]}


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        self.idx = pd.bdate_range("2026-01-05", periods=200)

    def fetch_for(self, frames):
        return lambda code: frames.get(code, pd.DataFrame())

    def test_picks_that_really_outperform_show_a_positive_difference(self):
        frames = {"A": frame(200, drift=0.004, seed=1), "B": frame(200, seed=2), "C": frame(200, seed=3), "D": frame(200, seed=4)}
        dates = [d.strftime("%Y-%m-%d") for d in self.idx[20:150:10]]
        r = ft.evaluate(make_log(dates), self.fetch_for(frames), horizon=10)
        self.assertGreaterEqual(r["periods"], 12)
        self.assertTrue(r["enough"])
        self.assertGreater(r["diff"]["ci_low"], 0)
        self.assertIn("明顯優於", ft.reading(r))

    def test_picks_that_underperform_are_reported_as_worse(self):
        frames = {"A": frame(200, drift=-0.004, seed=1), "B": frame(200, seed=2), "C": frame(200, seed=3), "D": frame(200, seed=4)}
        dates = [d.strftime("%Y-%m-%d") for d in self.idx[20:150:10]]
        r = ft.evaluate(make_log(dates), self.fetch_for(frames), horizon=10)
        self.assertLess(r["diff"]["ci_high"], 0)
        self.assertIn("明顯劣於", ft.reading(r))

    def test_overlapping_days_are_thinned_to_non_overlapping_periods(self):
        frames = {c: frame(200, seed=i) for i, c in enumerate("ABCD")}
        consecutive = [d.strftime("%Y-%m-%d") for d in self.idx[20:60]]       # 40 daily records
        r = ft.evaluate(make_log(consecutive), self.fetch_for(frames), horizon=10)
        self.assertGreater(r["evaluated_days"], r["periods"])
        self.assertLessEqual(r["periods"], 4)
        dates = list(r["table"]["date"])
        positions = [list(self.idx.strftime("%Y-%m-%d")).index(d) for d in dates]
        self.assertTrue(all(b - a >= 10 for a, b in zip(positions, positions[1:])))

    def test_recent_records_are_pending_not_evaluated(self):
        frames = {c: frame(200, seed=i) for i, c in enumerate("ABCD")}
        last = self.idx[-3].strftime("%Y-%m-%d")                                # fewer than 10 sessions remain
        r = ft.evaluate(make_log([last]), self.fetch_for(frames), horizon=10)
        self.assertEqual((r["periods"], r["pending"]), (0, 1))
        self.assertIn("還沒有滿", ft.reading(r))

    def test_too_few_periods_draws_no_conclusion(self):
        frames = {c: frame(200, drift=0.004 if c == "A" else 0, seed=i) for i, c in enumerate("ABCD")}
        dates = [d.strftime("%Y-%m-%d") for d in self.idx[20:60:10]]
        r = ft.evaluate(make_log(dates), self.fetch_for(frames), horizon=10)
        self.assertFalse(r["enough"])
        self.assertIn("不下任何結論", ft.reading(r))

    def test_baseline_is_everything_scanned_not_just_the_picks(self):
        frames = {"A": frame(200, drift=0.004, seed=1), "B": frame(200, seed=2), "C": frame(200, seed=3), "D": frame(200, seed=4)}
        dates = [d.strftime("%Y-%m-%d") for d in self.idx[20:150:10]]
        r = ft.evaluate(make_log(dates), self.fetch_for(frames), horizon=10)
        self.assertTrue((r["table"]["n_scanned"] == 4).all())
        self.assertTrue((r["table"]["n_picks"] == 1).all())
        self.assertFalse(np.allclose(r["table"]["picks"], r["table"]["baseline"]))

    def test_costs_are_deducted(self):
        flat = {c: frame(200, seed=i) for i, c in enumerate("ABCD")}
        dates = [d.strftime("%Y-%m-%d") for d in self.idx[20:150:10]]
        free = ft.evaluate(make_log(dates), self.fetch_for(flat), 10, be_cost(0))
        paid = ft.evaluate(make_log(dates), self.fetch_for(flat), 10, be_cost(1))
        self.assertLess(paid["table"]["baseline"].mean(), free["table"]["baseline"].mean() - 0.005)

    def test_prices_after_the_exit_do_not_matter(self):
        base = {c: frame(200, seed=i) for i, c in enumerate("ABCD")}
        later = {c: frame(200, seed=i, jump_after=170, jump=0.5) for i, c in enumerate("ABCD")}
        dates = [d.strftime("%Y-%m-%d") for d in self.idx[20:120:10]]            # all exits happen before bar 170
        a = ft.evaluate(make_log(dates), self.fetch_for(base), horizon=10)
        b = ft.evaluate(make_log(dates), self.fetch_for(later), horizon=10)
        pd.testing.assert_frame_equal(a["table"], b["table"])

    def test_missing_price_data_is_counted_not_hidden(self):
        r = ft.evaluate(make_log(["2026-03-02"]), lambda code: pd.DataFrame(), horizon=10)
        self.assertEqual((r["periods"], r["unusable"]), (0, 1))

    def test_days_without_any_pick_are_not_counted_as_zero_returns(self):
        frames = {c: frame(200, seed=i) for i, c in enumerate("ABCD")}
        dates = [d.strftime("%Y-%m-%d") for d in self.idx[20:60:10]]
        r = ft.evaluate(make_log(dates, picks=()), self.fetch_for(frames), horizon=10)
        self.assertEqual(r["periods"], 0)
        self.assertEqual(r["unusable"], len(dates))


def be_cost(on):
    import backtest_engine as be
    return be.ZERO_COST if on == 0 else be.CostModel()


if __name__ == "__main__":
    unittest.main()
