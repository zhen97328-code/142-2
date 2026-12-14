"""Run the real Streamlit script headlessly and make sure every tab renders.

Unit tests of core.py cannot catch UI-level failures such as duplicate widget
keys, which abort the whole script run and blank every tab after the failing one.
Network access is replaced by fixtures.
"""
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

import core
import institutional_history

APP = str(Path(__file__).resolve().parents[1] / "app.py")
TODAY = datetime.now(core.TZ).strftime("%Y-%m-%d")


def prices(rows=90):
    index = pd.bdate_range(end=pd.Timestamp(TODAY), periods=rows)
    close = 100 + np.cumsum(np.sin(np.arange(rows) / 5.0))
    return pd.DataFrame({
        "Open": close - 0.3, "High": close + 1.0, "Low": close - 1.0, "Close": close,
        "Volume": np.full(rows, 1_000_000.0),
    }, index=index)


def fake_state(codes=("2330",)):
    state = {
        "watchlist": [{"code": c, "name": f"股票{c}"} for c in codes],
        "settings": dict(core.DEFAULT_SETTINGS),
        "pushed": {"date": "", "codes": []}, "closing_done": "", "last_run": {},
    }
    return lambda: {**state, "watchlist": list(state["watchlist"])}


NEWS = {
    "error": None, "days": 30, "sentiment": "中性", "pos_count": 0, "neg_count": 0,
    "items": [{"title": "擴產", "link": "https://example.invalid/a", "date": "12/14",
               "source": "測試", "tags": ["🏭 設廠/擴產"]}],
    "foreign": [], "others": [],
}
LAST_BAR = prices().index[-1].strftime("%Y-%m-%d")
INSTITUTIONAL_OK = {
    "status": "合格", "date": LAST_BAR, "market": "上市", "source": "TWSE T86",
    "foreign_net": 100, "trust_net": 20, "dealer_net": 30, "total_net": 150, "warnings": [],
}
TREND_OK = {
    "status": "合格", "market": "上市", "latest_date": TODAY, "market_sessions": 20,
    "coverage": 20, "sessions": 20,
    **{f"{k}_streak": 3 for k in ("foreign", "trust", "dealer", "total")},
    **{f"{k}_{w}d_net": 1000 * w for k in ("foreign", "trust", "dealer", "total") for w in (5, 10, 20)},
}


class AppSmokeTests(unittest.TestCase):
    def setUp(self):
        # app.py caches price/news lookups for minutes; clear so each test sees its own fixtures
        st.cache_data.clear()

    def run_app(self, codes=("2330",), current=("2330", "股票2330"), before=None,
                history=None, snapshot=None, extra_patches=(), history_fn=None):
        patches = [
            patch.object(core, "load_state", side_effect=fake_state(codes)),
            (patch.object(core, "fetch_tw_stock_df", side_effect=history_fn) if history_fn else
             patch.object(core, "fetch_tw_stock_df",
                          return_value=history if history is not None else (prices(), "2330.TW"))),
            patch.object(core, "fetch_and_summarize_news", return_value=NEWS),
            patch.object(core.institutional, "fetch_institutional_snapshot",
                         return_value=snapshot or INSTITUTIONAL_OK),
            patch.object(institutional_history, "fetch_institutional_trend", return_value=TREND_OK),
            *extra_patches,
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        at = AppTest.from_file(APP, default_timeout=60)
        if current:
            at.session_state["current"] = current
        if before:
            before(at)
        at.run()
        return at

    def assertHealthy(self, at):
        self.assertEqual(list(at.exception), [], [e.value for e in at.exception])

    def test_same_stock_in_query_and_favourites_does_not_crash(self):
        """The reported bug: 台積電 shown in 查詢 and also selected in 我的最愛."""
        at = self.run_app(codes=("2330",), current=("2330", "台積電"))
        self.assertHealthy(at)

    def test_every_tab_renders_after_the_stock_tabs(self):
        at = self.run_app(codes=("2330",), current=("2330", "台積電"))
        self.assertHealthy(at)
        self.assertEqual(len(at.tabs), 4)
        labels = [b.label for b in at.button]
        self.assertIn("🚀 立即掃描", labels)   # 潛力股掃描 tab
        self.assertIn("📨 測試推播", labels)   # 推播狀態 tab

    def test_trend_buttons_in_both_tabs_work_independently(self):
        at = self.run_app(codes=("2330",), current=("2330", "台積電"))
        trend_buttons = [b for b in at.button if "法人趨勢" in b.label]
        self.assertEqual(len(trend_buttons), 2)
        self.assertEqual(len({b.key for b in trend_buttons}), 2)
        trend_buttons[0].click().run()
        self.assertHealthy(at)

    def test_different_stock_in_each_tab(self):
        at = self.run_app(codes=("2330", "2317"), current=("2454", "聯發科"))
        self.assertHealthy(at)

    def test_no_current_stock_and_empty_favourites(self):
        at = self.run_app(codes=(), current=None)
        self.assertHealthy(at)
        self.assertEqual(len(at.tabs), 4)

    # ---- every other interaction ------------------------------------------
    @staticmethod
    def button(at, label):
        return next(b for b in at.button if b.label == label)

    def test_scan_tab_runs_the_real_scoring_and_shows_stats(self):
        at = self.run_app(codes=("2330",), current=None, extra_patches=[
            patch.object(core, "get_candidate_pool", return_value=[("2330", "台積電")])])
        self.button(at, "🚀 立即掃描").click().run()
        self.assertHealthy(at)
        captions = " ".join(c.value for c in at.caption)
        self.assertIn("成功分析 1 檔", captions)
        self.assertGreaterEqual(len(at.dataframe), 1)

    def test_scan_shows_date_mismatch_instead_of_crashing_or_hiding_it(self):
        stale = {**INSTITUTIONAL_OK, "date": "2020-01-02"}
        at = self.run_app(codes=("2330",), current=None, snapshot=stale, extra_patches=[
            patch.object(core, "get_candidate_pool", return_value=[("2330", "台積電")])])
        self.button(at, "🚀 立即掃描").click().run()
        self.assertHealthy(at)
        frames = [df.value for df in at.dataframe]
        self.assertTrue(any("日期不符" in " ".join(map(str, f.get("法人資料狀態", []))) for f in frames
                            if hasattr(f, "get")), "date mismatch must be visible in the table")

    def test_scan_with_push_option_calls_push_signals(self):
        pushed = patch.object(core, "push_signals", return_value=(pd.DataFrame(), ["測試 ✅"]))
        at = self.run_app(codes=("2330",), current=None, extra_patches=[
            patch.object(core, "get_candidate_pool", return_value=[("2330", "台積電")]), pushed])
        at.checkbox[0].check()
        self.button(at, "🚀 立即掃描").click().run()
        self.assertHealthy(at)

    def test_empty_scan_pool_warns(self):
        at = self.run_app(codes=(), current=None, extra_patches=[
            patch.object(core, "get_candidate_pool", return_value=[])])
        self.button(at, "🚀 立即掃描").click().run()
        self.assertHealthy(at)
        self.assertTrue(any("沒有股票" in w.value for w in at.warning))

    def test_favourites_quick_overview(self):
        at = self.run_app(codes=("2330",), current=None)
        self.button(at, "📊 快速總覽（掃描所有最愛）").click().run()
        self.assertHealthy(at)

    def test_push_test_button(self):
        sent = patch.object(core, "push_message", return_value=["LINE ✅"])
        at = self.run_app(codes=(), current=None, extra_patches=[sent])
        self.button(at, "📨 測試推播").click().run()
        self.assertHealthy(at)

    def test_query_form_resolves_and_shows_the_stock(self):
        resolver = patch.object(core, "resolve_stock_query", return_value=("2330", "台積電", []))
        at = self.run_app(codes=(), current=None, extra_patches=[resolver])
        at.text_input(key=None)  # force widget tree to exist
        box = next(t for t in at.text_input if t.label == "股票名稱或代號")
        box.input("台積電")
        self.button(at, "查詢").click().run()
        self.assertHealthy(at)
        self.assertTrue(any("台積電" in sh.value for sh in at.subheader))

    def test_add_to_favourites_button(self):
        added = patch.object(core, "add_favorite", return_value=True)
        with added as mocked:
            at = self.run_app(codes=(), current=("2330", "台積電"))
            self.button(at, "⭐ 加入我的最愛").click().run()
        self.assertHealthy(at)
        mocked.assert_called_once_with("2330", "台積電")

    def test_price_data_unavailable_shows_an_error_not_an_exception(self):
        at = self.run_app(codes=("2330",), current=("2330", "台積電"),
                          history=(pd.DataFrame(), None))
        self.assertHealthy(at)
        self.assertTrue(any("找不到" in e.value for e in at.error))
        self.assertEqual(len(at.tabs), 4)

    def test_a_failed_price_lookup_is_not_cached(self):
        """A transient Yahoo failure must not keep showing "not found" for minutes."""
        state = {"ok": False}
        at = self.run_app(codes=(), current=("2330", "台積電"), history_fn=lambda *a, **k: (
            (prices(), "2330.TW") if state["ok"] else (pd.DataFrame(), None)))
        self.assertHealthy(at)
        self.assertTrue(any("找不到" in e.value for e in at.error))
        state["ok"] = True  # the source recovers; no cache clearing in between
        at.run()
        self.assertHealthy(at)
        self.assertFalse(any("找不到" in e.value for e in at.error))
        self.assertTrue(any("台積電" in sh.value for sh in at.subheader))

    def test_a_good_price_lookup_is_still_cached(self):
        calls = []

        def fetch(*args, **kwargs):
            calls.append(1)
            return prices(), "2330.TW"

        at = self.run_app(codes=(), current=("2330", "台積電"), history_fn=fetch)
        self.assertHealthy(at)
        first = len(calls)
        at.run()
        self.assertEqual(len(calls), first)  # served from cache on the rerun

    def test_too_little_history_shows_a_warning_not_an_exception(self):
        at = self.run_app(codes=("2330",), current=("2330", "台積電"),
                          history=(prices(rows=10), "2330.TW"))
        self.assertHealthy(at)
        self.assertTrue(any("無法進行可靠分析" in w.value for w in at.warning))

    def test_institutional_data_unavailable_is_shown_as_unavailable(self):
        at = self.run_app(codes=("2330",), current=("2330", "台積電"),
                          snapshot={"status": "資料不足", "warnings": ["API down"]})
        self.assertHealthy(at)
        self.assertTrue(any("法人資料目前不可用" in w.value for w in at.warning))

if __name__ == "__main__":
    unittest.main()
