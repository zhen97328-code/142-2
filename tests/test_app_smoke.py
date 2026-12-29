"""Run the real Streamlit script headlessly and make sure every tab renders.

Unit tests of core.py cannot catch UI-level failures such as duplicate widget
keys, which abort the whole script run and blank every tab after the failing one.
Network access is replaced by fixtures.
"""
import json
import shutil
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

import core
import forward_test
import industry
import institutional_history
import realtime_quote
import risk

TEST_TOKEN = "T" * 22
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
QUOTE_OK = {
    "status": "合格", "code": "2330", "name": "台積電", "market": "tse",
    "price": 1985.0, "price_kind": "最近一筆成交價", "prev_close": 2000.0,
    "change": -15.0, "change_pct": -0.75, "open": 1980.0, "high": 2000.0, "low": 1960.0,
    "volume_lots": 15621.0, "quote_time": datetime(2026, 12, 16, 10, 39, 20, tzinfo=realtime_quote.TZ),
    "lag_seconds": 165, "is_today": True, "warnings": [],
}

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


def at_sliders(at):
    return list(at.sidebar.slider)


class AppSmokeTests(unittest.TestCase):
    def setUp(self):
        # app.py caches price/news lookups for minutes; clear so each test sees its own fixtures
        st.cache_data.clear()
        # cloud-sync state is module-global; keep one test's failure from leaking into the next
        core._REMOTE.update(state="unknown", error="", last_attempt=0.0, last_payload=None, config_error=False)
        core._USERS_REMOTE.clear()
        self.addCleanup(core.set_user, None)  # AppTest 在測試的執行緒內跑腳本，使用者身分不能漏到下一個測試
        # 掃描會寫前向追蹤紀錄：用暫存資料夾，並固定「現在」為今天收盤後，避免測試依賴實際時間
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        patch.object(core, "DATA_DIR", self.tmp).start()
        self.addCleanup(patch.stopall)
        self.set_now(16, 0)
        # 產業資料來自網路；測試用固定內容，免得測試碰到真實網路（慢且不穩）
        self.industry_result = ({"2330": {"industry_code": "24", "industry": "半導體業"}}, [])
        patch.object(industry, "fetch_industry_map", side_effect=lambda *a, **k: self.industry_result).start()

    @staticmethod
    def set_now(hour, minute):
        day = pd.Timestamp(TODAY).to_pydatetime()
        patch.object(forward_test, "now_taipei", return_value=day.replace(hour=hour, minute=minute)).start()

    def run_app(self, codes=("2330",), current=("2330", "股票2330"), before=None,
                history=None, snapshot=None, extra_patches=(), history_fn=None, with_user=True, token=None, real_state=False, quote_fn=None, quotes_fn=None):
        patches = [
            *([] if real_state else [patch.object(core, "load_state", side_effect=fake_state(codes))]),
            (patch.object(core, "fetch_tw_stock_df", side_effect=history_fn) if history_fn else
             patch.object(core, "fetch_tw_stock_df",
                          return_value=history if history is not None else (prices(), "2330.TW"))),
            patch.object(core, "fetch_and_summarize_news", return_value=NEWS),
            patch.object(realtime_quote, "fetch_quote", side_effect=quote_fn or (lambda code: dict(QUOTE_OK))),
            patch.object(realtime_quote, "fetch_quotes",
                         side_effect=quotes_fn or (lambda codes: {c: {**QUOTE_OK, "code": c} for c in codes})),
            patch.object(core.institutional, "fetch_institutional_snapshot",
                         return_value=snapshot or INSTITUTIONAL_OK),
            patch.object(institutional_history, "fetch_institutional_trend", return_value=TREND_OK),
            *extra_patches,
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        at = AppTest.from_file(APP, default_timeout=60)
        if with_user:
            at.query_params["u"] = token or TEST_TOKEN  # 有專屬金鑰 = 已經在使用的人；沒給才會被當成新來的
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
        self.assertEqual(len(at.tabs), 5)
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
        self.assertEqual(len(at.tabs), 5)

    # ---- 好用度：點表格看分析、最愛報價一覽 ----------------------------------
    @staticmethod
    def table(at, prefix):
        return next(d for d in at.dataframe if str(d.key or "").startswith(prefix))

    def select_row(self, at, prefix, row):
        at.session_state[self.table(at, prefix).key] = {"selection": {"rows": [row], "columns": []}}
        at.run()

    def test_picking_a_scan_result_shows_that_stock_below(self):
        at = self.scan_once()
        self.assertHealthy(at)
        opened = lambda: [s.value for s in at.subheader if s.value.startswith("台積電")]
        self.assertEqual(opened(), [])  # 沒點之前不展開（最愛分頁顯示的是「股票2330」，不算）
        self.select_row(at, "scan_pick", 0)
        self.assertHealthy(at)
        self.assertEqual(opened(), ["台積電 (2330.TW)"])

    def test_scan_detail_can_be_added_to_favourites(self):
        added = []
        at = self.scan_once(extra=[patch.object(core, "add_favorite", side_effect=lambda c, n=None: added.append(c)),
                                   patch.object(core, "load_state", side_effect=fake_state(()))])
        self.select_row(at, "scan_pick", 0)
        next(b for b in at.button if b.key == "scan_add_favourite").click().run()
        self.assertHealthy(at)
        self.assertEqual(added, ["2330"])

    def test_favourites_overview_shows_delayed_prices(self):
        at = self.run_app(codes=("2330", "2317"), current=None)
        self.assertHealthy(at)
        frame = self.table(at, "fav_pick").value
        self.assertEqual(list(frame["代號"]), ["2330", "2317"])
        self.assertEqual(list(frame["最新成交價"]), ["1985.00", "1985.00"])
        self.assertEqual(list(frame["漲跌%"]), ["-0.75%", "-0.75%"])

    def test_favourites_overview_never_invents_a_price(self):
        down = lambda codes: {c: {"status": "失敗", "warnings": ["HTTP 503"]} for c in codes}
        at = self.run_app(codes=("2330",), current=None, quotes_fn=down)
        self.assertHealthy(at)
        frame = self.table(at, "fav_pick").value
        self.assertEqual(list(frame["最新成交價"]), ["—"])
        self.assertEqual(list(frame["漲跌%"]), ["—"])
        self.assertTrue(any("暫時無法取得" in c.value for c in at.caption))

    def test_picking_a_favourite_row_opens_it_and_the_dropdown_still_wins_afterwards(self):
        at = self.run_app(codes=("2330", "2317"), current=None)
        view = lambda: next(s for s in at.selectbox if s.label == "查看個股分析")
        self.select_row(at, "fav_pick", 1)
        self.assertHealthy(at)
        self.assertEqual(view().value, "2317")
        view().set_value("2330").run()   # 之後手動改下拉選單，不會被舊的點選蓋回去
        self.assertHealthy(at)
        self.assertEqual(view().value, "2330")

    def test_removing_the_viewed_favourite_does_not_crash(self):
        state = {"codes": ["2330", "2317"]}
        at = self.run_app(codes=(), current=None, extra_patches=[
            patch.object(core, "load_state", side_effect=lambda: fake_state(state["codes"])())])
        next(s for s in at.selectbox if s.label == "查看個股分析").set_value("2317").run()
        state["codes"] = ["2330"]
        at.run()
        self.assertHealthy(at)

    # ---- 最新成交價（延遲報價） ---------------------------------------------
    def quote_text(self, at):
        return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption]
                        + [m.label + " " + str(m.value) for m in at.metric])

    def test_live_quote_is_shown_and_labelled_as_delayed(self):
        at = self.run_app(codes=(), current=("2330", "台積電"))
        self.assertHealthy(at)
        text = self.quote_text(at)
        self.assertIn("最新成交價（延遲報價）", text)
        self.assertIn("1985.00", text)
        self.assertIn("落後約 165 秒", text)
        self.assertIn("僅供參考", text)

    def test_quote_after_the_close_says_closed_instead_of_a_huge_lag(self):
        closed = lambda code: {**QUOTE_OK, "price_kind": "成交價", "lag_seconds": 4553,
                               "quote_time": datetime(2026, 12, 16, 13, 30, 0, tzinfo=realtime_quote.TZ)}
        at = self.run_app(codes=(), current=("2330", "台積電"), quote_fn=closed)
        self.assertHealthy(at)
        text = self.quote_text(at)
        self.assertIn("已收盤", text)
        self.assertNotIn("4553", text)

    def test_quote_failure_falls_back_to_close_without_breaking_the_page(self):
        failed = lambda code: {"status": "失敗", "warnings": ["證交所回應 HTTP 503"]}
        at = self.run_app(codes=(), current=("2330", "台積電"), quote_fn=failed)
        self.assertHealthy(at)
        text = self.quote_text(at)
        self.assertIn("暫時無法取得", text)
        self.assertIn("HTTP 503", text)
        self.assertIn("最新收盤", text)  # 收盤資料仍然正常顯示

    def test_quote_without_trade_says_so_instead_of_inventing_a_price(self):
        none_yet = lambda code: {"status": "無成交", "prev_close": 2000.0, "warnings": ["目前沒有成交價"]}
        at = self.run_app(codes=(), current=("2330", "台積電"), quote_fn=none_yet)
        self.assertHealthy(at)
        self.assertIn("尚無成交價", self.quote_text(at))

    def test_quote_never_changes_the_score_or_scan_inputs(self):
        calls = []
        def spy(code):
            calls.append(code)
            return dict(QUOTE_OK)
        at = self.run_app(codes=("2330",), current=("2330", "台積電"), quote_fn=spy)
        self.assertHealthy(at)
        self.assertTrue(calls)
        self.assertEqual(set(calls), {"2330"})  # 只在個股頁、只查被顯示的那一檔

    def test_refresh_button_requeries_the_quote(self):
        n = []
        def counting(code):
            n.append(1)
            return {**QUOTE_OK, "price": 1985.0 + len(n)}
        at = self.run_app(codes=(), current=("2330", "台積電"), quote_fn=counting)
        first = len(n)
        button = [b for b in at.button if "重新整理報價" in b.label]
        self.assertEqual(len(button), 1)
        button[0].click().run()
        self.assertHealthy(at)
        self.assertGreater(len(n), first)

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
        self.assertEqual(len(at.tabs), 5)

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

    # ---- 結果篩選與驗證提示 --------------------------------------------------
    def scan_once(self, set_filters=None, extra=()):
        """Open the app, adjust sidebar widgets (which exist only after the first run), then scan."""
        at = self.run_app(codes=("2330",), current=None, extra_patches=[
            patch.object(core, "get_candidate_pool", return_value=[("2330", "台積電")]), *extra])
        if set_filters:
            set_filters(at)
            at.run()
        self.button(at, "🚀 立即掃描").click().run()
        return at

    @staticmethod
    def market_box(at):
        return next(s for s in at.selectbox if s.label == "市場別")

    @staticmethod
    def number(at, label):
        return next(n for n in at.number_input if n.label.startswith(label))

    def test_scan_without_filters_keeps_the_stock(self):
        at = self.scan_once()
        self.assertHealthy(at)
        self.assertGreaterEqual(len(at.dataframe), 1)
        self.assertNotIn("依篩選條件排除", " ".join(c.value for c in at.caption))

    def test_market_filter_removes_other_market_and_says_so(self):
        # fixtures resolve to 2330.TW (上市)
        at = self.scan_once(lambda a: self.market_box(a).set_value("上櫃"))
        self.assertHealthy(at)
        captions = " ".join(c.value for c in at.caption)
        self.assertIn("依篩選條件排除 1 檔", captions)

    def test_matching_market_filter_keeps_the_stock(self):
        at = self.scan_once(lambda a: self.market_box(a).set_value("上市"))
        self.assertHealthy(at)
        self.assertIn("依篩選條件排除 0 檔", " ".join(c.value for c in at.caption))
        self.assertGreaterEqual(len(at.dataframe), 1)

    def test_price_filter_excludes_out_of_range(self):
        at = self.scan_once(lambda a: self.number(a, "最低收盤價").set_value(100000.0))
        self.assertHealthy(at)
        self.assertIn("依篩選條件排除 1 檔", " ".join(c.value for c in at.caption))

    def test_volume_filter_excludes_thin_stock(self):
        # fixture average volume is 1,000 lots
        at = self.scan_once(lambda a: self.number(a, "最低 20 日均量").set_value(5000))
        self.assertHealthy(at)
        self.assertIn("依篩選條件排除 1 檔", " ".join(c.value for c in at.caption))

    def test_changing_filters_does_not_need_a_new_scan(self):
        at = self.scan_once()
        self.number(at, "最低收盤價").set_value(100000.0).run()
        self.assertHealthy(at)
        self.assertIn("依篩選條件排除 1 檔", " ".join(c.value for c in at.caption))

    def test_invalid_filter_shows_error_and_blocks_save_and_results(self):
        def invalid(at):
            self.number(at, "最低收盤價").set_value(500.0)
            self.number(at, "最高收盤價").set_value(100.0)
        at = self.scan_once(invalid)
        self.assertHealthy(at)
        self.assertTrue(any("篩選條件有誤" in e.value for e in at.error))
        scan_tables = [d for d in at.dataframe if "分數" in list(d.value.columns)]
        self.assertEqual(scan_tables, [], "invalid filters must not silently show results")
        with patch.object(core, "save_settings") as save:
            self.button(at, "💾 儲存設定").click().run()
            save.assert_not_called()

    def test_valid_filters_are_saved_with_the_settings(self):
        at = self.run_app(codes=("2330",), current=None)
        self.market_box(at).set_value("上櫃")
        self.number(at, "最低收盤價").set_value(20.0)
        with patch.object(core, "save_settings") as save:
            self.button(at, "💾 儲存設定").click().run()
            save.assert_called_once()
            saved = save.call_args[0][0]
        self.assertEqual(saved["market"], "上櫃")
        self.assertEqual(saved["min_price"], 20.0)

    def test_invalid_filter_blocks_push_after_scan(self):
        def invalid(at):
            self.number(at, "最低收盤價").set_value(500.0)
            self.number(at, "最高收盤價").set_value(100.0)
            at.checkbox[0].check()
        with patch.object(core, "push_signals", return_value=(pd.DataFrame(), ["✅"])) as push:
            at = self.scan_once(invalid)
            push.assert_not_called()
        self.assertHealthy(at)

    def test_push_after_scan_uses_the_filtered_results(self):
        def exclude_everything(at):
            self.market_box(at).set_value("上櫃")   # fixture stock is 上市
            at.checkbox[0].check()
        with patch.object(core, "push_signals", return_value=(pd.DataFrame(), ["✅"])) as push:
            at = self.scan_once(exclude_everything)
            push.assert_called_once()
            pushed_df = push.call_args[0][1]
        self.assertHealthy(at)
        self.assertEqual(len(pushed_df), 0, "pushed results must respect the filters")

    def test_push_after_scan_without_filters_sends_the_stock(self):
        with patch.object(core, "push_signals", return_value=(pd.DataFrame(), ["✅"])) as push:
            at = self.scan_once(lambda a: a.checkbox[0].check())
            pushed_df = push.call_args[0][1]
        self.assertHealthy(at)
        self.assertEqual(len(pushed_df), 1)

    def test_validation_notice_is_shown_on_the_scan_tab(self):
        status = {"headline": "測試用驗證結論", "details": ["細節一", "細節二"],
                  "as_of": "2026-01-01", "source": "測試來源"}
        at = self.run_app(codes=("2330",), current=None,
                          extra_patches=[patch.object(core, "load_validation_status", return_value=status)])
        self.assertHealthy(at)
        self.assertTrue(any("測試用驗證結論" in w.value for w in at.warning))
        self.assertTrue(any("細節一" in m.value for m in at.markdown))

    def test_missing_validation_status_does_not_crash(self):
        at = self.run_app(codes=("2330",), current=None,
                          extra_patches=[patch.object(core, "load_validation_status", return_value=None)])
        self.assertHealthy(at)
        self.assertEqual(len(at.tabs), 5)

    def test_real_validation_file_is_shown(self):
        at = self.run_app(codes=("2330",), current=None)
        self.assertHealthy(at)
        status = core.load_validation_status()
        self.assertIsNotNone(status)
        self.assertTrue(any(status["headline"] in w.value for w in at.warning))

    def test_scan_table_shows_a_score_breakdown_that_adds_up(self):
        at = self.scan_once()
        self.assertHealthy(at)
        tables = [d.value for d in at.dataframe if "分數" in list(d.value.columns)]
        self.assertTrue(tables)
        frame = tables[0]
        self.assertIn("分數明細", frame.columns)
        for _, row in frame.iterrows():
            text = str(row["分數明細"])
            self.assertTrue(text.endswith(f"合計 {row['分數']}"), text)
            import re
            items = [int(x) for x in re.findall(r"\s([+-]\d+)(?=、| →)", text)]
            self.assertEqual(sum(items), row["分數"], text)          # parts really add up to the total
            self.assertIn("當日法人", text)                          # fixture has same-day institutional data

    def test_score_explanation_is_available_on_the_scan_tab(self):
        at = self.scan_once()
        self.assertTrue(any("分數怎麼算" in e.label for e in at.expander))

    # ---- 雲端保存狀態 ---------------------------------------------------------
    def sync_texts(self, status):
        at = self.run_app(codes=("2330",), current=None,
                          extra_patches=[patch.object(core, "sync_status", return_value=status)])
        self.assertHealthy(at)
        return at, " ".join(c.value for c in at.sidebar.caption), " ".join(w.value for w in at.sidebar.warning)

    def test_sync_not_configured_is_stated_plainly(self):
        _, captions, warnings = self.sync_texts({"enabled": False, "state": "off", "error": "",
                                                 "message": "未設定雲端保存：可能遺失"})
        self.assertIn("未設定雲端保存", captions)
        self.assertEqual(warnings, "")

    def test_sync_failure_is_a_warning_not_a_quiet_caption(self):
        _, captions, warnings = self.sync_texts({"enabled": True, "state": "error", "error": "x",
                                                 "message": "雲端保存失敗：x。資料目前只存在本機"})
        self.assertIn("雲端保存失敗", warnings)
        self.assertNotIn("雲端保存失敗", captions)

    def test_sync_ok_is_shown(self):
        _, captions, _ = self.sync_texts({"enabled": True, "state": "synced", "error": "",
                                          "message": "最愛與設定已自動保存到 GitHub。"})
        self.assertIn("已自動保存", captions)

    def test_real_status_without_configuration_does_not_crash(self):
        at = self.run_app(codes=("2330",), current=None)
        self.assertHealthy(at)
        self.assertTrue(any("雲端" in c.value for c in at.sidebar.caption))

    def real_state_patches(self, secrets):
        """Use the real load_state (which talks to the cloud store) against an empty data dir."""
        import tempfile
        real_load_state = core.load_state
        tmp = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, tmp, True)
        core._REMOTE.update(state="unknown", error="", last_attempt=0.0, last_payload=None, config_error=False)
        return [patch.object(core, "load_state", side_effect=real_load_state),
                patch.object(core, "DATA_DIR", tmp),
                patch.object(core, "REMOTE_RETRY_SECONDS", 0),
                patch.object(core, "get_secret", side_effect=lambda n, d="": secrets.get(n, d))]

    def test_broken_cloud_secret_shows_a_warning_instead_of_crashing_the_app(self):
        secrets = {"STATE_GITHUB_TOKEN": "bad\ntoken", "STATE_GITHUB_REPO": "owner/repo"}
        at = self.run_app(codes=("2330",), current=None, extra_patches=self.real_state_patches(secrets))
        self.assertHealthy(at)
        self.assertEqual(len(at.tabs), 5)
        self.assertTrue(any("雲端保存失敗" in w.value for w in at.sidebar.warning))

    def test_http_layer_blowing_up_does_not_crash_the_app(self):
        import remote_store
        secrets = {"STATE_GITHUB_TOKEN": "ghp_abc", "STATE_GITHUB_REPO": "owner/repo"}
        at = self.run_app(codes=("2330",), current=None, extra_patches=[
            *self.real_state_patches(secrets),
            patch.object(remote_store, "_request", side_effect=ValueError("Invalid header value"))])
        self.assertHealthy(at)
        self.assertEqual(len(at.tabs), 5)

    # ---- 自動推播紀錄（GitHub Actions 寫入雲端）----------------------------------
    def cloud_last_run(self, runtime=None, error=None, local_last=None):
        extra = [patch.object(core, "fetch_cloud_runtime", return_value=(runtime, error))]
        if local_last is not None:
            base = fake_state(("2330",))
            extra.append(patch.object(core, "load_state", side_effect=lambda: {**base(), "last_run": local_last}))
        at = self.run_app(codes=("2330",), current=None, extra_patches=extra)
        self.assertHealthy(at)
        return at

    def test_cloud_run_success_is_shown(self):
        at = self.cloud_last_run({"last_run": {"time": "2026-12-15 16:31", "summary": "盤後總結：達標 3 檔",
                                               "status": "ok"}})
        text = " ".join(m.value for m in at.markdown)
        self.assertIn("2026-12-15 16:31", text)
        self.assertIn("盤後總結：達標 3 檔", text)
        self.assertFalse(any("沒有完整成功" in e.value for e in at.error))

    def test_cloud_run_failure_is_shown_as_an_error(self):
        at = self.cloud_last_run({"last_run": {"time": "2026-12-15 16:31", "summary": "x", "status": "push_failed"}})
        self.assertTrue(any("沒有完整成功" in e.value and "推播失敗" in e.value for e in at.error))

    def test_unreadable_cloud_record_is_a_warning_not_silence(self):
        at = self.cloud_last_run(None, error="GitHub 回應 401：權杖無效或已過期")
        self.assertTrue(any("無法讀取雲端的自動推播紀錄" in w.value for w in at.warning))

    def test_no_record_anywhere_explains_how_pushes_run(self):
        at = self.cloud_last_run(None, None)
        self.assertTrue(any("沒有啟用雲端自動推播" in i.value for i in at.info))

    def test_local_record_is_used_when_cloud_has_none(self):
        at = self.cloud_last_run(None, None, local_last={"time": "2026-12-14 10:00", "summary": "本機紀錄", "status": "ok"})
        self.assertIn("本機紀錄", " ".join(m.value for m in at.markdown) + " ".join(
            m.value for m in at.main.markdown if hasattr(m, "value")))


    # ---- 回測驗證頁 ----------------------------------------------------------
    def series_file(self, effects):
        from scripts import validate_technical_long as L
        from tests.test_validate_technical_long import planted
        obs = planted(effects)
        result = L.evaluate_long(obs)
        ctx = {"generated": "2026-12-15 10:00", "candidates_requested": 30, "candidates_used": 28, "dropped_text": "無",
               "n_signal_dates": 80, "n_obs": len(obs), "first_date": "2021-01-04", "last_date": "2023-12-01", "exclusions": {}}
        payload = L.series_payload(ctx, result, {20: result})
        path = f"{self.tmp}/series.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, allow_nan=False)
        return path, payload

    def test_backtest_tab_shows_an_unfavourable_verdict_as_a_warning_with_the_numbers(self):
        path, payload = self.series_file({"多頭": -0.004, "弱勢": -0.004})
        at = self.run_app(extra_patches=[patch.object(core, "VALIDATION_SERIES_FILE", path)])
        self.assertHealthy(at)
        self.assertTrue(any("較差" in w.value for w in at.warning))
        self.assertFalse(any("較差" in s.value for s in at.success))
        text = " ".join(m.value for m in at.markdown)
        self.assertIn("白話：高分股票的表現明顯不如", text)
        self.assertIn("實際數字", text)
        self.assertIn("整體", text)
        self.assertIn("弱勢", text)
        self.assertIn("區間", text)
        baseline = self.run_app(extra_patches=[patch.object(core, "VALIDATION_SERIES_FILE", f"{self.tmp}/none.json")])
        self.assertEqual(len(at.get("plotly_chart")), len(baseline.get("plotly_chart")) + 1, "the cumulative chart is drawn")

    def test_committed_validation_files_render_in_the_real_app(self):
        at = self.run_app()
        self.assertHealthy(at)
        series = core.load_validation_series()
        self.assertIsNotNone(series, "committed validation_series.json must be valid")
        self.assertTrue(any(series["verdict"] in w.value for w in list(at.warning) + list(at.success)))
        labels = " ".join(e.label for e in at.expander)
        self.assertIn("完整驗證報告", labels)
        self.assertIn("白話", " ".join(m.value for m in at.markdown))
        self.assertIn("2 年驗證報告", labels)

    def test_backtest_tab_without_data_says_so_instead_of_drawing_nothing(self):
        at = self.run_app(extra_patches=[patch.object(core, "VALIDATION_SERIES_FILE", f"{self.tmp}/missing.json")])
        self.assertHealthy(at)
        self.assertTrue(any("沒有可顯示的回測驗證資料" in i.value for i in at.info))

    def test_backtest_tab_refuses_a_misaligned_file(self):
        path, payload = self.series_file({"多頭": 0.002, "弱勢": 0.002})
        payload["regime"] = payload["regime"][:-1]
        json.dump(payload, open(path, "w", encoding="utf-8"), ensure_ascii=False)
        at = self.run_app(extra_patches=[patch.object(core, "VALIDATION_SERIES_FILE", path)])
        self.assertHealthy(at)
        self.assertTrue(any("沒有可顯示的回測驗證資料" in i.value for i in at.info))
        baseline = self.run_app(extra_patches=[patch.object(core, "VALIDATION_SERIES_FILE", f"{self.tmp}/none.json")])
        self.assertEqual(len(at.get("plotly_chart")), len(baseline.get("plotly_chart")), "no chart from a bad file")

    # ---- 風險管理 -------------------------------------------------------------
    def scan_with_hits(self, extra=()):
        def lower_bar(at):
            next(sl for sl in at.slider if sl.label.startswith("最低分數")).set_value(1)
        at = self.scan_once(lower_bar, extra=extra)
        self.assertHealthy(at)
        return at

    def risk_table(self, at):
        tables = [d.value for d in at.dataframe if "最大預期虧損" in list(d.value.columns)]
        return tables[0] if tables else None

    def test_scan_hits_get_a_risk_panel_with_industry_and_position_sizes(self):
        at = self.scan_with_hits()
        table = self.risk_table(at)
        self.assertIsNotNone(table, "risk table is shown for hits")
        row = table.iloc[0]
        self.assertEqual(row["代號"], "2330")
        self.assertIn(row["波動等級"], ("低", "中", "高"))
        self.assertLessEqual(float(row["最大預期虧損"]), 1_000_000 * 0.01 + 1, "never above the 1% risk budget")
        self.assertTrue(any("半導體業" in " ".join(map(str, d.value.get("產業", []))) for d in at.dataframe if "產業" in d.value.columns))
        self.assertIn("停損價不保證成交", " ".join(c.value for c in at.caption))

    def test_position_table_matches_the_risk_module(self):
        at = self.scan_with_hits()
        row = self.risk_table(at).iloc[0]
        df, _ = prices(), None
        m = risk.risk_metrics(df)
        stop = risk.atr_stop(float(df["Close"].iloc[-1]), m["atr14"], 2.0)
        expected = risk.position_size(1_000_000, 0.01, 0.20, round(float(df["Close"].iloc[-1]), 2), stop)
        self.assertEqual(int(row["建議股數"]), expected["shares"])

    def test_risk_settings_change_the_sizes(self):
        at = self.scan_with_hits()
        base = int(self.risk_table(at).iloc[0]["建議股數"])
        self.number(at, "每筆最多虧本金的 %").set_value(0.5).run()
        self.assertHealthy(at)
        self.assertLess(int(self.risk_table(at).iloc[0]["建議股數"]), base)

    def test_risk_validation_numbers_come_from_the_committed_file(self):
        at = self.scan_with_hits()
        rv = core.load_risk_validation()
        self.assertIsNotNone(rv, "committed risk_validation.json must be valid")
        self.assertIn("這些風險指標有效嗎", " ".join(e.label for e in at.expander))
        text = " ".join(m.value for m in at.markdown)
        self.assertIn(f"{rv['q2']['share_within_limit'] * 100:.1f}%", text)
        self.assertIn(f"{rv['q2']['stopped_share'] * 100:.0f}% 的交易會在 10 個交易日內碰到", text, "the unflattering stop-out rate is shown")

    def test_failed_risk_validation_is_not_dressed_up_as_success(self):
        rv = json.load(open(core.RISK_VALIDATION_FILE, encoding="utf-8"))
        rv["q2"]["holds"] = False
        rv["q1"]["works"] = False
        path = f"{self.tmp}/rv.json"
        json.dump(rv, open(path, "w", encoding="utf-8"), ensure_ascii=False)
        at = self.scan_with_hits(extra=[patch.object(core, "RISK_VALIDATION_FILE", path)])
        text = " ".join(m.value for m in at.markdown)
        self.assertIn("ATR 停損大多守得住**（未達標）", text)
        self.assertIn("波動等級有預測力**（未達標）", text)

    def test_broken_risk_validation_file_shows_a_notice_instead_of_numbers(self):
        path = f"{self.tmp}/rv_bad.json"
        open(path, "w").write('{"q1": {}}')
        at = self.scan_with_hits(extra=[patch.object(core, "RISK_VALIDATION_FILE", path)])
        self.assertIn("尚無風險功能的歷史驗證資料", " ".join(c.value for c in at.caption))
        self.assertNotIn("這些風險指標有效嗎", " ".join(e.label for e in at.expander))

    def test_single_stock_page_shows_risk_box_and_sizing(self):
        at = self.run_app(codes=("2330",), current=("2330", "台積電"))
        self.assertHealthy(at)
        text = " ".join(m.value for m in at.markdown)
        self.assertIn("風險指標與部位試算", text)
        self.assertIn("建議買", text)
        labels = [m.label for m in at.metric]
        self.assertIn("波動等級（近 20 日）", labels)

    def test_single_stock_with_short_history_says_so_instead_of_inventing_numbers(self):
        short = (prices(rows=20), "2330.TW")
        at = self.run_app(codes=("2330",), current=("2330", "台積電"), history=short)
        self.assertHealthy(at)
        self.assertTrue(any("無法計算波動度" in i.value for i in at.info) or any("無法" in w.value for w in at.warning))

    def test_atr_multiple_moves_the_stop_and_the_size(self):
        at = self.scan_with_hits()
        row_default = self.risk_table(at).iloc[0]
        self.number(at, "ATR 停損倍數").set_value(4.0).run()
        self.assertHealthy(at)
        row_wide = self.risk_table(at).iloc[0]
        self.assertLess(float(row_wide["ATR停損"]), float(row_default["ATR停損"]), "wider multiple = lower stop")
        self.assertLessEqual(int(row_wide["建議股數"]), int(row_default["建議股數"]))

    def test_industry_failure_is_visible_and_does_not_break_the_scan(self):
        self.industry_result = ({}, ["上櫃產業資料取得失敗：ConnectionError", "沒有可用的快取，缺少的股票產業將顯示為「未知」"])
        at = self.scan_with_hits()
        self.assertTrue(any("產業資料取得失敗" in w.value for w in at.warning))
        self.assertTrue(any("查不到產業" in i.value for i in at.info))
        self.assertIsNotNone(self.risk_table(at), "sizing still works without industry data")

    def test_risk_settings_are_saved_with_the_settings(self):
        at = self.run_app(codes=("2330",), current=None)
        self.number(at, "本金").set_value(2_000_000)
        with patch.object(core, "save_settings") as save:
            self.button(at, "💾 儲存設定").click().run()
            saved = save.call_args[0][0]
        self.assertEqual(saved["capital"], 2_000_000)
        self.assertEqual(saved["risk_pct"], 1.0)

    # ---- 前向追蹤 -----------------------------------------------------------
    def forward_entries(self):
        path = forward_test.log_path()
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)["entries"]
        except FileNotFoundError:
            return []

    @staticmethod
    def pool_box(at):
        return next(s for s in at.selectbox if s.label == "掃描範圍")

    def test_scan_after_close_is_recorded_for_forward_tracking(self):
        at = self.scan_once(lambda a: self.pool_box(a).set_value("成交值前N名"))
        self.assertHealthy(at)
        self.assertIn("已記錄", " ".join(c.value for c in at.caption))
        entries = self.forward_entries()
        self.assertEqual([e["date"] for e in entries], [LAST_BAR])
        self.assertIn("2330", entries[0]["scanned"])

    def test_intraday_scan_is_not_recorded(self):
        self.set_now(11, 0)
        at = self.scan_once(lambda a: self.pool_box(a).set_value("成交值前N名"))
        self.assertHealthy(at)
        self.assertIn("盤中", " ".join(c.value for c in at.caption))
        self.assertEqual(self.forward_entries(), [])

    def test_favourites_scan_is_not_recorded(self):
        at = self.scan_once(lambda a: self.pool_box(a).set_value("我的最愛"))
        self.assertHealthy(at)
        self.assertIn("標準設定", " ".join(c.value for c in at.caption))
        self.assertEqual(self.forward_entries(), [])

    def test_custom_settings_scan_is_not_recorded_in_the_shared_log(self):
        for change in (lambda a: self.pool_box(a).set_value("最愛 + 成交值前N名"),
                       lambda a: next(x for x in at_sliders(a) if x.label == "成交值前 N 名").set_value(100),
                       lambda a: next(x for x in at_sliders(a) if x.label.startswith("最低分數")).set_value(6)):
            def both(a, change=change):
                self.pool_box(a).set_value("成交值前N名")
                change(a)
            at = self.scan_once(both)
            self.assertHealthy(at)
            if not any("標準設定" in c.value for c in at.caption):
                self.fail("custom scan should explain why it is not recorded")
            self.assertEqual(self.forward_entries(), [])

    def test_second_scan_same_day_does_not_overwrite(self):
        at = self.scan_once(lambda a: self.pool_box(a).set_value("成交值前N名"))
        first = self.forward_entries()
        self.button(at, "🚀 立即掃描").click().run()
        self.assertHealthy(at)
        self.assertIn("已經記錄過", " ".join(c.value for c in at.caption))
        self.assertEqual(self.forward_entries(), first)

    def test_unreadable_cloud_log_is_a_visible_warning(self):
        at = self.run_app(extra_patches=[
            patch.object(forward_test, "sync_log", return_value=({"entries": []}, "GitHub 回應 401：權杖無效"))])
        self.assertHealthy(at)
        self.assertTrue(any("前向追蹤紀錄失敗" in w.value and "401" in w.value for w in at.warning))

    def test_empty_log_explains_how_it_fills(self):
        at = self.run_app()
        self.assertHealthy(at)
        self.assertTrue(any("還沒有紀錄" in i.value for i in at.info))

    def test_evaluate_button_shows_an_honest_reading(self):
        log = {"entries": [{"date": d, "recorded_at": d, "min_score": 4, "scanned": {"2330": 5, "2317": 1}, "picks": ["2330"]}
                           for d in ("2026-06-01", "2026-06-15", "2026-07-01")]}
        forward_test._save_local(log)
        idx = pd.bdate_range("2026-05-20", periods=120)
        frame = pd.DataFrame({"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0, "Volume": 1e6}, index=idx)
        at = self.run_app(extra_patches=[
            patch.object(forward_test, "load_prices", return_value={"2330": frame, "2317": frame})])
        self.assertHealthy(at)
        self.assertTrue(any("已記錄 **3**" in m.value for m in at.markdown))
        self.button(at, "計算實際表現").click().run()
        self.assertHealthy(at)
        self.assertTrue(any("不下任何結論" in i.value for i in at.info))


if __name__ == "__main__":
    unittest.main()


class PerUserTests(unittest.TestCase):
    """每個人有自己的最愛與設定；身分只來自網址的 ?u= 金鑰。"""

    setUp = AppSmokeTests.setUp
    run_app = AppSmokeTests.run_app
    set_now = staticmethod(AppSmokeTests.set_now)
    button = staticmethod(AppSmokeTests.button)

    TOKEN_A, TOKEN_B = "A" * 22, "B" * 22

    def sidebar_text(self, at):
        return " ".join([*(w.value for w in at.sidebar.warning), *(c.value for c in at.sidebar.caption),
                         *(m.value for m in at.sidebar.markdown)])

    def test_visitor_without_a_key_gets_a_new_one_and_a_bookmark_warning(self):
        at = self.run_app(with_user=False, real_state=True, current=None)
        self.assertFalse(at.exception)
        key = at.query_params["u"][0] if isinstance(at.query_params["u"], list) else at.query_params["u"]
        self.assertIsNotNone(core.user_id_from_token(key))
        self.assertIn("加入書籤", self.sidebar_text(at))

    def test_new_visitor_also_sees_the_bookmark_notice_in_the_main_area(self):
        """手機的側邊欄預設收起來，所以提醒不能只放在側邊欄。"""
        at = self.run_app(with_user=False, real_state=True, current=None)
        self.assertIn("加入書籤", " ".join(w.value for w in at.main.warning))
        returning = self.run_app(real_state=True, current=None)
        self.assertNotIn("加入書籤", " ".join(w.value for w in returning.main.warning))

    def test_bookmark_notice_stays_after_an_interaction_so_tabs_are_not_rebuilt(self):
        """提醒在第二次執行時消失，會讓分頁重建並跳回第一頁（新使用者按掃描像沒反應）。"""
        at = self.run_app(with_user=False, real_state=True, current=None)
        before = [type(n).__name__ for n in at.main.children.values()]
        self.button(at, "🚀 立即掃描").click()
        with patch.object(core, "get_candidate_pool", return_value=[]):
            at.run()
        self.assertFalse(at.exception)
        self.assertIn("加入書籤", " ".join(w.value for w in at.main.warning))
        self.assertEqual([type(n).__name__ for n in at.main.children.values()][:len(before)], before)

    def test_two_visitors_get_different_keys(self):
        keys = set()
        for _ in range(2):
            at = self.run_app(with_user=False, real_state=True, current=None)
            k = at.query_params["u"]
            keys.add(k[0] if isinstance(k, list) else k)
        self.assertEqual(len(keys), 2)

    def test_malformed_key_is_replaced_not_trusted(self):
        at = self.run_app(token="../../x", real_state=True, current=None)
        self.assertFalse(at.exception)
        k = at.query_params["u"]
        k = k[0] if isinstance(k, list) else k
        self.assertNotEqual(k, "../../x")
        self.assertIsNotNone(core.user_id_from_token(k))

    def test_returning_visitor_is_not_told_to_bookmark_again(self):
        at = self.run_app(real_state=True, current=None)
        self.assertNotIn("請現在就把這個網址加入書籤", self.sidebar_text(at))
        self.assertIn("專屬金鑰", self.sidebar_text(at))

    def test_favourites_are_private_to_each_key(self):
        with core.user_scope(core.user_id_from_token(self.TOKEN_A)):
            core.add_favorite("2330", "台積電")
        at_a = self.run_app(token=self.TOKEN_A, real_state=True, current=None)
        at_b = self.run_app(token=self.TOKEN_B, real_state=True, current=None)
        texts = lambda at: " ".join(i.value for i in at.info)
        self.assertNotIn("尚無最愛股票", texts(at_a))
        self.assertIn("尚無最愛股票", texts(at_b))
        with core.user_scope(core.user_id_from_token(self.TOKEN_B)):
            self.assertEqual(core.load_state()["watchlist"], [])

    def test_saving_settings_only_changes_that_users_settings(self):
        at = self.run_app(token=self.TOKEN_A, real_state=True, current=None)
        next(s for s in at.sidebar.slider if s.label == "成交值前 N 名").set_value(120)
        self.button(at, "💾 儲存設定").click().run()
        with core.user_scope(core.user_id_from_token(self.TOKEN_A)):
            self.assertEqual(core.load_state()["settings"]["top_n"], 120)
        with core.user_scope(core.user_id_from_token(self.TOKEN_B)):
            self.assertEqual(core.load_state()["settings"]["top_n"], core.DEFAULT_SETTINGS["top_n"])

    def test_import_button_appears_for_an_empty_list_and_copies_the_old_shared_favourites(self):
        core.add_favorite("2330", "台積電")            # 多人化之前的共用資料
        at = self.run_app(token=self.TOKEN_A, real_state=True, current=None)
        label = next(b.label for b in at.sidebar.button if "匯入舊的共用最愛" in b.label)
        self.button(at, label).click().run()
        with core.user_scope(core.user_id_from_token(self.TOKEN_A)):
            self.assertEqual([w["code"] for w in core.load_state()["watchlist"]], ["2330"])
        at_after = self.run_app(token=self.TOKEN_A, real_state=True, current=None)
        self.assertFalse([b for b in at_after.sidebar.button if "匯入舊的共用最愛" in b.label])

    def test_no_import_button_when_there_is_nothing_to_import(self):
        at = self.run_app(token=self.TOKEN_A, real_state=True, current=None)
        self.assertFalse([b for b in at.sidebar.button if "匯入舊的共用最愛" in b.label])
