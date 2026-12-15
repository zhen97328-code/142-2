"""forward_test.py — 前向追蹤：記錄每次收盤後掃描的結果，事後用真實走勢檢驗。

歷史回測再嚴謹，都是「事後」挑參數、挑股票池。前向追蹤沒有這個問題：推薦當天就被寫下來，
之後不能改，等時間過去再看實際表現。

規則：
- 每個「資料日期」只記一筆，第一筆為準，之後不得覆蓋（不能事後修改推薦）。
- 只記收盤後的完整資料：盤中掃描得到的是還沒收完的 K 線，不記錄。
- 記錄的是「掃描到的全部股票與分數」和「達標的推薦」；基準是同一天掃描到的全部股票平均。
- 評估沿用回測的做法：訊號日隔天開盤進場、持有 N 個交易日、扣手續費/證交稅/滑價。
- 為了避免持有期重疊造成信賴區間過窄，評估時每筆至少間隔 N 個交易日。
- 資料同步到雲端的 forward_log.json（和最愛設定同一個資料分支）；因為是「只增不改、依日期取聯集」，
  任何時候合併都不會遺失紀錄。
"""
from __future__ import annotations

import dataclasses
import logging
import os
from datetime import datetime
from datetime import time as dtime

import numpy as np
import pandas as pd

import backtest_engine as be
import core
import remote_store

LOGGER = logging.getLogger("forward_test")
LOG_NAME = "forward_log.json"
RECORD_AFTER = dtime(13, 40)
SCHEMA_VERSION = 1
MIN_PERIODS_FOR_READING = 12   # 少於這個期數不下任何結論


def now_taipei() -> datetime:
    return datetime.now(core.TZ)


def log_path() -> str:
    return os.path.join(core.DATA_DIR, LOG_NAME)


# --------------------------------------------------------------------------
# 紀錄的產生
# --------------------------------------------------------------------------
def is_final_session_bar(data_date: str, now: datetime) -> bool:
    """資料日期那根 K 線是否已經收完（收完才可以當作訊號）。"""
    today = now.strftime("%Y-%m-%d")
    if data_date < today:
        return True
    if data_date == today:
        return now.weekday() < 5 and now.time() >= RECORD_AFTER
    return False


def make_entry(scan_df: pd.DataFrame, filters: dict, min_score: int, now: datetime) -> dict | None:
    """把一次掃描結果整理成一筆紀錄；沒有可用資料回傳 None。"""
    if scan_df is None or scan_df.empty:
        return None
    df = core.apply_scan_filters(scan_df, filters)
    if df.empty:
        return None
    data_date = str(df["date"].mode().iloc[0])
    df = df[df["date"] == data_date]           # 只留同一個資料日期的股票，避免混入舊資料
    scanned = {str(c): int(s) for c, s in zip(df["code"], df["score"])}
    return {
        "version": SCHEMA_VERSION, "date": data_date, "recorded_at": now.isoformat(timespec="seconds"),
        "min_score": int(min_score),
        "filters": {k: filters.get(k) for k in ("market", "min_price", "max_price", "min_avg_lots")},
        "scanned": scanned,
        "picks": sorted(c for c, s in scanned.items() if s >= min_score),
    }


def merge_logs(a: dict | None, b: dict | None) -> dict:
    """依資料日期取聯集；同一天兩邊都有時，記錄時間較早的為準（不可事後覆蓋）。"""
    merged: dict[str, dict] = {}
    for log in (a, b):
        for entry in (log or {}).get("entries", []):
            existing = merged.get(entry["date"])
            if existing is None or entry.get("recorded_at", "") < existing.get("recorded_at", ""):
                merged[entry["date"]] = entry
    return {"version": SCHEMA_VERSION, "entries": [merged[d] for d in sorted(merged)]}


# --------------------------------------------------------------------------
# 儲存（本機 + 雲端）
# --------------------------------------------------------------------------
def _remote():
    cfg = core._remote_config()
    return dataclasses.replace(cfg, path=LOG_NAME) if cfg else None


def load_local() -> dict:
    data = core._read_json(log_path())
    return data if isinstance(data, dict) and isinstance(data.get("entries"), list) else {"version": SCHEMA_VERSION, "entries": []}


def _save_local(log: dict) -> None:
    os.makedirs(core.DATA_DIR, exist_ok=True)
    core._write_json_if_changed(log_path(), log)


def sync_log() -> tuple[dict, str | None]:
    """取得合併後的完整紀錄（本機 ∪ 雲端），並把合併結果寫回兩邊。回傳 (紀錄, 錯誤訊息)。"""
    local = load_local()
    cfg = _remote()
    if cfg is None:
        return local, None
    try:
        remote, _sha = remote_store.fetch(cfg)
        merged = merge_logs(local, remote)
        if remote != merged:
            remote_store.push(cfg, merged)
    except Exception as exc:
        return local, core._safe_error(exc)
    _save_local(merged)
    return merged, None


def record_scan(scan_df: pd.DataFrame, filters: dict, min_score: int, now: datetime | None = None) -> tuple[str, str]:
    """記錄這次掃描。回傳 (狀態, 訊息)；狀態為 recorded / exists / skipped / local_only。永遠不丟例外。"""
    try:
        now = now or now_taipei()
        entry = make_entry(scan_df, filters, min_score, now)
        if entry is None:
            return "skipped", "沒有可記錄的掃描結果。"
        if not is_final_session_bar(entry["date"], now):
            return "skipped", f"{entry['date']} 的資料還是盤中（尚未收盤），不納入前向追蹤。"
        log, error = sync_log()
        if any(e["date"] == entry["date"] for e in log["entries"]):
            return "exists", f"{entry['date']} 已經記錄過，不會覆蓋。"
        merged = merge_logs(log, {"entries": [entry]})
        _save_local(merged)
        if error:  # 讀不到雲端時絕不寫入，避免蓋掉雲端既有紀錄；下次成功同步時會自動補上傳
            return "local_only", f"已記錄在本機，但讀取雲端紀錄失敗（雲端未被改動）：{error}"
        cfg = _remote()
        if cfg is not None:
            try:
                remote_store.push(cfg, merged)
            except Exception as exc:
                return "local_only", f"已記錄在本機，但同步到雲端失敗：{core._safe_error(exc)}"
        return "recorded", f"已記錄 {entry['date']} 的掃描結果（{len(entry['scanned'])} 檔、推薦 {len(entry['picks'])} 檔），供日後追蹤。"
    except Exception as exc:  # 記錄失敗不能影響掃描本身
        LOGGER.warning("前向追蹤記錄失敗：%s", exc)
        return "local_only", f"前向追蹤記錄失敗：{type(exc).__name__}"


# --------------------------------------------------------------------------
# 事後評估
# --------------------------------------------------------------------------
def entry_start(log: dict) -> str:
    """抓價格要從最早一筆紀錄往前留一點空間開始。"""
    dates = [e["date"] for e in log.get("entries", [])]
    return (pd.Timestamp(min(dates)) - pd.Timedelta(days=10)).strftime("%Y-%m-%d") if dates else ""


def load_prices(codes, start: str, fetch_one=None, workers: int = 8) -> dict:
    """平行抓一批股票的價格；抓不到的股票不在回傳結果裡（evaluate 會把它們算進「無法評估」）。"""
    from concurrent.futures import ThreadPoolExecutor

    fetch_one = fetch_one or core.fetch_tw_stock_df

    def one(code):
        try:
            df, _ = fetch_one(code, start)
        except Exception as exc:  # 單一股票失敗不影響其他
            LOGGER.warning("%s 價格取得失敗：%s", code, exc)
            return code, None
        if df is None or df.empty:
            return code, None
        index = pd.DatetimeIndex(df.index)
        if index.tz is not None:
            index = index.tz_localize(None)
        df = df.copy()
        df.index = index.normalize()
        return code, df

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return {code: df for code, df in pool.map(one, list(codes)) if df is not None}


def evaluate(log: dict, fetch, horizon: int = 10, cost: be.CostModel | None = None) -> dict:
    """計算推薦 vs 同日全部掃描股票的實際淨報酬。

    fetch(code) 回傳該股票價格 DataFrame（或空表）。尚未滿 horizon 個交易日的紀錄列為 pending。
    """
    cost = cost or be.CostModel()
    entries = log.get("entries", [])
    codes = sorted({c for e in entries for c in e.get("scanned", {})})
    frames = {}
    for code in codes:
        frame = fetch(code)
        if frame is not None and not frame.empty:
            frames[code] = frame

    sessions = sorted({d.normalize() for f in frames.values() for d in pd.DatetimeIndex(f.index).tz_localize(None)}
                      if frames else [])
    position = {d: i for i, d in enumerate(sessions)}

    rows, pending, unusable = [], 0, 0
    for entry in entries:
        ts = pd.Timestamp(entry["date"])
        pick_returns, base_returns, incomplete = [], [], 0
        for code in entry["scanned"]:
            frame = frames.get(code)
            if frame is None:
                continue
            trade = be.simulate_trade(frame, ts, horizon, None, cost)
            if trade["status"] == "incomplete":
                incomplete += 1
            elif trade["status"] == "filled":
                base_returns.append(trade["net_return"])
                if code in entry["picks"]:
                    pick_returns.append(trade["net_return"])
        if not base_returns:
            pending += 1 if incomplete else 0
            unusable += 0 if incomplete else 1
            continue
        if not pick_returns:
            unusable += 1                      # 那天沒有達標推薦，或推薦都買不到
            continue
        rows.append({"date": entry["date"], "picks": float(np.mean(pick_returns)), "baseline": float(np.mean(base_returns)),
                     "n_picks": len(pick_returns), "n_scanned": len(base_returns)})

    spaced, last_pos = [], None
    for row in rows:                           # 持有期不重疊：兩筆之間至少相隔 horizon 個交易日
        pos = position.get(pd.Timestamp(row["date"]))
        if pos is None:
            continue
        if last_pos is None or pos - last_pos >= horizon:
            spaced.append(row)
            last_pos = pos
    frame = pd.DataFrame(spaced, columns=["date", "picks", "baseline", "n_picks", "n_scanned"])
    diff = frame["picks"] - frame["baseline"]
    per_year = 252 / horizon
    return {
        "horizon": horizon, "recorded_days": len(entries), "evaluated_days": len(rows),
        "periods": len(frame), "pending": pending, "unusable": unusable, "table": frame,
        "picks_summary": be.summarize_periods(frame["picks"], per_year) if len(frame) else {},
        "baseline_summary": be.summarize_periods(frame["baseline"], per_year) if len(frame) else {},
        "diff": be.paired_bootstrap(diff), "enough": len(frame) >= MIN_PERIODS_FOR_READING,
    }


def reading(result: dict) -> str:
    """把評估結果寫成一句誠實的白話。"""
    if result["periods"] == 0:
        return (f"已記錄 {result['recorded_days']} 天，但還沒有滿 {result['horizon']} 個交易日可以評估的紀錄。")
    if not result["enough"]:
        return (f"目前只有 {result['periods']} 個互不重疊的評估期，少於 {MIN_PERIODS_FOR_READING} 期，"
                "樣本太少，不下任何結論（下表僅供參考）。")
    box = result["diff"]
    if box["ci_low"] > 0:
        return "推薦明顯優於同日全部掃描股票的平均（95% 區間全在 0 之上）；仍需要更長期間確認。"
    if box["ci_high"] < 0:
        return "推薦明顯劣於同日全部掃描股票的平均（95% 區間全在 0 之下）。"
    return "推薦與同日全部掃描股票的平均沒有可辨識的差異（95% 區間包含 0）。"
