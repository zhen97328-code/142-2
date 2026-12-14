"""Expanded-universe, cost-aware validation of the stock-selection strategies.

Compares, on one disclosed universe and the same observations:

  universe  equal-weight every eligible stock (the "did picking help at all?" baseline)
  S0        technical score only
  S1        technical + same-day institutional score      (the current live ranking)
  S2        S1 + institutional-trend shadow score          (experimental, weight 1)
  WF        S1 + trend with a weight chosen by walk-forward (only past dates)

PRE-REGISTERED (fixed before looking at results; everything else is sensitivity):
  primary spec  = hold 10 sessions, no stop, top 5, default Taiwan costs.
  trend is only called "supported" if the primary S2-S1 paired bootstrap interval
  lies entirely above zero AND the walk-forward result also beats S1 out of sample.
  Otherwise it stays Shadow Only.

KNOWN LIMITS (also written into the report): the universe is chosen with today's
knowledge (survivorship / selection bias), only ~2 years of one market regime are
covered, and locked limit-down exits are not modelled.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import backtest_engine as be  # noqa: E402
import core  # noqa: E402
import institutional_history as history  # noqa: E402
from market_calendar import filter_market_frame  # noqa: E402
from scripts.backtest_institutional_trend import trend_shadow_score  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger("validate")

# Liquid names across sectors, picked without looking at any returns. Market
# (上市/上櫃) is taken from whichever Yahoo suffix returns data. Unavailable
# tickers are dropped *and listed in the report*; too many drops abort the run.
UNIVERSE = [
    # 上市
    "2330", "2317", "2454", "2881", "2882", "2308", "2303", "2382", "2891", "3231",
    "2412", "1301", "1303", "2002", "2603", "2609", "2615", "2884", "2885", "2886",
    "2892", "2880", "2883", "5880", "2357", "2379", "3008", "3034", "3045", "3711",
    "2327", "2345", "2353", "2356", "2376", "2377", "2395", "2408", "2301", "2324",
    "2344", "2360", "2449", "2451", "3037", "3443", "3661", "4938", "6669", "1216",
    "1101", "1102", "2105", "2207", "2610", "2618", "5871", "9904", "2887", "2890",
    "2801", "2812", "1326", "1402", "2915", "2912",
    # 上櫃
    "6488", "5274", "8299", "3105", "5347", "6147", "6187", "3529", "3374", "6510",
    "3293", "3260", "8069", "5483", "6223", "3081", "4968", "6446", "6182", "3289",
    "3680", "6121", "6533", "6472", "3324",
]

LOOKBACK_DAYS = int(os.environ.get("VALIDATION_LOOKBACK_DAYS", "600"))
SIGNAL_SPACING = 10  # sessions between signal dates -> non-overlapping for horizons <= 10
FIRST_SIGNAL_INDEX = 24  # needs >= 25 bars of price history and a full 20-session window
TOP_N = 5
MIN_ELIGIBLE_PER_DATE = 10
HORIZONS = (5, 10, 20)
STOPS = (None, 0.08)
PRIMARY = (10, None)
TREND_WEIGHTS = (0, 0.5, 1, 2)
WINDOW = 20
# 技術面分數拆解：討論期／保留期的切法事先固定（依日期先後，前 2/3 與後 1/3），不依結果調整
HOLDOUT_FRACTION = 1 / 3
# 各項分數預期的方向：加分項預期報酬較高(+1)、扣分項預期較低(-1)；與 core 的分數正負號一致（有測試）
EXPECTED_DIRECTION = {"trend_alignment": 1.0, "today_volume_signal": 1.0, "recent_surge": 1.0,
                      "near_10d_high": 1.0, "overextension": -1.0}
MIN_GROUP = 3  # 每期「有該項/沒有該項」兩組至少各幾檔，否則該期不計
MIN_RETAINED_RATIO = 0.85
MAX_SUSPECTED_CLOSURES = 3
COST = be.CostModel()
MARKETS = ("上市", "上櫃")


def cfg_col(horizon, stop):
    return f"net_h{horizon}_s{int(round((stop or 0) * 100))}"


CONFIGS = [(h, s) for h in HORIZONS for s in STOPS]


# --------------------------------------------------------------------------
# Data preparation
# --------------------------------------------------------------------------
def normalise_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    index = pd.DatetimeIndex(frame.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    frame.index = index.normalize()
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    return filter_market_frame(frame)


def load_prices(codes, start):
    frames, meta, dropped = {}, {}, []
    for code in codes:
        raw, symbol = core.fetch_tw_stock_df(code, start)
        if raw.empty or symbol is None:
            dropped.append((code, "沒有價格資料"))
            continue
        frame = normalise_frame(raw)
        if len(frame) < 60:
            dropped.append((code, f"價格資料只有 {len(frame)} 筆"))
            continue
        frames[code] = frame
        meta[code] = {"market": "上櫃" if symbol.endswith(".TWO") else "上市", "symbol": symbol}
    return frames, meta, dropped


def build_calendar(frames, meta, coverage=0.8):
    """Sessions = dates on which at least ``coverage`` of a market's stocks have a bar."""
    per_market = {}
    for market in MARKETS:
        codes = [c for c in frames if meta[c]["market"] == market]
        if not codes:
            continue
        counts = Counter(d for c in codes for d in frames[c].index)
        per_market[market] = {d.date() for d, n in counts.items() if n >= coverage * len(codes)}
    if not per_market:
        return []
    common = set.intersection(*per_market.values())
    return sorted(common)


def choose_signal_dates(cal, first_index=FIRST_SIGNAL_INDEX, spacing=SIGNAL_SPACING,
                        min_forward=min(HORIZONS)):
    return [cal[i] for i in range(first_index, len(cal) - min_forward, spacing)]


def needed_days(cal, signal_dates, window=WINDOW):
    position = {d: i for i, d in enumerate(cal)}
    days = set()
    for t in signal_dates:
        i = position[t]
        days.update(cal[i - window + 1:i + 1])
    return sorted(days)


def fetch_institutional(cal, markets, repair_cooldown=15.0):
    """Fetch whole-market reports for every needed (market, day).

    Days on which *both* exchanges answer with a non-transient "no report" are
    treated as suspected non-trading days (e.g. an emergency closure that the price
    vendor still lists) and removed from the calendar, loudly. Any other failure
    aborts: missing institutional data is never filled in.
    """
    results = {m: {} for m in markets}
    removed = []
    for _ in range(MAX_SUSPECTED_CLOSURES + 1):
        signal_dates = choose_signal_dates(cal)
        days = needed_days(cal, signal_dates)
        for market in markets:
            todo = [d for d in days if not results[market].get(d, {}).get("ok")]
            if todo:
                LOGGER.info("%s 抓取 %s 個交易日的法人日報", market, len(todo))
                results[market].update(history.fetch_market_days(
                    market, todo, repair_cooldown=repair_cooldown))
        failures = {(m, d): results[m][d] for m in markets for d in days
                    if not results[m][d]["ok"]}
        if not failures:
            return cal, signal_dates, results, removed
        failed_days = {d for _, d in failures}
        suspects = [d for d in failed_days
                    if all((m, d) in failures and not failures[(m, d)].get("retryable")
                           for m in markets)]
        other = [(m, d) for (m, d) in failures if d not in suspects]
        if other or not suspects or len(removed) + len(suspects) > MAX_SUSPECTED_CLOSURES:
            detail = "；".join(f"{m} {d}：{r['error']}" for (m, d), r in sorted(failures.items())[:10])
            raise RuntimeError(f"法人日報有無法補齊的缺漏，拒絕在不完整資料上回測：{detail}")
        for d in sorted(suspects):
            LOGGER.warning("%s 兩個市場都沒有法人日報，視為疑似休市日並自日曆移除", d)
            removed.append(d)
        cal = [d for d in cal if d not in set(suspects)]
    raise RuntimeError("疑似休市日過多，中止")


# --------------------------------------------------------------------------
# Observations
# --------------------------------------------------------------------------
def tech_features(history_frame):
    """(technical score, 20-day average volume, {component: points}) using the live scoring code."""
    if len(history_frame) < 25:
        return None
    last_bar = pd.Timestamp(history_frame.index[-1])
    try:
        analysis = core.compute_technical_analysis(history_frame, vol_multiplier=2.0, as_of=last_bar)
    except ValueError:
        return None
    score, _ = core.technical_signal_score(analysis)
    components = {k: pts for k, pts, _ in core.technical_signal_components(analysis)}
    return score, float(analysis["latest_vol_ma20"]), components


def build_observations(frames, meta, cal, signal_dates, results):
    """One row per (signal date, eligible stock) with scores and net trade returns."""
    position = {d: i for i, d in enumerate(cal)}
    rows, exclusions = [], Counter()
    trade_status = Counter()
    for t in signal_dates:
        i = position[t]
        window_days = cal[i - WINDOW + 1:i + 1]
        ts = pd.Timestamp(t)
        for code, frame in frames.items():
            market = meta[code]["market"]
            hit = frame.index.searchsorted(ts)
            if hit >= len(frame) or frame.index[hit] != ts:
                exclusions["沒有訊號日價格"] += 1
                continue
            features = tech_features(frame.iloc[:hit + 1])
            if features is None:
                exclusions["技術面歷史不足"] += 1
                continue
            tech, vol20, components = features
            if vol20 < core.MIN_AVG_VOLUME:
                exclusions["流動性不足(均量<50萬股)"] += 1
                continue
            record = results[market][t]["records"].get(code)
            if not record:
                exclusions["當日沒有法人資料列"] += 1
                continue
            daily = core.institutional_signal_score(record["total"], vol20)[0]
            by_day = {d: results[market][d]["records"] for d in window_days}
            trend_summary = history.summarize_trend(by_day, code, required_sessions=WINDOW)
            trend = None
            if trend_summary.get("status") == "合格":
                trend = trend_shadow_score(trend_summary, vol20)
            if trend is None:
                exclusions["20日法人資料不完整"] += 1
                continue
            row = {"date": t.isoformat(), "code": code, "market": market,
                   "tech": tech, "daily_inst": daily, "trend": trend,
                   **{f"c_{k}": components.get(k, 0) for k in core.TECH_COMPONENT_LABELS}}
            for horizon, stop in CONFIGS:
                trade = be.simulate_trade(frame, ts, horizon, stop, COST)
                trade_status[(horizon, stop, trade["status"])] += 1
                row[cfg_col(horizon, stop)] = trade.get("net_return", np.nan)
            rows.append(row)
    obs = pd.DataFrame(rows)
    if not obs.empty:
        counts = obs.groupby("date")["code"].transform("count")
        thin = sorted(obs.loc[counts < MIN_ELIGIBLE_PER_DATE, "date"].unique())
        if thin:
            exclusions[f"合格股票少於 {MIN_ELIGIBLE_PER_DATE} 檔的日期(整日剔除)"] += len(thin)
            obs = obs[counts >= MIN_ELIGIBLE_PER_DATE].reset_index(drop=True)
    return obs, exclusions, trade_status


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
STRATEGIES = {
    "全樣本平均": None,
    "S0 技術面": lambda o: o["tech"],
    "S1 技術面+當日法人(現行)": lambda o: o["tech"] + o["daily_inst"],
    "S2 S1+法人趨勢(權重1)": lambda o: be.weighted_score(o, 1.0),
}
PAIRS = [
    ("S1 技術面+當日法人(現行)", "全樣本平均"),
    ("S1 技術面+當日法人(現行)", "S0 技術面"),
    ("S2 S1+法人趨勢(權重1)", "S1 技術面+當日法人(現行)"),
    ("S2 S1+法人趨勢(權重1)", "全樣本平均"),
]


def evaluate(obs: pd.DataFrame) -> dict:
    out = {}
    all_dates = sorted(obs["date"].unique())
    for horizon, stop in CONFIGS:
        col = cfg_col(horizon, stop)
        # keep periods non-overlapping: every 2nd date when the hold exceeds the spacing
        step = 1 if horizon <= SIGNAL_SPACING else 2
        dates = all_dates[::step]
        per_year = 252 / (SIGNAL_SPACING * step)
        sub = obs[obs["date"].isin(dates)]
        series = {name: [] for name in STRATEGIES}
        for d in dates:
            day = sub[sub["date"] == d]
            for name, fn in STRATEGIES.items():
                if fn is None:
                    values = day[col].dropna()
                    series[name].append(float(values.mean()) if len(values) else np.nan)
                else:
                    series[name].append(be.period_return(day, fn(day), col, TOP_N))
        frame = pd.DataFrame(series, index=dates)
        wf = be.walk_forward_weights(sub, col, TREND_WEIGHTS, TOP_N, min_train=6)
        summaries = {n: be.summarize_periods(frame[n], per_year) for n in frame.columns}
        pairs = {(a, b): be.paired_bootstrap(frame[a] - frame[b]) for a, b in PAIRS}
        wf_block = None
        if len(wf):
            oos = frame.loc[wf["date"]]
            wf_series = pd.Series(wf["return"].to_numpy(), index=wf["date"])
            wf_block = {
                "n": len(wf), "weights": Counter(wf["chosen_weight"]),
                "wf": be.summarize_periods(wf_series, per_year),
                "s1": be.summarize_periods(oos["S1 技術面+當日法人(現行)"], per_year),
                "diff_vs_s1": be.paired_bootstrap(
                    wf_series - oos["S1 技術面+當日法人(現行)"]),
            }
        out[(horizon, stop)] = {"series": frame, "summaries": summaries,
                                "pairs": pairs, "wf": wf_block, "per_year": per_year}
    return out


def decompose(obs: pd.DataFrame, horizon=PRIMARY[0], stop=PRIMARY[1],
              holdout_fraction=HOLDOUT_FRACTION) -> dict:
    """技術面各組成項目單獨有沒有用（探索性，結果只當假說）。

    每個交易日，比較「有該項得分/扣分」與「沒有」兩組股票的平均淨報酬，差異乘上該項分數的
    正負號（加分項期望為正、扣分項期望為負），得到「方向正確時為正」的每期優勢，再對日期做
    bootstrap。日期依先後切成討論期與保留期，切法事先固定；只有兩段都顯示優勢才算一致。
    """
    col = cfg_col(horizon, stop)
    all_dates = sorted(obs["date"].unique())
    step = 1 if horizon <= SIGNAL_SPACING else 2
    dates = all_dates[::step]
    cut = len(dates) - int(round(len(dates) * holdout_fraction))
    split = {"討論期": dates[:cut], "保留期": dates[cut:]}
    out = {"split": {k: (v[0], v[-1], len(v)) if v else None for k, v in split.items()}, "components": {}}
    for key in core.TECH_COMPONENT_LABELS:
        column = f"c_{key}"
        sign = EXPECTED_DIRECTION[key]
        per_date = {}
        for d in dates:
            day = obs[(obs["date"] == d)].dropna(subset=[col])
            has, lacks = day[day[column] != 0][col], day[day[column] == 0][col]
            per_date[d] = (sign * (has.mean() - lacks.mean())
                           if len(has) >= MIN_GROUP and len(lacks) >= MIN_GROUP else np.nan)
        series = pd.Series(per_date)
        share = float((obs[column] != 0).mean())
        entry = {"sign": sign, "share_with": share}
        for name, ds in split.items():
            entry[name] = be.paired_bootstrap(series.reindex(ds))
        entry["consistency"] = decomposition_label(entry["討論期"], entry["保留期"])
        out["components"][key] = entry
    return out


def decomposition_label(discovery: dict, holdout: dict) -> str:
    if discovery["n"] < 2 or holdout["n"] < 2:
        return "樣本不足"
    if discovery["ci_low"] > 0 and holdout["ci_low"] > 0:
        return "兩段皆顯示正向優勢（假說，待更多資料確認）"
    if discovery["ci_high"] < 0 and holdout["ci_high"] < 0:
        return "兩段皆顯示反向（此項可能無益或有害）"
    return "無法判斷（區間包含 0 或兩段不一致）"


def verdict(result: dict) -> tuple[str, str]:
    primary = result[PRIMARY]
    s2_vs_s1 = primary["pairs"][("S2 S1+法人趨勢(權重1)", "S1 技術面+當日法人(現行)")]
    wf = primary["wf"]
    wf_ok = bool(wf and wf["diff_vs_s1"]["ci_low"] > 0)
    if s2_vs_s1["ci_low"] > 0 and wf_ok:
        return "有證據支持", "主要規格與前進式驗證的差異區間都在 0 之上；仍需更長期間與樣本外確認，才可考慮納入排名。"
    if s2_vs_s1["ci_high"] < 0:
        return "較差", "主要規格下加入法人趨勢明顯劣於現行做法；維持 Shadow Only。"
    return "證據不足", "差異區間包含 0 或前進式驗證未優於現行做法；維持 Shadow Only，不納入正式排名。"


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def pct(x, digits=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{digits}f}%"


def num(x, digits=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return "∞" if np.isinf(x) else f"{x:.{digits}f}"


def ci_text(b):
    if not b or b["n"] < 2:
        return "樣本不足"
    return f"{pct(b['mean'])}（95% 區間 {pct(b['ci_low'])} ~ {pct(b['ci_high'])}，n={b['n']}）"


def render_decomposition(dec: dict) -> list[str]:
    lines = ["## 技術面分數拆解（探索性；結果只當假說，不改變現行排名）", "",
             "每個交易日比較「有該項」與「沒有該項」的股票平均淨報酬（持有 "
             f"{PRIMARY[0]} 個交易日、已扣成本），乘上該項分數的正負號，所以**正值代表該項的方向是對的**。"
             f"每期兩組至少各 {MIN_GROUP} 檔才計入。日期先依先後切成討論期與保留期（切法事先固定）。", ""]
    for name, box in dec["split"].items():
        lines.append(f"- {name}：" + (f"{box[0]} ~ {box[1]}，{box[2]} 期" if box else "無資料"))
    lines += ["", "| 項目 | 持有該項的比例 | 討論期優勢 | 保留期優勢 | 判讀 |", "|---|---|---|---|---|"]
    for key, e in dec["components"].items():
        lines.append(f"| {core.TECH_COMPONENT_LABELS[key]} | {pct(e['share_with'], 0)} | "
                     f"{ci_text(e['討論期'])} | {ci_text(e['保留期'])} | {e['consistency']} |")
    lines += ["", "注意：各項彼此相關（例如放量收紅常伴隨逼近高點），單項差異不等於該項獨立貢獻；"
              "這裡同時檢查 5 個項目，偶然出現一項「顯著」並不稀奇。除非兩段都一致且之後的新資料再次確認，"
              "否則不應據此調整權重。", ""]
    return lines


def render_report(ctx: dict, result: dict) -> str:
    label, why = verdict(result)
    lines = ["# 選股策略驗證報告（含成本、滑價、前進式驗證）", ""]
    lines += [f"產生時間：{ctx['generated']}", "",
              f"## 結論：法人趨勢 → **{label}**", "", why, ""]
    lines += ["## 設定（事先固定，不因結果調整）", "",
              f"- 主要規格：持有 {PRIMARY[0]} 個交易日、{'無停損' if PRIMARY[1] is None else '停損'}、取前 {TOP_N} 名。",
              f"- 成本：手續費 {COST.commission_rate:.4%}/邊、證交稅 {COST.tax_rate:.2%}（賣出）、滑價 {COST.slippage_rate:.2%}/邊；"
              f"來回約 {pct(COST.round_trip_estimate())}。",
              "- 進場：訊號日隔天開盤價（訊號用收盤後資訊）；鎖死漲停開盤視為買不到並略過。",
              f"- 停損敏感度：固定 {int(STOPS[1] * 100)}%；跳空跌破以開盤價出場。",
              f"- 訊號日：每 {SIGNAL_SPACING} 個交易日一次；持有超過 {SIGNAL_SPACING} 日者只取隔一期，以維持期間互不重疊。",
              f"- 法人趨勢權重前進式驗證候選：{list(TREND_WEIGHTS)}，只用「當期之前」的資料選權重。", ""]
    lines += ["## 樣本", "",
              f"- 股票池 {ctx['universe_requested']} 檔，實際可用 {ctx['universe_used']} 檔"
              f"（上市 {ctx['n_listed']}、上櫃 {ctx['n_otc']}）。",
              f"- 無法取得而剔除：{ctx['dropped_text']}",
              f"- 訊號日 {ctx['n_signal_dates']} 個（{ctx['first_date']} ~ {ctx['last_date']}），有效觀察值 {ctx['n_obs']} 筆。",
              f"- 疑似休市日（兩市場皆無法人日報而自日曆移除）：{ctx['removed_text']}",
              "- 觀察值排除原因：" + ("；".join(f"{k} {v}" for k, v in ctx["exclusions"].items()) or "無"), ""]
    primary = result[PRIMARY]
    lines += ["## 主要規格結果", "",
              "| 策略 | 期數 | 每期平均淨報酬 | 中位數 | 勝率 | 累積 | 最大回撤 | 年化夏普 |",
              "|---|---|---|---|---|---|---|---|"]
    for name, s in primary["summaries"].items():
        lines.append(f"| {name} | {s.get('periods', 0)} | {pct(s.get('mean'))} | {pct(s.get('median'))} | "
                     f"{pct(s.get('win_rate'), 0)} | {pct(s.get('cumulative'))} | {pct(s.get('max_drawdown'))} | "
                     f"{num(s.get('sharpe_annualised'))} |")
    lines += ["", "### 配對差異（逐期相減，bootstrap 95% 區間）", ""]
    for (a, b), box in primary["pairs"].items():
        lines.append(f"- {a} − {b}：{ci_text(box)}；差異為正的機率 {pct(box['p_better'], 0)}")
    wf = primary["wf"]
    lines += ["", "### 前進式驗證（逐期只用過去資料選法人趨勢權重）", ""]
    if wf:
        weights = "、".join(f"權重 {k}：{v} 期" for k, v in sorted(wf["weights"].items()))
        lines += [f"- 樣本外期數 {wf['n']}；被選用的權重：{weights}",
                  f"- 前進式策略每期平均 {pct(wf['wf'].get('mean'))}，同期 S1 為 {pct(wf['s1'].get('mean'))}",
                  f"- 前進式 − S1：{ci_text(wf['diff_vs_s1'])}"]
    else:
        lines.append("- 期數不足以進行前進式驗證。")
    lines += ["", "## 敏感度分析（非主要規格，僅供檢視結論是否穩健）", "",
              "| 持有日數 | 停損 | S1−全樣本 | S2−S1 | 前進式−S1 |", "|---|---|---|---|---|"]
    for (h, s), r in result.items():
        s1u = r["pairs"][("S1 技術面+當日法人(現行)", "全樣本平均")]
        s2s1 = r["pairs"][("S2 S1+法人趨勢(權重1)", "S1 技術面+當日法人(現行)")]
        wfd = r["wf"]["diff_vs_s1"] if r["wf"] else None
        lines.append(f"| {h}{' ★' if (h, s) == PRIMARY else ''} | {'無' if s is None else f'{int(s * 100)}%'} | "
                     f"{ci_text(s1u)} | {ci_text(s2s1)} | {ci_text(wfd) if wfd else 'n/a'} |")
    lines += ["", "★ 為主要規格。", ""]
    if ctx.get("decomposition"):
        lines += render_decomposition(ctx["decomposition"])
    lines += ["## 限制（請一併閱讀）", "",
              "- **存活者／選樣偏差**：股票池以今日的認知挑選，已下市或表現差而不再熱門者不在其中。"
              "全樣本平均與策略共用同一偏差，相對比較受影響較小，但絕對報酬不可直接當作實盤預期。",
              "- **樣本期間短**：約兩年、同一段市場環境；不同行情（空頭、盤整）下結果可能不同。",
              "- **期數有限**：每個規格只有數十期，信賴區間寬是正常的，區間包含 0 代表「無法判斷」而非「確定沒用」。",
              "- **同時多組比較**：敏感度表有多個組合，其中任何單一組合偶然顯著都不代表有效；結論只依主要規格。",
              "- 未模擬鎖死跌停時的出場困難；收盤價為還原權值價格。", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------
def main():
    start = (datetime.now(core.TZ) - timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    frames, meta, dropped = load_prices(UNIVERSE, start)
    retained = len(frames) / len(UNIVERSE)
    LOGGER.info("可用股票 %s/%s；剔除：%s", len(frames), len(UNIVERSE), dropped)
    if retained < MIN_RETAINED_RATIO:
        raise RuntimeError(
            f"可用股票只有 {len(frames)}/{len(UNIVERSE)}，低於 {MIN_RETAINED_RATIO:.0%}，樣本被縮小太多，中止。"
            f"剔除清單：{dropped}")
    markets = [m for m in MARKETS if any(v["market"] == m for v in meta.values())]
    cal = build_calendar(frames, meta)
    if len(cal) < FIRST_SIGNAL_INDEX + 2 * SIGNAL_SPACING:
        raise RuntimeError(f"共同交易日只有 {len(cal)} 天，不足以回測")
    cal, signal_dates, results, removed = fetch_institutional(cal, markets)
    LOGGER.info("訊號日 %s 個：%s ~ %s", len(signal_dates), signal_dates[0], signal_dates[-1])
    obs, exclusions, trade_status = build_observations(frames, meta, cal, signal_dates, results)
    if obs.empty:
        raise RuntimeError("沒有任何有效觀察值，回測中止，不產生結論")
    result = evaluate(obs)

    ctx = {
        "generated": datetime.now(core.TZ).strftime("%Y-%m-%d %H:%M"),
        "universe_requested": len(UNIVERSE), "universe_used": len(frames),
        "n_listed": sum(v["market"] == "上市" for v in meta.values()),
        "n_otc": sum(v["market"] == "上櫃" for v in meta.values()),
        "dropped_text": "、".join(f"{c}（{r}）" for c, r in dropped) or "無",
        "removed_text": "、".join(d.isoformat() for d in removed) or "無",
        "n_signal_dates": obs["date"].nunique(), "n_obs": len(obs),
        "first_date": obs["date"].min(), "last_date": obs["date"].max(),
        "exclusions": dict(exclusions),
        "decomposition": decompose(obs),
    }
    report = render_report(ctx, result)
    Path("strategy_validation_report.md").write_text(report, encoding="utf-8")
    obs.to_csv("strategy_validation_observations.csv", index=False, encoding="utf-8-sig")
    periods = pd.concat({f"h{h}_s{int(round((s or 0) * 100))}": r["series"]
                         for (h, s), r in result.items()}, names=["config", "date"])
    periods.to_csv("strategy_validation_period_returns.csv", encoding="utf-8-sig")
    status = {f"h{h}_s{int(round((s or 0) * 100))}_{k}": v for (h, s, k), v in sorted(
        trade_status.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0, kv[0][2]))}
    print("TRADE_STATUS:", json.dumps(status, ensure_ascii=False, sort_keys=True))
    print("INSTITUTIONAL_FETCH_STATS:", json.dumps(history.fetch_stats(), sort_keys=True))
    print(report)


if __name__ == "__main__":
    main()
