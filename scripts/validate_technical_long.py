"""Long-history validation of the technical score across market regimes.

Why this exists: the first validation covered ~19 months of one bull market and a
universe hand-picked with today's knowledge. Here the technical score (the only part of
the live ranking that needs prices alone) is tested over several years, including the
2022 bear market, on a universe that is re-formed at every signal date.

  universe  every eligible stock on the date (equal weight): "did picking help at all?"
  S0        top-5 by the live technical score (core.technical_signal_score)

Not covered (stated in the report): the institutional part of the live score, because
official institutional reports for several years are too slow and fragile to fetch here.

PRE-REGISTERED before the first run (everything else is sensitivity):
  * primary spec: hold 10 sessions, no stop, top 5, default Taiwan costs, signal every
    10 sessions, tradable universe = the 100 most liquid stocks (20-day turnover) among
    the candidates *as of that date*, with the live minimum-volume floor.
  * regime on a date = 多頭 if the TAIEX closes above its own 200-day average on that
    date, otherwise 弱勢. Only information up to that date is used.
  * verdict "有證據支持" needs: S0-universe interval entirely above 0 overall AND a
    positive mean in *both* regimes AND at least MIN_REGIME_PERIODS periods in each.
    "較差" if the overall interval is entirely below 0. Otherwise "證據不足".

KNOWN LIMITS (also written into the report): candidates are today's most-traded stocks,
so stocks that were delisted or faded away are missing (survivorship bias; the
point-in-time liquidity ranking removes only part of the selection effect); prices are
dividend-adjusted vendor data; locked limit-down exits are not modelled.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import backtest_engine as be  # noqa: E402
import core  # noqa: E402
from scripts import validate_strategies as v  # noqa: E402

LOGGER = logging.getLogger("validate_long")

LOOKBACK_DAYS = int(os.environ.get("LONG_VALIDATION_LOOKBACK_DAYS", "730"))
N_CANDIDATES = int(os.environ.get("LONG_VALIDATION_CANDIDATES", "400"))
UNIVERSE_TOP = 100            # primary tradable universe size (by trailing turnover rank)
UNIVERSE_SENSITIVITY = (50, 200)
MAX_RANK = max((UNIVERSE_TOP, *UNIVERSE_SENSITIVITY))
TURNOVER_WINDOW = 20
REGIME_MA = 200
INDEX_SYMBOL = "^TWII"
MIN_RETAINED_RATIO = 0.8
MIN_REGIME_PERIODS = 10
TAIL_BARS = 150               # bars handed to the technical score (it needs well under this)
BULL, WEAK = "多頭", "弱勢"
STRATEGIES = {"全樣本平均": None, "S0 技術面": lambda o: o["tech"]}


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_prices_parallel(codes, start, workers=6):
    def work(code):
        raw, symbol = core.fetch_tw_stock_df(code, start)
        return code, raw, symbol

    with ThreadPoolExecutor(max_workers=workers) as pool:
        fetched = list(pool.map(work, codes))
    frames, meta, dropped = {}, {}, []
    for code, raw, symbol in fetched:
        if raw.empty or symbol is None:
            dropped.append((code, "沒有價格資料"))
            continue
        frame = v.normalise_frame(raw)
        if len(frame) < 60:
            dropped.append((code, f"價格資料只有 {len(frame)} 筆"))
            continue
        frames[code] = frame
        meta[code] = {"market": "上櫃" if symbol.endswith(".TWO") else "上市", "symbol": symbol}
    return frames, meta, dropped


def load_index(start) -> pd.Series:
    """TAIEX closes; failing to get it aborts the run (the regime split would be meaningless)."""
    import yfinance as yf
    frame = yf.Ticker(INDEX_SYMBOL).history(start=start, end=(datetime.now(core.TZ) + timedelta(days=1)).strftime("%Y-%m-%d"))
    if frame.empty:
        raise RuntimeError(f"取不到 {INDEX_SYMBOL} 指數資料，無法分辨多頭/弱勢，中止。")
    frame = frame.copy()
    frame["Volume"] = frame["Volume"].fillna(0) if "Volume" in frame else 0.0  # the index has no meaningful volume
    return v.normalise_frame(frame)["Close"]


def regime_series(index_close: pd.Series) -> pd.Series:
    """多頭/弱勢 on every date, using only that date's and earlier closes."""
    ma = index_close.rolling(REGIME_MA, min_periods=REGIME_MA).mean()
    out = pd.Series(np.where(index_close > ma, BULL, WEAK), index=index_close.index)
    return out.where(ma.notna())  # no label until a full 200-day average exists


def turnover_table(frames: dict) -> pd.DataFrame:
    """20-day average turnover (price x volume) per stock and date, known at that day's close."""
    columns = {code: (f["Close"] * f["Volume"]).rolling(TURNOVER_WINDOW, min_periods=TURNOVER_WINDOW).mean()
               for code, f in frames.items()}
    return pd.DataFrame(columns).sort_index()


# --------------------------------------------------------------------------
# Observations
# --------------------------------------------------------------------------
def build_observations_long(frames, meta, cal, signal_dates, turnover: pd.DataFrame, regimes: pd.Series):
    """One row per (signal date, stock ranked within MAX_RANK by turnover that day)."""
    rows, exclusions = [], {}

    def skip(reason):
        exclusions[reason] = exclusions.get(reason, 0) + 1

    for t in signal_dates:
        ts = pd.Timestamp(t)
        if ts not in turnover.index:
            skip("沒有成交值資料的日期")
            continue
        regime = regimes.get(ts) if ts in regimes.index else None
        if regime is None or (isinstance(regime, float) and np.isnan(regime)):
            skip("指數歷史不足以判斷多頭/弱勢的日期")
            continue
        ranked = turnover.loc[ts].dropna().sort_values(ascending=False)
        for rank, (code, _value) in enumerate(ranked.head(MAX_RANK).items(), start=1):
            frame = frames[code]
            hit = frame.index.searchsorted(ts)
            if hit >= len(frame) or frame.index[hit] != ts:
                skip("沒有訊號日價格")
                continue
            features = v.tech_features(frame.iloc[max(0, hit + 1 - TAIL_BARS):hit + 1])
            if features is None:
                skip("技術面歷史不足")
                continue
            tech, vol20, components = features
            if vol20 < core.MIN_AVG_VOLUME:
                skip("流動性不足(均量<50萬股)")
                continue
            row = {"date": t.isoformat(), "code": code, "market": meta[code]["market"], "rank": rank,
                   "regime": regime, "tech": tech,
                   **{f"c_{k}": components.get(k, 0) for k in core.TECH_COMPONENT_LABELS}}
            for horizon, stop in v.CONFIGS:
                trade = be.simulate_trade(frame, ts, horizon, stop, v.COST)
                row[v.cfg_col(horizon, stop)] = trade.get("net_return", np.nan)
            rows.append(row)
    obs = pd.DataFrame(rows)
    if not obs.empty:
        primary_counts = obs[obs["rank"] <= UNIVERSE_TOP].groupby("date").size()
        thin_dates = {d for d in obs["date"].unique() if primary_counts.get(d, 0) < v.MIN_ELIGIBLE_PER_DATE}
        if thin_dates:
            exclusions[f"合格股票少於 {v.MIN_ELIGIBLE_PER_DATE} 檔的日期(整日剔除)"] = len(thin_dates)
            obs = obs[~obs["date"].isin(thin_dates)].reset_index(drop=True)
    return obs, exclusions


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def evaluate_long(obs: pd.DataFrame, top: int = UNIVERSE_TOP) -> dict:
    sub_all = obs[obs["rank"] <= top]
    out = {}
    all_dates = sorted(sub_all["date"].unique())
    regime_of = sub_all.groupby("date")["regime"].first()
    for horizon, stop in v.CONFIGS:
        col = v.cfg_col(horizon, stop)
        step = 1 if horizon <= v.SIGNAL_SPACING else 2
        dates = all_dates[::step]
        per_year = 252 / (v.SIGNAL_SPACING * step)
        series = {name: [] for name in STRATEGIES}
        for d in dates:
            day = sub_all[sub_all["date"] == d]
            for name, fn in STRATEGIES.items():
                if fn is None:
                    values = day[col].dropna()
                    series[name].append(float(values.mean()) if len(values) else np.nan)
                else:
                    series[name].append(be.period_return(day, fn(day), col, v.TOP_N))
        frame = pd.DataFrame(series, index=dates)
        diff = frame["S0 技術面"] - frame["全樣本平均"]
        regimes = regime_of.reindex(dates)
        years = pd.Series([d[:4] for d in dates], index=dates)
        out[(horizon, stop)] = {
            "series": frame, "per_year": per_year,
            "summaries": {n: be.summarize_periods(frame[n], per_year) for n in frame.columns},
            "diff": be.paired_bootstrap(diff),
            "by_regime": {r: be.paired_bootstrap(diff[regimes == r]) for r in (BULL, WEAK)},
            "by_year": {y: be.paired_bootstrap(diff[years == y]) for y in sorted(set(years))},
            "regime_counts": {r: int((regimes == r).sum()) for r in (BULL, WEAK)},
            "regime_by_date": {d: str(r) for d, r in regimes.items()},
        }
    return out


def verdict_long(result: dict) -> tuple[str, str]:
    primary = result[v.PRIMARY]
    overall = primary["diff"]
    regimes = primary["by_regime"]
    counts = primary["regime_counts"]
    enough = all(counts[r] >= MIN_REGIME_PERIODS for r in (BULL, WEAK))
    both_positive = all(regimes[r]["n"] >= 2 and regimes[r]["mean"] > 0 for r in (BULL, WEAK))
    if overall["ci_low"] > 0 and both_positive and enough:
        return "有證據支持", "整體區間在 0 之上，且多頭與弱勢期平均都為正；仍有存活者偏差，請謹慎解讀。"
    if overall["ci_high"] < 0:
        return "較差", "整體而言技術面分數選出的股票明顯劣於全樣本平均。"
    reasons = []
    if not enough:
        reasons.append(f"其中一種行情的期數少於 {MIN_REGIME_PERIODS}，無法比較不同行情")
    if not both_positive:
        reasons.append("多頭與弱勢期並非都有正向的平均差異")
    if not overall["ci_low"] > 0:
        reasons.append("整體差異的區間包含 0")
    return "證據不足", "；".join(reasons) + "。維持「僅供篩選參考」的定位。"


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def render_report(ctx: dict, result: dict, sensitivity: dict, decomposition: dict) -> str:
    label, why = verdict_long(result)
    primary = result[v.PRIMARY]
    lines = ["# 技術面分數長期驗證（跨多頭與弱勢行情）", "",
             f"產生時間：{ctx['generated']}", "",
             f"## 結論：技術面分數 → **{label}**", "", why, "",
             "## 設定（事先固定，不因結果調整）", "",
             f"- 主要規格：持有 {v.PRIMARY[0]} 個交易日、無停損、取前 {v.TOP_N} 名；"
             f"每 {v.SIGNAL_SPACING} 個交易日一個訊號日；成本來回約 {v.pct(v.COST.round_trip_estimate())}。",
             f"- 可交易母體：每個訊號日當天「20 日平均成交值」前 {UNIVERSE_TOP} 名（候選名單內），"
             f"且 20 日均量不低於 {core.MIN_AVG_VOLUME // 1000} 張。",
             f"- 行情判定：加權指數收盤高於自身 {REGIME_MA} 日均線為「{BULL}」，否則「{WEAK}」，只用當天以前的資料。",
             f"- 判定「有證據支持」需同時：整體區間全在 0 之上、兩種行情平均都為正、每種行情至少 {MIN_REGIME_PERIODS} 期。",
             "- 這份驗證**只涵蓋技術面分數**；法人分數需要多年官方日報，無法在這裡取得，未納入。", "",
             "## 樣本", "",
             f"- 候選名單 {ctx['candidates_requested']} 檔，實際取得價格 {ctx['candidates_used']} 檔；"
             f"無法取得而剔除：{ctx['dropped_text']}",
             f"- 訊號日 {ctx['n_signal_dates']} 個（{ctx['first_date']} ~ {ctx['last_date']}），"
             f"有效觀察值 {ctx['n_obs']} 筆（含母體敏感度分析用的前 {MAX_RANK} 名）。",
             "- 觀察值排除原因：" + ("；".join(f"{k} {n}" for k, n in ctx["exclusions"].items()) or "無"), "",
             "## 主要規格結果", "",
             "| 策略 | 期數 | 每期平均淨報酬 | 中位數 | 勝率 | 累積 | 最大回撤 | 年化夏普 |",
             "|---|---|---|---|---|---|---|---|"]
    for name, s in primary["summaries"].items():
        lines.append(f"| {name} | {s.get('periods', 0)} | {v.pct(s.get('mean'))} | {v.pct(s.get('median'))} | "
                     f"{v.pct(s.get('win_rate'), 0)} | {v.pct(s.get('cumulative'))} | {v.pct(s.get('max_drawdown'))} | "
                     f"{v.num(s.get('sharpe_annualised'))} |")
    lines += ["", "### S0 − 全樣本平均（逐期相減，bootstrap 95% 區間）", "",
              f"- 整體：{v.ci_text(primary['diff'])}；差異為正的機率 {v.pct(primary['diff']['p_better'], 0)}"]
    for regime in (BULL, WEAK):
        lines.append(f"- {regime}期（{primary['regime_counts'][regime]} 期）：{v.ci_text(primary['by_regime'][regime])}")
    lines += ["", "### 逐年", ""]
    for year, box in primary["by_year"].items():
        lines.append(f"- {year}：{v.ci_text(box)}")
    lines += ["", f"## 母體大小敏感度（主要規格為前 {UNIVERSE_TOP} 名）", "",
              "| 母體 | S0−全樣本（整體） | 多頭 | 弱勢 |", "|---|---|---|---|"]
    for top, res in sensitivity.items():
        r = res[v.PRIMARY]
        lines.append(f"| 前 {top} 名{' ★' if top == UNIVERSE_TOP else ''} | {v.ci_text(r['diff'])} | "
                     f"{v.ci_text(r['by_regime'][BULL])} | {v.ci_text(r['by_regime'][WEAK])} |")
    lines += ["", "## 持有日數與停損敏感度（非主要規格）", "",
              "| 持有日數 | 停損 | S0−全樣本 | 多頭 | 弱勢 |", "|---|---|---|---|---|"]
    for (h, s), r in result.items():
        lines.append(f"| {h}{' ★' if (h, s) == v.PRIMARY else ''} | {'無' if s is None else f'{int(s * 100)}%'} | "
                     f"{v.ci_text(r['diff'])} | {v.ci_text(r['by_regime'][BULL])} | {v.ci_text(r['by_regime'][WEAK])} |")
    lines += [""] + v.render_decomposition(decomposition)
    lines += ["## 限制（請一併閱讀）", "",
              "- **存活者偏差**：候選名單是今天成交值最大的股票，已下市或沒落的股票不在其中。"
              "每個訊號日重新依當時成交值排名，只能去掉一部分「用今天的眼光挑」的影響，無法完全消除。"
              "全樣本平均與策略共用同一偏差，相對比較受影響較小，絕對報酬不可當作實盤預期。",
              "- **行情只分兩類**：以指數均線劃分很粗略，弱勢期的期數有限，區間寬是正常的。",
              "- **多組比較**：敏感度表有許多組合，單一組合偶然顯著不代表有效；結論只依主要規格。",
              "- 價格為還原權值的第三方資料；未模擬鎖死跌停時的出場困難。", ""]
    return "\n".join(lines)


def _clean(value):
    """NaN/inf → None，讓 JSON 合法；其餘轉成一般數字。"""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _box(box: dict) -> dict:
    return {k: (int(box[k]) if k == "n" else _clean(box.get(k))) for k in ("n", "mean", "ci_low", "ci_high", "p_better") if k in box}


def series_payload(ctx: dict, result: dict, sensitivity: dict) -> dict:
    """網頁「回測驗證」頁讀的結構化結果（主要規格的逐期報酬 + 各項區間）；數字全部來自這次真實執行。"""
    primary = result[v.PRIMARY]
    label, why = verdict_long(result)
    frame = primary["series"]
    return {
        "version": 1, "generated": ctx["generated"], "verdict": label, "why": why,
        "spec": {"horizon": v.PRIMARY[0], "stop": v.PRIMARY[1], "top_n": v.TOP_N, "universe_top": UNIVERSE_TOP,
                 "signal_spacing": v.SIGNAL_SPACING, "round_trip_cost": _clean(v.COST.round_trip_estimate())},
        "sample": {"candidates_requested": ctx["candidates_requested"], "candidates_used": ctx["candidates_used"],
                   "signal_dates": ctx["n_signal_dates"], "observations": ctx["n_obs"],
                   "first_date": ctx["first_date"], "last_date": ctx["last_date"]},
        "dates": list(frame.index),
        "regime": [primary["regime_by_date"].get(d, "") for d in frame.index],
        "returns": {name: [_clean(x) for x in frame[name]] for name in frame.columns},
        "summaries": {n: {k: _clean(x) for k, x in sm.items()} for n, sm in primary["summaries"].items()},
        "diff": _box(primary["diff"]),
        "by_regime": {r: {**_box(b), "periods": primary["regime_counts"][r]} for r, b in primary["by_regime"].items()},
        "by_year": {y: _box(b) for y, b in primary["by_year"].items()},
        "sensitivity": {str(t): {"diff": _box(r[v.PRIMARY]["diff"]),
                                 "bull": _box(r[v.PRIMARY]["by_regime"][BULL]), "weak": _box(r[v.PRIMARY]["by_regime"][WEAK])}
                        for t, r in sensitivity.items()},
        "limitations": ["候選名單是今天成交值最大的股票，已下市或沒落的股票不在其中（存活者偏差）；策略與全樣本共用同一偏差，絕對報酬不可當作實盤預期。",
                        "行情只以指數 200 日均線粗分兩類，弱勢期期數有限，區間寬是正常的。",
                        "只涵蓋技術面分數；法人分數需要多年官方日報，未納入。"],
    }


def main():
    start_dt = datetime.now(core.TZ) - timedelta(days=LOOKBACK_DAYS)
    start = start_dt.strftime("%Y-%m-%d")
    top = [code for code, _ in core.get_top_turnover(N_CANDIDATES)]
    if not top:
        raise RuntimeError("取不到今日成交值排名，無法建立候選名單，中止。")
    codes = list(dict.fromkeys(top + v.UNIVERSE))
    LOGGER.info("候選 %s 檔，開始抓取 %s 起的價格", len(codes), start)
    frames, meta, dropped = load_prices_parallel(codes, start)
    retained = len(frames) / len(codes)
    LOGGER.info("取得 %s/%s 檔；剔除 %s 檔", len(frames), len(codes), len(dropped))
    if retained < MIN_RETAINED_RATIO:
        raise RuntimeError(f"只取得 {len(frames)}/{len(codes)} 檔（{retained:.0%}），低於 {MIN_RETAINED_RATIO:.0%}，中止。")
    index_close = load_index((start_dt - timedelta(days=REGIME_MA * 2)).strftime("%Y-%m-%d"))
    regimes = regime_series(index_close)
    cal = v.build_calendar(frames, meta)
    if len(cal) < 300:
        raise RuntimeError(f"共同交易日只有 {len(cal)} 天，不足以做長期驗證，中止。")
    signal_dates = v.choose_signal_dates(cal)
    turnover = turnover_table(frames)
    obs, exclusions = build_observations_long(frames, meta, cal, signal_dates, turnover, regimes)
    if obs.empty:
        raise RuntimeError("沒有任何有效觀察值，中止，不產生結論。")
    result = evaluate_long(obs)
    sensitivity = {n: (result if n == UNIVERSE_TOP else evaluate_long(obs, n)) for n in sorted({UNIVERSE_TOP, *UNIVERSE_SENSITIVITY})}
    decomposition = v.decompose(obs[obs["rank"] <= UNIVERSE_TOP])
    ctx = {
        "generated": datetime.now(core.TZ).strftime("%Y-%m-%d %H:%M"),
        "candidates_requested": len(codes), "candidates_used": len(frames),
        "dropped_text": "、".join(f"{c}（{r}）" for c, r in dropped[:40]) + ("…" if len(dropped) > 40 else "") or "無",
        "n_signal_dates": obs["date"].nunique(), "n_obs": len(obs),
        "first_date": obs["date"].min(), "last_date": obs["date"].max(), "exclusions": exclusions,
    }
    report = render_report(ctx, result, sensitivity, decomposition)
    Path("technical_validation_report.md").write_text(report, encoding="utf-8")
    obs.to_csv("technical_validation_observations.csv", index=False, encoding="utf-8-sig")
    Path("technical_validation_series.json").write_text(
        json.dumps(series_payload(ctx, result, sensitivity), ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
