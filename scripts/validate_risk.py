"""validate_risk.py — 風險管理功能的歷史驗證（事先寫好規則，再看結果）。

要驗證的是三個「風險管理頁面上說的話」是否站得住腳，不是選股優勢：

Q1 波動等級有沒有預測力？
   訊號日當天算出的 20 日日波動（風險等級的依據），能不能排出之後 10 個交易日的實際風險？
   - 每個訊號日在可交易母體內，算「過去 20 日波動」與「之後 10 日實現波動」「之後 10 日最大不利變動」的
     Spearman 排序相關，再對所有訊號日取平均與 bootstrap 區間。
   - 並檢查低/中/高三組的平均是否依序變大。
   判定「有效」：兩個相關的區間下限都 > 0，且兩個指標的三組平均都由低到高遞增。
   另外檢查等級分布不失衡（每級 10%~70%）。分布是用來檢查門檻是否合理，不用報酬調門檻。

Q2 ATR 停損守得住嗎？
   用和網頁相同的規則（停損 = 訊號日收盤 − 2×ATR14、隔天開盤進場、持有至多 10 日）模擬。
   虧損以「預期虧損」（網頁算部位時用的每股虧損，已含來回成本）為 1R。
   - 觸及停損的比例、停損成交時實際虧損是預期的幾倍。
   - 隔天一開盤就已經低於停損價（等於還沒進場就失守）的比例單獨列出。
   判定「守得住」：觸及停損的交易中，至少 90% 的虧損 ≤ 1.5R。否則網頁必須明說跳空風險很常見。

Q3 同產業真的比較會一起漲跌嗎？（「產業集中度」提醒的前提）
   取互不重疊的 10 日報酬序列，比較「同產業股票兩兩相關」與「不同產業」的平均相關，
   以對期間重抽樣（bootstrap）求差異區間。判定「成立」：差異區間下限 > 0。

限制：股票池是今天成交值前段班（存活者偏差）；風險指標描述的是過去，不保證未來。
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timedelta
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import backtest_engine as be  # noqa: E402
import core  # noqa: E402
import industry  # noqa: E402
import risk  # noqa: E402
from scripts import validate_strategies as v  # noqa: E402
from scripts import validate_technical_long as L  # noqa: E402

LOGGER = logging.getLogger("validate_risk")
HORIZON = 10
UNIVERSE_TOP = L.UNIVERSE_TOP
HISTORY_BARS = 150
LEVELS = ("低", "中", "高")
MIN_LEVEL_SHARE, MAX_LEVEL_SHARE = 0.10, 0.70
STOP_OK_MULTIPLE, STOP_OK_SHARE = 1.5, 0.90
MIN_CORR_PERIODS = 30
MIN_CORR_COVERAGE = 0.8
MIN_STOCKS_PER_DATE = 20


# --------------------------------------------------------------------------
# Observations
# --------------------------------------------------------------------------
def build_risk_observations(frames: dict, signal_dates, turnover: pd.DataFrame, top: int = UNIVERSE_TOP,
                            horizon: int = HORIZON, atr_multiple: float = risk.ATR_STOP_MULTIPLE) -> pd.DataFrame:
    rows = []
    for t in signal_dates:
        ts = pd.Timestamp(t)
        if ts not in turnover.index:
            continue
        ranked = turnover.loc[ts].dropna().sort_values(ascending=False).head(top)
        for code in ranked.index:
            frame = frames[code]
            idx = frame.index
            matches = np.flatnonzero(idx == ts)
            if len(matches) == 0:
                continue
            pos = int(matches[-1])
            entry_idx, last_idx = pos + 1, pos + horizon
            if last_idx >= len(frame) or pos < 21:
                continue
            history = frame.iloc[max(0, pos + 1 - HISTORY_BARS):pos + 1]       # only data known at the signal close
            m = risk.risk_metrics(history)
            if m["vol20"] is None or m["atr14"] is None or frame["Volume"].iloc[pos - 19:pos + 1].mean() < core.MIN_AVG_VOLUME:
                continue
            opens = frame["Open"].to_numpy(float)
            lows, closes = frame["Low"].to_numpy(float), frame["Close"].to_numpy(float)
            entry_open, signal_close = opens[entry_idx], closes[pos]
            if not (entry_open > 0 and signal_close > 0):
                continue
            fwd_returns = closes[pos + 1:last_idx + 1] / closes[pos:last_idx] - 1
            mae = float(lows[entry_idx:last_idx + 1].min() / entry_open - 1)
            stop = risk.atr_stop(signal_close, m["atr14"], atr_multiple)
            row = {"date": ts.isoformat(), "code": code, "vol20": m["vol20"], "level": risk.risk_level(m["vol20"]),
                   "fwd_vol": float(np.std(fwd_returns, ddof=1)), "mae": mae, "stop": stop,
                   "signal_close": signal_close, "entry_open": entry_open}
            row.update({"stopped": False, "gap_at_entry": False, "r_multiple": np.nan})
            if stop is not None and stop < signal_close:
                planned = (signal_close - stop) + signal_close * risk.ROUND_TRIP_COST
                if entry_open <= stop:
                    row["gap_at_entry"] = True                     # opens already through the stop: never really entered
                else:
                    for i in range(entry_idx, last_idx + 1):
                        if lows[i] <= stop:
                            exit_price = min(opens[i], stop)       # a gap below the stop fills at the open
                            realized = (entry_open - exit_price) + entry_open * risk.ROUND_TRIP_COST
                            row.update({"stopped": True, "r_multiple": realized / planned})
                            break
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Q1 volatility persistence
# --------------------------------------------------------------------------
def spearman(a: pd.Series, b: pd.Series) -> float:
    """Spearman = Pearson on average ranks（不依賴 scipy）。"""
    return float(a.rank().corr(b.rank()))


def persistence(obs: pd.DataFrame) -> dict:
    corrs = {"fwd_vol": [], "abs_mae": []}
    for _, day in obs.groupby("date"):
        if len(day) < MIN_STOCKS_PER_DATE:
            continue
        corrs["fwd_vol"].append(spearman(day["vol20"], day["fwd_vol"]))
        corrs["abs_mae"].append(spearman(day["vol20"], day["mae"].abs()))
    boxes = {k: be.paired_bootstrap(pd.Series(vals)) for k, vals in corrs.items()}
    counts = obs["level"].value_counts()
    levels = {}
    for level in LEVELS:
        sub = obs[obs["level"] == level]
        levels[level] = {"n": int(len(sub)), "share": len(sub) / len(obs) if len(obs) else float("nan"),
                         "mean_fwd_vol": float(sub["fwd_vol"].mean()) if len(sub) else float("nan"),
                         "mean_abs_mae": float(sub["mae"].abs().mean()) if len(sub) else float("nan")}
    monotone = {key: bool(all(levels[a][key] < levels[b][key] for a, b in zip(LEVELS, LEVELS[1:])))
                for key in ("mean_fwd_vol", "mean_abs_mae")}
    balanced = all(MIN_LEVEL_SHARE <= levels[lv]["share"] <= MAX_LEVEL_SHARE for lv in LEVELS)
    works = bool(boxes["fwd_vol"]["ci_low"] > 0 and boxes["abs_mae"]["ci_low"] > 0 and all(monotone.values()))
    return {"spearman": boxes, "levels": levels, "monotone": monotone, "balanced": balanced, "works": works,
            "dates": len(corrs["fwd_vol"]), "n_obs": int(len(obs)), "unlabelled": int(len(obs) - counts.reindex(list(LEVELS)).sum())}


# --------------------------------------------------------------------------
# Q2 stop realism
# --------------------------------------------------------------------------
def stop_realism(obs: pd.DataFrame) -> dict:
    tradable = obs[~obs["gap_at_entry"] & obs["stop"].notna()]
    stopped = tradable[tradable["stopped"]]
    r = stopped["r_multiple"]
    share_ok = float((r <= STOP_OK_MULTIPLE).mean()) if len(r) else float("nan")
    return {
        "n_trades": int(len(obs)), "n_with_stop": int(obs["stop"].notna().sum()),
        "gap_at_entry": int(obs["gap_at_entry"].sum()),
        "gap_at_entry_share": float(obs["gap_at_entry"].mean()) if len(obs) else float("nan"),
        "n_stopped": int(len(stopped)),
        "stopped_share": float(len(stopped) / len(tradable)) if len(tradable) else float("nan"),
        "r_median": float(r.median()) if len(r) else float("nan"), "r_mean": float(r.mean()) if len(r) else float("nan"),
        "r_p90": float(r.quantile(0.9)) if len(r) else float("nan"), "r_max": float(r.max()) if len(r) else float("nan"),
        "share_within_limit": share_ok,
        "holds": bool(len(r) >= 30 and share_ok >= STOP_OK_SHARE),
    }


# --------------------------------------------------------------------------
# Q3 same-industry co-movement
# --------------------------------------------------------------------------
def period_returns(frames: dict, dates, codes, horizon: int = HORIZON) -> pd.DataFrame:
    """Non-overlapping horizon returns (close to close) per stock; rows are period end dates."""
    out = {}
    dates = [pd.Timestamp(d) for d in dates]
    for code in codes:
        close = frames[code]["Close"].reindex(dates)
        out[code] = close / close.shift(1) - 1
    return pd.DataFrame(out, index=dates).iloc[1:]


def _pair_means(corr: pd.DataFrame, groups: dict) -> tuple[float, float, int, int]:
    same, cross = [], []
    codes = list(corr.columns)
    for a, b in combinations(codes, 2):
        value = corr.at[a, b]
        if np.isnan(value):
            continue
        (same if groups[a] == groups[b] else cross).append(value)
    return (float(np.mean(same)) if same else float("nan"), float(np.mean(cross)) if cross else float("nan"),
            len(same), len(cross))


def industry_comovement(rets: pd.DataFrame, industry_map: dict, n_boot: int = 500, seed: int = 0) -> dict:
    keep = [c for c in rets.columns if c in industry_map and rets[c].notna().mean() >= MIN_CORR_COVERAGE]
    rets = rets[keep]
    if len(rets) < MIN_CORR_PERIODS or len(keep) < 10:
        return {"available": False, "reason": f"期數或股票數不足（{len(rets)} 期、{len(keep)} 檔）"}
    groups = {c: industry_map[c]["industry"] for c in keep}
    same, cross, n_same, n_cross = _pair_means(rets.corr(), groups)
    if n_same == 0:
        return {"available": False, "reason": "沒有任何同產業的股票配對"}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        sample = rets.iloc[rng.integers(0, len(rets), len(rets))]
        s, c, _, _ = _pair_means(sample.corr(), groups)
        diffs.append(s - c)
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return {"available": True, "periods": int(len(rets)), "stocks": len(keep), "same_pairs": n_same, "cross_pairs": n_cross,
            "same_mean": same, "cross_mean": cross, "diff": same - cross, "ci_low": float(lo), "ci_high": float(hi),
            "holds": bool(lo > 0)}


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def _j(x):
    if isinstance(x, dict):
        return {k: _j(val) for k, val in x.items()}
    if isinstance(x, (list, tuple)):
        return [_j(i) for i in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def render_report(ctx: dict, q1: dict, q2: dict, q3: dict) -> str:
    sp = q1["spearman"]
    verdict1 = "有效" if q1["works"] else "未達標"
    verdict2 = "守得住" if q2["holds"] else "常被跳空突破"
    verdict3 = ("成立" if q3.get("holds") else "不成立／無法確認") if q3.get("available") else "無法驗證"
    lines = ["# 風險管理功能驗證", "", f"產生時間：{ctx['generated']}", "",
             "## 結論", "",
             f"- Q1 波動等級能預測之後的風險嗎？ → **{verdict1}**",
             f"- Q2 ATR 停損守得住嗎？ → **{verdict2}**",
             f"- Q3 同產業真的比較會一起漲跌嗎？ → **{verdict3}**", "",
             "規則事先固定（見腳本說明），不因結果調整。", "",
             "## 樣本", "",
             f"- 候選 {ctx['candidates_used']}/{ctx['candidates_requested']} 檔；{ctx['n_signal_dates']} 個訊號日"
             f"（{ctx['first_date']} ~ {ctx['last_date']}）；每個訊號日取當時成交值前 {UNIVERSE_TOP} 名；有效觀察值 {q1['n_obs']} 筆。", "",
             "## Q1 波動等級的預測力", "",
             f"- 過去 20 日波動 vs 之後 10 日實現波動的排序相關：{v.num(sp['fwd_vol']['mean'], 3)}"
             f"（95% 區間 {v.num(sp['fwd_vol']['ci_low'], 3)} ~ {v.num(sp['fwd_vol']['ci_high'], 3)}，{sp['fwd_vol']['n']} 個訊號日）",
             f"- 過去 20 日波動 vs 之後 10 日最大不利變動（絕對值）：{v.num(sp['abs_mae']['mean'], 3)}"
             f"（95% 區間 {v.num(sp['abs_mae']['ci_low'], 3)} ~ {v.num(sp['abs_mae']['ci_high'], 3)}）", "",
             "| 等級 | 觀察值 | 佔比 | 之後 10 日實現日波動 | 之後 10 日平均最大不利變動 |", "|---|---|---|---|---|"]
    for lv in LEVELS:
        s = q1["levels"][lv]
        lines.append(f"| {lv} | {s['n']} | {v.pct(s['share'], 0)} | {v.pct(s['mean_fwd_vol'])} | {v.pct(s['mean_abs_mae'])} |")
    lines += ["", f"- 三組平均由低到高遞增：實現波動 {'是' if q1['monotone']['mean_fwd_vol'] else '否'}、最大不利變動 {'是' if q1['monotone']['mean_abs_mae'] else '否'}",
              f"- 等級分布{'均衡' if q1['balanced'] else '**失衡**（有一級低於 10% 或高於 70%，門檻可能不適合這個母體）'}", "",
              "## Q2 ATR 停損", "",
              f"- 模擬 {q2['n_trades']} 筆；其中隔天開盤就已低於停損價 {q2['gap_at_entry']} 筆（{v.pct(q2['gap_at_entry_share'])}）",
              f"- 持有期間觸及停損 {q2['n_stopped']} 筆（{v.pct(q2['stopped_share'])} 的可進場交易）",
              f"- 停損成交時的實際虧損 ÷ 預期虧損（1R）：中位數 {v.num(q2['r_median'])}R、平均 {v.num(q2['r_mean'])}R、"
              f"第 90 百分位 {v.num(q2['r_p90'])}R、最大 {v.num(q2['r_max'])}R",
              f"- 虧損在 {STOP_OK_MULTIPLE}R 以內的比例：{v.pct(q2['share_within_limit'], 1)}（門檻 ≥ {STOP_OK_SHARE * 100:.0f}%）", "",
              "## Q3 同產業的同步性", ""]
    if q3.get("available"):
        lines += [f"- {q3['stocks']} 檔、{q3['periods']} 個互不重疊的 10 日期間；同產業配對 {q3['same_pairs']}、不同產業配對 {q3['cross_pairs']}",
                  f"- 平均相關：同產業 {v.num(q3['same_mean'], 3)}、不同產業 {v.num(q3['cross_mean'], 3)}；"
                  f"差異 {v.num(q3['diff'], 3)}（95% 區間 {v.num(q3['ci_low'], 3)} ~ {v.num(q3['ci_high'], 3)}）"]
    else:
        lines.append(f"- 無法驗證：{q3.get('reason', '')}")
    lines += ["", "## 限制", "",
              "- 股票池是今天成交值前段班（存活者偏差）；已下市或沒落的股票不在其中，真實的跳空與波動可能更極端。",
              "- 指標描述過去，不保證未來；停損價不保證成交。",
              "- 只涵蓋這段期間的市場環境。", ""]
    return "\n".join(lines)


def main():
    lookback = L.LOOKBACK_DAYS
    start_dt = datetime.now(core.TZ) - timedelta(days=lookback)
    top = [code for code, _ in core.get_top_turnover(L.N_CANDIDATES)]
    if not top:
        raise RuntimeError("取不到今日成交值排名，無法建立候選名單，中止。")
    codes = list(dict.fromkeys(top + v.UNIVERSE))
    frames, meta, dropped = L.load_prices_parallel(codes, start_dt.strftime("%Y-%m-%d"))
    if len(frames) / len(codes) < L.MIN_RETAINED_RATIO:
        raise RuntimeError(f"只取得 {len(frames)}/{len(codes)} 檔，低於門檻，中止。")
    cal = v.build_calendar(frames, meta)
    if len(cal) < 150:
        raise RuntimeError(f"共同交易日只有 {len(cal)} 天，不足以驗證，中止。")
    signal_dates = v.choose_signal_dates(cal)
    turnover = L.turnover_table(frames)
    obs = build_risk_observations(frames, signal_dates, turnover)
    if obs.empty:
        raise RuntimeError("沒有任何有效觀察值，中止，不產生結論。")
    q1, q2 = persistence(obs), stop_realism(obs)
    imap, errors = industry.fetch_industry_map()
    if errors:
        LOGGER.warning("產業資料：%s", errors)
    if errors and not imap:
        q3 = {"available": False, "reason": "；".join(errors)}
    else:
        dates = [pd.Timestamp(d) for d in signal_dates]
        in_universe = [c for c in obs["code"].unique()]
        q3 = industry_comovement(period_returns(frames, dates, in_universe), imap)
        if errors:
            q3["note"] = "；".join(errors)
    ctx = {"generated": datetime.now(core.TZ).strftime("%Y-%m-%d %H:%M"), "candidates_used": len(frames),
           "candidates_requested": len(codes), "n_signal_dates": obs["date"].nunique(),
           "first_date": obs["date"].min()[:10], "last_date": obs["date"].max()[:10]}
    report = render_report(ctx, q1, q2, q3)
    Path("risk_validation_report.md").write_text(report, encoding="utf-8")
    payload = _j({"version": 1, "generated": ctx["generated"], "sample": ctx, "q1": q1, "q2": q2, "q3": q3,
                  "thresholds": {"low_below": risk.RISK_LOW_BELOW, "high_from": risk.RISK_HIGH_FROM,
                                 "atr_multiple": risk.ATR_STOP_MULTIPLE, "stop_ok_multiple": STOP_OK_MULTIPLE,
                                 "stop_ok_share": STOP_OK_SHARE}})
    Path("risk_validation.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    obs.to_csv("risk_validation_observations.csv", index=False, encoding="utf-8-sig")
    print(report)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
