"""validate_factors.py — 其他排序方式有沒有用？（事先登記的因子檢驗）

背景：現行技術面分數在 5 年驗證中看不出優勢。與其調權重（會過度配適），改測幾個
**不同的想法**，用同一套嚴格流程，規則在看結果之前寫死：

候選因子（全部只用訊號日收盤以前的資料；方向事先決定，不看結果再反過來）：
- REV5   短線反轉：近 5 日跌最多的排前面（−近 5 日報酬）
- LOWVOL 低波動：近 20 日日波動最小的排前面（−日波動）
- MOM60  中期動能：t−60 到 t−5 漲最多的排前面（跳過最近 5 日，避開短線反轉）
- MOM120 較長動能：t−120 到 t−5

做法：
- 每 10 個交易日一個訊號日；可交易母體 = 當天 20 日平均成交值前 100 名（候選名單內）且均量 ≥ 500 張。
- 隔天開盤進場、持有 10 個交易日、扣手續費／證交稅／滑價（來回約 0.78%）。
- 主要規格：每個因子取前 20 名（母體的前 1/5）等權；比較對象：同一天母體全部股票的平均。
  次要：前 5 名（網站實際會看的名單大小，雜訊大，只供參考）。
- 訊號日依先後切成討論期（前 2/3）與保留期（後 1/3），切法事先固定。

判定「通過」須同時滿足：
1. 討論期：差異的區間下限 > 0，且區間用多重比較校正（4 個因子 → 98.75% 區間，Bonferroni）；
2. 保留期：差異的 95% 區間下限 > 0。
只要有一項沒過就是「未通過」。通過也不會直接改排名，要先進前向追蹤。

限制：股票池是今天成交值前段班（存活者偏差）；所有比較都扣同樣成本，但絕對報酬不能當實盤預期。
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import backtest_engine as be  # noqa: E402
import core  # noqa: E402
from scripts import validate_strategies as v  # noqa: E402
from scripts import validate_technical_long as L  # noqa: E402

LOGGER = logging.getLogger("validate_factors")
FACTORS = ("REV5", "LOWVOL", "MOM60", "MOM120")
FACTOR_LABELS = {"REV5": "短線反轉（近 5 日跌最多）", "LOWVOL": "低波動（近 20 日）",
                 "MOM60": "中期動能（60 日，跳過近 5 日）", "MOM120": "較長動能（120 日，跳過近 5 日）"}
HORIZON = 10
UNIVERSE_TOP = 100
PRIMARY_N, SECONDARY_N = 20, 5
DISCOVERY_FRACTION = 2 / 3
FAMILY_ALPHA = 0.05
MIN_HISTORY = 125                    # MOM120 needs t-120; everything needs the same start so all factors share dates
MIN_STOCKS_PER_DATE = 40
COST = v.COST


def compute_factors(close: np.ndarray, pos: int) -> dict | None:
    """因子值，只用 close[:pos+1]。歷史不足回傳 None（整筆不用，不補值）。"""
    if pos < MIN_HISTORY or pos >= len(close):
        return None
    c = close[:pos + 1]
    if not np.all(np.isfinite(c[-(MIN_HISTORY + 1):])) or np.any(c[-(MIN_HISTORY + 1):] <= 0):
        return None
    daily = c[-21:][1:] / c[-21:][:-1] - 1
    return {
        "REV5": -(c[-1] / c[-6] - 1),
        "LOWVOL": -float(np.std(daily, ddof=1)),
        "MOM60": c[-6] / c[-61] - 1,
        "MOM120": c[-6] / c[-121] - 1,
    }


def build_factor_observations(frames: dict, signal_dates, turnover: pd.DataFrame, top: int = UNIVERSE_TOP,
                              horizon: int = HORIZON, cost=COST, regimes: pd.Series | None = None) -> pd.DataFrame:
    rows = []
    for t in signal_dates:
        ts = pd.Timestamp(t)
        if ts not in turnover.index:
            continue
        ranked = turnover.loc[ts].dropna().sort_values(ascending=False).head(top)
        for rank, code in enumerate(ranked.index, start=1):
            frame = frames[code]
            matches = np.flatnonzero(frame.index == ts)
            if len(matches) == 0:
                continue
            pos = int(matches[-1])
            if frame["Volume"].iloc[max(0, pos - 19):pos + 1].mean() < core.MIN_AVG_VOLUME:
                continue
            factors = compute_factors(frame["Close"].to_numpy(float), pos)
            if factors is None:
                continue
            trade = be.simulate_trade(frame, ts, horizon, None, cost)
            if trade["status"] != "filled":
                continue
            regime = regimes.get(ts) if regimes is not None and ts in regimes.index else None
            if isinstance(regime, float) and np.isnan(regime):
                regime = None
            rows.append({"date": ts.date().isoformat(), "code": code, "rank": rank, "regime": regime,
                         **factors, "net": trade["net_return"]})
    obs = pd.DataFrame(rows)
    if obs.empty:
        return obs
    counts = obs.groupby("date").size()
    keep = counts[counts >= MIN_STOCKS_PER_DATE].index
    return obs[obs["date"].isin(keep)].reset_index(drop=True)


def period_diffs(obs: pd.DataFrame, factor: str, n: int) -> pd.Series:
    """每個訊號日：因子前 n 名平均淨報酬 − 同日母體全部平均。"""
    out = {}
    for d, day in obs.groupby("date"):
        picks = be.top_n(day, day[factor], n)
        out[d] = float(picks["net"].mean() - day["net"].mean())
    return pd.Series(out).sort_index()


def boot_ci(values, level: float, n_boot: int = 5000, seed: int = 0) -> dict:
    vals = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if len(vals) < 2:
        return {"n": int(len(vals)), "mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "level": level}
    rng = np.random.default_rng(seed)
    means = vals[rng.integers(0, len(vals), size=(n_boot, len(vals)))].mean(axis=1)
    tail = (1 - level) / 2 * 100
    return {"n": int(len(vals)), "mean": float(vals.mean()), "ci_low": float(np.percentile(means, tail)),
            "ci_high": float(np.percentile(means, 100 - tail)), "level": level}


def split_dates(dates) -> tuple[list, list]:
    dates = sorted(dates)
    cut = int(round(len(dates) * DISCOVERY_FRACTION))
    return dates[:cut], dates[cut:]


def evaluate(obs: pd.DataFrame, factors=FACTORS) -> dict:
    discovery, holdout = split_dates(obs["date"].unique())
    bonferroni = 1 - FAMILY_ALPHA / len(factors)
    result = {"discovery_dates": [discovery[0], discovery[-1], len(discovery)],
              "holdout_dates": [holdout[0], holdout[-1], len(holdout)], "bonferroni_level": bonferroni, "factors": {}}
    for f in factors:
        entry = {}
        for label, n in (("primary", PRIMARY_N), ("secondary", SECONDARY_N)):
            diffs = period_diffs(obs, f, n)
            entry[label] = {
                "all": boot_ci(diffs, 0.95),
                "discovery": boot_ci(diffs[diffs.index.isin(discovery)], bonferroni),
                "holdout": boot_ci(diffs[diffs.index.isin(holdout)], 0.95),
                "series": {d: float(x) for d, x in diffs.items()},
            }
        regimes = {}
        if "regime" in obs.columns:
            day_regime = obs.groupby("date")["regime"].first()
            prim = pd.Series(entry["primary"]["series"])
            for name in sorted({r for r in day_regime.dropna().unique()}):
                regimes[name] = boot_ci(prim[prim.index.isin(day_regime[day_regime == name].index)], 0.95)
        entry["by_regime"] = regimes  # 只供參考，不影響判定
        p = entry["primary"]
        entry["passed"] = bool(p["discovery"]["ci_low"] > 0 and p["holdout"]["ci_low"] > 0)
        result["factors"][f] = entry
    return result


def _pct(x):
    return v.pct(x)


def _box(b):
    if not b or b["n"] < 2:
        return "樣本不足"
    return f"{_pct(b['mean'])}（{b['level'] * 100:.2f}% 區間 {_pct(b['ci_low'])} ~ {_pct(b['ci_high'])}，n={b['n']}）"


def render_report(ctx: dict, res: dict) -> str:
    passed = [f for f in FACTORS if res["factors"][f]["passed"]]
    lines = ["# 其他排序因子檢驗（事先登記）", "", f"產生時間：{ctx['generated']}", "",
             "## 結論", "",
             ("**通過的因子：" + "、".join(FACTOR_LABELS[f] for f in passed) + "**（仍需前向追蹤確認，不會直接改排名）")
             if passed else "**沒有任何因子通過。** 目前沒有已驗證、扣成本後優於「全部買下」的排序方式。", "",
             "## 規則（看結果前固定）", "",
             f"- 每個訊號日在當天成交值前 {UNIVERSE_TOP} 名中，取因子前 {PRIMARY_N} 名等權，與同日全部平均比較；持有 {HORIZON} 個交易日，"
             f"隔天開盤進場，扣來回約 {_pct(COST.round_trip_estimate())} 成本。",
             f"- 討論期 {res['discovery_dates'][0]} ~ {res['discovery_dates'][1]}（{res['discovery_dates'][2]} 期）、"
             f"保留期 {res['holdout_dates'][0]} ~ {res['holdout_dates'][1]}（{res['holdout_dates'][2]} 期）。",
             f"- 通過＝討論期 {res['bonferroni_level'] * 100:.2f}% 區間（4 個因子的多重比較校正）下限 > 0，且保留期 95% 區間下限 > 0。", "",
             "## 樣本", "",
             f"- 候選 {ctx['candidates_used']}/{ctx['candidates_requested']} 檔；{ctx['n_dates']} 個訊號日；觀察值 {ctx['n_obs']} 筆。", "",
             f"## 主要規格（前 {PRIMARY_N} 名 − 全部平均，每期）", "",
             "| 因子 | 全期間 | 討論期（校正後區間） | 保留期 | 判定 |", "|---|---|---|---|---|"]
    for f in FACTORS:
        p = res["factors"][f]["primary"]
        lines.append(f"| {FACTOR_LABELS[f]} | {_box(p['all'])} | {_box(p['discovery'])} | {_box(p['holdout'])} | "
                     f"{'通過' if res['factors'][f]['passed'] else '未通過'} |")
    lines += ["", "## 依大盤狀態（只供參考，不影響判定）", "", "| 因子 | 狀態 | 前 20 名 − 全部 |", "|---|---|---|"]
    for f in FACTORS:
        for name, box in res["factors"][f].get("by_regime", {}).items():
            lines.append(f"| {FACTOR_LABELS[f]} | {name} | {_box(box)} |")
    lines += ["", f"## 次要（前 {SECONDARY_N} 名，雜訊大、只供參考，不影響判定）", "",
              "| 因子 | 全期間 | 討論期 | 保留期 |", "|---|---|---|---|"]
    for f in FACTORS:
        s = res["factors"][f]["secondary"]
        lines.append(f"| {FACTOR_LABELS[f]} | {_box(s['all'])} | {_box(s['discovery'])} | {_box(s['holdout'])} |")
    lines += ["", "## 限制", "",
              "- 存活者偏差：候選名單是今天成交值前段班。", "- 同時測 4 個因子，已用 Bonferroni 校正討論期；保留期只看一次。",
              "- 方向在看資料前決定，結果不好也不會把因子反過來再測一次（那等於事後挑選）。", ""]
    return "\n".join(lines)


def _j(x):
    if isinstance(x, dict):
        return {str(k): _j(val) for k, val in x.items()}
    if isinstance(x, (list, tuple)):
        return [_j(i) for i in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def main():
    start_dt = datetime.now(core.TZ) - timedelta(days=L.LOOKBACK_DAYS)
    top = [code for code, _ in core.get_top_turnover(L.N_CANDIDATES)]
    if not top:
        raise RuntimeError("取不到今日成交值排名，無法建立候選名單，中止。")
    codes = list(dict.fromkeys(top + v.UNIVERSE))
    frames, meta, dropped = L.load_prices_parallel(codes, start_dt.strftime("%Y-%m-%d"))
    if len(frames) / len(codes) < L.MIN_RETAINED_RATIO:
        raise RuntimeError(f"只取得 {len(frames)}/{len(codes)} 檔，低於門檻，中止。")
    index_close = L.load_index((start_dt - timedelta(days=L.REGIME_MA * 2)).strftime("%Y-%m-%d"))
    regimes = L.regime_series(index_close)
    cal = v.build_calendar(frames, meta)
    signal_dates = v.choose_signal_dates(cal, first_index=MIN_HISTORY + 1, min_forward=HORIZON)
    obs = build_factor_observations(frames, signal_dates, L.turnover_table(frames), regimes=regimes)
    if obs.empty or obs["date"].nunique() < 30:
        raise RuntimeError("有效訊號日少於 30 個，不足以檢驗，中止。")
    res = evaluate(obs)
    ctx = {"generated": datetime.now(core.TZ).strftime("%Y-%m-%d %H:%M"), "candidates_used": len(frames),
           "candidates_requested": len(codes), "n_dates": int(obs["date"].nunique()), "n_obs": int(len(obs))}
    report = render_report(ctx, res)
    Path("factor_validation_report.md").write_text(report, encoding="utf-8")
    Path("factor_validation.json").write_text(json.dumps(_j({"version": 1, **ctx, "result": res,
                                                              "labels": FACTOR_LABELS}), ensure_ascii=False, indent=1,
                                                         allow_nan=False), encoding="utf-8")
    obs.to_csv("factor_validation_observations.csv", index=False, encoding="utf-8-sig")
    print(report)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
