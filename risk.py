"""risk.py — 風險管理：波動度、停損、部位大小、產業集中度。

這裡全部是「可以直接驗算的事實」（價格怎麼動、虧損上限是多少），不是預測。
不論選股分數準不準，這些資訊都有用；但它們是參考，不是保證：
- 停損價不保證成交，隔天跳空開低會虧得比預期多（因此另外顯示近期最大跳空）。
- 波動等級只描述「最近」的波動，不保證未來。

原則：資料不足就回傳 None，不用 0 補；輸入不合理就丟 ValueError，不靜默修正。
"""
from __future__ import annotations

import math

import pandas as pd

# ---- 事先固定的慣例（不是用報酬調出來的）----
VOL_WINDOW = 20            # 日報酬標準差的視窗
ATR_WINDOW = 14
DRAWDOWN_WINDOW = 60       # 最大單日跌幅、跳空、區間回撤的觀察視窗
RISK_LOW_BELOW = 0.02      # 日波動 < 2% → 低
RISK_HIGH_FROM = 0.035     # 日波動 >= 3.5% → 高；中間為「中」
ATR_STOP_MULTIPLE = 2.0
ROUND_TRIP_COST = 0.0078   # 來回約 0.78%（手續費、證交稅、滑價），與回測一致
MAX_INDUSTRY_SHARE = 0.40  # 單一產業超過這個比例就提醒
MIN_PICKS_FOR_CONCENTRATION = 3
BOARD_LOT = 1000

REQUIRED = ["Open", "High", "Low", "Close"]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"價格資料缺少欄位：{', '.join(missing)}")
    return df.sort_index().dropna(subset=REQUIRED)


def risk_metrics(df: pd.DataFrame) -> dict:
    """由日 K 計算風險指標；樣本不足的指標為 None（不補 0）。"""
    data = _clean(df)
    close = data["Close"].astype(float)
    out = {"vol20": None, "atr14": None, "atr_pct": None, "worst_1d": None, "worst_gap": None,
           "drawdown_60": None, "n_bars": int(len(data)), "close": float(close.iloc[-1]) if len(close) else None}
    if len(data) < 2:
        return out
    prev = close.shift(1)
    ret = (close / prev - 1).dropna()
    if len(ret) >= VOL_WINDOW:
        out["vol20"] = float(ret.tail(VOL_WINDOW).std(ddof=1))
    true_range = pd.concat([
        data["High"] - data["Low"], (data["High"] - prev).abs(), (data["Low"] - prev).abs()], axis=1).max(axis=1).iloc[1:]
    if len(true_range) >= ATR_WINDOW:
        out["atr14"] = float(true_range.tail(ATR_WINDOW).mean())
        out["atr_pct"] = out["atr14"] / float(close.iloc[-1])
    if len(ret) >= VOL_WINDOW:
        out["worst_1d"] = float(ret.tail(DRAWDOWN_WINDOW).min())
        gap = (data["Open"] / prev - 1).dropna()
        out["worst_gap"] = float(gap.tail(DRAWDOWN_WINDOW).min())
        window = close.tail(DRAWDOWN_WINDOW)
        out["drawdown_60"] = float((window / window.cummax() - 1).min())
    return out


def risk_level(vol20: float | None) -> str:
    """依近 20 日日波動分三級；資料不足回「資料不足」。"""
    if vol20 is None or (isinstance(vol20, float) and math.isnan(vol20)):
        return "資料不足"
    if vol20 < RISK_LOW_BELOW:
        return "低"
    if vol20 < RISK_HIGH_FROM:
        return "中"
    return "高"


def atr_stop(close: float, atr: float | None, multiple: float = ATR_STOP_MULTIPLE) -> float | None:
    """以 ATR 估的停損價 = 收盤 − 倍數 × ATR；ATR 缺或結果不為正時回 None。"""
    if atr is None or close is None or multiple <= 0:
        return None
    stop = close - multiple * atr
    return round(stop, 2) if stop > 0 else None


def position_size(capital: float, risk_pct: float, max_weight: float, entry: float, stop: float,
                  cost_rate: float = ROUND_TRIP_COST) -> dict:
    """依「每筆最多虧本金的 risk_pct」與「單檔最多佔本金 max_weight」算可買股數。

    每股預期虧損 = (進場價 − 停損價) + 進場價 × 來回成本（保守地把成本也算進虧損）。
    股數取「風險上限」與「單檔比重上限」兩者較小者，並無條件捨去到整股。
    台股可買零股，所以同時給股數與張數（1 張 = 1000 股）。
    """
    for name, value in (("本金", capital), ("單筆風險比例", risk_pct), ("單檔上限", max_weight), ("進場價", entry)):
        if value is None or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name}必須是大於 0 的數字")
    if risk_pct > 1 or max_weight > 1:
        raise ValueError("單筆風險比例與單檔上限必須以 0~1 表示（例如 1% = 0.01）")
    if stop is None or not math.isfinite(stop) or stop <= 0 or stop >= entry:
        raise ValueError("停損價必須大於 0 且低於進場價")
    loss_per_share = (entry - stop) + entry * cost_rate
    by_risk = math.floor(capital * risk_pct / loss_per_share)
    by_weight = math.floor(capital * max_weight / entry)
    shares = max(0, min(by_risk, by_weight))
    return {
        "shares": shares, "lots": shares // BOARD_LOT, "odd_shares": shares % BOARD_LOT,
        "binding": "風險上限" if by_risk <= by_weight else "單檔比重上限",
        "position_value": shares * entry, "weight": shares * entry / capital,
        "planned_loss": shares * loss_per_share, "planned_loss_pct": shares * loss_per_share / capital,
        "loss_per_share": loss_per_share,
    }


def concentration(codes, industry_map: dict) -> dict:
    """推薦名單的產業分布。找不到產業的股票單獨計為「未知」，不併入任何產業，也不從總數中默默扣掉。"""
    codes = list(dict.fromkeys(codes))
    counts: dict[str, int] = {}
    unknown = 0
    for code in codes:
        info = industry_map.get(code)
        if not info:
            unknown += 1
            continue
        counts[info["industry"]] = counts.get(info["industry"], 0) + 1
    known = sum(counts.values())
    shares = {k: v / known for k, v in counts.items()} if known else {}
    top = max(counts, key=counts.get) if counts else None
    hhi = sum(s * s for s in shares.values()) if shares else None
    warn = bool(top and known >= MIN_PICKS_FOR_CONCENTRATION and shares[top] > MAX_INDUSTRY_SHARE)
    return {"total": len(codes), "known": known, "unknown": unknown,
            "counts": dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            "shares": shares, "top": top, "top_share": shares[top] if top else None,
            "hhi": hhi, "warning": warn}


def portfolio_summary(positions: list[dict]) -> dict:
    """多檔部位加總：總投入比重與「全部停損時」的合計虧損（不含跳空）。"""
    weight = sum(p["weight"] for p in positions)
    loss = sum(p["planned_loss_pct"] for p in positions)
    return {"n": len(positions), "total_weight": weight, "total_planned_loss_pct": loss, "over_capital": weight > 1 + 1e-9}
