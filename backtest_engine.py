"""Cost-aware backtest engine for stock-selection strategies.

Pure pandas/numpy, no network. Design choices that keep results conservative:

* A signal is formed from the close of the signal date, so the position is
  entered at the *next session's open*, never at the signal-day close.
* Round-trip costs (commission both ways, sell-side transaction tax, adverse
  slippage both ways) are deducted from every trade.
* A fixed-percentage stop uses the day's low; gaps through the stop fill at the
  open, not at the stop price.
* An entry that opens locked at the daily limit-up is treated as unfillable and
  skipped (and counted) instead of being assumed to fill.
* Trades whose exit session is not yet available are *incomplete* and excluded,
  never marked to a partial price.

Known simplification: locked limit-down exits are not modelled, so stop losses
in such events are optimistic.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

LIMIT_UP_PCT = 0.095  # Taiwan daily limit is +/-10%; 9.5% open with no range = locked


@dataclass(frozen=True)
class CostModel:
    """Per-side rates. Defaults assume list-price commission (no broker discount)."""
    commission_rate: float = 0.001425
    tax_rate: float = 0.003  # ordinary stocks, charged on the sell side
    slippage_rate: float = 0.001  # adverse fill vs the quoted price, each side

    def round_trip_estimate(self) -> float:
        return 2 * self.commission_rate + self.tax_rate + 2 * self.slippage_rate


ZERO_COST = CostModel(0.0, 0.0, 0.0)


def _net_return(entry_raw: float, exit_raw: float, cost: CostModel) -> float:
    buy_price = entry_raw * (1 + cost.slippage_rate)
    cash_out = buy_price * (1 + cost.commission_rate)
    sell_price = exit_raw * (1 - cost.slippage_rate)
    cash_in = sell_price * (1 - cost.commission_rate - cost.tax_rate)
    return cash_in / cash_out - 1


def simulate_trade(frame: pd.DataFrame, signal_date, horizon: int,
                   stop_pct: float | None = None, cost: CostModel = CostModel()) -> dict:
    """Simulate one long trade signalled at the close of ``signal_date``.

    Returns a dict whose ``status`` is one of ``filled``, ``no_signal_bar``,
    ``incomplete`` (exit session not available yet) or ``unfillable_limit_up``.
    Only ``filled`` trades carry returns.
    """
    dates = pd.DatetimeIndex(frame.index)
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    dates = dates.normalize()
    signal_ts = pd.Timestamp(signal_date).normalize()
    matches = np.flatnonzero(dates == signal_ts)
    if len(matches) == 0:
        return {"status": "no_signal_bar"}
    pos = int(matches[-1])
    entry_idx, last_idx = pos + 1, pos + int(horizon)
    if last_idx >= len(frame):
        return {"status": "incomplete"}

    opens = frame["Open"].to_numpy(dtype=float)
    highs = frame["High"].to_numpy(dtype=float)
    lows = frame["Low"].to_numpy(dtype=float)
    closes = frame["Close"].to_numpy(dtype=float)
    entry_open = opens[entry_idx]
    prev_close = closes[pos]
    if not (entry_open > 0 and prev_close > 0):
        return {"status": "no_signal_bar"}
    if entry_open >= prev_close * (1 + LIMIT_UP_PCT) and highs[entry_idx] == lows[entry_idx]:
        return {"status": "unfillable_limit_up"}

    stop_price = entry_open * (1 - stop_pct) if stop_pct else None
    exit_idx, exit_raw, reason = last_idx, closes[last_idx], "horizon"
    if stop_price is not None:
        for i in range(entry_idx, last_idx + 1):
            if lows[i] <= stop_price:
                # A gap that opens below the stop fills at the open, not the stop.
                exit_idx, exit_raw, reason = i, min(opens[i], stop_price), "stop"
                break
    return {
        "status": "filled",
        "entry_date": dates[entry_idx], "exit_date": dates[exit_idx],
        "entry_price": float(entry_open), "exit_price": float(exit_raw),
        "exit_reason": reason, "bars_held": exit_idx - entry_idx + 1,
        "gross_return": float(exit_raw / entry_open - 1),
        "net_return": float(_net_return(entry_open, exit_raw, cost)),
    }


# --------------------------------------------------------------------------
# Portfolio-level statistics
# --------------------------------------------------------------------------
def top_n(group: pd.DataFrame, score: pd.Series, n: int) -> pd.DataFrame:
    """Highest ``score`` first; ties broken by code so results are deterministic."""
    ranked = group.assign(_score=score).sort_values(["_score", "code"], ascending=[False, True])
    return ranked.head(n).drop(columns="_score")


def equity_curve(period_returns) -> np.ndarray:
    values = np.asarray(list(period_returns), dtype=float)
    return np.cumprod(1.0 + values) if len(values) else np.array([])


def max_drawdown(period_returns) -> float:
    """Largest peak-to-trough fall of the compounded curve (negative number or 0)."""
    curve = equity_curve(period_returns)
    if not len(curve):
        return 0.0
    curve = np.concatenate([[1.0], curve])
    peaks = np.maximum.accumulate(curve)
    return float((curve / peaks - 1.0).min())


def summarize_periods(period_returns, periods_per_year: float) -> dict:
    values = np.asarray([v for v in period_returns if v is not None and not np.isnan(v)], dtype=float)
    if not len(values):
        return {"periods": 0}
    std = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
    gains, losses = values[values > 0].sum(), -values[values < 0].sum()
    return {
        "periods": int(len(values)),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "std": std,
        "win_rate": float((values > 0).mean()),
        "cumulative": float(np.prod(1 + values) - 1),
        "max_drawdown": max_drawdown(values),
        "profit_factor": float(gains / losses) if losses > 0 else float("inf") if gains > 0 else float("nan"),
        "sharpe_annualised": (
            float(values.mean() / std * np.sqrt(periods_per_year)) if std and std > 0 else float("nan")
        ),
    }


def paired_bootstrap(diff, n_boot: int = 5000, seed: int = 0) -> dict:
    """Bootstrap the mean of paired per-period differences (strategy minus baseline).

    With few periods the interval is wide; that width *is* the information.
    """
    values = np.asarray([v for v in diff if v is not None and not np.isnan(v)], dtype=float)
    if len(values) < 2:
        return {"n": int(len(values)), "mean": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "p_better": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return {
        "n": int(len(values)), "mean": float(values.mean()),
        "ci_low": float(np.percentile(means, 2.5)), "ci_high": float(np.percentile(means, 97.5)),
        "p_better": float((means > 0).mean()),
    }


# --------------------------------------------------------------------------
# Walk-forward selection of the institutional-trend weight
# --------------------------------------------------------------------------
def period_return(obs: pd.DataFrame, score: pd.Series, ret_col: str, n: int) -> float:
    """Mean net return of the top-n picks on one date; NaN if nothing was tradable."""
    picks = top_n(obs, score, n)
    values = picks[ret_col].dropna()
    return float(values.mean()) if len(values) else float("nan")


def weighted_score(obs: pd.DataFrame, trend_weight: float) -> pd.Series:
    return obs["tech"] + obs["daily_inst"] + trend_weight * obs["trend"]


def walk_forward_weights(observations: pd.DataFrame, ret_col: str, weights, n: int,
                         min_train: int = 6) -> pd.DataFrame:
    """Expanding-window walk-forward choice of the trend weight.

    For each date after ``min_train`` dates, pick the weight with the highest mean
    return over *earlier* dates only, then apply it to the current date. Ties go
    to the smallest weight (prefer not to rely on the experimental signal).
    """
    dates = sorted(observations["date"].unique())
    by_date = {d: observations[observations["date"] == d] for d in dates}
    table = {w: {d: period_return(by_date[d], weighted_score(by_date[d], w), ret_col, n)
                 for d in dates} for w in weights}
    rows = []
    for i, d in enumerate(dates):
        if i < min_train:
            continue
        past = dates[:i]
        means = {w: np.nanmean([table[w][p] for p in past]) for w in weights}
        best = max(sorted(weights), key=lambda w: (means[w] if not np.isnan(means[w]) else -np.inf))
        # sorted() + max() keeps the first (smallest) weight on exact ties
        rows.append({"date": d, "chosen_weight": best, "return": table[best][d],
                     **{f"fixed_{w}": table[w][d] for w in weights}})
    return pd.DataFrame(rows)
