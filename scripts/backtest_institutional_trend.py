"""Exploratory point-in-time backtest for institutional trend features.

This is a pilot comparison, not a production performance claim. It uses a
fixed, disclosed sample of liquid Taiwan equities and never changes live
ranking weights. Historical institutional data is validated by
institutional_history before it can affect a shadow score.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core
import institutional_history as history
from market_calendar import filter_market_frame

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

SAMPLE = [
    # 上市：半導體、電子代工、電源/散熱與金融
    ("2330", "台積電", "上市"),
    ("2317", "鴻海", "上市"),
    ("2454", "聯發科", "上市"),
    ("2881", "富邦金", "上市"),
    ("2882", "國泰金", "上市"),
    ("2308", "台達電", "上市"),
    ("2303", "聯電", "上市"),
    ("2382", "廣達", "上市"),
    ("2891", "中信金", "上市"),
    ("3231", "緯創", "上市"),
    # 上櫃：半導體設計、晶圓/封測與零組件
    ("6488", "環球晶", "上櫃"),
    ("5274", "信驊", "上櫃"),
    ("8299", "群聯", "上櫃"),
    ("3105", "穩懋", "上櫃"),
    ("5347", "世界", "上櫃"),
    ("6147", "頎邦", "上櫃"),
    ("6187", "萬潤", "上櫃"),
    ("3529", "力旺", "上櫃"),
    ("3374", "精材", "上櫃"),
    ("6510", "精測", "上櫃"),
]
FORWARD_WINDOWS = (5, 10, 20)


def _date_index(df):
    index = pd.DatetimeIndex(df.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    return index.normalize()


def technical_score(data):
    """Reproduce the current technical score components at a historical date."""
    close = data["Close"].astype(float)
    high = data["High"].astype(float)
    opn = data["Open"].astype(float)
    volume = data["Volume"].astype(float)
    if len(data) < 25:
        return None
    ma5 = close.rolling(5).mean().iloc[-1]
    ma20 = close.rolling(20).mean().iloc[-1]
    vol20 = volume.rolling(20).mean().iloc[-1]
    if pd.isna(ma5) or pd.isna(ma20) or pd.isna(vol20) or vol20 <= 0:
        return None
    latest_close = close.iloc[-1]
    latest_open = opn.iloc[-1]
    latest_vol = volume.iloc[-1]
    vol_ratio = latest_vol / vol20
    score = 0
    if latest_close > ma20 and ma5 > ma20:
        score += 2
    if latest_vol > vol20 * 2.0 and latest_close > latest_open:
        score += 3
    elif vol_ratio > 1.2 and latest_close > latest_open:
        score += 1
    surge_mask = (volume > volume.rolling(20).mean() * 2.0) & (close > opn)
    recent_cutoff = _date_index(data)[-1] - pd.Timedelta(days=30)
    recent_surge = int(surge_mask[_date_index(data) >= recent_cutoff].sum())
    score += min(int(recent_surge), 2)
    prev_high = high.iloc[-11:-1].max()
    if latest_close >= prev_high * 0.98:
        score += 1
    gap = (latest_close / ma20 - 1) * 100
    if gap > 12:
        score -= 1
    return {"score": score, "vol20": float(vol20), "close": float(latest_close)}


def daily_institutional_score(total_net, vol20):
    ratio = total_net / vol20 if vol20 > 0 else 0.0
    if ratio >= 0.05:
        return 2
    if ratio > 0:
        return 1
    if ratio < -0.05:
        return -1
    return 0


def trend_shadow_score(trend, vol20):
    """Bounded experimental score; cumulative 20-session flow normalized by volume."""
    total = trend.get("total_20d_net")
    if total is None or trend.get("total_20d_coverage") != 20 or vol20 <= 0:
        return None
    ratio = total / (vol20 * 20)
    if ratio >= 0.05:
        return 2
    if ratio > 0:
        return 1
    if ratio <= -0.05:
        return -1
    return 0


def forward_returns(data, signal_date):
    dates = _date_index(data)
    signal_positions = [i for i, d in enumerate(dates) if d.date() == signal_date]
    if not signal_positions:
        return None
    pos = signal_positions[-1]
    base = float(data["Close"].iloc[pos])
    out = {}
    for window in FORWARD_WINDOWS:
        future_pos = pos + window
        if future_pos >= len(data) or base <= 0:
            out[f"ret_{window}d"] = None
        else:
            out[f"ret_{window}d"] = float(data["Close"].iloc[future_pos]) / base - 1
    return out


def _signal_dates(frames):
    available = None
    for frame in frames:
        dates = set(_date_index(frame).date)
        available = dates if available is None else available.intersection(dates)
    ordered = sorted(available or [])
    if len(ordered) < 185:
        raise RuntimeError("樣本共同歷史交易日不足 185 日，無法進行八期且具備前後資料的回測")
    # Eight signal dates spaced 20 trading sessions apart. Their 20-session
    # forward-return windows do not overlap, reducing temporal dependence.
    return [
        ordered[-161], ordered[-141], ordered[-121], ordered[-101],
        ordered[-81], ordered[-61], ordered[-41], ordered[-21],
    ]


def backtest_coverage(detail, signal_dates, expected_codes):
    """Return per-date sample coverage and list dates missing any expected stock."""
    expected = {str(code) for code in expected_codes}
    coverage = {}
    incomplete = []
    for signal_date in signal_dates:
        date_text = signal_date.isoformat()
        rows = detail[detail["date"] == date_text]
        observed = set(rows["code"].astype(str)) & expected
        missing = sorted(expected - observed)
        coverage[date_text] = {
            "observed": len(observed),
            "expected": len(expected),
            "ratio": round(len(observed) / len(expected), 4) if expected else 0.0,
            "missing_codes": missing,
        }
        if missing:
            incomplete.append(date_text)
    return coverage, incomplete


def append_overall_summary(summary_df):
    """Append equal-observation aggregate metrics for each strategy."""
    overall_rows = []
    for strategy, group in summary_df.groupby("strategy", sort=False):
        row = {
            "date": "OVERALL",
            "strategy": strategy,
            "selected": "各期 Top 3 合併",
        }
        for window in FORWARD_WINDOWS:
            count_col = f"sample_count_{window}d"
            return_col = f"avg_ret_{window}d"
            positive_col = f"positive_rate_{window}d"
            counts = group[count_col].fillna(0).astype(int)
            total_count = int(counts.sum())
            row[count_col] = total_count
            if total_count:
                row[return_col] = float(
                    (group[return_col].fillna(0) * counts).sum() / total_count
                )
                row[positive_col] = float(
                    (group[positive_col].fillna(0) * counts).sum() / total_count
                )
            else:
                row[return_col] = None
                row[positive_col] = None
        overall_rows.append(row)
    return pd.concat([summary_df, pd.DataFrame(overall_rows)], ignore_index=True)


def run_backtest():
    # Longer history supports eight non-overlapping 20-session forward windows.
    start = (datetime.now(core.TZ) - timedelta(days=420)).strftime("%Y-%m-%d")
    frames = {}
    symbols = {}
    failed_price_history = []
    for code, name, market in SAMPLE:
        logging.info("下載 %s %s 歷史股價", code, name)
        yahoo_symbol = f"{code}.TWO" if market == "上櫃" else f"{code}.TW"
        frame, symbol = core.fetch_tw_stock_df(yahoo_symbol, start)
        if frame.empty or symbol is None:
            logging.error("%s %s (%s) 股價資料不可用", code, name, yahoo_symbol)
            failed_price_history.append(f"{code} {name} ({yahoo_symbol})")
            continue
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)
        raw_rows = len(frame)
        frame = filter_market_frame(frame.sort_index())
        removed_rows = raw_rows - len(frame)
        if removed_rows:
            logging.info("%s 已排除 %s 筆週末/已確認休市日資料列", code, removed_rows)
        if len(frame) < 25:
            logging.warning("%s 排除休市資料後，價格歷史不足 25 筆，略過", code)
            continue
        frames[code] = frame
        symbols[code] = (name, market, symbol)

    if failed_price_history:
        raise RuntimeError(
            "預先指定的股票樣本有價格歷史缺失，為避免靜默縮小樣本而中止："
            + "、".join(failed_price_history)
        )
    if len(frames) != len(SAMPLE):
        raise RuntimeError(
            f"可用股票樣本 {len(frames)}/{len(SAMPLE)} 檔，樣本數不一致，回測中止"
        )
    dates = _signal_dates(list(frames.values()))
    logging.info("回測訊號日期：%s", ", ".join(str(d) for d in dates))

    observations = []
    trend_cache = {}
    for code, frame in frames.items():
        name, market, symbol = symbols[code]
        index_dates = _date_index(frame)
        for signal_date in dates:
            positions = [i for i, d in enumerate(index_dates) if d.date() == signal_date]
            if not positions:
                continue
            pos = positions[-1]
            history_frame = frame.iloc[:pos + 1].copy()
            technical = technical_score(history_frame)
            returns = forward_returns(frame, signal_date)
            if technical is None or returns is None:
                continue
            cache_key = (market, signal_date)
            if cache_key not in trend_cache:
                trend_cache[cache_key] = {}
            if code not in trend_cache[cache_key]:
                # Pass the full point-in-time index; the calendar helper removes
                # emergency closures first, then takes the newest 20 real sessions.
                stock_sessions = [d.date() for d in index_dates[:pos + 1]]
                trend_cache[cache_key][code] = history.fetch_institutional_trend(
                    code, market, days=20, end_date=signal_date,
                    session_dates=stock_sessions,
                )
            trend = trend_cache[cache_key][code]
            if trend.get("status") != "合格" or trend.get("market_sessions") != 20:
                logging.warning("%s %s 法人歷史資料不足：%s", code, signal_date, trend.get("warnings"))
                continue
            latest_day = history._parse_date(trend.get("latest_date"))
            latest_record = history._fetch_day(market, latest_day)["records"].get(code)
            if not latest_record:
                logging.warning("%s %s 缺少最新法人資料", code, signal_date)
                continue
            old_inst_score = daily_institutional_score(latest_record["total"], technical["vol20"])
            shadow_score = trend_shadow_score(trend, technical["vol20"])
            if shadow_score is None:
                logging.warning("%s %s 20 日法人資料 coverage 不完整", code, signal_date)
                continue
            base_score = technical["score"] + old_inst_score
            observations.append({
                "date": signal_date.isoformat(), "code": code, "name": name,
                "market": market, "symbol": symbol,
                "baseline_score": base_score,
                "trend_score": shadow_score,
                "trend_adjusted_score": base_score + shadow_score,
                "total_20d_net": trend.get("total_20d_net"),
                "total_20d_coverage": trend.get("total_20d_coverage"),
                **returns,
            })

    if not observations:
        raise RuntimeError("沒有取得可用的完整樣本，回測中止，不產生虛假的績效結論")
    detail = pd.DataFrame(observations)
    detail_path = Path("institutional_trend_backtest_detail.csv")
    detail.to_csv(detail_path, index=False, encoding="utf-8-sig")

    summary = []
    for signal_date, group in detail.groupby("date"):
        for strategy, score_col in (
            ("原始分數", "baseline_score"),
            ("加入法人趨勢影子分數", "trend_adjusted_score"),
        ):
            selected = group.sort_values([score_col, "code"], ascending=[False, True]).head(3)
            row = {"date": signal_date, "strategy": strategy, "selected": ",".join(selected["code"])}
            for window in FORWARD_WINDOWS:
                values = selected[f"ret_{window}d"].dropna()
                row[f"avg_ret_{window}d"] = float(values.mean()) if len(values) else None
                row[f"positive_rate_{window}d"] = float((values > 0).mean()) if len(values) else None
                row[f"sample_count_{window}d"] = int(len(values))
            summary.append(row)

    summary_df = append_overall_summary(pd.DataFrame(summary))
    summary_path = Path("institutional_trend_backtest_summary.csv")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    coverage_by_date, incomplete_dates = backtest_coverage(
        detail, dates, frames.keys()
    )
    expected_observations = len(frames) * len(dates)
    print("BACKTEST_SAMPLE_STOCKS:", len(frames))
    print("BACKTEST_SIGNAL_DATES:", [str(d) for d in dates])
    print("BACKTEST_EXPECTED_OBSERVATIONS:", expected_observations)
    print("BACKTEST_OBSERVATIONS:", len(detail))
    # Where each official day report came from (network vs verified disk cache),
    # so a passing run can be traced back to its data sources.
    print("INSTITUTIONAL_FETCH_STATS:", json.dumps(history.fetch_stats(), sort_keys=True))
    print("BACKTEST_COVERAGE_BY_DATE:", json.dumps(coverage_by_date, ensure_ascii=False, sort_keys=True))
    print("BACKTEST_SUMMARY:")
    print(summary_df.to_string(index=False))
    print("DETAIL_FILE:", detail_path)
    print("SUMMARY_FILE:", summary_path)
    if incomplete_dates:
        raise RuntimeError(
            "回測資料完整度未達 100%，拒絕將不完整樣本視為有效比較；"
            f"缺資料日期：{', '.join(incomplete_dates)}。"
            "請檢查 detail CSV 與日期覆蓋診斷。"
        )


if __name__ == "__main__":
    run_backtest()
