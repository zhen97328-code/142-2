"""Historical institutional trading trends from official TWSE/TPEx daily reports.

Historical data is kept separate from the existing score until it has been
backtested. Missing sessions never become zero flows.
"""
from __future__ import annotations

import threading
import time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import requests

TZ = ZoneInfo("Asia/Taipei")
HEADERS = {"User-Agent": "Mozilla/5.0"}
TWSE_URL = "https://www.twse.com.tw/rwd/zh/fund/T86"
TPEX_URL = "https://www.tpex.org.tw/www/zh-tw/insti/dailyTrade"
_CACHE_LOCK = threading.Lock()
_DAY_CACHE = {}
_CACHE_TTL = 6 * 60 * 60


def _integer(value):
    if value is None:
        return None
    raw = str(value).strip().replace(",", "").replace("+", "")
    if raw in {"", "--", "---", "N/A", "null", "None"}:
        return None
    try:
        return int(float(raw))
    except (TypeError, ValueError, OverflowError):
        return None


def _parse_date(value):
    raw = str(value or "").strip().replace("/", "").replace("-", "")
    if len(raw) == 8 and raw.isdigit():
        try:
            return date(int(raw[:4]), int(raw[4:6]), int(raw[6:8]))
        except ValueError:
            return None
    if len(raw) == 7 and raw.isdigit():
        try:
            return date(int(raw[:3]) + 1911, int(raw[3:5]), int(raw[5:7]))
        except ValueError:
            return None
    return None


def parse_twse_history(payload, requested_date):
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError("TWSE 歷史資料格式不符")
    actual = _parse_date(payload.get("date"))
    if actual != requested_date:
        raise ValueError("TWSE 回傳日期與查詢日期不一致")
    fields = payload.get("fields") or []
    names = {
        "證券代號": "code",
        "外陸資買賣超股數(不含外資自營商)": "foreign",
        "投信買賣超股數": "trust",
        "自營商買賣超股數": "dealer",
        "三大法人買賣超股數": "total",
    }
    indexes = {}
    for label, key in names.items():
        if label not in fields:
            raise ValueError(f"TWSE 歷史資料缺少欄位：{label}")
        indexes[key] = fields.index(label)
    records = {}
    for row in payload["data"]:
        if not isinstance(row, (list, tuple)) or len(row) < len(fields):
            continue
        code = str(row[indexes["code"]]).strip()
        values = {key: _integer(row[idx]) for key, idx in indexes.items() if key != "code"}
        if not code or any(v is None for v in values.values()):
            continue
        if values["foreign"] + values["trust"] + values["dealer"] != values["total"]:
            continue
        records[code] = values
    return records


def parse_tpex_history(payload, requested_date):
    if not isinstance(payload, dict) or payload.get("stat") != "ok":
        raise ValueError("TPEx 歷史資料狀態不正確")
    if _parse_date(payload.get("date")) != requested_date:
        raise ValueError("TPEx 回傳日期與查詢日期不一致")
    tables = payload.get("tables")
    if not isinstance(tables, list) or not tables or not isinstance(tables[0], dict):
        raise ValueError("TPEx 歷史資料缺少明細表")
    rows = tables[0].get("data")
    if not isinstance(rows, list):
        raise ValueError("TPEx 歷史明細格式不符")
    records = {}
    # Repeated column labels require positional parsing plus accounting checks.
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 24:
            continue
        code = str(row[0]).strip()
        foreign = _integer(row[4])
        trust = _integer(row[13])
        dealer_self = _integer(row[16])
        dealer_hedge = _integer(row[19])
        dealer = _integer(row[22])
        total = _integer(row[23])
        if not code or any(v is None for v in (foreign, trust, dealer_self, dealer_hedge, dealer, total)):
            continue
        if dealer_self + dealer_hedge != dealer:
            continue
        if foreign + trust + dealer != total:
            continue
        records[code] = {"foreign": foreign, "trust": trust, "dealer": dealer, "total": total}
    return records


def _fetch_day(market, day):
    key = (market, day.isoformat())
    now = time.monotonic()
    with _CACHE_LOCK:
        cached = _DAY_CACHE.get(key)
        if cached and cached[0] > now:
            return cached[1]
    if market == "上市":
        params = {"response": "json", "date": day.strftime("%Y%m%d"), "selectType": "ALLBUT0999"}
        url = TWSE_URL
    else:
        roc = f"{day.year - 1911}/{day.month:02d}/{day.day:02d}"
        params = {"type": "Daily", "sect": "EW", "date": roc, "id": "", "response": "json"}
        url = TPEX_URL
    last_error = None
    for attempt in range(3):
        try:
            # Separate connect/read timeouts to bound each official API request.
            response = requests.get(url, params=params, headers=HEADERS, timeout=(8, 25))
            response.raise_for_status()
            payload = response.json()
            records = parse_twse_history(payload, day) if market == "上市" else parse_tpex_history(payload, day)
            result = {"ok": True, "records": records, "error": None}
            with _CACHE_LOCK:
                _DAY_CACHE[key] = (time.monotonic() + _CACHE_TTL, result)
            return result
        except requests.exceptions.RequestException as exc:
            last_error = str(exc)
            retryable = isinstance(exc, (
                requests.exceptions.Timeout,
                requests.exceptions.ConnectionError,
                requests.exceptions.ChunkedEncodingError,
            ))
            if isinstance(exc, requests.exceptions.HTTPError):
                status_code = getattr(getattr(exc, "response", None), "status_code", None)
                retryable = status_code == 429 or (status_code is not None and status_code >= 500)
            if not retryable or attempt == 2:
                break
            retry_after = None
            response_obj = getattr(exc, "response", None)
            if response_obj is not None:
                retry_after = getattr(response_obj, "headers", {}).get("Retry-After")
            try:
                delay = min(5.0, max(0.0, float(retry_after))) if retry_after else 0.5 * (2 ** attempt)
            except (TypeError, ValueError):
                delay = 0.5 * (2 ** attempt)
            time.sleep(delay)
        except (ValueError, TypeError, KeyError) as exc:
            # Schema/date/JSON problems are data-quality failures, not transient
            # transport errors; retrying them only delays a clear warning.
            last_error = str(exc)
            break
        except Exception as exc:
            last_error = str(exc)
            break
    result = {"ok": False, "records": {}, "error": last_error or "未知 API 錯誤"}
    # Keep failures briefly only; a transient timeout should not poison later
    # requests for the same market/date for five minutes.
    with _CACHE_LOCK:
        _DAY_CACHE[key] = (time.monotonic() + 30, result)
    return result


def _streak(values):
    count = 0
    for value in values:
        if value is None or value <= 0:
            break
        count += 1
    return count


def summarize_trend(records_by_date, stock_code, windows=(5, 10, 20)):
    """Summarize newest-first verified sessions; absent stock rows remain missing."""
    code = str(stock_code).strip().upper().replace(".TW", "").replace(".TWO", "")
    dates = sorted(records_by_date, reverse=True)
    stock_rows = [records_by_date[d].get(code) for d in dates]
    result = {"status": "資料不足", "sessions": len(dates), "coverage": 0}
    if not dates:
        result["warnings"] = ["沒有取得可驗證的交易日資料"]
        return result
    result["latest_date"] = dates[0].isoformat()
    result["coverage"] = sum(row is not None for row in stock_rows)
    for key in ("foreign", "trust", "dealer", "total"):
        values = [row.get(key) if row else None for row in stock_rows]
        result[f"{key}_streak"] = _streak(values)
        for window in windows:
            sample = values[:window]
            complete = len(sample) == window and all(v is not None for v in sample)
            result[f"{key}_{window}d_net"] = sum(sample) if complete else None
            result[f"{key}_{window}d_coverage"] = sum(v is not None for v in sample)
    result["status"] = "合格" if stock_rows[0] is not None else "資料不足"
    result["warnings"] = [] if result["status"] == "合格" else ["最新交易日缺少該股票法人資料"]
    return result


def fetch_institutional_trend(stock_code, market, days=20, end_date=None, session_dates=None):
    """Fetch up to the requested number of verified sessions for one market."""
    if market not in {"上市", "上櫃"}:
        return {"status": "資料不足", "warnings": ["市場參數必須是上市或上櫃"]}
    if not str(stock_code).strip():
        return {"status": "資料不足", "warnings": ["股票代號為空"]}
    try:
        requested = max(5, min(int(days), 20))
    except (TypeError, ValueError):
        requested = 20
    end = end_date or datetime.now(TZ).date()
    records_by_date = {}
    errors = []
    if session_dates is not None:
        # Backtests supply actual exchange sessions from the stock's own OHLC
        # history, so weekends and exchange holidays are never queried as sessions.
        target_dates = []
        for value in session_dates:
            parsed = value if isinstance(value, date) else _parse_date(value)
            if parsed and parsed <= end and parsed not in target_dates:
                target_dates.append(parsed)
        target_dates = sorted(target_dates, reverse=True)[:requested]
        for day in target_dates:
            day_result = _fetch_day(market, day)
            if not day_result["ok"]:
                errors.append(f"{day.isoformat()}：{day_result['error']}")
            elif day_result["records"]:
                records_by_date[day] = day_result["records"]
    else:
        cursor = end
        calendar_days = 0
        while len(records_by_date) < requested and calendar_days < 55:
            if cursor.weekday() < 5:
                day_result = _fetch_day(market, cursor)
                if not day_result["ok"]:
                    errors.append(f"{cursor.isoformat()}：{day_result['error']}")
                elif day_result["records"]:
                    records_by_date[cursor] = day_result["records"]
            cursor -= timedelta(days=1)
            calendar_days += 1
    summary = summarize_trend(records_by_date, stock_code)
    if errors:
        summary["status"] = "資料不足"
        summary["warnings"] = ["歷史 API 有日期查詢失敗，無法確認交易日完整性"] + errors[:3]
    elif len(records_by_date) < requested:
        summary["status"] = "資料不足"
        summary["warnings"] = [f"只取得 {len(records_by_date)} 個交易日，未達需求 {requested} 日"]
    summary["market"] = market
    summary["requested_sessions"] = requested
    summary["market_sessions"] = len(records_by_date)
    summary["session_dates"] = [d.isoformat() for d in sorted(records_by_date, reverse=True)]
    return summary


def clear_history_cache():
    with _CACHE_LOCK:
        _DAY_CACHE.clear()
