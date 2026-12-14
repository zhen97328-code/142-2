"""Historical institutional trading trends from official TWSE/TPEx daily reports.

Historical data is kept separate from the existing score until it has been
backtested. Missing sessions never become zero flows.
"""
from __future__ import annotations

import threading
import time
from datetime import date, datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import requests

from market_calendar import filter_session_dates, is_market_closed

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
    if not isinstance(payload, dict):
        raise ValueError(f"TWSE 回傳內容不是 JSON 物件：{type(payload).__name__}")
    stat = str(payload.get("stat", "")).strip()
    if stat != "OK":
        # Non-trading days, unavailable reports and upstream messages do not
        # share the normal T86 schema. Preserve the official status for diagnosis.
        raise ValueError(f"TWSE T86 stat 非 OK：{stat or '缺少 stat 欄位'}")
    if not isinstance(payload.get("fields"), list) or not isinstance(payload.get("data"), list):
        keys = sorted(str(k) for k in payload.keys())
        raise ValueError(f"TWSE T86 回傳結構不完整：keys={keys}")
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
            if market == "上市":
                try:
                    records = parse_twse_history(payload, day)
                except ValueError as primary_error:
                    # Some historical T86 dates respond differently to the
                    # default warrant filter. Retry once with ALL, but never
                    # accept a response unless its date, schema and totals pass.
                    if isinstance(payload, dict) and str(payload.get("stat", "")).strip() != "OK":
                        fallback_params = dict(params)
                        fallback_params["selectType"] = "ALL"
                        fallback_response = requests.get(
                            url, params=fallback_params, headers=HEADERS, timeout=(8, 25)
                        )
                        fallback_response.raise_for_status()
                        fallback_payload = fallback_response.json()
                        try:
                            records = parse_twse_history(fallback_payload, day)
                        except (ValueError, TypeError, KeyError) as fallback_error:
                            raise ValueError(
                                f"{primary_error}; selectType=ALL 備援亦失敗：{fallback_error}"
                            ) from fallback_error
                    else:
                        raise
            else:
                records = parse_tpex_history(payload, day)
            result = {"ok": True, "records": records, "error": None}
            with _CACHE_LOCK:
                _DAY_CACHE[key] = (time.monotonic() + _CACHE_TTL, result)
            return result
        except requests.exceptions.RequestException as exc:
            last_error = str(exc)
            # Some exchange gateways return an empty/non-JSON body with HTTP 200.
            # requests.JSONDecodeError is also a RequestException, so explicitly
            # treat ValueError-compatible decode failures as transient and retry.
            retryable = isinstance(exc, (
                requests.exceptions.Timeout,
                requests.exceptions.ConnectionError,
                requests.exceptions.ChunkedEncodingError,
            )) or isinstance(exc, ValueError)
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
                delay = min(8.0, max(0.0, float(retry_after))) if retry_after else 1.0 * (2 ** attempt)
            except (TypeError, ValueError):
                delay = 1.0 * (2 ** attempt)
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


def summarize_trend(records_by_date, stock_code, windows=(5, 10, 20), required_sessions=None):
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
    required_window = int(required_sessions) if required_sessions is not None else (max(windows) if windows else len(dates))
    required_coverage = result.get(f"total_{required_window}d_coverage", 0)
    complete_stock_history = len(dates) >= required_window and required_coverage == required_window
    result["status"] = "合格" if complete_stock_history else "資料不足"
    if result["status"] == "合格":
        result["warnings"] = []
    else:
        result["warnings"] = [
            f"該股票法人資料完整度不足：{required_coverage}/{required_window} 個交易日"
        ]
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
    deferred_current_day = False
    if session_dates is not None:
        # Backtests supply the complete price-history index up to the signal date.
        # Filter weekends and verified closure dates before choosing the newest N
        # sessions, so an emergency closure never consumes one of the 20 slots.
        target_dates = filter_session_dates(session_dates, end=end, limit=requested)
        # Historical backtests may need many market sessions. Fetch a small,
        # bounded number concurrently so transient slow responses do not make
        # the entire 20-session window exceed the workflow time limit.
        with ThreadPoolExecutor(max_workers=2) as executor:
            day_results = executor.map(lambda day: (day, _fetch_day(market, day)), target_dates)
            for day, day_result in day_results:
                if not day_result["ok"]:
                    errors.append(f"{day.isoformat()}：{day_result['error']}")
                elif day_result["records"]:
                    records_by_date[day] = day_result["records"]
                else:
                    errors.append(f"{day.isoformat()}：官方 API 回傳成功但沒有可驗證的法人資料列")
    else:
        cursor = end
        calendar_days = 0
        current_day = datetime.now(TZ).date()
        while len(records_by_date) < requested and calendar_days < 55:
            if not is_market_closed(cursor):
                day_result = _fetch_day(market, cursor)
                if not day_result["ok"]:
                    error = str(day_result.get("error") or "未知 API 錯誤")
                    # The current day's official report is not available before
                    # the exchange publishes it. Defer only this exact no-data
                    # response; transport/schema failures remain visible errors.
                    expected_unpublished_today = (
                        cursor == current_day and "沒有符合條件的資料" in error
                    )
                    if expected_unpublished_today:
                        deferred_current_day = True
                    else:
                        errors.append(f"{cursor.isoformat()}：{error}")
                elif day_result["records"]:
                    records_by_date[cursor] = day_result["records"]
            cursor -= timedelta(days=1)
            calendar_days += 1
    summary = summarize_trend(records_by_date, stock_code, required_sessions=requested)
    if errors:
        summary["status"] = "資料不足"
        summary["warnings"] = ["歷史 API 有日期查詢失敗或無有效資料列，無法確認交易日完整性"] + errors[:5]
    elif len(records_by_date) < requested:
        summary["status"] = "資料不足"
        summary["warnings"] = [f"只取得 {len(records_by_date)} 個市場交易日，未達需求 {requested} 日"]
    elif summary.get("status") != "合格":
        summary["status"] = "資料不足"
        summary["warnings"] = summary.get("warnings") or ["個股法人資料完整度不足"]
    if deferred_current_day:
        summary.setdefault("warnings", [])
        summary["warnings"].append("當日法人報表尚未發布，已改用最近可驗證交易日計算")
    summary["market"] = market
    summary["requested_sessions"] = requested
    summary["market_sessions"] = len(records_by_date)
    summary["session_dates"] = [d.isoformat() for d in sorted(records_by_date, reverse=True)]
    return summary


def clear_history_cache():
    with _CACHE_LOCK:
        _DAY_CACHE.clear()
