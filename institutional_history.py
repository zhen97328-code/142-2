"""Historical institutional trading trends from official TWSE/TPEx daily reports.

Historical data is kept separate from the existing score until it has been
backtested. Missing sessions never become zero flows.
"""
from __future__ import annotations

import json
import logging
import os
import random
import threading
import time
from collections import Counter
from datetime import date, datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from market_calendar import filter_session_dates, is_market_closed

LOGGER = logging.getLogger(__name__)
TZ = ZoneInfo("Asia/Taipei")
HEADERS = {"User-Agent": "Mozilla/5.0"}
TWSE_URL = "https://www.twse.com.tw/rwd/zh/fund/T86"
TPEX_URL = "https://www.tpex.org.tw/www/zh-tw/insti/dailyTrade"
_CACHE_LOCK = threading.Lock()
_DAY_CACHE = {}
_CACHE_TTL = 6 * 60 * 60
_FAILURE_TTL = 30

# Per-market request policy. TPEx sits behind a CDN whose TLS handshake to the
# origin intermittently times out or returns HTTP 525 under sustained historical
# queries, so it gets a longer connect timeout, more attempts, longer backoff
# and wider spacing between request starts than TWSE.
_REQUEST_POLICY = {
    "上市": {"timeout": (8, 25), "attempts": 3, "backoff_base": 1.0,
             "max_backoff": 8.0, "min_interval": 0.3},
    "上櫃": {"timeout": (15, 30), "attempts": 5, "backoff_base": 2.0,
             "max_backoff": 30.0, "min_interval": 0.8},
}
_THROTTLE_LOCKS = {market: threading.Lock() for market in _REQUEST_POLICY}
_LAST_REQUEST_AT = {market: 0.0 for market in _REQUEST_POLICY}

# Optional on-disk cache of *verified* past sessions. Official daily reports for
# a finished session do not change, so a validated copy can be reused across
# runs; every entry keeps its source and fetch time and is re-validated on load.
CACHE_DIR_ENV = "INSTITUTIONAL_HISTORY_CACHE_DIR"
_DISK_CACHE_VERSION = 1
_FLOW_KEYS = ("foreign", "trust", "dealer", "total")
_STATS_LOCK = threading.Lock()
_FETCH_STATS = Counter()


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


def _count(event):
    with _STATS_LOCK:
        _FETCH_STATS[event] += 1


def fetch_stats():
    """Counts of how day reports were obtained in this process (for run logs)."""
    with _STATS_LOCK:
        return dict(_FETCH_STATS)


def _throttle(market):
    """Space out request starts per market so retries do not hammer an upstream."""
    interval = _REQUEST_POLICY[market]["min_interval"]
    with _THROTTLE_LOCKS[market]:
        wait = _LAST_REQUEST_AT[market] + interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _LAST_REQUEST_AT[market] = time.monotonic()


def _get_json(market, url, params):
    _throttle(market)
    response = requests.get(
        url, params=params, headers=HEADERS, timeout=_REQUEST_POLICY[market]["timeout"]
    )
    response.raise_for_status()
    return response.json()


def _valid_records(records):
    """Structural and accounting check shared by the parsers' output and disk cache."""
    if not isinstance(records, dict) or not records:
        return False
    for code, row in records.items():
        if not isinstance(code, str) or not code or not isinstance(row, dict):
            return False
        values = [row.get(key) for key in _FLOW_KEYS]
        if any(type(value) is not int for value in values):
            return False
        if values[0] + values[1] + values[2] != values[3]:
            return False
    return True


def _cache_dir():
    raw = os.environ.get(CACHE_DIR_ENV, "").strip()
    return Path(raw) if raw else None


def _disk_cache_path(base, market, day):
    folder = "twse" if market == "上市" else "tpex"
    return base / folder / f"{day.isoformat()}.json"


def _load_disk_day(market, day):
    base = _cache_dir()
    if base is None:
        return None
    path = _disk_cache_path(base, market, day)
    if not path.exists():
        return None
    try:
        entry = json.loads(path.read_text(encoding="utf-8"))
        records = entry.get("records")
        if (
            entry.get("version") != _DISK_CACHE_VERSION
            or entry.get("market") != market
            or entry.get("date") != day.isoformat()
            or entry.get("record_count") != len(records or {})
            or not _valid_records(records)
        ):
            raise ValueError("快取內容與版本、市場、日期或會計恆等式不符")
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        # A damaged cache entry is ignored and re-fetched, never trusted.
        LOGGER.warning("忽略無效的法人歷史快取 %s：%s", path, exc)
        _count("disk_cache_rejected")
        return None
    return {
        "ok": True, "records": records, "error": None, "source": "disk_cache",
        "source_url": entry.get("source_url"), "fetched_at": entry.get("fetched_at"),
    }


def _store_disk_day(market, day, records, url, params):
    base = _cache_dir()
    # Only finished sessions are cached; today's report may still be pending.
    if base is None or day >= datetime.now(TZ).date() or not _valid_records(records):
        return
    path = _disk_cache_path(base, market, day)
    entry = {
        "version": _DISK_CACHE_VERSION,
        "market": market,
        "date": day.isoformat(),
        "source_url": url,
        "source_params": params,
        "fetched_at": datetime.now(TZ).isoformat(timespec="seconds"),
        "record_count": len(records),
        "records": records,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(entry, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        # Caching is an optimisation; failing to write must not fail the fetch.
        LOGGER.warning("無法寫入法人歷史快取 %s：%s", path, exc)


def _forget_failure(market, day):
    """Drop a cached failure so the next request goes to the network again."""
    key = (market, day.isoformat())
    with _CACHE_LOCK:
        cached = _DAY_CACHE.get(key)
        if cached and not cached[1].get("ok"):
            del _DAY_CACHE[key]


def _retry_delay(policy, attempt, exc):
    retry_after = None
    response_obj = getattr(exc, "response", None)
    if response_obj is not None:
        retry_after = getattr(response_obj, "headers", {}).get("Retry-After")
    try:
        if retry_after:
            return min(policy["max_backoff"], max(0.0, float(retry_after)))
    except (TypeError, ValueError):
        pass
    delay = min(policy["max_backoff"], policy["backoff_base"] * (2 ** attempt))
    # Jitter keeps concurrent workers from retrying in lockstep.
    return delay + random.uniform(0, delay * 0.25)


def _fetch_day(market, day):
    key = (market, day.isoformat())
    now = time.monotonic()
    with _CACHE_LOCK:
        cached = _DAY_CACHE.get(key)
        if cached and cached[0] > now:
            return cached[1]
    disk_result = _load_disk_day(market, day)
    if disk_result is not None:
        _count("disk_cache_hit")
        with _CACHE_LOCK:
            _DAY_CACHE[key] = (time.monotonic() + _CACHE_TTL, disk_result)
        return disk_result
    if market == "上市":
        params = {"response": "json", "date": day.strftime("%Y%m%d"), "selectType": "ALLBUT0999"}
        url = TWSE_URL
    else:
        roc = f"{day.year - 1911}/{day.month:02d}/{day.day:02d}"
        params = {"type": "Daily", "sect": "EW", "date": roc, "id": "", "response": "json"}
        url = TPEX_URL
    policy = _REQUEST_POLICY[market]
    last_error = None
    retryable = False
    attempts = 0
    for attempt in range(policy["attempts"]):
        attempts = attempt + 1
        used_params = params
        try:
            payload = _get_json(market, url, params)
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
                        fallback_payload = _get_json(market, url, fallback_params)
                        try:
                            records = parse_twse_history(fallback_payload, day)
                        except (ValueError, TypeError, KeyError) as fallback_error:
                            raise ValueError(
                                f"{primary_error}; selectType=ALL 備援亦失敗：{fallback_error}"
                            ) from fallback_error
                        used_params = fallback_params
                    else:
                        raise
            else:
                records = parse_tpex_history(payload, day)
            result = {
                "ok": True, "records": records, "error": None, "source": "network",
                "source_url": url, "attempts": attempts,
            }
            _count("network_ok")
            if attempt:
                _count("network_ok_after_retry")
            if records:
                _store_disk_day(market, day, records, url, used_params)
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
                # 5xx includes Cloudflare 52x origin/handshake errors seen on TPEx.
                retryable = status_code == 429 or (status_code is not None and status_code >= 500)
            if not retryable or attempt == policy["attempts"] - 1:
                break
            _count("network_retry")
            time.sleep(_retry_delay(policy, attempt, exc))
        except (ValueError, TypeError, KeyError) as exc:
            # Schema/date/JSON problems are data-quality failures, not transient
            # transport errors; retrying them only delays a clear warning.
            last_error = str(exc)
            retryable = False
            break
        except Exception as exc:
            last_error = str(exc)
            retryable = False
            break
    _count("network_failed")
    result = {
        "ok": False, "records": {}, "error": last_error or "未知 API 錯誤",
        "retryable": retryable, "attempts": attempts, "source": "network",
    }
    # Keep failures briefly only; a transient timeout should not poison later
    # requests for the same market/date for long.
    with _CACHE_LOCK:
        _DAY_CACHE[key] = (time.monotonic() + _FAILURE_TTL, result)
    return result


def fetch_market_days(market, days, repair_passes=2, repair_cooldown=15.0, max_workers=2):
    """Fetch whole-market reports for several sessions; return {day: result}.

    Each report covers every stock in the market, so a multi-stock backtest should
    fetch each (market, day) once here and read per-stock rows from the results.
    Transient failures (timeouts, 5xx/52x) get serial re-fetches after a cooldown;
    days that still fail keep their error and are never filled in.
    """
    days = list(days)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = dict(executor.map(lambda day: (day, _fetch_day(market, day)), days))
    for _ in range(max(0, int(repair_passes))):
        retry_days = [d for d in days if not results[d]["ok"] and results[d].get("retryable")]
        if not retry_days:
            break
        LOGGER.info("%s 法人歷史資料 %s 個日期暫時失敗，冷卻 %.0f 秒後重新查詢",
                    market, len(retry_days), repair_cooldown)
        time.sleep(repair_cooldown)
        for day in retry_days:
            _forget_failure(market, day)
            results[day] = _fetch_day(market, day)
    return results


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


def fetch_institutional_trend(stock_code, market, days=20, end_date=None, session_dates=None,
                              repair_passes=2, repair_cooldown=15.0):
    """Fetch up to the requested number of verified sessions for one market.

    With ``session_dates`` (historical/backtest use), days that failed with a
    transient transport error get up to ``repair_passes`` serial re-fetches after
    a cooldown. Days that still fail stay reported as errors; nothing is filled in.
    """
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
        day_results = fetch_market_days(
            market, target_dates, repair_passes=repair_passes, repair_cooldown=repair_cooldown,
        )
        for day in target_dates:
            day_result = day_results[day]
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
