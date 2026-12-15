"""Official TWSE/TPEx daily institutional trading data.

All net amounts are shares (股). Missing or malformed data is represented as
unavailable; it is never converted into a zero net flow.
"""
from __future__ import annotations

import logging
import threading
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import requests

logger = logging.getLogger(__name__)
TZ = ZoneInfo("Asia/Taipei")
HEADERS = {"User-Agent": "Mozilla/5.0"}
TWSE_URL = "https://www.twse.com.tw/rwd/zh/fund/T86"
TPEX_URL = "https://www.tpex.org.tw/openapi/v1/tpex_3insti_daily_trading"

_CACHE_LOCK = threading.Lock()
_CACHE = {"expires": 0.0, "twse": None, "tpex": None}


def _to_int(value):
    if value is None:
        return None
    text = str(value).strip().replace(",", "").replace("+", "")
    if text in {"", "--", "---", "N/A", "null", "None"}:
        return None
    try:
        return int(float(text))
    except (TypeError, ValueError, OverflowError):
        return None


def _parse_roc_date(value):
    raw = str(value or "").strip().replace("/", "").replace("-", "")
    if len(raw) != 7 or not raw.isdigit():
        return None
    try:
        return date(int(raw[:3]) + 1911, int(raw[3:5]), int(raw[5:7]))
    except ValueError:
        return None


def _parse_twse_payload(payload, requested_date):
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError("TWSE T86 回傳格式不符")
    fields = payload.get("fields") or []
    required = {
        "證券代號": "code",
        "外陸資買賣超股數(不含外資自營商)": "foreign_net",
        "投信買賣超股數": "trust_net",
        "自營商買賣超股數": "dealer_net",
        "三大法人買賣超股數": "total_net",
    }
    indexes = {}
    for field, key in required.items():
        if field not in fields:
            raise ValueError(f"TWSE T86 缺少欄位：{field}")
        indexes[key] = fields.index(field)

    records = {}
    for row in payload["data"]:
        if not isinstance(row, (list, tuple)) or len(row) < len(fields):
            continue
        code = str(row[indexes["code"]]).strip()
        values = {key: _to_int(row[index]) for key, index in indexes.items() if key != "code"}
        if not code or any(value is None for value in values.values()):
            continue
        if values["foreign_net"] + values["trust_net"] + values["dealer_net"] != values["total_net"]:
            logger.warning("TWSE T86 %s 法人合計不一致，略過該筆", code)
            continue
        records[code] = values
    return requested_date, records


def _parse_tpex_row(row):
    if not isinstance(row, dict):
        return None
    code = str(row.get("SecuritiesCompanyCode", "")).strip()
    ad_date = _parse_roc_date(row.get("Date"))
    if not code or ad_date is None:
        return None

    compact = {"".join(str(k).split()): v for k, v in row.items()}
    def get_value(key):
        return _to_int(compact.get("".join(key.split())))

    values = {
        "foreign_net": get_value("Foreign Investors include Mainland Area Investors (Foreign Dealers excluded)-Difference"),
        "trust_net": get_value("SecuritiesInvestmentTrustCompanies-Difference"),
        "dealer_net": get_value("Dealers-Difference"),
        "total_net": get_value("TotalDifference"),
    }
    if any(value is None for value in values.values()):
        return None
    if values["foreign_net"] + values["trust_net"] + values["dealer_net"] != values["total_net"]:
        logger.warning("TPEx %s 法人合計不一致，略過該筆", code)
        return None
    return code, ad_date, values


def _fetch_twse():
    today = datetime.now(TZ).date()
    last_error = None
    for offset in range(11):
        trading_date = today - timedelta(days=offset)
        params = {
            "response": "json",
            "date": trading_date.strftime("%Y%m%d"),
            "selectType": "ALLBUT0999",
        }
        try:
            response = requests.get(TWSE_URL, params=params, headers=HEADERS, timeout=12)
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict) and payload.get("data"):
                parsed_date, records = _parse_twse_payload(payload, trading_date)
                if records:
                    return {"date": parsed_date, "records": records, "error": None}
        except Exception as exc:
            last_error = str(exc)
            logger.warning("TWSE T86 取得失敗（%s）：%s", trading_date, exc)
    return {"date": None, "records": {}, "error": last_error or "近 11 日沒有可用資料"}


def _fetch_tpex():
    try:
        response = requests.get(TPEX_URL, headers=HEADERS, timeout=12)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list) or not payload:
            return {"date": None, "records": {}, "error": "TPEx 回傳空資料或格式不符"}
        records = {}
        dates = set()
        for row in payload:
            parsed = _parse_tpex_row(row)
            if parsed:
                code, ad_date, values = parsed
                dates.add(ad_date)
                records[code] = values
        if not records or len(dates) != 1:
            return {"date": None, "records": {}, "error": "TPEx 日期不一致或沒有通過欄位驗證的資料"}
        return {"date": dates.pop(), "records": records, "error": None}
    except Exception as exc:
        logger.warning("TPEx 三大法人資料取得失敗：%s", exc)
        return {"date": None, "records": {}, "error": str(exc)}


def _load_market_data(force_refresh=False):
    import time
    now = time.monotonic()
    with _CACHE_LOCK:
        if not force_refresh and _CACHE["expires"] > now:
            return _CACHE["twse"], _CACHE["tpex"]
    twse = _fetch_twse()
    tpex = _fetch_tpex()
    with _CACHE_LOCK:
        _CACHE.update({"expires": now + 300, "twse": twse, "tpex": tpex})
    return twse, tpex


def fetch_institutional_snapshot(stock_code, force_refresh=False):
    """Return one stock's latest verified daily institutional net flows."""
    code = str(stock_code).strip().upper().replace(".TW", "").replace(".TWO", "")
    if not code:
        return {"status": "資料不足", "warnings": ["股票代號為空"]}
    try:
        twse, tpex = _load_market_data(force_refresh=force_refresh)
    except Exception as exc:
        return {"status": "資料不足", "warnings": [f"法人資料載入失敗：{exc}"]}

    if code in (twse or {}).get("records", {}):
        market_data, market, source = twse, "上市", "TWSE T86"
    elif code in (tpex or {}).get("records", {}):
        market_data, market, source = tpex, "上櫃", "TPEx OpenAPI"
    else:
        errors = [item.get("error") for item in (twse, tpex) if item and item.get("error")]
        if errors:
            return {"status": "資料不足", "warnings": errors}
        return {"status": "無個股資料", "warnings": ["官方當日法人報表沒有這檔股票；不視為零買超"]}

    return {
        "status": "合格",
        "date": market_data["date"].isoformat(),
        "market": market,
        "source": source,
        "unit": "股",
        **market_data["records"][code],
        "warnings": [],
    }


def clear_institutional_cache():
    with _CACHE_LOCK:
        _CACHE.update({"expires": 0.0, "twse": None, "tpex": None})
