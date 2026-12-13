"""Live schema smoke test for TWSE T86 and TPEx institutional data."""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import requests

TZ = ZoneInfo("Asia/Taipei")
HEADERS = {"User-Agent": "Mozilla/5.0"}
TWSE_URL = "https://www.twse.com.tw/rwd/zh/fund/T86"
TPEX_URL = "https://www.tpex.org.tw/openapi/v1/tpex_3insti_daily_trading"

TWSE_FIELDS = {
    "證券代號",
    "外陸資買賣超股數(不含外資自營商)",
    "投信買賣超股數",
    "自營商買賣超股數",
    "三大法人買賣超股數",
}
TPEX_FIELDS = {
    "SecuritiesCompanyCode",
    "Date",
    "Foreign Investors include Mainland Area Investors (Foreign Dealers excluded)-Difference",
    "SecuritiesInvestmentTrustCompanies-Difference",
    "Dealers-Difference",
    "TotalDifference",
}


def roc_date(value):
    raw = str(value or "").strip().replace("/", "").replace("-", "")
    if len(raw) != 7 or not raw.isdigit():
        return None
    try:
        return date(int(raw[:3]) + 1911, int(raw[3:5]), int(raw[5:7]))
    except ValueError:
        return None


def to_int(value):
    return int(str(value).strip().replace(",", "").replace("+", ""))


def check_twse():
    today = datetime.now(TZ).date()
    payload = None
    requested = None
    for offset in range(11):
        day = today - timedelta(days=offset)
        response = requests.get(
            TWSE_URL,
            params={"response": "json", "date": day.strftime("%Y%m%d"), "selectType": "ALLBUT0999"},
            headers=HEADERS,
            timeout=20,
        )
        response.raise_for_status()
        candidate = response.json()
        if isinstance(candidate, dict) and isinstance(candidate.get("data"), list) and candidate["data"]:
            payload, requested = candidate, day
            break
    if payload is None:
        raise RuntimeError("TWSE T86 最近 11 日未取得資料")

    fields = payload.get("fields") or []
    missing = TWSE_FIELDS - set(fields)
    if missing:
        raise RuntimeError(f"TWSE 欄位缺失：{sorted(missing)}")
    indexes = {name: fields.index(name) for name in TWSE_FIELDS}
    checked = 0
    mismatches = []
    for row in payload["data"]:
        if len(row) <= max(indexes.values()):
            continue
        try:
            foreign = to_int(row[indexes["外陸資買賣超股數(不含外資自營商)"]])
            trust = to_int(row[indexes["投信買賣超股數"]])
            dealer = to_int(row[indexes["自營商買賣超股數"]])
            total = to_int(row[indexes["三大法人買賣超股數"]])
        except (TypeError, ValueError):
            continue
        checked += 1
        if foreign + trust + dealer != total:
            mismatches.append(str(row[indexes["證券代號"]]))
    title = str(payload.get("title", ""))
    title_match = re.search(r"(\d{3})年(\d{1,2})月(\d{1,2})日", title)
    report_date = None
    if title_match:
        y, m, d = map(int, title_match.groups())
        report_date = date(y + 1911, m, d)
    print(f"TWSE requested_date={requested} report_title={title!r} report_date={report_date}")
    print(f"TWSE rows={len(payload['data'])} checked={checked} fields={fields}")
    if checked == 0:
        raise RuntimeError("TWSE 沒有可核對的數值資料")
    if mismatches:
        raise RuntimeError(f"TWSE 法人合計不一致筆數={len(mismatches)}，代號樣本={mismatches[:10]}")
    if report_date and report_date != requested:
        raise RuntimeError(f"TWSE 報表日期 {report_date} 與查詢日期 {requested} 不一致")
    print("TWSE T86: PASS")


def check_tpex():
    response = requests.get(TPEX_URL, headers=HEADERS, timeout=20)
    response.raise_for_status()
    rows = response.json()
    if not isinstance(rows, list) or not rows:
        raise RuntimeError("TPEx 回傳不是非空 JSON list")
    keys = set().union(*(row.keys() for row in rows if isinstance(row, dict)))
    compact = {"".join(str(key).split()): key for key in keys}
    missing = {"".join(name.split()) for name in TPEX_FIELDS} - set(compact)
    if missing:
        raise RuntimeError(f"TPEx 欄位缺失（移除空白後）：{sorted(missing)}")

    key = {name: compact["".join(name.split())] for name in TPEX_FIELDS}
    dates = set()
    checked = 0
    mismatches = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        parsed_date = roc_date(row.get(key["Date"]))
        if parsed_date:
            dates.add(parsed_date)
        try:
            foreign = to_int(row[key["Foreign Investors include Mainland Area Investors (Foreign Dealers excluded)-Difference"]])
            trust = to_int(row[key["SecuritiesInvestmentTrustCompanies-Difference"]])
            dealer = to_int(row[key["Dealers-Difference"]])
            total = to_int(row[key["TotalDifference"]])
        except (KeyError, TypeError, ValueError):
            continue
        checked += 1
        if foreign + trust + dealer != total:
            mismatches.append(str(row.get(key["SecuritiesCompanyCode"])))
    print(f"TPEx rows={len(rows)} checked={checked} dates={sorted(dates)}")
    print(f"TPEx actual_keys={sorted(keys)}")
    if checked == 0:
        raise RuntimeError("TPEx 沒有可核對的數值資料")
    if len(dates) != 1:
        raise RuntimeError(f"TPEx 資料日期不是單一日期：{sorted(dates)}")
    if mismatches:
        raise RuntimeError(f"TPEx 法人合計不一致筆數={len(mismatches)}，代號樣本={mismatches[:10]}")
    print("TPEx institutional OpenAPI: PASS")


if __name__ == "__main__":
    check_twse()
    check_tpex()
    print("LIVE INSTITUTIONAL DATA CHECK: PASS (both markets)")
