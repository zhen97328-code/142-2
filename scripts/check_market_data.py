"""Smoke-test the live TWSE and TPEx market-data endpoints.

This is an integration check, separate from deterministic unit tests.
It reports status, response shape, row counts, and latest date without
printing the full market payload.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from datetime import date

SOURCES = [
    {
        "name": "TWSE",
        "url": "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL",
        "required": {"Code", "Name", "TradeValue", "Date"},
        "code": "Code",
        "name_field": "Name",
        "amount": "TradeValue",
    },
    {
        "name": "TPEx",
        "url": "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes",
        "required": {
            "SecuritiesCompanyCode",
            "CompanyName",
            "TransactionAmount",
            "Date",
        },
        "code": "SecuritiesCompanyCode",
        "name_field": "CompanyName",
        "amount": "TransactionAmount",
    },
]


def roc_date_to_iso(value: object) -> str | None:
    raw = str(value or "").strip()
    if len(raw) != 7 or not raw.isdigit():
        return None
    try:
        return date(int(raw[:3]) + 1911, int(raw[3:5]), int(raw[5:])).isoformat()
    except ValueError:
        return None


def check_source(source: dict) -> bool:
    print(f"\\n[{source['name']}] {source['url']}")
    request = urllib.request.Request(
        source["url"],
        headers={"User-Agent": "142-2-market-data-smoke-test/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=25) as response:
            status = response.status
            payload = json.loads(response.read().decode("utf-8-sig"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        print(f"FAIL: request or JSON parsing failed: {exc}")
        return False

    print(f"HTTP status: {status}")
    if not isinstance(payload, list) or not payload:
        print(f"FAIL: expected a non-empty JSON array; got {type(payload).__name__}")
        return False

    first = payload[0]
    if not isinstance(first, dict):
        print("FAIL: first array item is not an object")
        return False

    keys = set().union(*(row.keys() for row in payload if isinstance(row, dict)))
    missing = sorted(source["required"] - keys)
    print(f"Rows returned: {len(payload)}")
    print(f"Sample keys: {', '.join(sorted(keys))}")
    if missing:
        print(f"FAIL: missing required fields: {', '.join(missing)}")
        return False

    valid_rows = []
    dates = []
    for row in payload:
        if not isinstance(row, dict):
            continue
        code = str(row.get(source["code"], "")).strip()
        name = str(row.get(source["name_field"], "")).strip()
        amount = str(row.get(source["amount"], "")).strip().replace(",", "")
        try:
            amount_value = float(amount)
        except ValueError:
            amount_value = 0.0
        if code.isdigit() and 4 <= len(code) <= 6 and not code.startswith("00") and name and amount_value > 0:
            valid_rows.append(row)
        parsed_date = roc_date_to_iso(row.get("Date"))
        if parsed_date:
            dates.append(parsed_date)

    if not valid_rows:
        print("FAIL: no valid ordinary-stock rows with positive turnover value")
        return False

    latest_date = max(dates) if dates else "unavailable"
    print(f"Valid ordinary-stock rows: {len(valid_rows)}")
    print(f"Latest data date: {latest_date}")
    print("PASS")
    return True


def main() -> int:
    results = [check_source(source) for source in SOURCES]
    if all(results):
        print("\\nLIVE MARKET DATA CHECK: PASS (both markets)")
        return 0
    print("\\nLIVE MARKET DATA CHECK: FAIL (see source diagnostics above)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
