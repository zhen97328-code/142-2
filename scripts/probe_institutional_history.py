"""Probe historical daily institutional endpoints before integrating trend scoring."""
from __future__ import annotations

import json
from datetime import date
from urllib.parse import urlencode

import requests

HEADERS = {"User-Agent": "Mozilla/5.0"}
TWSE_URL = "https://www.twse.com.tw/rwd/zh/fund/T86"
TPEX_URL = "https://www.tpex.org.tw/www/zh-tw/insti/dailyTrade"


def probe_twse(day: date) -> None:
    params = {"response": "json", "date": day.strftime("%Y%m%d"), "selectType": "ALLBUT0999"}
    response = requests.get(TWSE_URL, params=params, headers=HEADERS, timeout=20)
    response.raise_for_status()
    payload = response.json()
    print("TWSE_HTTP:", response.status_code)
    print("TWSE_STAT:", payload.get("stat"))
    print("TWSE_DATE:", payload.get("date"))
    print("TWSE_FIELDS:", json.dumps(payload.get("fields", []), ensure_ascii=False))
    print("TWSE_ROWS:", len(payload.get("data", [])))
    if payload.get("data"):
        print("TWSE_SAMPLE_ROW:", json.dumps(payload["data"][0], ensure_ascii=False))


def probe_tpex(day: date) -> None:
    roc_date = f"{day.year - 1911}/{day.month:02d}/{day.day:02d}"
    params = {"type": "Daily", "sect": "EW", "date": roc_date, "id": "", "response": "json"}
    response = requests.get(TPEX_URL, params=params, headers=HEADERS, timeout=25)
    response.raise_for_status()
    payload = response.json()
    print("TPEX_HTTP:", response.status_code)
    print("TPEX_TOP_LEVEL_TYPE:", type(payload).__name__)
    print("TPEX_TOP_LEVEL_KEYS:", list(payload) if isinstance(payload, dict) else "not-a-dict")
    if isinstance(payload, dict):
        for key in ("date", "stat", "title", "tables"):
            if key in payload:
                value = payload[key]
                if key == "tables" and isinstance(value, list):
                    print("TPEX_TABLE_COUNT:", len(value))
                    for index, table in enumerate(value[:5]):
                        print(f"TPEX_TABLE_{index}_KEYS:", list(table) if isinstance(table, dict) else type(table).__name__)
                        if isinstance(table, dict):
                            for field in ("title", "fields", "data"):
                                if field in table:
                                    item = table[field]
                                    if field == "data" and isinstance(item, list):
                                        print(f"TPEX_TABLE_{index}_ROWS:", len(item))
                                        if item:
                                            print(f"TPEX_TABLE_{index}_SAMPLE_ROW:", json.dumps(item[0], ensure_ascii=False))
                                    else:
                                        print(f"TPEX_TABLE_{index}_{field.upper()}:", json.dumps(item, ensure_ascii=False)[:6000])
                else:
                    print(f"TPEX_{key.upper()}:", json.dumps(value, ensure_ascii=False)[:2000])
    else:
        print("TPEX_SAMPLE:", json.dumps(payload, ensure_ascii=False)[:6000])


if __name__ == "__main__":
    target = date(2026, 12, 11)
    print("TARGET_DATE:", target.isoformat())
    probe_twse(target)
    probe_tpex(target)
    print("HISTORICAL_INSTITUTIONAL_PROBE: PASS")
