"""Probe: what does the official TWSE T86 report really contain for one stock, and does the
app's parser agree with it?  (Investigates a report that 三大法人合計 looked wrong for 2059.)

Prints the raw row next to the field names, the app's parsed values, and how many rows the
parser silently drops because the three displayed components do not add up to the official total.
Integration check only; read-only.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import institutional as inst  # noqa: E402

CODES = sys.argv[1:] or ["2059", "2330"]
HEADERS = {"User-Agent": "Mozilla/5.0 (stock-quant-check)"}


def fetch_latest():
    today = datetime.now(inst.TZ).date()
    for offset in range(11):
        day = today - timedelta(days=offset)
        resp = requests.get(inst.TWSE_URL, params={"response": "json", "date": day.strftime("%Y%m%d"),
                                                   "selectType": "ALLBUT0999"}, headers=HEADERS, timeout=30)
        payload = resp.json()
        if isinstance(payload, dict) and payload.get("data"):
            return day, payload
    return None, None


def main() -> int:
    day, payload = fetch_latest()
    if payload is None:
        print("FAILED: no T86 data in the last 11 days")
        return 1
    fields, rows = payload["fields"], payload["data"]
    print("date:", day, "rows:", len(rows), "stat:", payload.get("stat"))
    print("fields:")
    for i, f in enumerate(fields):
        print(f"  [{i}] {f}")
    idx = {f: i for i, f in enumerate(fields)}

    for code in CODES:
        print(f"\n== {code}")
        row = next((r for r in rows if str(r[0]).strip() == code), None)
        if row is None:
            print("not in the T86 report")
            continue
        for f, v in zip(fields, row):
            print(f"  {f}: {v}")
        ints = {f: inst._to_int(v) for f, v in zip(fields, row)}
        parts = {k: ints.get(k) for k in ("外陸資買賣超股數(不含外資自營商)", "外資自營商買賣超股數",
                                           "投信買賣超股數", "自營商買賣超股數")}
        print("  components:", parts)
        known = [v for v in parts.values() if v is not None]
        print("  sum of all four components:", sum(known), "| official 三大法人買賣超股數:", ints.get("三大法人買賣超股數"))
        _d, parsed = inst._parse_twse_payload(payload, day)
        print("  app parser keeps this row:", code in parsed, parsed.get(code))

    _d, parsed = inst._parse_twse_payload(payload, day)
    print(f"\nparser kept {len(parsed)} of {len(rows)} rows")
    if "外資自營商買賣超股數" in idx:
        nonzero = [r for r in rows if (inst._to_int(r[idx["外資自營商買賣超股數"]]) or 0) != 0]
        print("rows with non-zero 外資自營商買賣超:", len(nonzero))
        dropped = [str(r[0]).strip() for r in rows if str(r[0]).strip() not in parsed]
        print("dropped codes (first 40):", dropped[:40])
        print("dropped rows that have non-zero 外資自營商:",
              [c for c in dropped if any(str(r[0]).strip() == c for r in nonzero)][:40])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
