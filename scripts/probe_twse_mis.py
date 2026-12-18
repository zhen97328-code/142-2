"""Probe: does the TWSE MIS real-time quote endpoint work from a cloud runner, and how fresh is it?

Read-only. Fetches quotes for a listed (tse_), an OTC (otc_) and an unknown code, several times
a few seconds apart, and prints the raw fields that matter (z last price, y previous close,
t/d quote time, tlong epoch ms) next to the runner clock, so we can judge latency and update rate.
Integration check only; nothing is written.
"""
from __future__ import annotations

import sys
import time
from datetime import datetime, timezone, timedelta

import requests

TZ = timezone(timedelta(hours=8))
BASE = "https://mis.twse.com.tw/stock"
API = f"{BASE}/api/getStockInfo.jsp"
HEADERS = {"User-Agent": "Mozilla/5.0 (stock-quant-check)", "Referer": f"{BASE}/index.jsp"}
CHANNELS = sys.argv[1:] or ["tse_2330.tw", "tse_2059.tw", "otc_6488.tw", "tse_9999x.tw"]
import os  # noqa: E402
SAMPLES, GAP = int(os.environ.get("PROBE_SAMPLES", "40")), 3


def main() -> int:
    s = requests.Session()
    s.headers.update(HEADERS)
    try:
        r = s.get(f"{BASE}/index.jsp", timeout=8)
        print(f"session page: HTTP {r.status_code}, cookies={list(s.cookies.keys())}")
    except Exception as exc:  # noqa: BLE001
        print(f"session page failed (not required): {type(exc).__name__}: {exc}")
    ok_any = False
    for i in range(SAMPLES):
        now = datetime.now(TZ)
        try:
            resp = s.get(API, params={"ex_ch": "|".join(CHANNELS), "json": "1", "delay": "0",
                                      "_": int(time.time() * 1000)}, timeout=10)
            print(f"\n[{i}] runner time {now:%Y-%m-%d %H:%M:%S} +08  HTTP {resp.status_code}")
            payload = resp.json()
        except Exception as exc:  # noqa: BLE001
            print(f"[{i}] FAILED: {type(exc).__name__}: {exc}")
            time.sleep(GAP)
            continue
        print(f"    rtcode={payload.get('rtcode')} rtmessage={payload.get('rtmessage')} "
              f"queryTime={payload.get('queryTime', {}).get('sysTime')}")
        for row in payload.get("msgArray", []):
            tl = row.get("tlong")
            lag = ""
            if tl and str(tl).isdigit():
                lag = f" lag={now.timestamp() - int(tl) / 1000:.0f}s"
            print(f"    {row.get('ex')}_{row.get('c')} {row.get('n')}: z={row.get('z')} y={row.get('y')} "
                  f"o={row.get('o')} h={row.get('h')} l={row.get('l')} v={row.get('v')} "
                  f"d={row.get('d')} t={row.get('t')}{lag}")
            ok_any = ok_any or bool(row.get("c"))
            if i == 0 and row.get("c") == "2330":
                pass
        if i < SAMPLES - 1:
            time.sleep(GAP)
    print("\nRESULT:", "got quote rows" if ok_any else "NO quote rows")
    return 0 if ok_any else 1


if __name__ == "__main__":
    sys.exit(main())
