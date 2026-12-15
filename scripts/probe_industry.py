"""Probe the official listed-company profile endpoints that carry the industry code.

Integration check only: it prints the response shape, row counts and which industry codes
exist (with a few example names), so the app's industry mapping can be built on what the
service really returns instead of on assumptions. Exit code 1 if either source is unusable.
"""
from __future__ import annotations

import collections
import sys

import requests

SOURCES = {
    "TWSE": "https://openapi.twse.com.tw/v1/opendata/t187ap03_L",
    "TPEx": "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O",
}
HEADERS = {"User-Agent": "Mozilla/5.0 (stock-quant-check)"}


def main() -> int:
    failed = False
    for name, url in SOURCES.items():
        print(f"== {name} {url}")
        try:
            resp = requests.get(url, headers=HEADERS, timeout=30)
            print("HTTP", resp.status_code, resp.headers.get("content-type"))
            resp.raise_for_status()
            rows = resp.json()
        except Exception as exc:
            print("FAILED:", type(exc).__name__, exc)
            failed = True
            continue
        if not isinstance(rows, list) or not rows:
            print("FAILED: not a non-empty list:", type(rows).__name__)
            failed = True
            continue
        print("rows:", len(rows))
        print("keys:", sorted(rows[0].keys()))
        for row in rows[:2]:
            print("sample:", {k: row[k] for k in list(row)[:8]})
        code_key = next((k for k in rows[0] if "公司代號" in k or k.lower() in {"companycode", "securitiescompanycode"}), None)
        ind_key = next((k for k in rows[0] if "產業" in k or "industry" in k.lower()), None)
        name_key = next((k for k in rows[0] if "簡稱" in k or k.lower() in {"companyabbreviation", "companyname"}), None)
        print("detected keys -> code:", code_key, "industry:", ind_key, "name:", name_key)
        if not (code_key and ind_key):
            print("FAILED: cannot find code/industry columns")
            failed = True
            continue
        by_ind = collections.defaultdict(list)
        for row in rows:
            by_ind[str(row.get(ind_key, "")).strip()].append((str(row.get(code_key, "")).strip(), str(row.get(name_key, "")).strip()))
        print("distinct industry values:", len(by_ind))
        for ind in sorted(by_ind):
            print(f"  {ind!r}: {len(by_ind[ind])} 檔，例：{by_ind[ind][:3]}")
        blanks = sum(1 for r in rows if not str(r.get(ind_key, "")).strip())
        print("rows with blank industry:", blanks)
        for probe in ("2330", "2317", "6488", "3105"):
            hit = [r for r in rows if str(r.get(code_key, "")).strip() == probe]
            print("probe", probe, "->", [str(r.get(ind_key)) for r in hit] or "not in this market")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
