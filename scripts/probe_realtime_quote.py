"""Probe: run the app's real realtime_quote.fetch_quote against the live TWSE MIS service.

Integration check only; read-only. Prints the parsed result for a listed stock, an OTC stock,
an unknown code and a malformed code, so we can see the same thing the app would show.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import realtime_quote as rq  # noqa: E402

CODES = sys.argv[1:] or ["2330", "2059", "6488", "9999", "2330|x"]


def main() -> int:
    good = 0
    for code in CODES:
        q = rq.fetch_quote(code)
        shown = {k: (str(v) if k == "quote_time" else v) for k, v in q.items()}
        print(f"{code!r}: {shown}")
        good += q["status"] == "合格"
    print(f"\nRESULT: {good}/{len(CODES)} returned a valid price (9999 and 2330|x are expected to fail)")

    # 我的最愛用的批次查詢：超過 BATCH_SIZE 會分批；上市、上櫃混在同一請求
    many = ["2330", "2317", "2454", "2059", "6488", "3105", "8299", "2603", "2881", "2882", "1101", "1301",
            "2002", "2303", "2308", "2382", "2412", "3008", "3711", "5483", "6669", "2357", "9999"]
    batch = rq.fetch_quotes(many)
    status = {}
    for code, q in batch.items():
        status.setdefault(q["status"], []).append(code)
    print(f"BATCH {len(many)} codes (chunks of {rq.BATCH_SIZE}): "
          + ", ".join(f"{k}={len(v)} {v if k != '合格' else ''}" for k, v in status.items()))
    return 0 if good >= 2 and len(status.get("合格", [])) >= len(many) - 3 else 1


if __name__ == "__main__":
    sys.exit(main())
