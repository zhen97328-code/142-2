"""Live smoke test for the production historical institutional parsers."""
from datetime import datetime, timedelta
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import institutional_history as history


def latest_market_day(market):
    errors = []
    for offset in range(10):
        day = (datetime.now(history.TZ).date() - timedelta(days=offset))
        if day.weekday() >= 5:
            continue
        result = history._fetch_day(market, day)
        if result["ok"] and result["records"]:
            print(f"{market}_DATE: {day.isoformat()}")
            print(f"{market}_ROWS: {len(result['records'])}")
            sample_code = next(iter(result["records"]))
            print(f"{market}_SAMPLE: {sample_code} {result['records'][sample_code]}")
            # Anchor the 20-session check to the latest date actually returned
            # by the official endpoint, not the runner's current calendar date.
            trend = history.fetch_institutional_trend(
                sample_code, market, days=20, end_date=day
            )
            print(f"{market}_TREND_STATUS: {trend.get('status')}")
            print(f"{market}_TREND_SESSIONS: {trend.get('market_sessions')}")
            print(f"{market}_TREND_COVERAGE: {trend.get('coverage')}")
            print(f"{market}_TREND_LATEST_DATE: {trend.get('latest_date')}")
            print(f"{market}_TREND_WARNINGS: {trend.get('warnings')}")
            if trend.get("status") != "合格" or trend.get("market_sessions", 0) < 20:
                raise RuntimeError(f"{market} 20-session trend retrieval incomplete: {trend.get('warnings')}")
            print(f"{market}_TOTAL_5D: {trend.get('total_5d_net')}")
            print(f"{market}_TOTAL_20D: {trend.get('total_20d_net')}")
            return True
        if not result["ok"]:
            errors.append(f"{day.isoformat()}: {result['error']}")
    raise RuntimeError(f"{market} historical endpoint unavailable: {'; '.join(errors[:3])}")


if __name__ == "__main__":
    latest_market_day("上市")
    latest_market_day("上櫃")
    print("LIVE HISTORICAL INSTITUTIONAL CHECK: PASS")
