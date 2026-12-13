"""Taiwan market calendar overrides and parsing helpers.

The exchange's annual calendar is supplemented with confirmed 2026 closures.
The 2026-10-23 closure was an emergency typhoon closure announced on 2026-10-22,
so it is not safe to assume that a vendor's price-history index contains only
exchange sessions.

The annual official calendar can roll forward and stop exposing prior years;
these dated records keep the 2026 historical pilot reproducible.
"""
from __future__ import annotations

from datetime import date, datetime

# Dates reflect Taiwan market closure notices/calendar for 2026. In particular,
# 2026-10-23 was a one-day emergency closure for Typhoon薔琵:
# https://www.cna.com.tw/news/afe/202610220388.aspx
KNOWN_MARKET_CLOSURES = {
    date(2026, 1, 1): "中華民國開國紀念日",
    date(2026, 2, 12): "春節市場無交易",
    date(2026, 2, 13): "春節市場無交易",
    date(2026, 2, 16): "農曆春節",
    date(2026, 2, 17): "農曆春節",
    date(2026, 2, 18): "農曆春節",
    date(2026, 2, 19): "農曆春節",
    date(2026, 2, 20): "春節補假",
    date(2026, 2, 27): "和平紀念日補假",
    date(2026, 4, 3): "兒童節及清明節補假",
    date(2026, 4, 6): "清明節補假",
    date(2026, 5, 1): "勞動節",
    date(2026, 6, 19): "端午節",
    date(2026, 9, 25): "中秋節",
    date(2026, 9, 28): "教師節",
    date(2026, 10, 9): "國慶日補假",
    date(2026, 10, 23): "薔琵颱風：集中市場及櫃買市場全日休市",
    date(2026, 10, 26): "臺灣光復暨金門古寧頭大捷紀念日補假",
    date(2026, 12, 25): "行憲紀念日",
}


def _as_date(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if hasattr(value, "to_pydatetime"):
        try:
            return value.to_pydatetime().date()
        except Exception:
            pass
    if hasattr(value, "date") and callable(value.date):
        try:
            candidate = value.date()
            if isinstance(candidate, date):
                return candidate
        except Exception:
            pass
    raw = str(value or "").strip()
    if len(raw) >= 10:
        try:
            return date.fromisoformat(raw[:10])
        except ValueError:
            pass
    digits = raw.replace("/", "").replace("-", "")
    if len(digits) == 8 and digits.isdigit():
        try:
            return date(int(digits[:4]), int(digits[4:6]), int(digits[6:8]))
        except ValueError:
            return None
    if len(digits) == 7 and digits.isdigit():
        try:
            return date(int(digits[:3]) + 1911, int(digits[3:5]), int(digits[5:7]))
        except ValueError:
            return None
    return None


def get_known_market_closures(year: int) -> set[date]:
    """Return locally pinned, verified closure dates for a historical year."""
    return {day for day in KNOWN_MARKET_CLOSURES if day.year == int(year)}


def is_market_closed(value) -> bool:
    """Return True for weekends and locally verified closure dates."""
    day = _as_date(value)
    return day is None or day.weekday() >= 5 or day in KNOWN_MARKET_CLOSURES


def filter_session_dates(values, end=None, limit=None) -> list[date]:
    """Normalize, deduplicate and return newest eligible supplied dates first."""
    end_date = _as_date(end) if end is not None else None
    unique = set()
    for value in values:
        day = _as_date(value)
        if day is None or is_market_closed(day) or (end_date is not None and day > end_date):
            continue
        unique.add(day)
    result = sorted(unique, reverse=True)
    return result[:limit] if limit is not None else result


def filter_market_frame(frame):
    """Remove weekend/known closure rows from a daily market-price DataFrame."""
    if frame is None or frame.empty:
        return frame.copy() if frame is not None else frame
    keep = [not is_market_closed(index_value) for index_value in frame.index]
    return frame.loc[keep].copy()


def parse_twse_holiday_rows(rows, year: int):
    """Parse one year's official holiday rows; return None when year is uncovered."""
    if not isinstance(rows, list) or not rows:
        return None
    covered_years = set()
    holidays = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        day = _as_date(row.get("Date"))
        if day is None:
            continue
        covered_years.add(day.year)
        name = str(row.get("Name", "")).strip()
        description = str(row.get("Description", "")).strip()

        # A "last trading day" description may mention the next closed days;
        # do not accidentally mark the last trading day itself as a holiday.
        if "最後交易" in name or "開始交易" in name:
            continue
        named_closure = any(token in name for token in ("市場無交易", "停止交易", "休市"))
        described_holiday = "放假" in description or "補假" in description
        if named_closure or described_holiday:
            holidays.add(day)

    if int(year) not in covered_years:
        return None
    return holidays | get_known_market_closures(year)
