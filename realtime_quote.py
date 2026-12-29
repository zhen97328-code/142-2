"""個股「最新成交價」：證交所 MIS 即時報價（延遲報價，僅供參考）。

重要限制（探測實測，見 scripts/probe_twse_mis.py）：
- 非官方公開 API，格式可能改變；失敗時一律回傳 status="失敗"，由畫面退回顯示收盤資料。
- 資料約每 1～2 分鐘才更新一次，所以不是逐筆即時。
- 「z」（成交價）常常是 "-"（該時段沒有新成交），此時改用最近一筆成交價 trade.z；
  兩者都沒有就誠實回報「尚無成交價」，**不會**拿昨收冒充成交價。
- 這份報價只用來顯示，不進入選股分數、回測或前向追蹤。
"""
from __future__ import annotations

import logging
import re
import threading
import time
from datetime import datetime, timedelta, timezone

import requests

logger = logging.getLogger(__name__)

TZ = timezone(timedelta(hours=8))
API_URL = "https://mis.twse.com.tw/stock/api/getStockInfo.jsp"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (stock-quant-quote)",
    "Referer": "https://mis.twse.com.tw/stock/index.jsp",
}
CODE_RE = re.compile(r"^[0-9A-Z]{4,6}$")
TIMEOUT_SECONDS = 6
ATTEMPTS = 2
# 失敗後的冷卻時間：我的最愛一次顯示很多檔時，服務掛掉也不會讓每一檔都等逾時。
COOLDOWN_SECONDS = 45
BATCH_SIZE = 20  # 一次請求最多帶幾檔

_lock = threading.Lock()
_last_failure_at: float | None = None


def _number(value) -> float | None:
    """MIS 用 "-" 或空字串代表沒有值；解析不了就當作沒有，不補 0。"""
    try:
        number = float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return None
    return number if number == number and number > 0 else None


def _stamp(date_text, time_text) -> datetime | None:
    try:
        return datetime.strptime(f"{date_text} {time_text}", "%Y%m%d %H:%M:%S").replace(tzinfo=TZ)
    except (TypeError, ValueError):
        return None


def _failed(reason: str) -> dict:
    return {"status": "失敗", "warnings": [reason]}


def parse_quote(payload, code: str, now: datetime | None = None) -> dict:
    """把 MIS 回應轉成標準結構（純函式，不連網）。

    status：
    - "合格"：有可驗證的成交價
    - "無成交"：有這檔股票但目前沒有成交價（例如開盤前）
    - "失敗"：回應無法使用
    """
    now = now or datetime.now(TZ)
    if not isinstance(payload, dict):
        return _failed("證交所回應格式不是預期的 JSON 物件")
    if payload.get("rtcode") not in (None, "0000"):
        return _failed(f"證交所回應異常：{payload.get('rtmessage') or payload.get('rtcode')}")
    rows = [r for r in payload.get("msgArray") or [] if isinstance(r, dict) and r.get("c") == code]
    if not rows:
        return _failed("查無這檔股票的即時報價（可能是代號不在上市櫃，或服務暫時沒有資料）")
    row = rows[0]

    warnings: list[str] = []
    prev_close = _number(row.get("y"))
    limit_up, limit_down = _number(row.get("u")), _number(row.get("w"))

    price, kind, stamp = _number(row.get("z")), "成交價", _stamp(row.get("d"), row.get("t"))
    if price is None:
        trade = row.get("trade") if isinstance(row.get("trade"), dict) else {}
        price = _number(trade.get("z"))
        if price is not None:
            kind = "最近一筆成交價"
            stamp = _stamp(row.get("d"), trade.get("t")) or stamp

    result = {
        "status": "無成交", "code": code, "name": row.get("n"), "market": row.get("ex"),
        "price": None, "price_kind": None, "prev_close": prev_close,
        "change": None, "change_pct": None,
        "open": _number(row.get("o")), "high": _number(row.get("h")), "low": _number(row.get("l")),
        "volume_lots": _number(row.get("v")),
        "quote_time": stamp, "lag_seconds": None,
        "is_today": row.get("d") == now.strftime("%Y%m%d"),
        "warnings": warnings,
    }
    if stamp is not None:
        result["lag_seconds"] = max(0, int((now - stamp).total_seconds()))
    if price is None:
        warnings.append("目前沒有成交價（尚未成交，或這段時間沒有新成交）")
        return result

    # 漲跌停價範圍是交易所給的硬限制；超出代表資料有問題，不能拿來顯示。
    if (limit_up and price > limit_up * 1.0001) or (limit_down and price < limit_down * 0.9999):
        return _failed(f"成交價 {price} 超出漲跌停範圍（{limit_down}～{limit_up}），資料不可信")

    result.update(status="合格", price=price, price_kind=kind)
    if prev_close:
        result["change"] = round(price - prev_close, 4)
        result["change_pct"] = round((price / prev_close - 1) * 100, 2)
    if not result["is_today"]:
        warnings.append("報價日期不是今天（休市或尚未開盤），這是最近一個交易日的資料")
    return result


def _clean_code(code) -> str | None:
    code = (code or "").strip().upper()
    if code.endswith((".TW", ".TWO")):
        code = code.split(".")[0]
    return code if CODE_RE.match(code) else None


def _cooling(now_fn) -> bool:
    with _lock:
        return _last_failure_at is not None and now_fn() - _last_failure_at < COOLDOWN_SECONDS


def _mark(failed_at: float | None) -> None:
    global _last_failure_at
    with _lock:
        _last_failure_at = failed_at


def _get_payload(codes, session, now_fn):
    """一次請求查多檔（上市與上櫃代號都帶上）。回傳 (payload, None) 或 (None, 失敗原因)。"""
    http = session or requests
    channels = "|".join(f"tse_{c}.tw|otc_{c}.tw" for c in codes)
    reason = "未知錯誤"
    for _ in range(ATTEMPTS):
        try:
            resp = http.get(
                API_URL,
                params={"ex_ch": channels, "json": "1", "delay": "0", "_": int(now_fn() * 1000)},
                headers=HEADERS, timeout=TIMEOUT_SECONDS,
            )
            if resp.status_code != 200:
                reason = f"證交所回應 HTTP {resp.status_code}"
                continue
            payload = resp.json()
        except Exception as exc:  # noqa: BLE001 - 網路、JSON 解析等任何失敗都要退回收盤資料
            reason = f"{type(exc).__name__}"
            continue
        if not isinstance(payload, dict):
            reason = "證交所回應格式不是預期的 JSON 物件"
        elif payload.get("rtcode") not in (None, "0000"):
            reason = f"證交所回應異常：{payload.get('rtmessage') or payload.get('rtcode')}"
        else:
            return payload, None
    logger.warning("MIS 報價取得失敗（%d 檔）：%s", len(codes), reason)
    return None, reason


def fetch_quotes(codes, session=None, now_fn=time.time, now: datetime | None = None) -> dict:
    """查多檔股票，回傳 {呼叫端給的代號: 報價}。永遠不拋例外。"""
    results: dict = {}
    wanted: dict[str, list] = {}
    for original in codes:
        clean = _clean_code(original)
        if clean is None:
            results[original] = _failed("股票代號格式不正確")
        else:
            wanted.setdefault(clean, []).append(original)

    pending = list(wanted)
    for start in range(0, len(pending), BATCH_SIZE):
        batch = pending[start:start + BATCH_SIZE]
        if _cooling(now_fn):
            payload, reason = None, "即時報價服務剛失敗過，稍後自動重試"
        else:
            payload, reason = _get_payload(batch, session, now_fn)
            _mark(now_fn() if payload is None else None)
        for clean in batch:
            quote = _failed(reason) if payload is None else parse_quote(payload, clean, now)
            for original in wanted[clean]:
                results[original] = quote
    return results


def fetch_quote(code: str, session=None, now_fn=time.time, now: datetime | None = None) -> dict:
    """查一檔股票。永遠不拋例外；失敗回傳 status="失敗" 與原因。"""
    return fetch_quotes([code], session=session, now_fn=now_fn, now=now)[code]


def reset_cooldown() -> None:
    """測試用：清除失敗冷卻狀態。"""
    global _last_failure_at
    with _lock:
        _last_failure_at = None
