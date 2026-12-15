"""industry.py — 產業分類（證交所／櫃買中心公開資料「上市／上櫃公司基本資料」的產業別代碼）。

欄位與代碼對照是用實際回傳內容確認過的（scripts/probe_industry.py）。
看不懂的代碼不猜，顯示「產業代碼 NN」；抓不到的市場會明說，不把缺的當成「沒有產業」。
"""
from __future__ import annotations

import json
import logging
import os
import time

import requests

LOGGER = logging.getLogger("industry")

TWSE_URL = "https://openapi.twse.com.tw/v1/opendata/t187ap03_L"
TPEX_URL = "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O"
HEADERS = {"User-Agent": "Mozilla/5.0 (stock-quant)"}
CACHE_MAX_AGE_DAYS = 30   # 產業分類很少變動；網路失敗時可用較舊的快取，但會明說

# 代碼對照：每一項都已在實際回傳的公司名稱上對過（例如 24=聯電/穩懋、31=鴻海、17=彰銀、15=長榮）。
INDUSTRY_NAMES = {
    "01": "水泥工業", "02": "食品工業", "03": "塑膠工業", "04": "紡織纖維", "05": "電機機械",
    "06": "電器電纜", "08": "玻璃陶瓷", "09": "造紙工業", "10": "鋼鐵工業", "11": "橡膠工業",
    "12": "汽車工業", "14": "建材營造", "15": "航運業", "16": "觀光餐旅", "17": "金融保險",
    "18": "貿易百貨", "20": "其他", "21": "化學工業", "22": "生技醫療", "23": "油電燃氣",
    "24": "半導體業", "25": "電腦及週邊設備", "26": "光電業", "27": "通信網路", "28": "電子零組件",
    "29": "電子通路", "30": "資訊服務", "31": "其他電子", "32": "文化創意", "33": "農業科技",
    "35": "綠能環保", "36": "數位雲端", "37": "運動休閒", "38": "居家生活", "91": "存託憑證",
}


class IndustryError(Exception):
    pass


def industry_name(code: str) -> str:
    return INDUSTRY_NAMES.get(code, f"產業代碼 {code}")


def _parse(rows, code_key: str, industry_key: str, label: str) -> dict:
    if not isinstance(rows, list) or not rows:
        raise IndustryError(f"{label} 回傳不是有內容的清單")
    if code_key not in rows[0] or industry_key not in rows[0]:
        raise IndustryError(f"{label} 回傳欄位與預期不同（缺 {code_key} 或 {industry_key}），為避免誤判已停用")
    mapping = {}
    for row in rows:
        code = str(row.get(code_key, "")).strip()
        ind = str(row.get(industry_key, "")).strip()
        if code and ind:
            mapping[code] = {"industry_code": ind, "industry": industry_name(ind)}
    if len(mapping) < len(rows) * 0.9:
        raise IndustryError(f"{label} 有超過 10% 的公司缺產業別，資料不完整")
    return mapping


def parse_twse(rows) -> dict:
    return _parse(rows, "公司代號", "產業別", "證交所")


def parse_tpex(rows) -> dict:
    return _parse(rows, "SecuritiesCompanyCode", "SecuritiesIndustryCode", "櫃買中心")


def _cache_path() -> str:
    import core
    return os.path.join(core.DATA_DIR, "industry_map.json")


def _load_cache():
    try:
        with open(_cache_path(), encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data.get("mapping"), dict) and isinstance(data.get("saved_at"), (int, float)):
            return data
    except (OSError, ValueError):
        pass
    return None


def _save_cache(mapping: dict, saved_at: float) -> None:
    try:
        os.makedirs(os.path.dirname(_cache_path()), exist_ok=True)
        with open(_cache_path(), "w", encoding="utf-8") as f:
            json.dump({"saved_at": saved_at, "mapping": mapping}, f, ensure_ascii=False)
    except OSError as exc:
        LOGGER.warning("產業快取寫入失敗：%s", exc)


def fetch_industry_map(get=requests.get, now: float | None = None) -> tuple[dict, list[str]]:
    """回傳 (代號 -> 產業, 訊息清單)。訊息清單為空代表兩個市場都成功取得最新資料。"""
    now = now or time.time()
    errors, mapping = [], {}
    for parser, url, label in ((parse_twse, TWSE_URL, "上市"), (parse_tpex, TPEX_URL, "上櫃")):
        try:
            resp = get(url, headers=HEADERS, timeout=20)
            resp.raise_for_status()
            mapping.update(parser(resp.json()))
        except Exception as exc:  # 任何失敗都要明說
            errors.append(f"{label}產業資料取得失敗：{type(exc).__name__}")
    if not errors:
        _save_cache(mapping, now)
        return mapping, []
    cached = _load_cache()
    if cached:
        age_days = (now - cached["saved_at"]) / 86400
        if age_days <= CACHE_MAX_AGE_DAYS:
            return cached["mapping"], errors + [f"改用 {age_days:.0f} 天前的快取（產業分類很少變動）"]
    return mapping, errors + ["沒有可用的快取，缺少的股票產業將顯示為「未知」"]
