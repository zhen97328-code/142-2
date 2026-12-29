"""core.py — 台股分析核心（不依賴任何 UI），由 app.py 與 notify_job.py 共用"""
import contextlib
import dataclasses
import hashlib
import json
import logging
import os
import re
import secrets
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from datetime import time as dtime
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

import institutional
import remote_store
import risk
from market_calendar import get_known_market_closures, parse_twse_holiday_rows

logger = logging.getLogger("stockapp")

TZ = ZoneInfo("Asia/Taipei")
DATA_DIR = os.environ.get("STOCK_APP_DIR", "data")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
MIN_AVG_VOLUME = 500_000  # 近 20 日均量（股）低於此值視為流動性不足，不列入掃描

POOL_OPTIONS = ["我的最愛", "成交值前N名", "最愛 + 成交值前N名"]
DEFAULT_SETTINGS = {
    "tg_chat": "",
    "interval": 30,
    "pool": "最愛 + 成交值前N名",
    "top_n": 50,
    "min_score": 4,
    "multiplier": 2.0,
    # 掃描結果篩選（客觀事實條件；0 代表不限制）
    "market": "全部",
    "min_price": 0.0,
    "max_price": 0.0,
    "min_avg_lots": 0,
    # 風險管理（部位大小試算；不影響分數與推播）
    "capital": 1_000_000,
    "risk_pct": 1.0,        # 每筆最多虧本金的百分比
    "max_weight_pct": 20.0,  # 單檔最多佔本金的百分比
    "atr_multiple": 2.0,
}
MARKET_OPTIONS = ["全部", "上市", "上櫃"]
VALIDATION_STATUS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validation_status.json")
VALIDATION_SERIES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validation_series.json")
VALIDATION_REPORT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validation_report.md")
RISK_VALIDATION_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "risk_validation.json")
VALIDATION_REPORT_2Y_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validation_report_2y.md")

# 常見股票備援對照表（API 無法連線時使用）
FALLBACK_NAME_TO_CODE = {
    "台積電": "2330", "聯發科": "2454", "鴻海": "2317", "國巨": "2327",
    "廣達": "2382", "台達電": "2308", "聯電": "2303", "中華電": "2412",
    "富邦金": "2881", "國泰金": "2882", "玉山金": "2884", "中信金": "2891",
    "長榮": "2603", "陽明": "2609", "萬海": "2615",
    "元大台灣50": "0050", "元大高股息": "0056",
}


# ============================================================
# 設定、密鑰、狀態儲存
# ============================================================
def get_secret(name: str, default: str = "") -> str:
    """依序讀取：環境變數 -> Streamlit secrets（.streamlit/secrets.toml 或雲端 Secrets）"""
    value = os.environ.get(name)
    if value:
        return value
    try:
        import streamlit as st

        value = st.secrets.get(name)
        if value:
            return str(value)
    except Exception:
        pass
    return default


_LOCK = threading.Lock()


# ------------------------------------------------------------
# 多人使用：每個人有自己的最愛與設定
# 身分 = 網址裡的隨機金鑰（?u=...），不需要登入。金鑰只存在使用者的網址裡；
# 伺服器與雲端只保存它的雜湊值，所以從雲端檔名無法反推出別人的專屬連結。
# 每個 Streamlit 工作階段在自己的執行緒執行，目前使用者放在 thread-local。
# ------------------------------------------------------------
_CTX = threading.local()
_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
_USERS_REMOTE: dict[str, dict] = {}
_MAX_TRACKED_USERS = 2000


def new_user_token() -> str:
    return secrets.token_urlsafe(16)  # 128 位元隨機


def user_id_from_token(token) -> str | None:
    """金鑰格式不對一律回傳 None（呼叫端會改發新的），不嘗試「修正」。"""
    if not isinstance(token, str) or not _TOKEN_RE.match(token):
        return None
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:32]


def set_user(user_id: str | None) -> None:
    _CTX.user = user_id


def current_user() -> str | None:
    return getattr(_CTX, "user", None)


@contextlib.contextmanager
def user_scope(user_id: str | None):
    previous = current_user()
    set_user(user_id)
    try:
        yield
    finally:
        set_user(previous)


def _remote_state() -> dict:
    """雲端同步狀態：每位使用者各自一份（沒有使用者時用全域那份，排程程式與舊測試沿用）。"""
    uid = current_user()
    if uid is None:
        return _REMOTE
    state = _USERS_REMOTE.get(uid)
    if state is None:
        if len(_USERS_REMOTE) >= _MAX_TRACKED_USERS:
            _USERS_REMOTE.pop(next(iter(_USERS_REMOTE)))
        state = _USERS_REMOTE[uid] = {"state": "unknown", "error": "", "last_attempt": 0.0, "last_payload": None}
    return state


def _config_file() -> str:
    uid = current_user()
    if uid:
        return os.path.join(DATA_DIR, "users", f"{uid}.json")  # 個人的最愛 + 設定
    return os.path.join(DATA_DIR, "config.json")  # 最愛清單 + 設定（網頁寫入）


def _runtime_file() -> str:
    return os.path.join(DATA_DIR, "runtime.json")  # 推播紀錄（排程程式寫入）


def _legacy_file() -> str:
    return os.path.join(DATA_DIR, "app_state.json")  # 舊版單一檔案，僅供讀取


def _read_json(path: str):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None
    except Exception as e:
        logger.warning("讀取 %s 失敗：%s", path, e)
        return None


def _write_json_if_changed(path: str, obj: dict) -> None:
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    try:
        with open(path, "r", encoding="utf-8") as f:
            if f.read() == text:
                return  # 內容沒變就不寫，避免產生無意義的 git 變更
    except FileNotFoundError:
        pass
    folder = os.path.dirname(path) or "."
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)  # 原子寫入


# ------------------------------------------------------------
# 雲端自動保存（最愛 + 設定）
# Streamlit Cloud 重啟後本機 data/ 會消失；有設定 STATE_GITHUB_TOKEN / STATE_GITHUB_REPO
# 時，config.json 同步到 GitHub 的資料分支。沒設定就只存本機，並在介面上明講。
# ------------------------------------------------------------
REMOTE_RETRY_SECONDS = 60
_REMOTE_LOCK = threading.RLock()
# state: off（未設定）/ unknown（尚未與雲端確認）/ synced / empty（雲端確認為空）/ error
_REMOTE = {"state": "unknown", "error": "", "last_attempt": 0.0, "last_payload": None}
_REMOTE_PRIVATE_KEYS = ("tg_chat",)  # 聊天室 ID 不上傳；請改用 TELEGRAM_CHAT_ID 密鑰


def _safe_error(exc: Exception) -> str:
    """RemoteError 的訊息已確認不含權杖；其他例外只顯示類型，避免把含權杖的內容印出來。"""
    if isinstance(exc, remote_store.RemoteError):
        return str(exc)
    return f"內部錯誤（{type(exc).__name__}），已停用雲端同步，資料仍保存在本機"


def _remote_config():
    R = _remote_state()
    try:
        cfg = remote_store.load_config(get_secret)
    except Exception as exc:
        R.update(state="error", error=_safe_error(exc), config_error=True)
        return None
    if R.get("config_error"):  # Secrets 已修好：清掉設定錯誤，重新與雲端確認
        R.update(state="unknown", error="", config_error=False)
    return cfg


def _state_remote_config():
    """最愛與設定在雲端的位置：每位使用者一個檔案（users/<雜湊>.json），沒有使用者時沿用 config.json。"""
    cfg = _remote_config()
    uid = current_user()
    if cfg is None or uid is None:
        return cfg
    return dataclasses.replace(cfg, path=f"users/{uid}.json")


def _config_payload(state: dict) -> dict:
    settings = {k: v for k, v in state["settings"].items() if k not in _REMOTE_PRIVATE_KEYS}
    return {"watchlist": state["watchlist"], "settings": settings}


def merge_remote_config(remote: dict, local: dict) -> dict:
    """雲端與本機都有資料時的合併：最愛取聯集，設定以雲端為底、套用本機「與預設不同」的項目。"""
    watchlist = list(remote.get("watchlist", []))
    known = {w["code"] for w in watchlist}
    watchlist += [w for w in local.get("watchlist", []) if w["code"] not in known]
    changed = {k: v for k, v in local.get("settings", {}).items() if DEFAULT_SETTINGS.get(k) != v}
    return {"watchlist": watchlist, "settings": {**remote.get("settings", {}), **changed}}


def fetch_cloud_runtime() -> tuple[dict | None, str | None]:
    """讀取雲端的排程紀錄（GitHub Actions 寫入）。回傳 (紀錄, 錯誤訊息)；未啟用雲端時兩者皆 None。"""
    cfg = _remote_config()
    if cfg is None:
        return None, None
    try:
        data, _sha = remote_store.fetch(dataclasses.replace(cfg, path="runtime.json"))
    except Exception as exc:
        return None, _safe_error(exc)
    return data, None


def sync_status() -> dict:
    """給介面顯示：enabled / state / error / message。"""
    with _REMOTE_LOCK:
        R = _remote_state()
        cfg = _remote_config()
        if cfg is None and R["state"] != "error":
            return {"enabled": False, "state": "off", "error": "",
                    "message": "未設定雲端保存：Streamlit 重啟後，最愛與設定可能遺失。"
                               "（需在 Secrets 設定 STATE_GITHUB_TOKEN 與 STATE_GITHUB_REPO）"}
        state = R["state"]
        if state == "error":
            return {"enabled": cfg is not None, "state": "error", "error": R["error"],
                    "message": f"雲端保存失敗：{R['error']}。資料目前只存在本機，重啟前可能遺失。"}
        if state == "unknown":
            return {"enabled": True, "state": "unknown", "error": "",
                    "message": "雲端保存已啟用，尚未與雲端確認（第一次儲存時會同步）。"}
        return {"enabled": True, "state": state, "error": "",
                "message": "最愛與設定已自動保存到 GitHub。"}


def _restore_from_remote() -> None:
    """本機沒有設定檔（例如剛重啟）時，從雲端讀回；失敗只記錄狀態、稍後重試，不會覆蓋雲端。"""
    with _REMOTE_LOCK:
        R = _remote_state()
        cfg = _state_remote_config()
        if cfg is None or R["state"] in ("synced", "empty"):
            return
        if time.time() - R["last_attempt"] < REMOTE_RETRY_SECONDS:
            return
        R["last_attempt"] = time.time()
        try:
            data, _sha = remote_store.fetch(cfg)
        except Exception as exc:  # 雲端保存出任何狀況都不能讓網站當掉
            R.update(state="error", error=_safe_error(exc))
            logger.warning("雲端設定讀取失敗：%s", _safe_error(exc))
            return
        if data is None:
            R.update(state="empty", error="")
            return
        os.makedirs(DATA_DIR, exist_ok=True)
        _write_json_if_changed(_config_file(), data)
        R.update(state="synced", error="", last_payload=data)
        logger.info("已從雲端還原 %s 檔最愛", len(data.get("watchlist", [])))


def _push_config(state: dict) -> None:
    """本機寫入成功後同步到雲端。任何失敗都記錄為 error 狀態（介面會顯示），本機資料不受影響。"""
    with _REMOTE_LOCK:
        R = _remote_state()
        cfg = _state_remote_config()
        if cfg is None:
            return
        payload = _config_payload(state)
        if R["state"] == "synced" and R["last_payload"] == payload:
            return
        try:
            if R["state"] not in ("synced", "empty"):
                # 還沒確認過雲端內容：先讀，雲端已有不同資料就合併，避免用空白/部分資料覆蓋
                remote, _sha = remote_store.fetch(cfg)
                if remote is not None and remote != payload:
                    payload = merge_remote_config(remote, payload)
                    state["watchlist"] = payload["watchlist"]
                    state["settings"].update(payload["settings"])
                    os.makedirs(DATA_DIR, exist_ok=True)
                    _write_json_if_changed(
                        _config_file(), {"watchlist": state["watchlist"], "settings": state["settings"]})
            remote_store.push(cfg, payload)
        except Exception as exc:
            R.update(state="error", error=_safe_error(exc))
            logger.warning("雲端設定同步失敗：%s", _safe_error(exc))
            return
        R.update(state="synced", error="", last_payload=payload)


def shared_config() -> dict | None:
    """多人化之前「全站共用」的最愛與設定；沒有（或讀不到）回傳 None。供使用者一次性匯入自己的清單。"""
    with user_scope(None):
        config = _read_json(_config_file())
        if config is None:
            _restore_from_remote()
            config = _read_json(_config_file())
    return config if isinstance(config, dict) else None


def import_shared_watchlist() -> int:
    """把舊的共用最愛加進目前使用者的清單（已有的略過）。回傳新增檔數；不改動共用那份。"""
    config = shared_config()
    added = 0
    for item in (config or {}).get("watchlist", []):
        if isinstance(item, dict) and item.get("code") and add_favorite(item["code"], item.get("name")):
            added += 1
    return added


STANDARD_SCAN = {"pool": "成交值前N名", "top_n": DEFAULT_SETTINGS["top_n"], "min_score": DEFAULT_SETTINGS["min_score"],
                 "multiplier": DEFAULT_SETTINGS["multiplier"], "market": "全部", "min_price": 0.0, "max_price": 0.0,
                 "min_avg_lots": 0}


def is_standard_scan(pool, top_n, min_score, multiplier, filters: dict) -> bool:
    """前向追蹤是全站共用的一份紀錄，只收「標準設定」的掃描，才能讓每天的紀錄互相比較，
    不會因為某位使用者的自訂範圍或最愛清單而混進不同的股票池。"""
    actual = {"pool": pool, "top_n": int(top_n), "min_score": int(min_score), "multiplier": float(multiplier),
              **{k: filters.get(k) for k in ("market", "min_price", "max_price", "min_avg_lots")}}
    return all(actual[k] == STANDARD_SCAN[k] for k in STANDARD_SCAN)


def load_state() -> dict:
    state = {
        "watchlist": [],  # [{"code": "2330", "name": "台積電"}]
        "settings": dict(DEFAULT_SETTINGS),
        "pushed": {"date": "", "codes": []},  # 當日已推播過的代號
        "closing_done": "",  # 已完成盤後總結的日期
        "last_run": {},  # 最近一次自動推播的結果
    }
    config = _read_json(_config_file())
    if config is None:
        _restore_from_remote()
        config = _read_json(_config_file())
    runtime = _read_json(_runtime_file())
    if config is None and runtime is None and current_user() is None:
        config = runtime = _read_json(_legacy_file())  # 舊版單檔只給「沒有使用者」的舊流程；個人空間一律從空白開始
    if config:
        state["watchlist"] = config.get("watchlist", [])
        state["settings"].update(config.get("settings", {}))
    if runtime:
        for key in ("pushed", "closing_done", "last_run"):
            if key in runtime:
                state[key] = runtime[key]
    return state


def save_state(state: dict, parts=("config", "runtime")) -> None:
    """parts 指定要寫哪個檔：網頁只寫 config、排程只寫 runtime，彼此不會互相覆蓋"""
    os.makedirs(DATA_DIR, exist_ok=True)
    with _LOCK:
        if "config" in parts:
            _write_json_if_changed(
                _config_file(),
                {"watchlist": state["watchlist"], "settings": state["settings"]},
            )
        if "runtime" in parts:
            _write_json_if_changed(
                _runtime_file(),
                {k: state[k] for k in ("pushed", "closing_done", "last_run")},
            )
    if "config" in parts:
        _push_config(state)


def update_state(fn, parts=("config", "runtime")) -> dict:
    state = load_state()
    fn(state)
    save_state(state, parts)
    return state


def norm_code(code: str) -> str:
    c = code.strip().upper()
    for suffix in (".TWO", ".TW"):
        if c.endswith(suffix):
            return c[: -len(suffix)]
    return c


def add_favorite(code: str, name: str | None = None) -> bool:
    code = norm_code(code)
    state = load_state()
    if any(w["code"] == code for w in state["watchlist"]):
        return False
    state["watchlist"].append({"code": code, "name": name or code})
    save_state(state, parts=("config",))
    return True


def remove_favorites(codes) -> None:
    codes = set(codes)
    update_state(
        lambda s: s.update(
            watchlist=[w for w in s["watchlist"] if w["code"] not in codes]
        ),
        parts=("config",),
    )


def save_settings(settings: dict) -> None:
    update_state(lambda s: s["settings"].update(settings), parts=("config",))


def build_cfg() -> dict:
    """合併已儲存設定與密鑰（Token 只從環境變數 / secrets 讀取，不寫入檔案）"""
    s = load_state()["settings"]
    return {
        **s,
        "tg_token": get_secret("TELEGRAM_TOKEN"),
        "tg_chat": s.get("tg_chat") or get_secret("TELEGRAM_CHAT_ID"),
        "discord": get_secret("DISCORD_WEBHOOK"),
        "line_token": get_secret("LINE_CHANNEL_ACCESS_TOKEN"),
        "line_user": get_secret("LINE_USER_ID"),
    }


# ============================================================
# 股票名稱 / 代號
# ============================================================
_STOCK_MAP_CACHE: dict[str, tuple[str, str]] | None = None


def get_tw_stock_directory() -> dict[str, tuple[str, str]]:
    """取得上市/上櫃「代號 -> (代號, 名稱)」對照表，當日快取"""
    global _STOCK_MAP_CACHE
    if _STOCK_MAP_CACHE is not None:
        return _STOCK_MAP_CACHE

    today_str = datetime.now(TZ).strftime("%Y-%m-%d")
    cache_file = os.path.join(DATA_DIR, "tw_stock_map_cache.json")

    try:
        with open(cache_file, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("date") == today_str and cached.get("mapping"):
            _STOCK_MAP_CACHE = {k: tuple(v) for k, v in cached["mapping"].items()}
            return _STOCK_MAP_CACHE
    except Exception:
        pass

    mapping: dict[str, tuple[str, str]] = {}
    try:
        resp = requests.get(
            "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL",
            headers=HEADERS, timeout=6,
        )
        resp.raise_for_status()
        for row in resp.json():
            code = str(row.get("Code", "")).strip()
            name = str(row.get("Name", "")).strip()
            if code and name:
                mapping[code] = (code, name)
    except Exception:
        pass

    try:
        resp = requests.get(
            "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes",
            headers=HEADERS, timeout=6,
        )
        resp.raise_for_status()
        for row in resp.json():
            code = str(row.get("SecuritiesCompanyCode") or row.get("Code") or "").strip()
            name = str(row.get("CompanyName") or row.get("Name") or "").strip()
            if code and name:
                mapping.setdefault(code, (code, name))
    except Exception:
        pass

    for name, code in FALLBACK_NAME_TO_CODE.items():
        mapping.setdefault(code, (code, name))

    if mapping:
        try:
            os.makedirs(DATA_DIR, exist_ok=True)
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(
                    {"date": today_str, "mapping": {k: list(v) for k, v in mapping.items()}},
                    f, ensure_ascii=False,
                )
        except Exception:
            pass

    _STOCK_MAP_CACHE = mapping
    return mapping


def resolve_stock_query(user_query: str):
    """名稱或代號 -> (code, name, suggestions)"""
    q = user_query.strip()
    if not q:
        return None, None, []

    base_code = norm_code(q)
    stock_map = get_tw_stock_directory()

    if base_code in stock_map:
        code, name = stock_map[base_code]
        return code, name, []

    # 純 ASCII 的英數字且含數字 -> 視為代號（中文名稱如「元大台灣50」不會被誤判）
    if base_code.isascii() and base_code.isalnum() and any(ch.isdigit() for ch in base_code):
        return q.upper(), None, []

    for code, name in stock_map.values():
        if name == q:
            return code, name, []

    matches = [(c, n) for c, n in stock_map.values() if q in n]
    if len(matches) == 1:
        return matches[0][0], matches[0][1], []
    if len(matches) > 1:
        matches.sort(key=lambda x: (0 if x[1].startswith(q) else 1, len(x[1])))
        return None, None, matches[:10]
    return None, None, []


# ============================================================
# 股價、技術分析、新聞
# ============================================================
def fetch_tw_stock_df(stock_code: str, start_date: str):
    """抓取上市 (.TW) 或上櫃 (.TWO) 歷史股價"""
    clean = stock_code.strip().upper()
    end_date = (datetime.now(TZ) + timedelta(days=1)).strftime("%Y-%m-%d")
    candidates = (
        [clean] if clean.endswith((".TW", ".TWO")) else [f"{clean}.TW", f"{clean}.TWO"]
    )
    for position, symbol in enumerate(candidates):
        # 上櫃股票先試 .TW 一定會 404；這是預期的探測，不要讓 yfinance 的 ERROR 洗版。
        # 只在「後面還有備選代號」時降低噪音；最後一個代號失敗仍照常顯示。
        probing = position < len(candidates) - 1
        yf_logger = logging.getLogger("yfinance")
        previous_level = yf_logger.level
        if probing:
            yf_logger.setLevel(logging.CRITICAL)
        try:
            df = yf.Ticker(symbol).history(start=start_date, end=end_date)
        except Exception as e:
            logger.warning("%s 取得失敗：%s", symbol, e)
            continue
        finally:
            yf_logger.setLevel(previous_level)
        if not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            return df, symbol
    return pd.DataFrame(), None


def compute_technical_analysis(df: pd.DataFrame, vol_multiplier: float = 2.0, recent_days: int = 30,
                               as_of=None) -> dict:
    """as_of：「近 N 日」視窗的基準日；預設為現在（即時用），回測請傳入訊號日避免用到未來。"""
    required = {"Open", "High", "Low", "Close", "Volume"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"股價資料缺少必要欄位：{', '.join(sorted(missing))}")
    data = df.copy().sort_index()
    data = data.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    if len(data) < 20:
        raise ValueError(f"有效交易日資料不足：目前 {len(data)} 筆，至少需要 20 筆")
    if (data[["Open", "High", "Low", "Close", "Volume"]] < 0).any().any():
        raise ValueError("股價或成交量出現負值，資料品質檢查未通過")
    data["MA5"] = data["Close"].rolling(window=5, min_periods=5).mean()
    data["MA20"] = data["Close"].rolling(window=20).mean()
    data["Vol_MA20"] = data["Volume"].rolling(window=20).mean()
    # 放量收紅只代表價格與成交量型態，不代表法人或主力買超。
    data["Volume_Surge_Up"] = (data["Volume"] > data["Vol_MA20"] * vol_multiplier) & (
        data["Close"] > data["Open"]
    )

    reference = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp(datetime.now(TZ).replace(tzinfo=None))
    if reference.tzinfo is not None:
        reference = reference.tz_localize(None)
    # 視窗以「日期」計算：回測傳入的是訊號日 00:00，即時若帶著時分秒，
    # 剛好 N 天前的那一天會被即時排除、回測卻納入，兩邊就不是同一套規則。
    reference = reference.normalize()
    cutoff = reference - timedelta(days=recent_days)
    if data.index.tz is not None:
        cutoff = cutoff.tz_localize(data.index.tz)
    recent_volume_surge = data[data["Volume_Surge_Up"] & (data.index >= cutoff)]

    latest = data.iloc[-1]
    close = float(latest["Close"])
    opn = float(latest["Open"])
    if pd.isna(latest["MA5"]) or pd.isna(latest["MA20"]):
        raise ValueError("均線資料不足，無法進行可靠的技術分析")
    ma5 = float(latest["MA5"])
    ma20 = float(latest["MA20"])
    vol = float(latest["Volume"])
    vol_ma20 = (
        float(latest["Vol_MA20"])
        if pd.notna(latest["Vol_MA20"]) and latest["Vol_MA20"] > 0
        else 0.0
    )
    vol_ratio = vol / vol_ma20 if vol_ma20 > 0 else 0.0
    is_volume_surge_up = bool(vol_ma20 > 0 and vol > vol_ma20 * vol_multiplier and close > opn)

    if len(data) >= 11:
        prev_10_high = float(data["High"].iloc[-11:-1].max())
        prev_10_low = float(data["Low"].iloc[-11:-1].min())
    else:
        prev_10_high = float(data["High"].max())
        prev_10_low = float(data["Low"].min())

    advice = []
    if close > ma20 and ma5 > ma20:
        advice.append("🚀 技術面偏多：股價處於 20 日均線上方且短期均線向上，多方力道較強。")
    elif close < ma20:
        advice.append("⚠️ 技術面偏弱：股價跌破 20 日均線，短線需注意回檔風險或尋求底部支撐。")
    else:
        advice.append("⚖️ 技術面盤整：目前多空膠著，建議觀望或等待明確突破訊號。")
    if is_volume_surge_up:
        advice.append("📊 量價訊號：今日成交量高於近期均量且收紅；此訊號不代表法人或主力買超。")

    return {
        "df": data,
        "recent_large_buy": recent_volume_surge,  # 舊欄位名稱保留，供既有介面相容
        "recent_volume_surge": recent_volume_surge,
        "latest_date": data.index[-1].strftime("%Y-%m-%d"),
        "latest_close": close,
        "latest_vol": vol,
        "latest_vol_ma20": vol_ma20,
        "today_vol_ratio": vol_ratio,
        "is_today_large_buy": is_volume_surge_up,  # 舊欄位名稱保留，語意已修正
        "is_volume_surge_up": is_volume_surge_up,
        "short_trend": "偏多" if close > ma5 else "偏空",
        "mid_trend": "多頭排列" if ma5 > ma20 else "空頭排列/盤整",
        "prev_10_high": round(prev_10_high, 2),
        "prev_10_low": round(prev_10_low, 2),
        "support_price": round(ma20, 2),
        "pullback_price": round(max(prev_10_low, ma20 * 0.98), 2),
        "breakout_price": round(max(prev_10_high * 1.005, close * 1.005), 2),
        "stop_support": round(ma20 * 0.97, 2),
        "stop_pullback": round(min(prev_10_low, ma20) * 0.98, 2),
        "stop_breakout": round(max(prev_10_high * 0.98, close * 0.96), 2),
        "advice": advice,
    }


# 重大事件關鍵字（比對新聞標題）
EVENT_RULES = {
    "🤝 合作/結盟": [
        "合作", "結盟", "策略聯盟", "攜手", "聯手", "簽署", "備忘錄", "MOU",
        "合資", "共同開發", "簽約", "入股", "併購", "收購", "合作夥伴",
    ],
    "🏭 設廠/擴產": [
        "設廠", "新廠", "建廠", "擴產", "擴廠", "擴建", "興建", "動土",
        "新產線", "資本支出", "斥資",
    ],
    "📦 訂單/客戶": [
        "訂單", "大單", "獲單", "接單", "拿下", "供貨", "打入", "供應鏈",
        "得標", "標案", "通過認證", "客戶導入",
    ],
}
RISK_KEYWORDS = ["砍單", "取消訂單", "訂單縮減", "終止合作", "解約", "停工", "減產", "撤廠", "撤資", "喊停", "中止合作"]
# 標題含這些字眼多半是盤勢、籌碼、技術面類的雜訊（外資相關標題例外，見下）
NOISE_KEYWORDS = [
    "技術面", "K線", "均線", "籌碼", "當沖", "三大法人", "融資", "融券", "目標價",
    "懶人包", "必買", "飆股", "盤中速報", "盤後", "個股論壇", "漲停", "跌停",
    "除息", "除權", "殖利率",
]

# 外國大廠（可自行增減；英文名稱以完整單字比對）
FOREIGN_COMPANIES = [
    "輝達", "NVIDIA", "蘋果", "Apple", "特斯拉", "Tesla", "微軟", "Microsoft",
    "谷歌", "Google", "亞馬遜", "Amazon", "AWS", "Meta", "超微", "AMD",
    "英特爾", "Intel", "高通", "Qualcomm", "博通", "Broadcom", "三星", "Samsung",
    "美光", "Micron", "艾司摩爾", "ASML", "安謀", "OpenAI", "戴爾", "Dell",
    "惠普", "思科", "Cisco", "索尼", "Sony", "豐田", "Toyota", "西門子",
    "英飛凌", "德州儀器", "恩智浦", "應用材料", "外商", "國際大廠",
]
# 外資 / 外資券商
FOREIGN_INVESTORS = [
    "外資", "高盛", "大摩", "摩根士丹利", "小摩", "摩根大通", "花旗", "瑞銀",
    "美林", "美銀", "野村", "麥格理", "里昂", "匯豐", "德意志", "巴克萊", "星展", "大和",
]
INVESTOR_BULL = ["調升", "升評", "上調", "看好", "唱多", "看多", "加碼", "連買", "大買", "買超", "買進", "上看"]
INVESTOR_BEAR = ["調降", "降評", "下調", "看壞", "唱衰", "看空", "減碼", "連賣", "大賣", "賣超", "賣出", "下修"]
INVESTOR_OTHER = ["評等", "目標價", "持股", "報告"]


def _mentions(title: str, names: list[str]) -> bool:
    low = title.replace("高通膨", "").lower()  # 避免「高通膨」被誤判成高通
    for n in names:
        if n.isascii():
            if re.search(rf"(?<![a-z0-9]){re.escape(n.lower())}(?![a-z0-9])", low):
                return True
        elif n in low:
            return True
    return False


def _fetch_rss(query: str, timeout: int = 6) -> list[dict]:
    resp = requests.get(
        "https://news.google.com/rss/search",
        params={"q": query, "hl": "zh-TW", "gl": "TW", "ceid": "TW:zh-Hant"},
        headers=HEADERS, timeout=timeout,
    )
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    out = []
    for item in root.findall(".//item"):
        raw = (item.findtext("title") or "").strip()
        title, source = raw.rsplit(" - ", 1) if " - " in raw else (raw, "")
        src_el = item.find("source")
        if src_el is not None and src_el.text:
            source = src_el.text
        try:
            dt = parsedate_to_datetime(item.findtext("pubDate")).astimezone(TZ)
        except Exception:
            dt = None
        out.append(
            {
                "title": title.strip(),
                "link": (item.findtext("link") or "#").strip(),
                "source": source.strip(),
                "dt": dt,
            }
        )
    return out


def _safe_fetch(query: str):
    try:
        return _fetch_rss(query), None
    except Exception as e:
        return [], str(e)


def _is_relevant(title: str, code: str, name: str | None) -> bool:
    """標題要和這家公司有關（避免只是在內文順帶提到）"""
    if not name:
        return True
    if name in title or norm_code(code) in title:
        return True
    return len(name) >= 3 and name[:2] in title  # 例如「台積」


def fetch_and_summarize_news(
    stock_code: str, stock_name: str | None = None, limit: int = 8, days: int = 30
) -> dict:
    """挑出合作 / 設廠擴產 / 訂單 / 風險事件，以及外資與外國大廠的消息；盤勢技術面雜訊會被濾掉
    回傳 items（公司重大事件）、foreign（外資與外國大廠動態）、others（其他一般新聞）"""
    who = f'"{stock_name}"' if stock_name else stock_code
    queries = [
        f"{who} (合作 OR 結盟 OR 簽約 OR 訂單 OR 大單 OR 供貨 OR 入股) when:{days}d",
        f"{who} (設廠 OR 新廠 OR 擴產 OR 擴廠 OR 建廠 OR 砍單 OR 減產 OR 停工) when:{days}d",
        f"{who} (外資 OR 高盛 OR 大摩 OR 小摩 OR 花旗 OR 瑞銀 OR 美林 OR 野村 OR 麥格理 OR 目標價 OR 評等) when:{days}d",
        f"{who} (輝達 OR 蘋果 OR 特斯拉 OR 微軟 OR 谷歌 OR 亞馬遜 OR Meta OR 超微 OR 英特爾 OR 高通 OR 博通 OR 三星 OR 美光 OR OpenAI OR 外商 OR 國際大廠) when:{days}d",
    ]
    with ThreadPoolExecutor(max_workers=len(queries)) as ex:
        fetched = list(ex.map(_safe_fetch, queries))
    raw, errors = [], []
    for items_, err in fetched:
        raw += items_
        if err:
            errors.append(err)

    result = {
        "items": [], "foreign": [], "others": [], "pos_count": 0, "neg_count": 0,
        "sentiment": "", "error": None, "days": days,
    }
    if not raw:
        result["error"] = errors[0] if errors else None
        result["sentiment"] = f"⚖️ 近 {days} 天沒有找到相關新聞"
        return result

    raw.sort(key=lambda x: x["dt"] or datetime.min.replace(tzinfo=TZ), reverse=True)
    seen, events, foreign, others = set(), [], [], []
    for it in raw:
        title = it["title"]
        key = re.sub(r"\W+", "", title)[:16]  # 各媒體轉載同一則只留一筆
        if key in seen:
            continue
        seen.add(key)
        if not _is_relevant(title, stock_code, stock_name):
            continue

        inv_hit = any(k in title for k in FOREIGN_INVESTORS) and any(
            k in title for k in INVESTOR_BULL + INVESTOR_BEAR + INVESTOR_OTHER
        )
        if not inv_hit and any(k in title for k in NOISE_KEYWORDS):
            continue

        tags, polarity = [], 0
        if any(k in title for k in RISK_KEYWORDS):
            tags, polarity = ["⚠️ 風險事件"], -1
        else:
            tags = [t for t, kws in EVENT_RULES.items() if any(k in title for k in kws)]
            if tags:
                polarity = 1
        has_event = bool(tags)
        foreign_co = _mentions(title, FOREIGN_COMPANIES)
        if foreign_co:
            tags.append("🌐 外國大廠")
        if inv_hit:
            bull = any(k in title for k in INVESTOR_BULL)
            bear = any(k in title for k in INVESTOR_BEAR)
            if bull and not bear:
                tags.append("🌏 外資看多")
                polarity = polarity or 1
            elif bear and not bull:
                tags.append("🌏 外資看空")
                polarity = polarity or -1
            else:
                tags.append("🌏 外資動向")

        it["date"] = it["dt"].strftime("%m/%d") if it["dt"] else "近期"
        it["tags"], it["polarity"] = tags, polarity
        if has_event:
            events.append(it)
        elif inv_hit or foreign_co:
            foreign.append(it)
        else:
            others.append(it)

    shown = events[:limit] + foreign[:6]
    pos = sum(1 for e in shown if e["polarity"] > 0)
    neg = sum(1 for e in shown if e["polarity"] < 0)
    if not shown:
        sentiment = f"⚖️ 近 {days} 天沒有明確的合作、設廠、訂單或外資消息"
    elif pos > neg:
        sentiment = "🟢 利多消息居多"
    elif neg > pos:
        sentiment = "🔴 風險消息居多"
    else:
        sentiment = "⚖️ 利多與風險消息並存"

    result.update(
        items=events[:limit], foreign=foreign[:6], others=others[:5],
        pos_count=pos, neg_count=neg, sentiment=sentiment,
    )
    return result


# ============================================================
# 潛力股評分與掃描
# ============================================================
def _parse_turnover_amount(value) -> float:
    """將交易所回傳的成交金額安全轉成數值。"""
    try:
        text = str(value).strip().replace(",", "")
        if not text or text in {"-", "--", "None"}:
            return 0.0
        return float(text)
    except (TypeError, ValueError):
        return 0.0


def _parse_market_turnover_rows(payload, market: str) -> list[tuple[str, str, float]]:
    """依市場官方欄位解析成交值；欄位不符或無有效個股時視為來源驗證失敗。"""
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"{market} API 回傳空資料或非清單格式")

    parsed = []
    for row in payload:
        if not isinstance(row, dict):
            continue
        if market == "TWSE":
            code = str(row.get("Code", "")).strip()
            name = str(row.get("Name", "")).strip()
            amount = _parse_turnover_amount(row.get("TradeValue"))
        elif market == "TPEx":
            code = str(row.get("SecuritiesCompanyCode", "")).strip()
            name = str(row.get("CompanyName", "")).strip()
            amount = _parse_turnover_amount(row.get("TransactionAmount"))
        else:
            raise ValueError(f"不支援的市場來源：{market}")

        # 只納入一般股票代號；排除 00 開頭 ETF，避免把 ETF 混入個股排名。
        if not (code.isdigit() and 4 <= len(code) <= 6):
            continue
        if code.startswith("00") or not name or amount <= 0:
            continue
        parsed.append((code, name, amount))

    if not parsed:
        raise ValueError(
            f"{market} API 雖有回傳資料，但找不到符合預期欄位的有效個股成交值"
        )
    return parsed


def get_top_turnover(n: int) -> list[tuple[str, str]]:
    """合併上市與上櫃個股成交值排名；任一市場未通過欄位驗證即停止。"""
    sources = (
        ("TWSE", "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"),
        ("TPEx", "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes"),
    )
    merged: dict[str, tuple[float, str]] = {}

    for market, url in sources:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            parsed_rows = _parse_market_turnover_rows(resp.json(), market)
            for code, name, amount in parsed_rows:
                previous = merged.get(code)
                if previous is None or amount > previous[0]:
                    merged[code] = (amount, name)
        except Exception as exc:
            logger.error(
                "取得%s成交值資料或欄位驗證失敗；本次不提供不完整的全市場排名：%s",
                market,
                exc,
            )
            return []

    ranked = sorted(
        ((amount, code, name) for code, (amount, name) in merged.items()),
        reverse=True,
    )
    return [(code, name) for amount, code, name in ranked[: max(0, int(n))]]

def get_candidate_pool(mode: str, top_n: int) -> list[tuple[str, str]]:
    fav = [(w["code"], w["name"]) for w in load_state()["watchlist"]]
    if mode == "我的最愛":
        return fav
    top = get_top_turnover(top_n)
    if mode == "成交值前N名":
        return top
    merged = dict(fav)
    for c, nm in top:
        merged.setdefault(c, nm)
    return list(merged.items())


# TWSE 官方休市行事曆快取；只快取成功且格式完整的年度資料
_TWSE_HOLIDAY_CACHE: dict[int, set] = {}


def _fetch_twse_holidays(year: int):
    """讀取證交所年度休市資料；年份未被官方資料涵蓋時回傳 None。"""
    if year in _TWSE_HOLIDAY_CACHE:
        return _TWSE_HOLIDAY_CACHE[year]
    try:
        response = requests.get(
            "https://openapi.twse.com.tw/v1/holidaySchedule/holidaySchedule",
            headers=HEADERS,
            timeout=8,
        )
        response.raise_for_status()
        result = parse_twse_holiday_rows(response.json(), year)
        if result is None:
            return None
        _TWSE_HOLIDAY_CACHE[year] = result
        return result
    except Exception as exc:
        logger.warning("取得證交所休市行事曆失敗（%s）：%s", year, exc)
        return None


def validate_price_history(
    df: pd.DataFrame, max_age_days: int = 14, as_of=None,
    max_stale_trading_days: int = 7,
) -> dict:
    """檢查日線 OHLCV 與交易日新鮮度；週末/已知休市日不計入交易日延遲。"""
    required = {"Open", "High", "Low", "Close", "Volume"}
    missing_columns = sorted(required.difference(df.columns))
    if missing_columns:
        raise ValueError(f"資料品質不合格：缺少欄位 {', '.join(missing_columns)}")
    if df.empty:
        raise ValueError("資料品質不合格：沒有任何價格資料")

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("資料品質不合格：日期索引不是 DatetimeIndex")
    data = df.copy().sort_index()
    if data.index.has_duplicates:
        raise ValueError("資料品質不合格：交易日期重複")

    numeric = data[["Open", "High", "Low", "Close", "Volume"]].apply(
        pd.to_numeric, errors="coerce"
    )
    missing_rows = int(numeric.isna().any(axis=1).sum())
    clean = numeric.dropna()
    if clean.empty:
        raise ValueError("資料品質不合格：沒有完整 OHLCV 紀錄")
    if (clean[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise ValueError("資料品質不合格：價格必須大於零")
    if (clean["Volume"] < 0).any():
        raise ValueError("資料品質不合格：成交量不可為負數")
    invalid_ohlc = (
        (clean["High"] < clean[["Open", "Close", "Low"]].max(axis=1))
        | (clean["Low"] > clean[["Open", "Close"]].min(axis=1))
    )
    if invalid_ohlc.any():
        raise ValueError(f"資料品質不合格：發現 {int(invalid_ohlc.sum())} 筆 OHLC 價格關係異常")

    latest_date = pd.Timestamp(clean.index[-1]).date()
    reference_date = pd.Timestamp(as_of).date() if as_of is not None else datetime.now(TZ).date()
    age_days = (reference_date - latest_date).days
    if age_days < 0:
        raise ValueError("資料品質不合格：最新交易日期晚於檢查日期")

    warnings = []
    years = set(range(latest_date.year, reference_date.year + 1))
    holiday_sets = ({year: _fetch_twse_holidays(year) for year in years} if age_days else {})
    known_closures = set().union(*(get_known_market_closures(year) for year in years)) if years else set()
    calendar_verified = age_days == 0 or all(value is not None for value in holiday_sets.values())

    if calendar_verified:
        holidays = (set().union(*holiday_sets.values()) if holiday_sets else set()) | known_closures
        trading_days_elapsed = sum(
            1 for offset in range(1, age_days + 1)
            if (latest_date + timedelta(days=offset)).weekday() < 5
            and (latest_date + timedelta(days=offset)) not in holidays
        )
        if trading_days_elapsed > max_stale_trading_days:
            raise ValueError(
                f"資料已過期：最新資料 {latest_date.isoformat()}，"
                f"之後已經過 {trading_days_elapsed} 個台股交易日"
            )
        calendar_status = "證交所行事曆"
    else:
        # 官方行事曆未能覆蓋日期時，不猜測國定假日；改用保守日曆天門檻。
        if age_days > max_age_days:
            raise ValueError(
                f"資料已過期：最新資料 {latest_date.isoformat()}，距檢查日 {age_days} 天"
            )
        trading_days_elapsed = sum(
            1 for offset in range(1, age_days + 1)
            if (latest_date + timedelta(days=offset)).weekday() < 5
            and (latest_date + timedelta(days=offset)) not in known_closures
        )
        calendar_status = "週末規則（官方行事曆未確認）"
        warnings.append("未能取得涵蓋資料日期的證交所行事曆；新鮮度採保守日曆天門檻")

    if missing_rows:
        warnings.append(f"{missing_rows} 筆紀錄含缺漏欄位")
    zero_volume_rows = int((clean["Volume"] == 0).sum())
    if zero_volume_rows:
        warnings.append(f"{zero_volume_rows} 筆紀錄成交量為零")
    return {
        "status": "注意" if warnings else "合格",
        "latest_date": latest_date.isoformat(),
        "age_days": age_days,
        "age_trading_days": trading_days_elapsed,
        "calendar_status": calendar_status,
        "warnings": warnings,
        "valid_rows": int(len(clean)),
        "missing_rows": missing_rows,
        "zero_volume_rows": zero_volume_rows,
    }


TECH_COMPONENT_LABELS = {
    "trend_alignment": "多頭排列(收盤>20MA 且 5MA>20MA)",
    "today_volume_signal": "今日放量收紅/量增收紅",
    "recent_surge": "近一月放量收紅次數",
    "near_10d_high": "逼近/突破10日高",
    "overextension": "乖離20MA過大(扣分)",
}


TECH_COMPONENT_SHORT = {
    "trend_alignment": "多頭排列",
    "today_volume_signal": "今日放量/量增收紅",
    "recent_surge": "近一月放量",
    "near_10d_high": "逼近10日高",
    "overextension": "乖離過大",
}


def format_score_breakdown(parts: list[tuple[str, int]], total: int) -> str:
    """把每個得分/扣分項目與分數列出來，最後附上合計，例如「多頭排列 +2、乖離過大 -1 → 合計 1」。

    parts：[(項目名稱, 分數)]；分數為 0 的項目不列。合計必須等於各項相加（呼叫端負責，測試會檢查）。
    """
    shown = [f"{name} {points:+d}" for name, points in parts if points]
    return ("、".join(shown) if shown else "無得分項目") + f" → 合計 {total}"


def technical_signal_components(a: dict) -> list[tuple[str, int, str]]:
    """技術面分數的組成項目 [(key, 分數, 理由)]；只列出實際得分/扣分的項目（純函式）。

    總分 = 各項相加（見 technical_signal_score）。拆開提供是為了讓歷史驗證能檢查
    「每一項各自有沒有用」，而不是只看加總後的黑箱分數。
    """
    latest = a["df"].iloc[-1]
    close = a["latest_close"]
    ma5, ma20 = float(latest["MA5"]), float(latest["MA20"])
    parts = []
    if close > ma20 and ma5 > ma20:
        parts.append(("trend_alignment", 2, "多頭排列"))
    if a["is_today_large_buy"]:
        parts.append(("today_volume_signal", 3,
                      f"放量收紅訊號({a['today_vol_ratio']:.1f}倍；非法人買超資料)"))
    elif a["today_vol_ratio"] > 1.2 and close > float(latest["Open"]):
        parts.append(("today_volume_signal", 1, f"量增收紅({a['today_vol_ratio']:.1f}倍)"))
    n_recent = len(a["recent_large_buy"])
    if n_recent:
        parts.append(("recent_surge", min(n_recent, 2), f"近一月放量收紅{n_recent}次"))
    if close >= a["prev_10_high"] * 0.98:
        parts.append(("near_10d_high", 1, "逼近/突破10日高"))
    gap = (close / ma20 - 1) * 100
    if gap > 12:
        parts.append(("overextension", -1, f"乖離20MA過大({gap:.0f}%)"))
    return parts


def technical_signal_score(a: dict) -> tuple[int, list[str]]:
    """技術面分數（純函式）。即時掃描與回測共用同一份，避免兩邊邏輯悄悄分歧。

    a：compute_technical_analysis 的輸出。
    """
    parts = technical_signal_components(a)
    return sum(points for _, points, _ in parts), [reason for _, _, reason in parts]


def institutional_signal_score(total_net: int, vol_ma20: float) -> tuple[int, str | None]:
    """單日三大法人合計買賣超相對 20 日均量的分數（純函式；呼叫前須確認日期已對齊）。"""
    ratio = total_net / vol_ma20 if vol_ma20 > 0 else 0.0
    if ratio >= 0.05:
        return 2, f"三大法人合計買超（{total_net:,} 股，約均量 {ratio:.1%}）"
    if ratio > 0:
        return 1, f"三大法人小幅買超（{total_net:,} 股）"
    if ratio < -0.05:
        return -1, f"三大法人合計賣超（{total_net:,} 股）"
    return 0, None


def score_stock(code: str, name: str, multiplier: float):
    """技術面打分；資料不足或流動性太低回傳 None"""
    start = (datetime.now(TZ) - timedelta(days=150)).strftime("%Y-%m-%d")
    df, _symbol = fetch_tw_stock_df(code, start_date=start)
    if df.empty or len(df) < 25:
        return None

    quality = validate_price_history(df)
    a = compute_technical_analysis(df, vol_multiplier=multiplier)
    inst = institutional.fetch_institutional_snapshot(code)
    d = a["df"]
    if a["latest_vol_ma20"] < MIN_AVG_VOLUME:
        return None

    close = a["latest_close"]
    chg = (close / float(d["Close"].iloc[-2]) - 1) * 100

    score, reasons = technical_signal_score(a)
    breakdown = [(TECH_COMPONENT_SHORT[key], points) for key, points, _ in technical_signal_components(a)]
    rm = risk.risk_metrics(df)

    institutional_score = 0
    institutional_status = inst.get("status", "資料不足")
    if institutional_status == "合格" and inst.get("date") != a["latest_date"]:
        # 法人日報盤後才公布；盤中或資料來源落後時，取得的是較早交易日的買賣超。
        # 不同日期的籌碼與價格不可混為同一筆訊號，因此不計分並明確標示。
        reasons.append(
            f"法人資料日期 {inst.get('date')} 與價格資料日期 {a['latest_date']} 不一致，未納入評分"
        )
        institutional_status = "日期不符"
    elif institutional_status == "合格":
        institutional_score, inst_reason = institutional_signal_score(
            inst["total_net"], a["latest_vol_ma20"]
        )
        if inst_reason:
            reasons.append(inst_reason)
        score += institutional_score
        breakdown.append(("當日法人", institutional_score))
    else:
        reasons.append("法人籌碼資料不足，未納入評分")

    return {
        "code": code, "name": name, "date": a["latest_date"],
        "close": round(close, 2), "chg": round(chg, 2), "score": score,
        "vol_ratio": round(a["today_vol_ratio"], 2),
        "institutional_status": institutional_status,
        "institutional_date": inst.get("date", ""),
        "institutional_market": inst.get("market", ""),
        "institutional_source": inst.get("source", ""),
        "foreign_net": inst.get("foreign_net"),
        "trust_net": inst.get("trust_net"),
        "dealer_net": inst.get("dealer_net"),
        "institutional_total_net": inst.get("total_net"),
        "institutional_score": institutional_score,
        "data_source": _symbol,
        "market": symbol_market(_symbol),
        "avg_volume": round(a["latest_vol_ma20"]),
        "data_status": "最新交易日" if a["latest_date"] == datetime.now(TZ).strftime("%Y-%m-%d") else "非當日資料",
        "data_quality": quality["status"],
        "data_age_days": quality["age_days"],
        "data_age_trading_days": quality["age_trading_days"],
        "data_calendar_status": quality["calendar_status"],
        "data_warnings": "；".join(quality["warnings"]) if quality["warnings"] else "",
        "reasons": "、".join(reasons) if reasons else "無明顯訊號",
        "score_breakdown": format_score_breakdown(breakdown, score),
        "breakout": a["breakout_price"], "stop": a["stop_breakout"],
        # 風險指標（資料不足時為 None，不補 0）
        "vol20": None if rm["vol20"] is None else round(rm["vol20"] * 100, 2),
        "risk_level": risk.risk_level(rm["vol20"]),
        "atr14": None if rm["atr14"] is None else round(rm["atr14"], 3),
        "atr_pct": None if rm["atr_pct"] is None else round(rm["atr_pct"] * 100, 2),
        "worst_1d": None if rm["worst_1d"] is None else round(rm["worst_1d"] * 100, 2),
        "worst_gap": None if rm["worst_gap"] is None else round(rm["worst_gap"] * 100, 2),
    }


def load_validation_status(path: str | None = None) -> dict | None:
    """讀取最近一次策略歷史驗證的摘要（網頁與推播共用同一份文字）；檔案缺漏或格式不符回傳 None。"""
    data = _read_json(path or VALIDATION_STATUS_FILE)
    if not isinstance(data, dict) or not data.get("headline"):
        return None
    return data


def load_validation_series(path: str | None = None) -> dict | None:
    """讀取最近一次長期驗證的結構化結果（給「回測驗證」頁）。

    檔案缺漏、格式不符、各欄長度對不上都回傳 None，由畫面顯示「尚無資料」，不拿壞資料畫圖。
    """
    data = _read_json(path or VALIDATION_SERIES_FILE)
    if not isinstance(data, dict):
        return None
    try:
        dates = data["dates"]
        returns = data["returns"]
        if not isinstance(dates, list) or not dates or len(data["regime"]) != len(dates):
            return None
        for name in ("全樣本平均", "S0 技術面"):
            if len(returns[name]) != len(dates):
                return None
        for key in ("verdict", "why", "spec", "sample", "summaries", "diff", "by_regime", "by_year", "generated"):
            if key not in data:
                return None
    except (KeyError, TypeError):
        return None
    return data


def load_risk_validation(path: str | None = None) -> dict | None:
    """讀取風險管理功能的歷史驗證結果；缺漏或格式不符回傳 None（畫面就不顯示驗證數字，而不是顯示壞資料）。"""
    data = _read_json(path or RISK_VALIDATION_FILE)
    try:
        q1, q2, q3 = data["q1"], data["q2"], data["q3"]
        needed = (q1["spearman"]["fwd_vol"]["mean"], q1["spearman"]["abs_mae"]["mean"], q1["works"], q1["levels"]["高"]["mean_abs_mae"],
                  q2["share_within_limit"], q2["stopped_share"], q2["r_max"], q2["holds"], data["generated"], data["sample"]["first_date"])
        if any(x is None for x in needed) or not isinstance(q3, dict) or "available" not in q3:
            return None
    except (KeyError, TypeError):
        return None
    return data


def load_validation_report(path: str | None = None) -> str | None:
    try:
        with open(path or VALIDATION_REPORT_FILE, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return None
    return text if text.strip() else None


def symbol_market(symbol) -> str:
    """由 Yahoo 代號後綴判斷市場：.TWO 為上櫃，其餘（.TW）為上市。"""
    return "上櫃" if str(symbol or "").upper().endswith(".TWO") else "上市"


def validate_scan_filters(filters: dict) -> list[str]:
    """回傳條件錯誤清單（空清單代表有效）。"""
    errors = []
    market = filters.get("market", "全部")
    if market not in MARKET_OPTIONS:
        errors.append(f"市場別必須是 {'、'.join(MARKET_OPTIONS)}")
    try:
        min_price = float(filters.get("min_price") or 0)
        max_price = float(filters.get("max_price") or 0)
        min_lots = float(filters.get("min_avg_lots") or 0)
    except (TypeError, ValueError):
        return errors + ["價格與均量條件必須是數字"]
    if min_price < 0 or max_price < 0 or min_lots < 0:
        errors.append("價格與均量條件不可為負數")
    if min_price > 0 and max_price > 0 and min_price > max_price:
        errors.append("最低價不可高於最高價")
    return errors


def apply_scan_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """依市場別、收盤價區間、20 日均量篩選掃描結果。

    缺少所需欄位資料的股票不會被當成符合條件，而是被排除並計入 filtered_out。
    條件矛盾（例如最低價高於最高價）直接拋出 ValueError，不靜默忽略。
    """
    errors = validate_scan_filters(filters)
    if errors:
        raise ValueError("；".join(errors))
    if df.empty:
        return df
    mask = pd.Series(True, index=df.index)
    market = filters.get("market", "全部")
    if market != "全部":
        mask &= df["market"].eq(market) if "market" in df else False
    min_price = float(filters.get("min_price") or 0)
    max_price = float(filters.get("max_price") or 0)
    if min_price > 0:
        mask &= (df["close"] >= min_price).fillna(False)
    if max_price > 0:
        mask &= (df["close"] <= max_price).fillna(False)
    min_lots = float(filters.get("min_avg_lots") or 0)
    if min_lots > 0:
        mask &= (df["avg_volume"] >= min_lots * 1000).fillna(False) if "avg_volume" in df else False
    result = df[mask].reset_index(drop=True)
    result.attrs = dict(df.attrs)
    stats = dict(df.attrs.get("scan_stats", {}))
    stats["filtered_out"] = len(df) - len(result)
    result.attrs["scan_stats"] = stats
    return result


def describe_scan_filters(filters: dict) -> str:
    """給畫面與推播用的條件說明；沒有任何條件時回傳空字串。"""
    parts = []
    if filters.get("market", "全部") != "全部":
        parts.append(filters["market"])
    min_price = float(filters.get("min_price") or 0)
    max_price = float(filters.get("max_price") or 0)
    if min_price > 0 and max_price > 0:
        parts.append(f"收盤價 {min_price:g}~{max_price:g}")
    elif min_price > 0:
        parts.append(f"收盤價 ≥ {min_price:g}")
    elif max_price > 0:
        parts.append(f"收盤價 ≤ {max_price:g}")
    if float(filters.get("min_avg_lots") or 0) > 0:
        parts.append(f"20日均量 ≥ {int(float(filters['min_avg_lots']))} 張")
    return "、".join(parts)


def scan_pool(pool, multiplier: float, workers: int = 6, progress=None) -> pd.DataFrame:
    """掃描候選清單，並在 DataFrame.attrs 保留成功/排除/錯誤數量供 UI 揭露。

    progress(done, total)：選用，每完成一檔呼叫一次（在呼叫端的執行緒）。
    """
    def work(item):
        code, name = item
        try:
            result = score_stock(code, name, multiplier)
            return result, "qualified" if result is not None else "excluded"
        except Exception as exc:
            logger.warning("%s 掃描失敗：%s", code, exc)
            return None, "error"

    with ThreadPoolExecutor(max_workers=workers) as executor:
        outcomes = []
        for outcome in executor.map(work, pool):
            outcomes.append(outcome)
            if progress:
                progress(len(outcomes), len(pool))

    results = [result for result, status in outcomes if result is not None]
    stats = {
        "requested": len(pool),
        "qualified": len(results),
        "excluded": sum(status == "excluded" for _, status in outcomes),
        "errors": sum(status == "error" for _, status in outcomes),
        "quality_warnings": sum(
            bool(result and result.get("data_quality") == "注意")
            for result, _ in outcomes
        ),
    }
    df = pd.DataFrame(results)
    if not df.empty:
        df = df.sort_values(["score", "vol_ratio"], ascending=False).reset_index(drop=True)
    df.attrs["scan_stats"] = stats
    return df


# ============================================================
# 推播（Telegram / Discord）
# ============================================================
def send_telegram(token: str, chat_id: str, text: str) -> str:
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": text[:4000], "disable_web_page_preview": True},
            timeout=10,
        )
        return "Telegram ✅" if r.ok else f"Telegram ❌ {r.status_code} {r.text[:80]}"
    except Exception as e:
        return f"Telegram ❌ {e}"


def send_line(token: str, user_id: str, text: str) -> str:
    """LINE Messaging API 推播給單一使用者（每次推播計 1 則額度）"""
    try:
        r = requests.post(
            "https://api.line.me/v2/bot/message/push",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json={"to": user_id, "messages": [{"type": "text", "text": text[:4900]}]},
            timeout=10,
        )
        return "LINE ✅" if r.ok else f"LINE ❌ {r.status_code} {r.text[:80]}"
    except Exception as e:
        return f"LINE ❌ {e}"


def send_discord(webhook: str, text: str) -> str:
    try:
        r = requests.post(webhook, json={"content": text[:1900]}, timeout=10)
        return "Discord ✅" if r.ok else f"Discord ❌ {r.status_code} {r.text[:80]}"
    except Exception as e:
        return f"Discord ❌ {e}"


# 各管道單則訊息上限（需與 send_* 內的截斷長度一致）
TELEGRAM_LIMIT, LINE_LIMIT, DISCORD_LIMIT = 4000, 4900, 1900


def split_message(text: str, limit: int) -> list[str]:
    """依「每檔股票一個區塊」切成多則訊息，避免超長內容被靜默截斷而漏掉訊號。

    縮排開頭的行屬於上一個區塊；單一區塊本身超過上限時才硬切。
    """
    if len(text) <= limit:
        return [text]
    blocks: list[str] = []
    for line in text.split("\n"):
        if blocks and line[:1] in (" ", "\t"):
            blocks[-1] += "\n" + line
        else:
            blocks.append(line)
    chunks: list[str] = []
    current = ""
    for block in blocks:
        while len(block) > limit:  # 極端情況：單一區塊過長
            if current:
                chunks.append(current)
                current = ""
            chunks.append(block[:limit])
            block = block[limit:]
        candidate = f"{current}\n{block}" if current else block
        if len(candidate) <= limit:
            current = candidate
        else:
            chunks.append(current)
            current = block
    if current:
        chunks.append(current)
    return chunks


def _send_chunks(label: str, send, text: str, limit: int) -> str:
    chunks = split_message(text, limit)
    outcomes = [send(chunk) for chunk in chunks]
    failed = [o for o in outcomes if "✅" not in o]
    if not failed:
        return outcomes[0] if len(outcomes) == 1 else f"{label} ✅（分 {len(outcomes)} 則）"
    return f"{label} ❌ {len(failed)}/{len(outcomes)} 則失敗：{failed[0]}"


def push_message(text: str, cfg: dict) -> list[str]:
    results = []
    if cfg.get("tg_token") and cfg.get("tg_chat"):
        results.append(_send_chunks(
            "Telegram", lambda t: send_telegram(cfg["tg_token"], cfg["tg_chat"], t),
            text, TELEGRAM_LIMIT))
    if cfg.get("line_token") and cfg.get("line_user"):
        results.append(_send_chunks(
            "LINE", lambda t: send_line(cfg["line_token"], cfg["line_user"], t),
            text, LINE_LIMIT))
    if cfg.get("discord"):
        results.append(_send_chunks(
            "Discord", lambda t: send_discord(cfg["discord"], t), text, DISCORD_LIMIT))
    return results or ["⚠️ 尚未設定任何推播管道"]


def format_signals(rows: list[dict], title: str) -> str:
    fav_codes = {w["code"] for w in load_state()["watchlist"]}
    lines = [f"📈 {title}｜{datetime.now(TZ):%m/%d %H:%M}"]
    today = datetime.now(TZ).strftime("%Y-%m-%d")
    for r in rows:
        star = "⭐" if r["code"] in fav_codes else ""
        # 讓收到通知的人能自行判斷資料新舊與完整度，而不是只看到分數。
        data_date = r.get("date", "")
        date_note = data_date if data_date == today else f"{data_date}（非當日）"
        inst_status = r.get("institutional_status", "資料不足")
        inst_note = "法人已納入" if inst_status == "合格" else f"法人未納入（{inst_status}）"
        lines.append(
            f"{star}{r['name']}({r['code']}) 收 {r['close']:.2f}"
            f"（{r['chg']:+.1f}%）分數 {r['score']}\n"
            f"  {r['reasons']}\n"
            f"  資料日 {date_note}｜{inst_note}\n"
            f"  突破參考 {r['breakout']}｜停損參考 {r['stop']}"
        )
        if r.get("data_warnings"):
            lines.append(f"  ⚠️ 資料品質提醒：{r['data_warnings']}")
    lines.append("⚠️ 僅為技術面條件篩選，非投資建議")
    status = load_validation_status()
    if status and status.get("short"):
        lines.append(f"📊 {status['short']}（驗證日 {status.get('as_of', '?')}）")
    return "\n".join(lines)


def push_signals(cfg: dict, df: pd.DataFrame, dedupe: bool = True,
                 title: str = "潛力股訊號", require_today: bool = False):
    """從掃描結果挑出達標股票並推播，回傳 (達標 DataFrame, 推播結果訊息清單)"""
    if df.empty:
        return df, ["沒有可用資料"]
    today = datetime.now(TZ).strftime("%Y-%m-%d")
    if require_today:  # 休市日資料日期不是今天，直接略過
        df = df[df["date"] == today]
    sig = df[df["score"] >= cfg["min_score"]]

    if dedupe:
        pushed = load_state()["pushed"]
        done = set(pushed["codes"]) if pushed.get("date") == today else set()
        sig = sig[~sig["code"].isin(done)]

    if sig.empty:
        return sig, ["沒有新的潛力股訊號"]

    top = sig.head(10)
    results = push_message(format_signals(top.to_dict("records"), title), cfg)

    if dedupe and any("✅" in r for r in results):  # 推播成功才記錄，失敗下一輪會重試
        codes = list(top["code"])

        def mark(s):
            if s["pushed"].get("date") != today:
                s["pushed"] = {"date": today, "codes": []}
            s["pushed"]["codes"] += codes

        update_state(mark, parts=("runtime",))
    return sig, results


# ============================================================
# 排程判斷（notify_job.py 使用）
# ============================================================
RUN_STATUS_LABELS = {
    "ok": "完成",
    "scan_failed": "掃描失敗：沒有取得任何可用的股票資料",
    "scan_degraded": "掃描不完整：超過一半的股票抓取失敗",
    "no_today_data": "沒有取得今日行情（休市日，或資料來源尚未更新）",
    "push_failed": "推播失敗：至少一個管道沒有送出",
    "no_channel": "尚未設定任何推播管道，沒有送出任何訊息",
}


def run_status(scanned: pd.DataFrame, results: list[str], require_today: bool, today: str) -> str:
    """把一次排程的結果歸類，讓呼叫端能分辨「完成」與各種「看起來完成但其實沒做到」的情況。"""
    if scanned.empty:
        return "scan_failed"
    stats = scanned.attrs.get("scan_stats", {})
    requested = stats.get("requested", 0)
    if requested and stats.get("errors", 0) * 2 >= requested:
        return "scan_degraded"
    if require_today and not (scanned["date"] == today).any():
        return "no_today_data"
    if any("❌" in r for r in results):
        return "push_failed"
    if any("尚未設定任何推播管道" in r for r in results):
        return "no_channel"
    return "ok"


def scheduled_run(cfg: dict, force: bool = False):
    """依目前時間決定要做什麼，回傳 (模式, 摘要文字)
    - 平日 09:10–13:30：盤中掃描（同一天不重複推播同一檔）
    - 平日 13:40–18:00：盤後總結（每天一次）
    """
    now = datetime.now(TZ)
    t = now.time()
    today = now.strftime("%Y-%m-%d")

    if force:
        mode, title, dedupe, req_today = "manual", "手動掃描", False, False
    elif now.weekday() >= 5:
        return "idle", "週末，略過"
    elif dtime(9, 10) <= t < dtime(13, 30):
        mode, title, dedupe, req_today = "intraday", "盤中潛力股訊號", True, True
    elif dtime(13, 40) <= t < dtime(18, 0) and load_state().get("closing_done") != today:
        mode, title, dedupe, req_today = "closing", "盤後潛力股總結", False, True
    else:
        return "idle", "非推播時段"

    pool = get_candidate_pool(cfg["pool"], cfg["top_n"])
    scanned = scan_pool(pool, cfg["multiplier"])
    # 篩選只決定推播哪些；「是否取得當日資料」必須看篩選前的完整掃描結果，
    # 否則條件太嚴（篩到 0 檔）會被誤判成沒資料而整個下午重複重試。
    df = apply_scan_filters(scanned, cfg)
    sig, results = push_signals(cfg, df, dedupe=dedupe, title=title, require_today=req_today)

    if mode == "closing":
        # 僅在取得當日有效行情時標記完成；空資料或舊資料應保留重試機會。
        has_today_data = not scanned.empty and (scanned["date"] == today).any()
        if has_today_data:
            update_state(lambda s: s.update(closing_done=today), parts=("runtime",))

    status = run_status(scanned, results, require_today=req_today, today=today)
    condition = describe_scan_filters(cfg)
    summary = (f"{title}：掃描 {len(scanned)} 檔"
               + (f"，篩選（{condition}）後 {len(df)} 檔" if condition else "")
               + f"，達標 {len(sig)} 檔｜" + "、".join(results))
    update_state(
        lambda s: s.update(last_run={"time": now.strftime("%Y-%m-%d %H:%M"), "summary": summary,
                                     "status": status}),
        parts=("runtime",),
    )
    return mode, summary
