"""把「最愛清單 + 設定」自動保存到 GitHub 的獨立資料分支（預設 app-data）。

Streamlit Cloud 的本機檔案在重啟/重新部署時會消失，所以只存在 data/ 不夠。
這個模組只負責和 GitHub Contents API 溝通：讀、寫、必要時建立資料分支。
它從不把失敗當成功：讀不到、寫不進去、內容壞掉都會丟出 RemoteError，由呼叫端決定如何呈現。
權杖只用於請求標頭，不會出現在日誌或錯誤訊息裡。
"""
import base64
import json
import logging
import time
from dataclasses import dataclass

import requests

API = "https://api.github.com"
TIMEOUT = (5, 15)
LOGGER = logging.getLogger("remote_store")


class RemoteError(Exception):
    """與雲端保存有關的失敗；訊息可以安全地顯示給使用者（不含權杖）。"""


@dataclass(frozen=True)
class RemoteConfig:
    token: str
    repo: str          # "owner/name"
    branch: str = "app-data"
    path: str = "config.json"


def load_config(get_secret) -> RemoteConfig | None:
    """權杖與 repo 都有設定才啟用；任一缺漏回傳 None（維持只存本機）。"""
    token = get_secret("STATE_GITHUB_TOKEN")
    repo = get_secret("STATE_GITHUB_REPO")
    if not token or not repo:
        return None
    if repo.count("/") != 1 or any(c.isspace() for c in repo):
        raise RemoteError("STATE_GITHUB_REPO 格式必須是 owner/name")
    branch = get_secret("STATE_GITHUB_BRANCH") or "app-data"
    token = token.strip()
    if not (token.isascii() and token.isprintable() and not any(c.isspace() for c in token)):
        raise RemoteError("STATE_GITHUB_TOKEN 含有不合法的字元（換行、空白或全形符號），"
                          "請在 Secrets 重新貼上，整串金鑰要放在同一行的半形雙引號裡")
    return RemoteConfig(token=token, repo=repo.strip(), branch=branch.strip())


def _request(method: str, url: str, token: str, **kwargs):
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    return requests.request(method, url, headers=headers, timeout=TIMEOUT, **kwargs)


def _call(cfg: RemoteConfig, method: str, endpoint: str, ok=(200, 201), allow=(), attempts=3, **kwargs):
    """送出請求；暫時性錯誤（逾時、5xx、速率限制）重試，其餘狀態碼直接回傳或丟錯。"""
    url = f"{API}/repos/{cfg.repo}" + (f"/{endpoint}" if endpoint else "")
    last = "未知錯誤"
    for attempt in range(1, attempts + 1):
        try:
            resp = _request(method, url, cfg.token, **kwargs)
        except requests.RequestException as exc:
            last = f"連線失敗（{type(exc).__name__}）"
        except Exception as exc:  # 例如標頭含不合法字元；只回報類型，不帶可能含權杖的訊息
            raise RemoteError(f"無法送出請求（{type(exc).__name__}），請檢查 STATE_GITHUB_TOKEN 是否貼正確") from exc
        else:
            if resp.status_code in ok or resp.status_code in allow:
                return resp
            last = _describe(resp)
            retryable = resp.status_code >= 500 or resp.status_code == 429
            if not retryable:
                raise RemoteError(last)
        if attempt < attempts:
            time.sleep(min(2.0 * attempt, 6.0))
    raise RemoteError(last)


def _describe(resp) -> str:
    try:
        message = resp.json().get("message", "")
    except Exception:
        message = ""
    hints = {
        401: "權杖無效或已過期",
        403: "權杖沒有寫入權限，或觸發速率限制",
        404: "找不到 repo（確認 STATE_GITHUB_REPO，且權杖可存取該 repo）",
    }
    hint = hints.get(resp.status_code, "")
    return f"GitHub 回應 {resp.status_code}" + (f"：{hint}" if hint else "") + (f"（{message}）" if message else "")


def fetch(cfg: RemoteConfig) -> tuple[dict | None, str | None]:
    """讀取雲端設定。回傳 (內容, sha)；檔案或分支尚不存在回傳 (None, None)。

    內容壞掉（不是 JSON 物件）一律丟 RemoteError，絕不當成「空的」，以免被新資料覆蓋。
    """
    resp = _call(cfg, "GET", f"contents/{cfg.path}", allow=(404,), params={"ref": cfg.branch})
    if resp.status_code == 404:
        # 404 同時可能是「檔案不存在」或「repo 無法存取」；用 repo 本身再確認一次
        _call(cfg, "GET", "")  # 無法存取 repo 會在這裡丟錯
        return None, None
    body = resp.json()
    try:
        data = json.loads(base64.b64decode(body["content"]).decode("utf-8"))
    except Exception as exc:
        raise RemoteError(f"雲端檔案無法解析（{type(exc).__name__}），已停止同步以免覆蓋") from exc
    if not isinstance(data, dict):
        raise RemoteError("雲端檔案格式不是 JSON 物件，已停止同步以免覆蓋")
    return data, body.get("sha")


def _branch_exists(cfg: RemoteConfig) -> bool:
    resp = _call(cfg, "GET", f"git/ref/heads/{cfg.branch}", allow=(404,))
    return resp.status_code == 200


def _create_branch_with_file(cfg: RemoteConfig, text: str) -> None:
    """建立沒有任何程式碼歷史的獨立資料分支，第一個提交就是設定檔。"""
    tree = _call(cfg, "POST", "git/trees", json={
        "tree": [{"path": cfg.path, "mode": "100644", "type": "blob", "content": text}]}).json()
    commit = _call(cfg, "POST", "git/commits", json={
        "message": "Initialise app data", "tree": tree["sha"], "parents": []}).json()
    _call(cfg, "POST", "git/refs", json={"ref": f"refs/heads/{cfg.branch}", "sha": commit["sha"]})


def push(cfg: RemoteConfig, obj: dict) -> None:
    """把設定寫到雲端；sha 衝突時重新讀取後重試。失敗丟 RemoteError。"""
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    if not _branch_exists(cfg):
        _create_branch_with_file(cfg, text)
        return
    for _ in range(3):
        _, sha = fetch(cfg)
        body = {"message": "Update app config", "branch": cfg.branch,
                "content": base64.b64encode(text.encode("utf-8")).decode("ascii")}
        if sha:
            body["sha"] = sha
        resp = _call(cfg, "PUT", f"contents/{cfg.path}", allow=(409, 422), json=body)
        if resp.status_code in (200, 201):
            return
        LOGGER.info("雲端設定寫入遇到版本衝突，重新讀取後重試")
    raise RemoteError("雲端設定一直發生版本衝突，請稍後再試")
