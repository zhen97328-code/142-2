"""cloud_job.py — 在 GitHub Actions 上執行的每日自動推播。

和 notify_job.py 共用同一套掃描、篩選、推播邏輯（core.scheduled_run），差別是：
Actions 每次都是全新環境，所以開始前先從雲端資料分支（app-data）讀回最愛、設定與
「今天已推播過什麼」，結束後把紀錄寫回去。

原則：任何一步做不到都要讓工作失敗（退出碼 1），而不是安靜地成功：
讀不到雲端設定、掃描沒有資料、推播沒送出、排程延遲到錯過時段，都算失敗。

用法：
  python cloud_job.py              # 正式執行（依目前時段）
  python cloud_job.py --force      # 忽略時段與去重（測試用）
  python cloud_job.py --dry-run    # 只掃描，不推播也不寫回雲端紀錄
"""
import argparse
import dataclasses
import os
import sys
from datetime import datetime

import core
import market_calendar
import remote_store

CLOUD_FILES = ("config", "runtime")
# 這些結果代表「今天沒事可做」，不是失敗
BENIGN = {"ok"}


def log(message: str) -> None:
    print(message, flush=True)


def restore_state(cfg: remote_store.RemoteConfig) -> list[str]:
    """從雲端讀回設定與紀錄到本機資料夾。讀取失敗會丟 RemoteError（不能用空白狀態繼續）。"""
    notes = []
    os.makedirs(core.DATA_DIR, exist_ok=True)
    paths = {"config": core._config_file(), "runtime": core._runtime_file()}
    for name in CLOUD_FILES:
        data, _sha = remote_store.fetch(dataclasses.replace(cfg, path=f"{name}.json"))
        if data is None:
            notes.append(f"雲端沒有 {name}.json"
                         + ("（尚未在網頁儲存過設定，使用預設設定與空的最愛清單）" if name == "config" else "（第一次執行）"))
            continue
        core._write_json_if_changed(paths[name], data)
    return notes


def push_runtime(cfg: remote_store.RemoteConfig) -> None:
    state = core.load_state()
    runtime = {k: state[k] for k in ("pushed", "closing_done", "last_run")}
    remote_store.push(dataclasses.replace(cfg, path="runtime.json"), runtime)


def run(force: bool = False, dry_run: bool = False) -> int:
    try:
        cfg = remote_store.load_config(core.get_secret)
    except remote_store.RemoteError as exc:
        log(f"❌ 雲端設定錯誤：{exc}")
        return 1
    if cfg is None:
        log("❌ 沒有設定 STATE_GITHUB_TOKEN / STATE_GITHUB_REPO，無法讀取最愛與設定，不會用空白資料推播。")
        return 1

    try:
        for note in restore_state(cfg):
            log(f"ℹ️ {note}")
    except Exception as exc:
        log(f"❌ 無法從雲端讀回設定：{core._safe_error(exc)}（已停止，沒有掃描也沒有推播）")
        return 1

    push_cfg = core.build_cfg()
    if dry_run:  # 乾跑：把所有推播管道清掉，確保不會送出任何訊息
        push_cfg.update(tg_token="", line_token="", discord="")

    now = datetime.now(core.TZ)
    mode, summary = core.scheduled_run(push_cfg, force=force)
    state = core.load_state()
    log(f"[{now:%Y-%m-%d %H:%M}] 模式 {mode}｜{summary}")

    code, verdict = judge(mode, state, now, dry_run)

    if not dry_run and mode != "idle":
        try:
            push_runtime(cfg)
        except Exception as exc:
            log(f"❌ 排程紀錄無法寫回雲端：{core._safe_error(exc)}（重複推播的防護可能失效）")
            code = 1
    log(("✅ " if code == 0 else "❌ ") + verdict)
    return code


def judge(mode: str, state: dict, now: datetime, dry_run: bool) -> tuple[int, str]:
    """把一次執行歸類成 (退出碼, 說明)。"""
    today = now.strftime("%Y-%m-%d")
    if mode == "idle":
        if now.weekday() >= 5:
            return 0, "週末，沒有排程工作。"
        if state.get("closing_done") == today:
            return 0, "今天的盤後總結已經完成，不重複推播。"
        return 1, "現在不在推播時段（排程延遲過久或時間設定有誤），今天沒有推播。"
    status = (state.get("last_run") or {}).get("status", "")
    if status == "no_today_data" and market_calendar.is_market_closed(today):
        return 0, "今天是休市日，沒有行情是正常的，略過。"
    if status == "no_channel" and dry_run:
        return 0, "乾跑完成（沒有推播）。"
    if status in BENIGN:
        return 0, "完成。" + ("（乾跑，沒有推播也沒有寫回紀錄）" if dry_run else "")
    return 1, core.RUN_STATUS_LABELS.get(status, f"未知狀態：{status or '沒有紀錄'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    sys.exit(run(force=args.force, dry_run=args.dry_run))


if __name__ == "__main__":
    main()
