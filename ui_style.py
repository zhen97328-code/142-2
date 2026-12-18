"""ui_style.py — 版面外觀（純樣式，不含任何分析邏輯）。

只放 CSS 與小型 HTML 元件，讓 app.py 專心處理內容。所有動態文字都會先做 HTML 跳脫。
"""
from __future__ import annotations

from html import escape

CSS = """
<style>
/* 版面：縮小頂端空白，內容寬度更舒服 */
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1240px; }
[data-testid="stDeployButton"], footer { display: none !important; }

/* 手機：四格數字卡片排成 2x2，不要每張佔一整排（只作用在 kpi 容器，不影響表單與報價區的欄位） */
@media (max-width: 640px) {
  [class*="st-key-"][class*="_kpi_"] [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: .5rem; }
  [class*="st-key-"][class*="_kpi_"] [data-testid="stColumn"] {
    flex: 1 1 calc(50% - .5rem) !important; min-width: calc(50% - .5rem) !important; width: calc(50% - .5rem) !important;
  }
}

/* 標題橫幅 */
.hero {
  background: linear-gradient(135deg, #0f2a52 0%, #1b4585 60%, #2a62ad 100%);
  color: #fff; border-radius: 14px; padding: 20px 26px; margin-bottom: 14px;
  box-shadow: 0 4px 14px rgba(0, 0, 0, .45);
}
.hero h1 { color: #fff; font-size: 1.7rem; font-weight: 700; margin: 0; padding: 0; letter-spacing: .5px; }
.hero p { color: rgba(255,255,255,.82); margin: 6px 0 12px 0; font-size: .92rem; }
.chip {
  display: inline-block; padding: 3px 11px; margin: 0 8px 4px 0; border-radius: 999px;
  font-size: .78rem; font-weight: 600; background: rgba(255,255,255,.16); color: #fff;
  border: 1px solid rgba(255,255,255,.28);
}
.chip.warn { background: #fff4d6; color: #7a5200; border-color: #f0d28a; }
.chip.ok { background: #e3f6ea; color: #14633a; border-color: #a8dcbd; }
.chip.bad { background: #fde8e8; color: #8a1f1f; border-color: #f2b5b5; }

/* 指標卡片 */
[data-testid="stMetric"] {
  background: #16223a; border: 1px solid #27395c; border-radius: 12px; padding: 12px 16px; min-height: 112px;
}
[data-testid="stMetricLabel"] { color: #a3b3d0; }
[data-testid="stMetricValue"] { font-size: 1.55rem; font-weight: 700; }

/* 分頁 */
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid #27395c; }
.stTabs [data-baseweb="tab"] { height: 46px; padding: 0 14px; font-weight: 600; }
.stTabs [aria-selected="true"] { color: #7db0ff; }

/* 摺疊區、表格、按鈕 */
[data-testid="stExpander"] { border-radius: 12px; border: 1px solid #27395c; background: #121d33; }
[data-testid="stDataFrame"] { border: 1px solid #27395c; border-radius: 10px; overflow: hidden; }
.stButton > button[kind="primary"] { border-radius: 10px; font-weight: 700; padding: .55rem 1.4rem; }
.stButton > button { border-radius: 10px; }
[data-testid="stSidebar"] { background: #101a2e; }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { font-size: 1.05rem; }
h2, h3 { letter-spacing: .3px; }
</style>
"""

TONES = {"info", "ok", "warn", "bad"}


def chip(text: str, tone: str = "info") -> str:
    tone = tone if tone in TONES else "info"
    cls = "chip" if tone == "info" else f"chip {tone}"
    return f'<span class="{cls}">{escape(str(text))}</span>'


def hero(title: str, subtitle: str, chips: list[tuple[str, str]]) -> str:
    """chips：[(文字, 色調)]。所有文字都會跳脫，避免外部資料夾帶 HTML。"""
    body = "".join(chip(text, tone) for text, tone in chips)
    return f'<div class="hero"><h1>{escape(title)}</h1><p>{escape(subtitle)}</p>{body}</div>'


def verdict_tone(verdict: str | None) -> str:
    return {"有證據支持": "ok", "較差": "bad", "證據不足": "warn"}.get(verdict or "", "warn")
