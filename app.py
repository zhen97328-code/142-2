"""app.py — 散戶救星（Streamlit 介面）
啟動：streamlit run app.py
"""
from datetime import datetime, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import core
import forward_test
import industry
import institutional_history
import realtime_quote
import risk
import ui_style

st.set_page_config(page_title="散戶救星", page_icon="📈", layout="wide")
st.markdown(ui_style.CSS, unsafe_allow_html=True)
_series = core.load_validation_series()
_verdict = _series["verdict"] if _series else None
st.markdown(
    ui_style.hero(
        "📈 散戶救星",
        "技術面條件篩選工具，不構成投資建議。",
        [
            (f"資料日 {datetime.now(core.TZ).strftime('%Y-%m-%d')}", "info"),
            ("資料來源：Yahoo Finance、證交所／櫃買中心", "info"),
            (f"長期驗證：{_verdict}" if _verdict else "長期驗證：尚無資料", ui_style.verdict_tone(_verdict)),
            ("分數 = 篩選條件，不是漲幅預測", "warn"),
        ],
    ),
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# 使用者身分：網址裡的 ?u=金鑰（不需登入）。沒有或格式不對就發一把新的。
# 金鑰只存在使用者自己的網址；伺服器與雲端只保存它的雜湊值。
# ------------------------------------------------------------
def _identify_user() -> tuple[str, bool]:
    token = st.query_params.get("u")
    uid = core.user_id_from_token(token)
    if uid is not None:
        return uid, False
    token = core.new_user_token()
    st.query_params["u"] = token
    return core.user_id_from_token(token), True


_uid, _new_user = _identify_user()
core.set_user(_uid)  # 每個工作階段各自的執行緒；之後所有最愛、設定的讀寫都屬於這位使用者

state = core.load_state()
S = state["settings"]

# 手機的側邊欄預設收起來，書籤提醒放在側邊欄會被漏看；主畫面也放一份。
# 分頁上方的元件數量不能在操作之間改變，否則分頁會重建、跳回第一頁：
# 所以固定保留一個位置，而且提醒在同一次瀏覽期間一直顯示。
if _new_user:
    st.session_state["show_bookmark_notice"] = True
_notice_slot = st.empty()
if st.session_state.get("show_bookmark_notice"):
    _notice_slot.warning("**請現在就把這個網址加入書籤。** 你的最愛與設定綁在網址裡的專屬金鑰上，"
               "沒有帳號密碼；換瀏覽器或網址遺失，就找不回這份清單。")


# ------------------------------------------------------------
# 快取（避免每次操作都重抓資料）
# ------------------------------------------------------------
class _CloudRuntimeFailed(Exception):
    pass


@st.cache_data(ttl=120, show_spinner=False)
def _cached_cloud_runtime():
    data, error = core.fetch_cloud_runtime()
    if error:
        raise _CloudRuntimeFailed(error)  # 失敗不快取，下次操作會重試
    return data


def cloud_runtime():
    """回傳 (紀錄, 錯誤)；雲端保存未啟用時為 (None, None)。"""
    try:
        return _cached_cloud_runtime(), None
    except _CloudRuntimeFailed as exc:
        return None, str(exc)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_industry():
    return industry.fetch_industry_map()


def industry_map():
    """回傳 (代號 -> 產業, 訊息清單)；任何失敗都不會讓頁面壞掉，訊息會顯示在畫面上。"""
    try:
        return _cached_industry()
    except Exception as exc:  # 產業資料是輔助資訊，抓不到不能影響掃描
        return {}, [f"產業資料無法使用：{type(exc).__name__}"]


class _NotCacheable(Exception):
    """st.cache_data 不會快取例外；用它避免把暫時性的失敗結果快取數分鐘。"""


@st.cache_data(ttl=300, show_spinner=False)
def _cached_history(code: str, start: str):
    df, symbol = core.fetch_tw_stock_df(code, start)
    if df.empty or not symbol:
        raise _NotCacheable("no price data")
    return df, symbol


def cached_history(code: str, start: str):
    try:
        return _cached_history(code, start)
    except _NotCacheable:
        return pd.DataFrame(), None


@st.cache_data(ttl=30, show_spinner=False)
def _cached_quote(code: str):
    quote = realtime_quote.fetch_quote(code)
    if quote["status"] == "失敗":
        raise _NotCacheable(quote["warnings"][0])  # 失敗不快取，按「重新整理報價」或下次操作就會重試
    return quote


@st.cache_data(ttl=30, show_spinner=False)
def _cached_quotes(codes: tuple):
    quotes = realtime_quote.fetch_quotes(codes)
    if quotes and all(q["status"] == "失敗" for q in quotes.values()):
        raise _NotCacheable(next(iter(quotes.values()))["warnings"][0])
    return quotes


def cached_quotes(codes: tuple) -> dict:
    try:
        return _cached_quotes(codes)
    except _NotCacheable as exc:
        return {c: {"status": "失敗", "warnings": [str(exc)]} for c in codes}


def cached_quote(code: str) -> dict:
    try:
        return _cached_quote(code)
    except _NotCacheable as exc:
        return {"status": "失敗", "warnings": [str(exc)]}


def render_live_quote(code: str, key_prefix: str) -> None:
    """延遲報價（證交所 MIS，約 1～2 分鐘更新一次）。只用來顯示，不進入分數、回測或前向追蹤。"""
    clean = core.norm_code(code)
    quote = cached_quote(clean)
    with st.container(border=True):
        left, right = st.columns([4, 1])
        if quote["status"] == "合格":
            pct = quote.get("change_pct")
            left.metric(
                f"最新成交價（延遲報價）— {quote['price_kind']}", f"{quote['price']:.2f}",
                f"{pct:+.2f}%（相對昨收 {quote['prev_close']:.2f}）" if pct is not None else None,
                delta_color="inverse",
            )
            stamp, lag = quote["quote_time"], quote["lag_seconds"]
            if stamp is None:
                when = "時間不明"
            elif quote["is_today"] and (stamp.hour, stamp.minute) >= (13, 30):
                when = f"{stamp:%Y-%m-%d %H:%M:%S}（已收盤，這是今日最後成交價）"
            else:
                when = f"{stamp:%Y-%m-%d %H:%M:%S}（落後約 {lag} 秒）"
            left.caption(
                f"報價時間：{when}｜來源：證交所 MIS（非官方介面，約 1～2 分鐘更新一次）｜"
                "僅供參考，選股分數與回測仍只用收盤資料"
            )
            for warning in quote["warnings"]:
                left.warning(warning)
        elif quote["status"] == "無成交":
            left.markdown("**最新成交價：尚無成交價**")
            left.caption("；".join(quote["warnings"]) + "｜以下仍是最近一次收盤資料")
        else:
            left.markdown("**最新成交價：暫時無法取得**")
            left.caption("；".join(quote["warnings"]) + "｜以下是收盤資料，不是即時行情")
        if right.button("🔄 重新整理報價", key=f"{key_prefix}_quote_refresh_{clean}"):
            _cached_quote.clear()
            _cached_quotes.clear()
            realtime_quote.reset_cooldown()
            st.rerun()


@st.cache_data(ttl=900, show_spinner=False)
def _cached_news(code: str, name: str | None):
    result = core.fetch_and_summarize_news(code, stock_name=name, limit=6)
    if result.get("error"):
        raise _NotCacheable(result["error"])
    return result


def cached_news(code: str, name: str | None):
    try:
        return _cached_news(code, name)
    except _NotCacheable:
        # 失敗時直接再查一次（不經快取），把原始錯誤訊息回給畫面
        return core.fetch_and_summarize_news(code, stock_name=name, limit=6)


# ------------------------------------------------------------
# 側邊欄：掃描 / 推播設定
# ------------------------------------------------------------
with st.sidebar:
    st.subheader("👤 你的專屬空間")
    if _new_user:
        st.warning("**請現在就把這個網址加入書籤。** 你的最愛與設定綁在網址裡的專屬金鑰上，"
                   "沒有帳號密碼；換瀏覽器或網址遺失，就找不回這份清單。")
    else:
        st.caption("最愛與設定存在你網址裡的專屬金鑰上（不用登入）。請把這個網址加入書籤；"
                   "知道這個網址的人，就能看到並修改你的清單，請不要公開貼出。")
    _shared = core.shared_config()
    if _shared and _shared.get("watchlist") and not state["watchlist"]:
        if st.button(f"📥 匯入舊的共用最愛（{len(_shared['watchlist'])} 檔）"):
            _added = core.import_shared_watchlist()
            st.success(f"已匯入 {_added} 檔到你的清單。")
            st.rerun()
    sync_slot = st.empty()  # 內容在整個腳本跑完後才填，才能反映這次操作（新增最愛、儲存設定）的同步結果
    st.header("⚙️ 掃描與推播設定")
    pool = st.selectbox(
        "掃描範圍",
        core.POOL_OPTIONS,
        index=core.POOL_OPTIONS.index(S["pool"]) if S["pool"] in core.POOL_OPTIONS else 2,
    )
    top_n = st.slider("成交值前 N 名", 10, 200, int(S["top_n"]), step=10)
    min_score = st.slider("最低分數（達標門檻）", 1, 8, int(S["min_score"]))
    multiplier = st.number_input("爆量倍數", 0.5, 20.0, float(S["multiplier"]), step=0.1)
    with st.expander("推播設定（自動推播目前未啟用）"):
        interval = st.slider("常駐模式：盤中掃描間隔（分）", 10, 120, int(S["interval"]), step=5)
        tg_chat = st.text_input("Telegram Chat ID", value=S.get("tg_chat", ""))

    st.subheader("🔎 結果篩選")
    st.caption("只用可查證的事實縮小範圍，不會改變分數。")
    market = st.selectbox(
        "市場別", core.MARKET_OPTIONS,
        index=core.MARKET_OPTIONS.index(S["market"]) if S.get("market") in core.MARKET_OPTIONS else 0,
    )
    min_price = st.number_input("最低收盤價（0＝不限）", 0.0, 100000.0, float(S.get("min_price", 0.0)), step=10.0)
    max_price = st.number_input("最高收盤價（0＝不限）", 0.0, 100000.0, float(S.get("max_price", 0.0)), step=10.0)
    min_lots = st.number_input(
        "最低 20 日均量（張，0＝不限）", 0, 10_000_000, int(S.get("min_avg_lots", 0)), step=100,
    )
    st.caption(f"另外，20 日均量低於 {core.MIN_AVG_VOLUME // 1000} 張的股票一律不列入掃描。")
    filters = {"market": market, "min_price": min_price, "max_price": max_price, "min_avg_lots": min_lots}
    filter_errors = core.validate_scan_filters(filters)
    if filter_errors:
        st.error("篩選條件有誤：" + "；".join(filter_errors))

    st.subheader("🛡️ 風險管理")
    st.caption("只用來試算部位大小與停損，不會改變分數。停損價不保證成交，跳空時實際虧損可能更大。")
    capital = st.number_input("本金（元）", 10_000, 1_000_000_000, int(S.get("capital", 1_000_000)), step=100_000)
    risk_pct = st.number_input("每筆最多虧本金的 %", 0.1, 10.0, float(S.get("risk_pct", 1.0)), step=0.1)
    max_weight_pct = st.number_input("單檔最多佔本金的 %", 1.0, 100.0, float(S.get("max_weight_pct", 20.0)), step=1.0)
    atr_multiple = st.number_input("ATR 停損倍數", 0.5, 6.0, float(S.get("atr_multiple", 2.0)), step=0.5)
    risk_settings = {"capital": capital, "risk_pct": risk_pct, "max_weight_pct": max_weight_pct, "atr_multiple": atr_multiple}

    if st.button("💾 儲存設定"):
        if filter_errors:
            st.error("篩選條件有誤，未儲存。")
        else:
            core.save_settings(
                {
                    "pool": pool, "top_n": top_n, "min_score": min_score,
                    "multiplier": multiplier, "interval": interval, "tg_chat": tg_chat.strip(),
                    **filters, **risk_settings,
                }
            )
            st.success("已儲存")

cfg = {
    "pool": pool, "top_n": top_n, "min_score": min_score,
    "multiplier": multiplier, "interval": interval, **filters,
    "tg_token": core.get_secret("TELEGRAM_TOKEN"),
    "tg_chat": tg_chat.strip() or core.get_secret("TELEGRAM_CHAT_ID"),
    "discord": core.get_secret("DISCORD_WEBHOOK"),
    "line_token": core.get_secret("LINE_CHANNEL_ACCESS_TOKEN"),
    "line_user": core.get_secret("LINE_USER_ID"),
}


# ------------------------------------------------------------
# 圖表與單檔分析
# ------------------------------------------------------------
UP_COLOR, DOWN_COLOR = "#ff5a4f", "#2ecc8f"  # 台股慣例：紅漲綠跌


def make_chart(a: dict, mult: float):
    d = a["df"].tail(180)
    recent = a["recent_large_buy"]

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.03
    )
    fig.add_trace(
        go.Candlestick(
            x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
            increasing_line_color=UP_COLOR, increasing_fillcolor=UP_COLOR,
            decreasing_line_color=DOWN_COLOR, decreasing_fillcolor=DOWN_COLOR,
            name="K線",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=d.index, y=d["MA5"], name="MA5", line=dict(color="#f59e0b", width=1.4)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=d.index, y=d["MA20"], name="MA20", line=dict(color="#5b9bff", width=1.6)),
        row=1, col=1,
    )
    if not recent.empty:
        fig.add_trace(
            go.Scatter(
                x=recent.index, y=recent["Low"] * 0.985, mode="markers",
                marker=dict(symbol="triangle-up", size=12, color=UP_COLOR),
                name=f"近一月放量收紅（>{mult}倍均量；非法人買超）",
            ),
            row=1, col=1,
        )

    colors = [UP_COLOR if c > o else DOWN_COLOR for c, o in zip(d["Close"], d["Open"])]
    fig.add_trace(
        go.Bar(x=d.index, y=d["Volume"] / 1000, marker_color=colors, opacity=0.5, name="成交量（張）"),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=d.index, y=d["Vol_MA20"] / 1000, name="均量 MA20", line=dict(color="#b794f6", width=1.4)),
        row=2, col=1,
    )
    # 關閉縮放與平移：兩軸鎖定範圍，手機上滑動也不會被圖表攔截
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])], fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(
        height=620, margin=dict(l=10, r=10, t=30, b=10),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", y=1.04),
        dragmode=False,
        template="plotly_dark",
        font=dict(size=13),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#101a2e",
    )
    fig.update_xaxes(gridcolor="#223152")
    fig.update_yaxes(gridcolor="#223152")
    return fig


def render_stock(code: str, name: str | None, mult: float, key_prefix: str) -> bool:
    """key_prefix：每個分頁唯一。查詢頁與我的最愛頁可能同時顯示同一檔股票，
    若 widget / 圖表的 key 相同，Streamlit 會中止整個腳本，後面的分頁全部空白。"""
    start = (datetime.now(core.TZ) - timedelta(days=400)).strftime("%Y-%m-%d")
    with st.spinner("取得資料中…"):
        df, symbol = cached_history(code, start)
    if df.empty or not symbol:
        st.error(f"找不到 {name or code} 的歷史股價資料，請確認代號是否正確。")
        return False

    try:
        a = core.compute_technical_analysis(df, vol_multiplier=mult)
    except ValueError as exc:
        st.warning(f"目前無法進行可靠分析：{exc}")
        return False
    d = a["df"]
    chg = (a["latest_close"] / float(d["Close"].iloc[-2]) - 1) * 100 if len(d) > 1 else 0.0

    st.subheader(f"{name} ({symbol})" if name else symbol)
    with st.container(key=f"{key_prefix}_kpi_price"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("最新收盤", f"{a['latest_close']:.2f}", f"{chg:+.2f}%", delta_color="inverse")
        c2.metric("今日量 / 近月均量", f"{a['today_vol_ratio']:.2f} 倍")
        c3.metric("短期趨勢 (MA5)", a["short_trend"])
        c4.metric("中期趨勢 (MA20)", a["mid_trend"])
    render_live_quote(code, key_prefix)
    freshness = "最新交易日資料" if a["latest_date"] == datetime.now(core.TZ).strftime("%Y-%m-%d") else "非當日資料，請勿視為即時行情"
    st.caption(f"資料來源：Yahoo Finance（{symbol}）｜資料日期：{a['latest_date']}｜資料狀態：{freshness}｜近一月放量收紅訊號：{len(a['recent_large_buy'])} 次")

    with st.expander("三大法人籌碼（官方日報）"):
        inst = core.institutional.fetch_institutional_snapshot(code)
        if inst.get("status") == "合格":
            st.caption(f"資料日期：{inst['date']}｜市場：{inst['market']}｜來源：{inst['source']}｜單位：股")
            st.dataframe(pd.DataFrame([{
                "外資（不含外資自營商）": inst["foreign_net"],
                "投信": inst["trust_net"],
                "自營商": inst["dealer_net"],
                "三大法人合計": inst["total_net"],
            }]), hide_index=True)
            st.caption("單日資料只代表當日買賣超，不代表連續買超趨勢。")
        else:
            st.warning("法人資料目前不可用：" + "；".join(inst.get("warnings", ["沒有可驗證的資料"])))

    with st.expander("法人歷史趨勢（實驗分析，不納入選股排名）"):
        inst = core.institutional.fetch_institutional_snapshot(code)
        trend_key = f"institutional_trend_{core.norm_code(code)}"
        if st.button("載入近 20 個交易日法人趨勢", key=f"{key_prefix}_load_{trend_key}"):
            if inst.get("status") == "合格":
                with st.spinner("查詢官方歷史法人日報，首次載入可能需要一些時間…"):
                    st.session_state[trend_key] = institutional_history.fetch_institutional_trend(
                        code, inst["market"], days=20
                    )
            else:
                st.session_state[trend_key] = {
                    "status": "資料不足",
                    "warnings": ["無法確認股票市場別，請先確認最新法人日報資料。"],
                }
        trend = st.session_state.get(trend_key)
        if trend:
            if trend.get("status") != "合格":
                st.warning("歷史趨勢資料不足：" + "；".join(trend.get("warnings", [])))
            else:
                st.caption(
                    f"市場：{trend.get('market')}｜最新交易日：{trend.get('latest_date')}｜"
                    f"已取得 {trend.get('market_sessions', 0)} 個市場交易日；"
                    f"該股有效資料 {trend.get('coverage', 0)} 筆"
                )
                avg_volume = float(a["latest_vol_ma20"])
                trend_rows = []
                for label, key in [("外資", "foreign"), ("投信", "trust"), ("自營商", "dealer"), ("三大法人", "total")]:
                    row = {"法人": label, "連續買超交易日": trend.get(f"{key}_streak", 0)}
                    for window in (5, 10, 20):
                        net = trend.get(f"{key}_{window}d_net")
                        row[f"近{window}日買賣超(股)"] = net
                        row[f"近{window}日占均量"] = (
                            f"{net / (avg_volume * window):.1%}"
                            if net is not None and avg_volume > 0 else "資料不足"
                        )
                    trend_rows.append(row)
                st.dataframe(pd.DataFrame(trend_rows), hide_index=True)
                st.caption("占均量＝期間累計買賣超 ÷（近20日平均成交量 × 期間交易日數）。這是成交量正規化指標，不是報酬率。")
                st.caption("趨勢資料目前只供觀察，尚未納入原始分數；需先完成回測再決定權重。")

    st.plotly_chart(
        make_chart(a, mult),
        key=f"{key_prefix}_chart_{core.norm_code(code)}",
        config={"displayModeBar": False, "scrollZoom": False, "doubleClick": False},
    )

    st.markdown("**🎯 動態進場 / 停損參考（僅供技術面參考）**")
    st.dataframe(
        pd.DataFrame(
            {
                "策略": ["均線支撐進場", "區間/均線回檔", "突破前高確認"],
                "參考進場價": [a["support_price"], a["pullback_price"], a["breakout_price"]],
                "參考停損價": [a["stop_support"], a["stop_pullback"], a["stop_breakout"]],
            }
        ),
        hide_index=True,
    )
    for line in a["advice"]:
        st.write(line)

    rm = risk.risk_metrics(df)
    st.markdown("**🛡️ 風險指標與部位試算**")
    if rm["vol20"] is None:
        st.info("歷史資料不足 21 個交易日，無法計算波動度。")
    else:
        level = risk.risk_level(rm["vol20"])
        with st.container(key=f"{key_prefix}_kpi_risk"):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("波動等級（近 20 日）", level, f"日波動 {rm['vol20'] * 100:.2f}%", delta_color="off")
            c2.metric("ATR（14 日）", f"{rm['atr14']:.2f}" if rm["atr14"] is not None else "—",
                      f"{rm['atr_pct'] * 100:.2f}% 股價" if rm["atr_pct"] is not None else None, delta_color="off")
            c3.metric("近 60 日最大單日跌幅", f"{rm['worst_1d'] * 100:.1f}%")
            c4.metric("近 60 日最大跳空", f"{rm['worst_gap'] * 100:.1f}%")
        stop = risk.atr_stop(a["latest_close"], rm["atr14"], atr_multiple)
        if stop is None:
            st.caption("無法算出 ATR 停損。")
        else:
            pos = risk.position_size(capital, risk_pct / 100, max_weight_pct / 100, a["latest_close"], stop)
            st.write(
                f"依你的設定（本金 {capital:,.0f}、每筆最多虧 {risk_pct:g}%、單檔最多 {max_weight_pct:g}%）："
                f"以收盤 {a['latest_close']:.2f} 進場、{atr_multiple:g}×ATR 停損 **{stop}**，"
                f"建議買 **{pos['shares']:,} 股**（約 {pos['lots']} 張又 {pos['odd_shares']} 股），"
                f"投入 {pos['position_value']:,.0f} 元（{pos['weight'] * 100:.1f}% 本金），"
                f"觸及停損的預期虧損約 {pos['planned_loss']:,.0f} 元（受限於{pos['binding']}）。"
            )
        st.caption("停損價不保證成交；隔天跳空開低會虧得比預期多，可參考上面的最大跳空。波動只描述最近，不代表未來。")

    st.markdown("**📰 近期重大消息（合作 / 設廠擴產 / 訂單 / 外國大廠 / 外資）**")
    news = cached_news(code, name)
    if news["error"]:
        st.warning(f"新聞取得失敗：{news['error']}")
    else:
        st.caption(
            f"近 {news['days']} 天｜{news['sentiment']}"
            f"（利多 {news['pos_count']} 則 / 風險 {news['neg_count']} 則）"
            "｜依標題關鍵字篩選，僅供參考"
        )

        def news_line(it, with_source=True):
            src = f"　{it['source']}" if with_source and it.get("source") else ""
            tags = " ".join(it.get("tags", []))
            return f"- {tags}　[{it['title']}]({it['link']})　`{it['date']}`{src}"

        if news["items"]:
            st.markdown("**公司重大事件**")
            for it in news["items"]:
                st.markdown(news_line(it))
        else:
            st.write("近期沒有找到明確的合作、設廠或訂單消息。")

        if news["foreign"]:
            st.markdown("**🌏 外資與外國大廠動態**")
            for it in news["foreign"]:
                st.markdown(news_line(it))

        if news["others"]:
            with st.expander("其他一般新聞"):
                for it in news["others"]:
                    st.markdown(f"- [{it['title']}]({it['link']})　`{it['date']}`")
    return True


def _num(value):
    """DataFrame 裡的缺值（NaN/None）一律視為 None，不拿來當 0 計算。"""
    return None if value is None or pd.isna(value) else float(value)


def render_risk_validation():
    """把風險功能的歷史驗證結果（真實資料、事先訂好規則）列出來，包含不好的那一面。"""
    rv = core.load_risk_validation()
    if rv is None:
        st.caption("尚無風險功能的歷史驗證資料。")
        return
    q1, q2, q3, sample = rv["q1"], rv["q2"], rv["q3"], rv["sample"]
    with st.expander("這些風險指標有效嗎？歷史驗證結果"):
        st.caption(f"驗證日期 {rv['generated']}｜{sample['first_date']} ～ {sample['last_date']}｜{sample['n_signal_dates']} 個訊號日｜"
                   "每個訊號日取當時成交值前 100 名｜驗證規則事先固定")
        sp = q1["spearman"]
        lv = q1["levels"]
        st.markdown(
            f"- **波動等級有預測力**（{'達標' if q1['works'] else '未達標'}）：過去 20 日波動高的股票，之後 10 日的實際波動與最大不利變動也較大"
            f"（排序相關 {sp['fwd_vol']['mean']:.2f}，95% 區間 {sp['fwd_vol']['ci_low']:.2f}～{sp['fwd_vol']['ci_high']:.2f}）。"
            f"低／中／高三級之後 10 日的平均最大不利變動分別是 {lv['低']['mean_abs_mae']*100:.1f}%／{lv['中']['mean_abs_mae']*100:.1f}%／{lv['高']['mean_abs_mae']*100:.1f}%。"
        )
        st.markdown(
            f"- **ATR 停損大多守得住**（{'達標' if q2['holds'] else '未達標'}）：停損成交時，{q2['share_within_limit'] * 100:.1f}% 的虧損在預期的 1.5 倍以內"
            f"（中位數 {q2['r_median']:.2f} 倍、最大 {q2['r_max']:.2f} 倍）；隔天一開盤就跌破停損價的有 {q2['gap_at_entry_share'] * 100:.2f}%。"
            f"**但 {q2['stopped_share'] * 100:.0f}% 的交易會在 10 個交易日內碰到 2×ATR 的停損**，也就是常常被洗出場；想少被洗掉可以調大倍數（但單筆虧損上限也會變大，建議股數會變少）。"
        )
        if q3.get("available"):
            st.markdown(
                f"- **同產業確實比較會一起漲跌**（{'成立' if q3['holds'] else '不成立'}）：10 日報酬的平均相關，同產業 {q3['same_mean']:.2f}、不同產業 {q3['cross_mean']:.2f}"
                f"（差 {q3['diff']:.2f}，95% 區間 {q3['ci_low']:.2f}～{q3['ci_high']:.2f}）。所以「同產業佔太多」的提醒有依據；不同產業之間仍有 {q3['cross_mean']:.2f} 的相關，分散不等於不會一起跌。"
            )
        else:
            st.markdown(f"- 同產業同步性：無法驗證（{q3.get('reason', '')}）。")
        st.caption("限制：股票池是今天成交值前段班（有存活者偏差，已下市的不在其中，真實的跳空可能更極端）；"
                   "沒有模擬跌停鎖死時賣不掉的情況；這些指標描述過去，不保證未來。")


def render_risk_panel(hits: pd.DataFrame, imap: dict, imap_messages: list[str]):
    """達標股票的風險試算：產業集中度、ATR 停損、依風險預算算出的部位大小。"""
    with st.expander("🛡️ 風險管理：部位大小與產業集中度", expanded=True):
        for message in imap_messages:
            st.warning(message)
        conc = risk.concentration(list(hits["code"]), imap)
        if conc["known"]:
            st.markdown("**產業分布（達標股票）**")
            st.dataframe(pd.DataFrame({"產業": list(conc["counts"]), "檔數": list(conc["counts"].values()),
                                       "比例": [f"{conc['shares'][k] * 100:.0f}%" for k in conc["counts"]]}), hide_index=True)
        if conc["unknown"]:
            st.info(f"有 {conc['unknown']} 檔查不到產業，沒有算進上面的比例。")
        if conc["warning"]:
            st.warning(f"「{conc['top']}」佔達標股票的 {conc['top_share'] * 100:.0f}%，超過 {risk.MAX_INDUSTRY_SHARE * 100:.0f}%。"
                       "同產業的股票常一起漲跌，集中持有時一次下跌會同時傷到多檔。")

        rows, positions = [], []
        for _, r in hits.iterrows():
            close, atr = _num(r.get("close")), _num(r.get("atr14"))
            stop = risk.atr_stop(close, atr, atr_multiple) if close else None
            row = {"代號": r["code"], "名稱": r["name"], "收盤": close, "波動等級": r.get("risk_level", "資料不足"),
                   "日波動%": _num(r.get("vol20")), "ATR停損": stop}
            if stop is None:
                row.update({"建議股數": "—", "約幾張": "—", "投入金額": "—", "佔本金": "—", "最大預期虧損": "—", "受限於": "資料不足，無法試算"})
            else:
                pos = risk.position_size(capital, risk_pct / 100, max_weight_pct / 100, close, stop)
                positions.append(pos)
                row.update({"建議股數": pos["shares"], "約幾張": f"{pos['lots']} 張又 {pos['odd_shares']} 股" if pos["odd_shares"] else f"{pos['lots']} 張",
                            "投入金額": round(pos["position_value"]), "佔本金": f"{pos['weight'] * 100:.1f}%",
                            "最大預期虧損": round(pos["planned_loss"]), "受限於": pos["binding"]})
            rows.append(row)
        st.markdown(f"**部位試算**（本金 {capital:,.0f}｜每筆最多虧 {risk_pct:g}%｜單檔最多 {max_weight_pct:g}%｜停損 = 收盤 − {atr_multiple:g}×ATR）")
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        if positions:
            total = risk.portfolio_summary(positions)
            st.caption(f"全部依建議股數買進：投入約 {total['total_weight'] * 100:.0f}% 本金；"
                       f"若全部同時觸及停損，預期虧損約 {total['total_planned_loss_pct'] * 100:.1f}% 本金（已含來回成本，不含跳空）。")
            if total["over_capital"]:
                st.error("合計投入超過 100% 本金，無法全部買進：請減少檔數或降低單檔上限。")
        st.caption("最大預期虧損已把來回成本（約 0.78%）算進去。停損價不保證成交：隔天跳空開低會虧得更多，"
                   "請參考表格「掃描結果」的近 60 日最大跳空。波動等級只描述最近 20 日，不代表未來。")
        render_risk_validation()


SCAN_FIRST_COLUMNS = ["代號", "名稱", "產業", "收盤", "漲跌%", "分數", "量比", "波動等級", "訊號", "分數明細",
                      "停損參考", "突破參考"]  # 先看這些；其餘資料品質／法人明細排在後面


SCAN_COLUMN_CONFIG = {  # 長文字欄位限制寬度，避免把分數明細擠到畫面外
    "代號": st.column_config.TextColumn("代號", width="small", pinned=True),  # 手機左右滑動時代號、名稱不會跑掉
    "名稱": st.column_config.TextColumn("名稱", width="small", pinned=True),
    "訊號": st.column_config.TextColumn("訊號", width="medium"),
    "分數明細": st.column_config.TextColumn("分數明細", width="medium"),
    "品質提醒": st.column_config.TextColumn("品質提醒", width="medium"),
}


def scan_table(df: pd.DataFrame) -> pd.DataFrame:
    renamed = _scan_rename(df)
    first = [c for c in SCAN_FIRST_COLUMNS if c in renamed.columns]
    return renamed[first + [c for c in renamed.columns if c not in first]]


def _scan_rename(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(
        columns={
            "code": "代號", "name": "名稱", "date": "日期", "close": "收盤",
            "chg": "漲跌%", "score": "分數", "score_breakdown": "分數明細", "vol_ratio": "量比",
            "reasons": "訊號", "breakout": "突破參考", "stop": "停損參考",
            "market": "市場", "avg_volume": "20日均量(股)",
            "data_source": "資料來源", "data_status": "資料日期狀態",
            "data_quality": "資料品質", "data_age_days": "資料距今天數",
            "data_age_trading_days": "經過交易日數", "data_calendar_status": "行事曆依據",
            "data_warnings": "品質提醒",
            "institutional_status": "法人資料狀態", "institutional_date": "法人資料日期",
            "foreign_net": "外資買賣超(股)", "trust_net": "投信買賣超(股)",
            "dealer_net": "自營商買賣超(股)", "institutional_total_net": "法人合計(股)",
            "institutional_score": "法人分數",
            "institutional_market": "法人資料市場", "institutional_source": "法人資料來源",
            "industry": "產業", "risk_level": "波動等級", "vol20": "日波動%(20日)",
            "atr_pct": "ATR%", "worst_1d": "近60日最大單日跌幅%", "worst_gap": "近60日最大跳空%",
        }
    )


def pick_row(shown: pd.DataFrame, key: str, **kwargs) -> str | None:
    """可點選一列的表格，回傳被選到那列的代號。key 帶上代號清單，內容一變就清掉舊的選取。"""
    codes = [str(c) for c in shown["代號"]]
    event = st.dataframe(
        shown, hide_index=True, key=f"{key}_{abs(hash(tuple(codes)))}",
        on_select="rerun", selection_mode="single-row", **kwargs,
    )
    rows = event.selection.rows if event else []
    return codes[rows[0]] if rows and 0 <= rows[0] < len(codes) else None


def scan_result_table(df: pd.DataFrame, multiplier: float) -> None:
    """掃描結果：點一列就在下方顯示那一檔的完整分析，不用自己記代號再去查。"""
    st.caption("👆 點一列最左邊的方框，下方就會顯示那一檔的圖表與分析。")
    code = pick_row(scan_table(df), "scan_pick", column_config=SCAN_COLUMN_CONFIG)
    if code:
        name = str(df.loc[df["code"] == code, "name"].iloc[0])
        with st.container(border=True):
            if render_stock(code, name, multiplier, "scan"):
                favourite_button(code, name, "scan")


def favourite_button(code: str, name: str | None, key_prefix: str) -> None:
    if any(w["code"] == core.norm_code(code) for w in core.load_state()["watchlist"]):
        st.success("⭐ 已在我的最愛")
    elif st.button("⭐ 加入我的最愛", key=f"{key_prefix}_add_favourite"):
        core.add_favorite(code, name)
        st.rerun()


def favourites_overview(fav: list) -> pd.DataFrame:
    """我的最愛一覽：代號、名稱、延遲報價。抓不到就寫「—」，不補 0 也不拿舊價充數。"""
    quotes = cached_quotes(tuple(w["code"] for w in fav))
    rows = []
    for w in fav:
        q = quotes.get(w["code"]) or {"status": "失敗"}
        ok = q["status"] == "合格"
        stamp = q.get("quote_time") if ok else None
        rows.append({
            "代號": w["code"],
            "名稱": w["name"],
            "最新成交價": f"{q['price']:.2f}" if ok else "—",
            "漲跌%": f"{q['change_pct']:+.2f}%" if ok and q.get("change_pct") is not None else "—",
            "報價時間": (stamp.strftime("%H:%M:%S" if q.get("is_today") else "%m/%d %H:%M") if stamp else "—"),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------
# 分頁
# ------------------------------------------------------------
tab_query, tab_fav, tab_scan, tab_backtest, tab_push = st.tabs(
    ["🔍 查詢", "⭐ 我的最愛", "🚀 潛力股掃描", "🧪 回測驗證", "🔔 推播狀態"]
)

# ---------- 查詢 ----------
with tab_query:
    with st.form("query_form"):
        c1, c2 = st.columns([4, 1])
        q = c1.text_input("股票名稱或代號", placeholder="例如：台積電、聯發科、2330")
        submitted = c2.form_submit_button("查詢")

    if submitted and q.strip():
        code, name, sugg = core.resolve_stock_query(q)
        st.session_state["sugg"] = [] if code else sugg
        if code:
            st.session_state["current"] = (code, name)
        elif not sugg:
            st.warning(f"找不到與「{q}」相符的股票")

    if st.session_state.get("sugg"):
        options = {f"{n}（{c}）": (c, n) for c, n in st.session_state["sugg"]}
        pick = st.selectbox("找到多檔相符，請選擇", list(options))
        if st.button("查看這檔"):
            st.session_state["current"] = options[pick]
            st.session_state["sugg"] = []
            st.rerun()

    cur = st.session_state.get("current")
    if cur:
        code, name = cur
        if render_stock(code, name, multiplier, "query"):
            favourite_button(code, name, "query")

# ---------- 我的最愛 ----------
with tab_fav:
    with st.form("add_form", clear_on_submit=True):
        a1, a2 = st.columns([4, 1])
        new_q = a1.text_input("新增股票", placeholder="名稱或代號")
        add_sub = a2.form_submit_button("新增")
    if add_sub and new_q.strip():
        code, name, sugg = core.resolve_stock_query(new_q)
        if code:
            if core.add_favorite(code, name):
                st.success(f"已加入：{name or code}")
            else:
                st.info("已經在清單中")
        elif sugg:
            st.warning("找到多檔，請輸入完整名稱或代號：" + "、".join(f"{n}({c})" for c, n in sugg[:6]))
        else:
            st.warning("找不到符合的股票")

    fav = core.load_state()["watchlist"]  # 新增後重新讀取
    if not fav:
        st.info("尚無最愛股票。可在上方新增，或到「查詢」頁加入。")
    else:
        names = {w["code"]: w["name"] for w in fav}
        fmt = lambda c: f"{names[c]}（{c}）"

        overview = favourites_overview(fav)
        picked = pick_row(overview, "fav_pick")
        if (overview["最新成交價"] == "—").all():
            st.caption("即時報價暫時無法取得；下方個股分析仍可看收盤資料。")
        else:
            st.caption("延遲報價（證交所 MIS，約 1～2 分鐘更新一次）。點一列可在下方查看該股分析。")
        # 只在「剛點了另一列」時帶動下拉選單，之後手動改下拉選單不會被舊的點選蓋回去
        if picked != st.session_state.get("fav_last_pick"):
            st.session_state["fav_last_pick"] = picked
            if picked in names:
                st.session_state["fav_view"] = picked
        if st.session_state.get("fav_view") not in names:
            st.session_state.pop("fav_view", None)

        left, right = st.columns([1, 1])
        with left:
            to_remove = st.multiselect("移除", list(names), format_func=fmt)
            if st.button("🗑️ 移除所選") and to_remove:
                core.remove_favorites(to_remove)
                st.rerun()
        with right:
            if st.button("📊 快速總覽（掃描所有最愛）"):
                with st.spinner("掃描中…"):
                    ov = core.scan_pool([(w["code"], w["name"]) for w in fav], multiplier)
                if ov.empty:
                    st.warning("沒有取得可用資料（或流動性過低被排除）")
                else:
                    st.dataframe(scan_table(ov), hide_index=True, column_config=SCAN_COLUMN_CONFIG)

        st.divider()
        view = st.selectbox("查看個股分析", list(names), format_func=fmt, key="fav_view")
        render_stock(view, names[view], multiplier, "fav")

# ---------- 潛力股掃描 ----------
with tab_scan:
    validation = core.load_validation_status()
    if validation:
        st.warning("📊 **這個排名可信嗎？** " + validation["headline"])
        with st.expander("查看歷史驗證的完整細節"):
            for line in validation.get("details", []):
                st.markdown(f"- {line}")
            st.caption(f"驗證日期：{validation.get('as_of', '?')}｜{validation.get('source', '')}")
    st.write(
        f"目前設定：**{pool}**"
        + (f"（成交值前 {top_n} 名）" if pool != "我的最愛" else "")
        + f"｜最低分數 **{min_score}**｜爆量倍數 **{multiplier}**"
    )
    condition = core.describe_scan_filters(filters)
    if condition and not filter_errors:
        st.write(f"結果篩選：**{condition}**")
    push_now = st.checkbox("掃描後同時推播結果")
    if st.button("🚀 立即掃描", type="primary"):
        items = core.get_candidate_pool(pool, top_n)
        if not items:
            st.warning("掃描範圍內沒有股票（最愛清單是空的？）")
        else:
            bar = st.progress(0.0, text=f"掃描 {len(items)} 檔中，請稍候…")
            df_scan = core.scan_pool(
                items, multiplier,
                progress=lambda done, total: bar.progress(done / total, text=f"掃描中 {done}/{total} 檔…"),
            )
            bar.empty()
            st.session_state["scan_df"] = df_scan
            st.session_state["scan_time"] = datetime.now(core.TZ).strftime("%m/%d %H:%M")
            st.session_state["scan_push"] = None
            st.session_state["forward_note"] = None
            st.session_state["forward_log"] = None
            if filter_errors or df_scan.empty:
                st.session_state["forward_note"] = ("skipped", "沒有可記錄的掃描結果。")
            elif not core.is_standard_scan(pool, top_n, min_score, multiplier, filters):
                st.session_state["forward_note"] = (
                    "skipped",
                    "前向追蹤是所有人共用的一份紀錄，只收「標準設定」的掃描，才能每天互相比較。"
                    "要列入：掃描範圍選「成交值前N名」、成交值前 50 名、最低分數 4、爆量倍數 2.0、結果篩選全部不限。")
            else:
                st.session_state["forward_note"] = forward_test.record_scan(df_scan, filters, min_score)
            if push_now and not df_scan.empty:
                if filter_errors:
                    st.session_state["scan_push"] = ["篩選條件有誤，未推播：" + "；".join(filter_errors)]
                else:
                    _, res = core.push_signals(
                        cfg, core.apply_scan_filters(df_scan, filters), dedupe=False, title="潛力股掃描結果"
                    )
                    st.session_state["scan_push"] = res

    df_scan = st.session_state.get("scan_df")
    if df_scan is not None and filter_errors:
        st.error("篩選條件有誤，無法顯示結果：" + "；".join(filter_errors))
        df_scan = None
    elif df_scan is not None:
        # 篩選在顯示時套用，調整條件不必重新掃描；統計仍以篩選前的完整掃描為準
        raw_stats = df_scan.attrs.get("scan_stats", {})
        df_scan = core.apply_scan_filters(df_scan, filters)
        df_scan.attrs["scan_stats"] = {**raw_stats, **df_scan.attrs.get("scan_stats", {})}
    if df_scan is not None:
        stats = df_scan.attrs.get("scan_stats", {})
        if stats:
            st.caption(
                f"掃描時間 {st.session_state.get('scan_time', '')}｜"
                f"候選 {stats.get('requested', 0)} 檔｜"
                f"成功分析 {stats.get('qualified', 0)} 檔｜"
                f"資料不足/流動性排除 {stats.get('excluded', 0)} 檔｜"
                f"分析錯誤 {stats.get('errors', 0)} 檔｜"
                f"品質提醒 {stats.get('quality_warnings', 0)} 檔"
                + (f"｜依篩選條件排除 {stats.get('filtered_out', 0)} 檔" if condition else "")
            )
        if df_scan.empty:
            st.warning("沒有取得可用資料；請檢查資料來源、網路狀態或候選股票清單。")
        else:
            imap, imap_messages = industry_map()
            df_scan = df_scan.assign(industry=df_scan["code"].map(lambda c: imap.get(c, {}).get("industry", "未知")))
            hit = df_scan[df_scan["score"] >= min_score]
            st.caption(f"達標 {len(hit)} 檔｜分數是篩選條件，用來縮小要看的範圍，不是漲幅預測，也非報酬保證")
            with st.expander("分數怎麼算？各項目有效嗎？"):
                st.markdown(
                    """
總分 = 下列項目相加，表格的「分數明細」欄會列出每一檔實際拿到哪些項目：

- **多頭排列 +2**：收盤價高於 20 日均線，且 5 日均線高於 20 日均線
- **今日放量收紅 +3**（或 **量增收紅 +1**）：今天成交量明顯放大且收紅
- **近一月放量收紅 +1~+2**：最近一個月出現放量收紅的次數（最多 +2）
- **逼近 / 突破 10 日高 +1**：收盤價在前 10 日高點的 98% 以上
- **乖離 20 日均線過大 −1**：收盤價高出 20 日均線超過 12%
- **當日法人 +2 / +1 / −1**：三大法人當日合計買賣超相對 20 日均量的大小（資料日期必須和價格日期相同才計入）

**這些項目有效嗎？** 歷史驗證的拆解結果顯示：沒有任何一項在前後兩段期間都一致有效，
其中「乖離過大扣分」在其中一段反而是被扣分的股票表現較好。所以分數明細是為了讓你看懂分數怎麼來的，
不代表每一項都有預測力。詳見上方「這個排名可信嗎？」。
"""
                )
            if hit.empty:
                st.info("沒有股票達標，以下顯示分數最高的 10 檔")
                scan_result_table(df_scan.head(10), multiplier)
            else:
                scan_result_table(hit, multiplier)
            if not hit.empty:
                render_risk_panel(hit, imap, imap_messages)
            if st.session_state.get("scan_push"):
                st.write("推播結果：" + "、".join(st.session_state["scan_push"]))

    note = st.session_state.get("forward_note")
    if note:
        status, message = note
        (st.warning if status == "local_only" else st.caption)(f"前向追蹤：{message}")

    with st.expander("📈 前向追蹤：推薦之後真的有賺嗎？"):
        st.markdown(
            "每次**收盤後**掃描「成交值排行」，系統會把當天的推薦與全部掃描股票的分數存起來（同一天只記第一次，之後不能改）。"
            "等時間過去，再用**真實走勢**比較：推薦股 vs 同一天掃描的全部股票，扣掉手續費、證交稅與滑價。"
            "這是最誠實的檢驗，因為推薦是事先留下的，沒有「事後挑」的空間。需要累積幾個月才有意義。"
        )
        cached = st.session_state.get("forward_log")
        if cached is None or (datetime.now() - cached[0]).total_seconds() > 120:
            cached = (datetime.now(), *forward_test.sync_log())  # 雲端讀取不要每次操作都做
            st.session_state["forward_log"] = cached
        _, flog, flog_error = cached
        if flog_error:
            st.warning(f"讀取雲端的前向追蹤紀錄失敗，以下只含本機紀錄：{flog_error}")
        entries = flog.get("entries", [])
        if not entries:
            st.info("目前還沒有紀錄。收盤後（平日 13:40 之後）掃描「成交值前N名」就會自動記錄。")
        else:
            st.write(f"已記錄 **{len(entries)}** 個交易日（{entries[0]['date']} ～ {entries[-1]['date']}）。")
            horizon = st.selectbox("持有幾個交易日", [5, 10, 20], index=1, key="forward_horizon")
            if st.button("計算實際表現", key="forward_eval"):
                codes = sorted({c for e in entries for c in e["scanned"]})
                with st.spinner(f"抓取 {len(codes)} 檔的實際價格…"):
                    prices = forward_test.load_prices(codes, forward_test.entry_start(flog))
                st.session_state["forward_result"] = forward_test.evaluate(flog, lambda c: prices.get(c), horizon=horizon)
            result = st.session_state.get("forward_result")
            if result:
                (st.success if result["enough"] else st.info)(forward_test.reading(result))
                st.caption(
                    f"持有 {result['horizon']} 個交易日｜已記錄 {result['recorded_days']} 天｜"
                    f"可評估且互不重疊 {result['periods']} 期｜還沒滿期 {result['pending']} 天｜無法評估 {result['unusable']} 天"
                )
                if result["periods"]:
                    table = result["table"].rename(columns={
                        "date": "訊號日", "picks": "推薦股平均淨報酬", "baseline": "全部掃描平均淨報酬",
                        "n_picks": "推薦檔數", "n_scanned": "掃描檔數"})
                    for col in ("推薦股平均淨報酬", "全部掃描平均淨報酬"):
                        table[col] = (table[col] * 100).round(2).astype(str) + "%"
                    st.dataframe(table, hide_index=True)

# ---------- 回測驗證 ----------
def _pct(x, digits=2):
    return "—" if x is None else f"{x * 100:.{digits}f}%"


def _ci(box):
    if not box or box.get("mean") is None:
        return "—"
    return f"{_pct(box['mean'])}（95% 區間 {_pct(box.get('ci_low'))} ～ {_pct(box.get('ci_high'))}，{box.get('n', 0)} 期）"


with tab_backtest:
    series = core.load_validation_series()
    if series is None:
        st.info("目前沒有可顯示的回測驗證資料。請在 GitHub 的 Actions 執行「Technical validation」後，把結果放進 validation_series.json。")
    else:
        verdict = series["verdict"]
        (st.success if verdict == "有證據支持" else st.warning)(
            f"技術面分數長期驗證結論：**{verdict}**。{series['why']}"
        )
        plain = {
            "證據不足": "白話：看不出這個評分比「隨便買一籃子」好，但資料也不足以證明它比較差。結果是「無法判斷」，不是「確定沒用」。目前不要把高分當成買進的理由。",
            "較差": "白話：高分股票的表現明顯不如全部股票的平均，區間整個在 0 以下。",
            "有證據支持": "白話：高分股票的表現優於全部股票的平均，而且多頭與弱勢期都是如此；但股票池仍有存活者偏差，請謹慎解讀。",
        }.get(verdict, "")
        diff = series["diff"]
        if plain:
            st.markdown(
                f"{plain}\n\n"
                f"實際數字：高分前段每期比全部平均 **{_pct(diff.get('mean'))}**，可信範圍（95% 區間）是 "
                f"{_pct(diff.get('ci_low'))} ～ {_pct(diff.get('ci_high'))}。"
                "區間如果跨過 0，就代表單看這些數字，分不出是真的差異還是運氣。"
            )
        spec, sample = series["spec"], series["sample"]
        st.caption(
            f"驗證日期 {series['generated']}｜訊號日 {sample['signal_dates']} 個（{sample['first_date']} ～ {sample['last_date']}）｜"
            f"候選 {sample['candidates_requested']} 檔、取得價格 {sample['candidates_used']} 檔｜"
            f"每個訊號日取當時成交值前 {spec['universe_top']} 名、再取分數前 {spec['top_n']} 名、持有 {spec['horizon']} 個交易日、"
            f"隔天開盤進場、來回成本約 {_pct(spec['round_trip_cost'])}"
        )
        frame = pd.DataFrame({"date": series["dates"], "regime": series["regime"],
                              **{k: series["returns"][k] for k in ("S0 技術面", "全樣本平均")}})
        frame = frame.dropna(subset=["S0 技術面", "全樣本平均"]).reset_index(drop=True)
        if frame.empty:
            st.warning("驗證資料裡沒有可用的逐期報酬。")
        else:
            fig = go.Figure()
            for name, color in (("S0 技術面", "#ff5a4f"), ("全樣本平均", "#a0a8b8")):
                fig.add_trace(go.Scatter(x=frame["date"], y=(1 + frame[name]).cumprod(), mode="lines", name=name,
                                         line=dict(color=color, width=2)))
            weak = frame["regime"].eq("弱勢")
            for i in frame.index[weak]:
                x1 = frame["date"][i + 1] if i + 1 < len(frame) else frame["date"][i]
                fig.add_vrect(x0=frame["date"][i], x1=x1, fillcolor="#5b9bff", opacity=0.22, line_width=0)
            fig.update_layout(title="累積淨值（起點 = 1；藍色底 = 加權指數低於 200 日均線的弱勢期）", height=380,
                              margin=dict(l=10, r=10, t=50, b=10), yaxis_title="累積淨值")
            st.plotly_chart(fig)

        rows = [{"策略": n, "期數": sm.get("periods"), "每期平均淨報酬": _pct(sm.get("mean")), "中位數": _pct(sm.get("median")),
                 "勝率": _pct(sm.get("win_rate"), 0), "累積": _pct(sm.get("cumulative")), "最大回撤": _pct(sm.get("max_drawdown"))}
                for n, sm in series["summaries"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)

        st.markdown("**技術面分數前段 − 全樣本平均（逐期相減）**")
        st.markdown(f"- 整體：{_ci(series['diff'])}")
        for regime, box in series["by_regime"].items():
            st.markdown(f"- {regime}：{_ci(box)}")
        for year, box in series["by_year"].items():
            st.markdown(f"- {year} 年：{_ci(box)}")
        st.caption("區間包含 0 代表「無法判斷」，不代表「確定無效」；區間全在 0 之下才是「明顯較差」。")

        if series.get("sensitivity"):
            sens_rows = [{"母體（前 N 名）": k, "整體": _ci(v["diff"]), "多頭": _ci(v["bull"]), "弱勢": _ci(v["weak"])}
                         for k, v in series["sensitivity"].items()]
            with st.expander("改變母體大小，結論會變嗎？"):
                st.dataframe(pd.DataFrame(sens_rows), hide_index=True)
        with st.expander("限制（請一併閱讀）"):
            for line in series.get("limitations", []):
                st.markdown(f"- {line}")
        report = core.load_validation_report()
        if report:
            with st.expander("完整驗證報告（5 年）"):
                st.markdown(report)
        report_2y = core.load_validation_report(core.VALIDATION_REPORT_2Y_FILE)
        if report_2y:
            with st.expander("較短的 2 年驗證報告（結論為「較差」，保留供對照）"):
                st.markdown(report_2y)
    st.caption("這一頁是靜態結果，不會自己更新；新的驗證跑完後要把結果檔放進專案才會更新。")

# ---------- 推播狀態 ----------
with tab_push:
    st.markdown("**推播管道（Token 只從環境變數或 secrets 讀取，不會寫入檔案）**")
    st.write(
        f"- LINE（Channel access token + User ID）：{'✅ 已設定' if cfg['line_token'] and cfg['line_user'] else '❌ 未設定'}\n"
        f"- Telegram Token：{'✅ 已設定' if cfg['tg_token'] else '➖ 未設定（選用）'}\n"
        f"- Telegram Chat ID：{'✅ 已設定' if cfg['tg_chat'] else '➖ 未設定（選用）'}\n"
        f"- Discord Webhook：{'✅ 已設定' if cfg['discord'] else '➖ 未設定（選用）'}"
    )
    if st.button("📨 測試推播"):
        st.write("、".join(core.push_message("✅ 股票推播測試成功", cfg)))

    st.divider()
    cloud_last, cloud_error = cloud_runtime()
    last = cloud_last.get("last_run") if cloud_last else None
    last = last or core.load_state().get("last_run") or {}
    if cloud_error:
        st.warning(f"無法讀取雲端的自動推播紀錄：{cloud_error}")
    if last:
        status = last.get("status", "")
        st.markdown(f"**最近一次自動推播**：{last.get('time', '')}")
        st.write(last.get("summary", ""))
        if status and status != "ok":
            st.error("這次執行沒有完整成功：" + core.RUN_STATUS_LABELS.get(status, status))
    elif not cloud_error:
        st.info("尚未有自動推播紀錄。目前沒有啟用雲端自動推播，需要時請看下方「排程怎麼跑？」。")

    with st.expander("排程怎麼跑？"):
        st.markdown(
            """
**目前沒有啟用自動推播**，這個網頁本身也不會在背景定時執行。可以怎麼用：

- **看結果**：直接在「潛力股掃描」頁按「立即掃描」。收盤後（平日 13:40 之後）掃描「成交值排行」，還會自動記錄到「前向追蹤」。
- **想收推播**：在自己的電腦或伺服器執行 `python notify_job.py --loop`，金鑰從環境變數或 secrets 讀取，不會寫進檔案。
- **雲端自動推播**：程式已備妥（`cloud_job.py`＋GitHub Actions 流程），但需要先決定推播管道並設定金鑰，之後才會啟用。
- 推播時間建議在台灣時間 16:30 之後，因為三大法人日報通常下午三點多才公布，太早跑法人資料會是前一天的。
"""
        )


# ------------------------------------------------------------
# 雲端保存狀態（放最後，才會包含本次操作的結果）
# ------------------------------------------------------------
_sync = core.sync_status()
with sync_slot.container():
    if _sync["state"] == "error":
        st.warning("☁️ " + _sync["message"])
    else:
        st.caption("☁️ " + _sync["message"])
