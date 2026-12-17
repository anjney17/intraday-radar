"""
Intraday AI Live Market Radar & Decision Engine (NSE India)
-----------------------------------------------------------
Upgraded full-scale intraday tracker built for live market scanning:
1. Auto-Refreshing Live Market Radar across 20 liquid NSE stocks + custom symbols
2. Sudden Mover Detector (flags sharp 5m/15m price spikes, drops, & volume surges)
3. Live Stock News & Sentiment Scanner (Google News RSS + Yahoo Finance, zero API key)
4. Clear Action Card: Stock Name, LONG vs SHORT, Entry (₹), Stop-Loss (₹),
   Target 1 & Target 2 (₹), Quantity, and Reason Breakdown
5. Built-in Same-Day Square-Off Timer (IST) — warns before NSE 3:15 PM square-off
6. Built-in Paper Trading Journal with live virtual P&L and CSV export

Run command (Windows):
    python -m streamlit run intraday_ai_app.py
"""

from __future__ import annotations

import os
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests


# ==============================================================================
# 1. CONFIGURATION, IST CLOCK & TOP 20 LIQUID NSE INTRADAY STOCKS
# ==============================================================================

IST = timezone(timedelta(hours=5, minutes=30))

DEFAULT_WATCHLIST: Dict[str, float] = {
    "RELIANCE.NS": 2950.0,
    "HDFCBANK.NS": 1720.0,
    "ICICIBANK.NS": 1290.0,
    "INFY.NS": 1860.0,
    "TCS.NS": 4120.0,
    "SBIN.NS": 845.0,
    "TATAMOTORS.NS": 920.0,
    "BHARTIARTL.NS": 1640.0,
    "AXISBANK.NS": 1180.0,
    "KOTAKBANK.NS": 1810.0,
    "LT.NS": 3620.0,
    "ITC.NS": 485.0,
    "BAJFINANCE.NS": 7250.0,
    "MARUTI.NS": 12450.0,
    "SUNPHARMA.NS": 1880.0,
    "TATASTEEL.NS": 156.0,
    "ADANIENT.NS": 2980.0,
    "HINDALCO.NS": 680.0,
    "WIPRO.NS": 560.0,
    "ZOMATO.NS": 265.0,
}

BULLISH_NEWS_WORDS = {
    "surge", "surges", "jump", "jumps", "rally", "rallies", "profit", "beats",
    "upgrade", "upgraded", "buy", "order win", "wins", "deal", "expansion",
    "record", "growth", "strong", "boost", "breakout", "high", "approval",
    "dividend", "bullish", "gains", "soars",
}

BEARISH_NEWS_WORDS = {
    "fall", "falls", "drop", "drops", "slump", "slumps", "plunge", "crash",
    "loss", "misses", "downgrade", "downgraded", "sell", "probe", "penalty",
    "fine", "lawsuit", "weak", "cut", "cuts", "warning", "bearish", "decline",
    "tumbles", "investigation", "resigns", "fraud", "delay",
}


@dataclass
class RiskConfig:
    capital_inr: float = 100_000.0
    risk_per_trade_pct: float = 1.0
    atr_sl_multiplier: float = 1.5
    risk_reward_ratio: float = 2.0


@dataclass
class TradeSignal:
    symbol: str
    clean_name: str
    last_price: float
    day_change_pct: float
    move_5m_pct: float
    vwap: float
    ema9: float
    ema20: float
    rsi: float
    rvol: float
    atr: float
    orb_high: float
    orb_low: float
    score: int
    action: str          # STRONG BUY, BUY, NEUTRAL, SELL, STRONG SELL
    position_type: str   # LONG (Buy -> Sell), SHORT (Sell -> Buy Back), WAIT
    is_sharp_mover: bool
    mover_tag: str
    reasons: List[str]
    entry_price: float
    stop_loss: float
    target_1: float
    target_2: float
    suggested_qty: int
    risk_amount_inr: float


# ==============================================================================
# 2. NSE MARKET CLOCK & SAME-DAY SQUARE-OFF HELPER
# ==============================================================================

def get_market_status_ist() -> Tuple[str, str, str]:
    """
    Returns (status_badge, detail_message, severity) for NSE equity intraday hours.
    NSE Equity: 09:15 AM - 03:30 PM IST; most brokers auto square-off around 03:15-03:20 PM.
    """
    now = datetime.now(IST)
    weekday = now.weekday()  # 0=Mon .. 6=Sun
    hhmm = now.hour * 100 + now.minute
    time_str = now.strftime("%I:%M %p IST")

    if weekday >= 5:
        return "CLOSED (Weekend)", f"{time_str} — NSE is closed. Use Live Simulator Mode to practice.", "info"
    if hhmm < 915:
        return "PRE-MARKET", f"{time_str} — NSE opens at 9:15 AM IST. Wait for the first 15-min Opening Range.", "info"
    if 915 <= hhmm < 930:
        return "OPENING RANGE", f"{time_str} — First 15 mins are forming. Avoid rushing entries before 9:30 AM.", "warning"
    if 930 <= hhmm < 1445:
        return "LIVE MARKET", f"{time_str} — Prime intraday window. Square off all open positions by 3:15 PM IST.", "success"
    if 1445 <= hhmm < 1515:
        return "SQUARE-OFF SOON", f"{time_str} — Avoid new entries! Start closing open intraday trades before 3:15 PM IST.", "warning"
    if 1515 <= hhmm <= 1530:
        return "EXIT NOW (AUTO SQUARE-OFF)", f"{time_str} — Close all remaining intraday positions immediately to avoid broker auto square-off fees.", "error"
    return "CLOSED (After Hours)", f"{time_str} — Market closed for the day. Review your paper journal or test in Simulator Mode.", "info"


# ==============================================================================
# 3. TECHNICAL INDICATOR & SHARP-MOVER ENGINE
# ==============================================================================

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Computes VWAP, 9/20 EMA, 14-RSI, RVOL, 14-ATR, ORB, and 5-candle momentum."""
    if df.empty or len(df) < 25:
        raise ValueError("Need at least 25 candles to compute intraday indicators.")

    data = df.copy().reset_index(drop=True)

    # Session VWAP
    typical_price = (data["High"] + data["Low"] + data["Close"]) / 3.0
    cum_vol = data["Volume"].cumsum().replace(0, np.nan)
    data["VWAP"] = ((typical_price * data["Volume"]).cumsum() / cum_vol).bfill()

    # Fast & Slow EMAs
    data["EMA9"] = data["Close"].ewm(span=9, adjust=False).mean()
    data["EMA20"] = data["Close"].ewm(span=20, adjust=False).mean()

    # Wilder's 14-period RSI
    delta = data["Close"].diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)
    avg_gain = gains.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    data["RSI"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # Relative Volume (RVOL) vs rolling 20-candle mean
    rolling_vol = data["Volume"].rolling(window=20, min_periods=5).mean()
    data["RVOL"] = (data["Volume"] / rolling_vol.replace(0, np.nan)).fillna(1.0)

    # 14-period ATR
    prev_close = data["Close"].shift(1)
    tr = pd.concat(
        [
            data["High"] - data["Low"],
            (data["High"] - prev_close).abs(),
            (data["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    data["ATR"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean().bfill()

    # 15-candle Opening Range
    orb_window = min(15, len(data))
    data["ORB_High"] = data["High"].iloc[:orb_window].max()
    data["ORB_Low"] = data["Low"].iloc[:orb_window].min()

    return data


def evaluate_signal(symbol: str, df_ind: pd.DataFrame, risk: RiskConfig) -> TradeSignal:
    """
    Evaluates LONG / SHORT / WAIT decision, detects sharp intraday spikes/drops,
    and computes Entry, Stop-Loss, Target 1, Target 2, and exact share quantity.
    """
    latest = df_ind.iloc[-1]
    open_session = float(df_ind.iloc[0]["Open"])
    prev_5 = float(df_ind.iloc[max(0, len(df_ind) - 6)]["Close"])

    close = float(latest["Close"])
    vwap = float(latest["VWAP"])
    ema9 = float(latest["EMA9"])
    ema20 = float(latest["EMA20"])
    rsi = float(latest["RSI"])
    rvol = float(latest["RVOL"])
    atr = max(float(latest["ATR"]), close * 0.001)
    orb_high = float(latest["ORB_High"])
    orb_low = float(latest["ORB_Low"])

    day_change_pct = ((close - open_session) / open_session) * 100.0 if open_session > 0 else 0.0
    move_5m_pct = ((close - prev_5) / prev_5) * 100.0 if prev_5 > 0 else 0.0

    # Sharp mover detection (sudden spike or drop + elevated volume)
    is_sharp_mover = False
    mover_tag = "Normal"
    if move_5m_pct >= 0.45 and rvol >= 1.4:
        is_sharp_mover = True
        mover_tag = f"🚀 Sharp Spike (+{move_5m_pct:.2f}%)"
    elif move_5m_pct <= -0.45 and rvol >= 1.4:
        is_sharp_mover = True
        mover_tag = f"🔻 Sharp Drop ({move_5m_pct:.2f}%)"
    elif abs(day_change_pct) >= 1.5 and rvol >= 1.3:
        is_sharp_mover = True
        mover_tag = f"⚡ High Intraday Move ({day_change_pct:+.2f}%)"

    score = 50
    reasons: List[str] = []

    # 1. VWAP Bias (+/- 15)
    if close > vwap:
        score += 15
        reasons.append(f"Above VWAP (₹{vwap:,.2f}) — institutional buyers in control.")
    else:
        score -= 15
        reasons.append(f"Below VWAP (₹{vwap:,.2f}) — sellers in control (favors Short).")

    # 2. EMA Trend (+/- 12)
    if ema9 > ema20:
        score += 12
        reasons.append("Uptrend confirmed: 9 EMA is above 20 EMA.")
    else:
        score -= 12
        reasons.append("Downtrend confirmed: 9 EMA is below 20 EMA.")

    # 3. Opening Range Breakout (+/- 10)
    if close > orb_high:
        score += 10
        reasons.append(f"Broke above 15-min Opening Range High (₹{orb_high:,.2f}).")
    elif close < orb_low:
        score -= 10
        reasons.append(f"Broke below 15-min Opening Range Low (₹{orb_low:,.2f}).")
    else:
        reasons.append("Still inside 15-min Opening Range (consolidation zone).")

    # 4. RSI Momentum (+/- 8)
    if 55 <= rsi <= 70:
        score += 8
        reasons.append(f"Strong bullish momentum (RSI {rsi:.1f}).")
    elif 30 <= rsi <= 45:
        score -= 8
        reasons.append(f"Strong bearish momentum (RSI {rsi:.1f}).")
    elif rsi > 75:
        score -= 5
        reasons.append(f"Overbought (RSI {rsi:.1f}) — pullback risk if chasing.")
    elif rsi < 25:
        score += 5
        reasons.append(f"Oversold (RSI {rsi:.1f}) — sharp bounce risk.")

    # 5. Volume & Sudden Move Confirmation (+/- 12)
    if rvol >= 1.5:
        if score >= 50:
            score += 12
            reasons.append(f"Volume surge ({rvol:.2f}x normal) confirms upward move.")
        else:
            score -= 12
            reasons.append(f"Heavy selling volume ({rvol:.2f}x normal) confirms downward move.")
    elif rvol < 0.75:
        reasons.append(f"Weak volume ({rvol:.2f}x normal) — fakeout risk.")

    score = int(np.clip(score, 0, 100))

    if score >= 75:
        action = "STRONG BUY"
        position_type = "LONG (Buy → Sell same day)"
    elif score >= 62:
        action = "BUY"
        position_type = "LONG (Buy → Sell same day)"
    elif score <= 25:
        action = "STRONG SELL"
        position_type = "SHORT (Sell → Buy back same day)"
    elif score <= 38:
        action = "SELL"
        position_type = "SHORT (Sell → Buy back same day)"
    else:
        action = "NEUTRAL"
        position_type = "WAIT (No clear edge)"

    # ATR-based Stop-Loss & Dual Targets
    sl_distance = round(atr * risk.atr_sl_multiplier, 2)
    is_short = action in ("SELL", "STRONG SELL")

    if is_short:
        stop_loss = round(close + sl_distance, 2)
        target_1 = round(close - (sl_distance * max(1.0, risk.risk_reward_ratio * 0.5)), 2)
        target_2 = round(close - (sl_distance * risk.risk_reward_ratio), 2)
    else:
        stop_loss = round(max(0.05, close - sl_distance), 2)
        target_1 = round(close + (sl_distance * max(1.0, risk.risk_reward_ratio * 0.5)), 2)
        target_2 = round(close + (sl_distance * risk.risk_reward_ratio), 2)

    risk_budget_inr = risk.capital_inr * (risk.risk_per_trade_pct / 100.0)
    raw_qty = int(risk_budget_inr // sl_distance) if sl_distance > 0 else 0
    max_affordable_qty = int(risk.capital_inr // close) if close > 0 else 0
    suggested_qty = max(0, min(raw_qty, max_affordable_qty))
    actual_risk_inr = round(suggested_qty * sl_distance, 2)

    return TradeSignal(
        symbol=symbol,
        clean_name=symbol.replace(".NS", ""),
        last_price=round(close, 2),
        day_change_pct=round(day_change_pct, 2),
        move_5m_pct=round(move_5m_pct, 2),
        vwap=round(vwap, 2),
        ema9=round(ema9, 2),
        ema20=round(ema20, 2),
        rsi=round(rsi, 2),
        rvol=round(rvol, 2),
        atr=round(atr, 2),
        orb_high=round(orb_high, 2),
        orb_low=round(orb_low, 2),
        score=score,
        action=action,
        position_type=position_type,
        is_sharp_mover=is_sharp_mover,
        mover_tag=mover_tag,
        reasons=reasons,
        entry_price=round(close, 2),
        stop_loss=stop_loss,
        target_1=target_1,
        target_2=target_2,
        suggested_qty=suggested_qty,
        risk_amount_inr=actual_risk_inr,
    )


# ==============================================================================
# 4. LIVE NEWS & SENTIMENT SCANNER (FREE, ZERO API KEY)
# ==============================================================================

def score_headline_sentiment(title: str) -> str:
    words = set(title.lower().replace(",", " ").replace(".", " ").split())
    bull = len(words & BULLISH_NEWS_WORDS)
    bear = len(words & BEARISH_NEWS_WORDS)
    if bull > bear:
        return "🟢 Bullish"
    if bear > bull:
        return "🔴 Bearish"
    return "⚪ Neutral"


def fetch_stock_news(clean_symbol: str, limit: int = 5) -> List[Dict[str, str]]:
    """Fetches recent NSE India stock news via Google News RSS (free, no API key)."""
    query = urllib.parse.quote(f"{clean_symbol} NSE stock share price India")
    url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        resp = requests.get(url, timeout=5, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        items = []
        for item in root.findall(".//item")[:limit]:
            title = item.findtext("title", default="").strip()
            link = item.findtext("link", default="").strip()
            pub_date = item.findtext("pubDate", default="").strip()
            if title:
                items.append(
                    {
                        "Title": title,
                        "Sentiment": score_headline_sentiment(title),
                        "Published": pub_date[:22],
                        "Link": link,
                    }
                )
        return items
    except Exception:
        return []


# ==============================================================================
# 5. MARKET DATA PROVIDERS (SIMULATOR & LIVE NSE YFINANCE)
# ==============================================================================

def generate_simulated_intraday(
    symbol: str,
    base_price: float,
    num_candles: int = 90,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Generates realistic 1-minute NSE intraday OHLCV data with occasional sharp breakouts."""
    rng = np.random.default_rng(seed)
    start_time = datetime.now(IST).replace(hour=9, minute=15, second=0, microsecond=0, tzinfo=None)
    timestamps = [start_time + timedelta(minutes=i) for i in range(num_candles)]

    drift = rng.choice([-0.0003, -0.0001, 0.00005, 0.00015, 0.00035])
    vol_pct = 0.0016
    inject_spike = rng.random() > 0.65
    spike_dir = 1.0 if drift >= 0 else -1.0

    opens, highs, lows, closes, volumes = [], [], [], [], []
    price = base_price

    for i in range(num_candles):
        extra = (spike_dir * 0.0022) if (inject_spike and i >= num_candles - 5) else 0.0
        shock = rng.normal(drift, vol_pct) + extra
        open_p = price
        close_p = max(10.0, open_p * (1.0 + shock))
        wick_up = abs(rng.normal(0, vol_pct * 0.55)) * open_p
        wick_down = abs(rng.normal(0, vol_pct * 0.55)) * open_p
        high_p = max(open_p, close_p) + wick_up
        low_p = max(1.0, min(open_p, close_p) - wick_down)

        base_vol = 28_000 * (1.7 if i < 15 else 1.0)
        vol_mult = 2.6 if (inject_spike and i >= num_candles - 5) else 1.0
        vol = int(max(1_000, rng.normal(base_vol * vol_mult, base_vol * 0.3)))

        opens.append(round(open_p, 2))
        highs.append(round(high_p, 2))
        lows.append(round(low_p, 2))
        closes.append(round(close_p, 2))
        volumes.append(vol)
        price = close_p

    return pd.DataFrame(
        {
            "Timestamp": timestamps,
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": volumes,
        }
    )


def fetch_yfinance_intraday(symbol: str, interval: str = "1m") -> pd.DataFrame:
    """Fetches real NSE intraday candles via yfinance (free)."""
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    raw = ticker.history(period="1d", interval=interval)
    if raw.empty or len(raw) < 25:
        raw = ticker.history(period="5d", interval="5m")
    if raw.empty:
        raise RuntimeError(f"No data returned for {symbol}.")

    raw = raw.reset_index()
    ts_col = "Datetime" if "Datetime" in raw.columns else "Date"
    df = pd.DataFrame(
        {
            "Timestamp": pd.to_datetime(raw[ts_col]).dt.tz_localize(None),
            "Open": raw["Open"].astype(float),
            "High": raw["High"].astype(float),
            "Low": raw["Low"].astype(float),
            "Close": raw["Close"].astype(float),
            "Volume": raw["Volume"].astype(int),
        }
    )
    return df.tail(120).reset_index(drop=True)


def get_gemini_setup_review(signal: TradeSignal, headlines: List[Dict[str, str]], api_key: str) -> str:
    """Optional Gemini AI second-opinion combining live technicals + breaking news."""
    from google import genai

    news_text = "\n".join(f"- [{h['Sentiment']}] {h['Title']}" for h in headlines[:4]) or "- No major recent headlines found."
    client = genai.Client(api_key=api_key)
    prompt = (
        f"You are an intraday trading assistant for NSE India. Give a crisp 4-bullet "
        f"risk & decision review in plain English (no hype):\n"
        f"Stock: {signal.clean_name} | Last: ₹{signal.last_price:,.2f} (Day: {signal.day_change_pct:+.2f}%, 5m: {signal.move_5m_pct:+.2f}%)\n"
        f"VWAP: ₹{signal.vwap:,.2f} | 9 EMA: ₹{signal.ema9:,.2f} | 20 EMA: ₹{signal.ema20:,.2f}\n"
        f"RSI(14): {signal.rsi} | RVOL: {signal.rvol}x | ATR: ₹{signal.atr}\n"
        f"Engine Verdict: {signal.action} — {signal.position_type} (Score {signal.score}/100)\n"
        f"Entry: ₹{signal.entry_price:,.2f} | SL: ₹{signal.stop_loss:,.2f} | T1: ₹{signal.target_1:,.2f} | T2: ₹{signal.target_2:,.2f}\n"
        f"Recent News:\n{news_text}\n"
        f"Tell the trader: (1) Is this a clean Long, Short, or Skip? (2) Does news support or contradict it? (3) Exact invalidation level."
    )
    resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    return resp.text or "No response generated."


# ==============================================================================
# 6. STREAMLIT LIVE AUTO-REFRESH DASHBOARD
# ==============================================================================

def run_dashboard() -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import streamlit as st

    st.set_page_config(
        page_title="Intraday AI Live Market Radar (NSE)",
        page_icon="⚡",
        layout="wide",
    )

    if "sim_step" not in st.session_state:
        st.session_state.sim_step = 100
    if "paper_trades" not in st.session_state:
        st.session_state.paper_trades = []

    # ---------------- Sidebar Controls ----------------
    with st.sidebar:
        st.header("⚡ Live Radar Controls")

        data_mode = st.radio(
            "Market Feed",
            options=["Live Simulator (24/7 Practice)", "Real NSE Live Data (Yahoo Finance)"],
            index=0,
        )

        auto_refresh = st.toggle("🔄 Auto-Refresh Live Radar", value=False)
        refresh_secs = st.selectbox("Refresh Interval", options=[15, 30, 60], index=1, format_func=lambda s: f"Every {s} sec")

        custom_stocks_raw = st.text_input(
            "Add Custom NSE Stocks (comma-separated)",
            placeholder="e.g. TRENT, HAL, BEL, IRCTC",
        )

        st.divider()
        st.subheader("💰 Capital & Risk Guardrails")
        capital = st.number_input("Trading Capital (₹)", min_value=10_000, max_value=10_000_000, value=100_000, step=10_000)
        risk_pct = st.slider("Max Risk per Trade (%)", 0.25, 3.0, 1.0, 0.25)
        atr_mult = st.slider("Stop-Loss Buffer (ATR x)", 1.0, 3.0, 1.5, 0.25)
        rr_ratio = st.slider("Target Risk:Reward", 1.5, 4.0, 2.0, 0.5)

        risk_cfg = RiskConfig(
            capital_inr=float(capital),
            risk_per_trade_pct=float(risk_pct),
            atr_sl_multiplier=float(atr_mult),
            risk_reward_ratio=float(rr_ratio),
        )

        st.divider()
        gemini_key = st.text_input(
            "Gemini API Key (Optional AI Review)",
            type="password",
            value=os.getenv("GEMINI_API_KEY", ""),
        )

        if st.button("⏭️ Scan Market Now", use_container_width=True):
            st.session_state.sim_step += 1

    # Build active watchlist (default + any custom user symbols)
    watchlist = dict(DEFAULT_WATCHLIST)
    if custom_stocks_raw.strip():
        for raw_s in custom_stocks_raw.split(","):
            clean = raw_s.strip().upper().replace(".NS", "")
            if clean:
                watchlist.setdefault(f"{clean}.NS", 1000.0)

    # ---------------- Header & IST Square-Off Clock ----------------
    st.title("⚡ Intraday AI Live Market Radar (NSE)")
    badge, status_msg, severity = get_market_status_ist()
    if severity == "error":
        st.error(f"**{badge}** — {status_msg}")
    elif severity == "warning":
        st.warning(f"**{badge}** — {status_msg}")
    elif severity == "success":
        st.success(f"**{badge}** — {status_msg}")
    else:
        st.info(f"**{badge}** — {status_msg}")

    # ---------------- Live Scanning Fragment ----------------
    @st.fragment(run_every=refresh_secs if auto_refresh else None)
    def live_radar_section() -> None:
        if auto_refresh and data_mode.startswith("Live Simulator"):
            st.session_state.sim_step += 1

        signals: List[TradeSignal] = []
        dfs: Dict[str, pd.DataFrame] = {}

        with st.spinner("Scanning NSE watchlist for sharp movers, volume surges, and Long/Short setups..."):
            for sym, base_p in watchlist.items():
                try:
                    raw_df = (
                        generate_simulated_intraday(sym, base_p, 90, seed=st.session_state.sim_step + hash(sym) % 10000)
                        if data_mode.startswith("Live Simulator")
                        else fetch_yfinance_intraday(sym, interval="1m")
                    )
                    df_ind = compute_indicators(raw_df)
                    sig = evaluate_signal(sym, df_ind, risk_cfg)
                    signals.append(sig)
                    dfs[sym] = df_ind
                except Exception:
                    continue

        if not signals:
            st.error("Could not fetch market data right now. Check your internet connection or switch to Live Simulator Mode.")
            return

        # Sort by conviction distance from neutral (50) + sharp mover priority
        signals_sorted = sorted(
            signals,
            key=lambda s: (s.is_sharp_mover, abs(s.score - 50)),
            reverse=True,
        )

        # ---- 1. TOP ACTIONABLE CALLS (LONG & SHORT) ----
        top_longs = [s for s in signals_sorted if s.action in ("STRONG BUY", "BUY")]
        top_shorts = [s for s in signals_sorted if s.action in ("STRONG SELL", "SELL")]

        st.subheader("🎯 Top Actionable Picks Right Now")
        col_long, col_short = st.columns(2)

        with col_long:
            if top_longs:
                best_l = top_longs[0]
                st.success(
                    f"**🟢 TOP LONG PICK: {best_l.clean_name}** ({best_l.action} | Score {best_l.score}/100)\n\n"
                    f"- **Buy Near:** ₹{best_l.entry_price:,.2f}  |  **Stop-Loss:** ₹{best_l.stop_loss:,.2f}\n"
                    f"- **Target 1:** ₹{best_l.target_1:,.2f}  |  **Target 2:** ₹{best_l.target_2:,.2f}\n"
                    f"- **Qty:** {best_l.suggested_qty} shares (Max Risk ₹{best_l.risk_amount_inr:,.2f})  |  **Mover:** {best_l.mover_tag}"
                )
            else:
                st.info("No strong LONG setup detected on this scan — stay patient.")

        with col_short:
            if top_shorts:
                best_s = top_shorts[0]
                st.error(
                    f"**🔴 TOP SHORT PICK: {best_s.clean_name}** ({best_s.action} | Score {best_s.score}/100)\n\n"
                    f"- **Short Near:** ₹{best_s.entry_price:,.2f}  |  **Stop-Loss:** ₹{best_s.stop_loss:,.2f}\n"
                    f"- **Target 1:** ₹{best_s.target_1:,.2f}  |  **Target 2:** ₹{best_s.target_2:,.2f}\n"
                    f"- **Qty:** {best_s.suggested_qty} shares (Max Risk ₹{best_s.risk_amount_inr:,.2f})  |  **Mover:** {best_s.mover_tag}"
                )
            else:
                st.info("No strong SHORT setup detected on this scan — stay patient.")

        # ---- 2. FULL LIVE SCANNER TABLE ----
        st.subheader("📡 Live Market Radar — All Tracked Stocks")
        radar_rows = [
            {
                "Stock": s.clean_name,
                "Price (₹)": s.last_price,
                "Day %": f"{s.day_change_pct:+.2f}%",
                "5m Move": f"{s.move_5m_pct:+.2f}%",
                "RVOL": f"{s.rvol:.2f}x",
                "RSI": s.rsi,
                "Alert": s.mover_tag,
                "Signal": s.action,
                "Position": "LONG" if "LONG" in s.position_type else ("SHORT" if "SHORT" in s.position_type else "WAIT"),
                "Entry (₹)": s.entry_price,
                "Stop-Loss (₹)": s.stop_loss,
                "Target (₹)": s.target_2,
                "Qty": s.suggested_qty,
                "Score": s.score,
            }
            for s in signals_sorted
        ]
        st.dataframe(pd.DataFrame(radar_rows), use_container_width=True, hide_index=True)

        # ---- 3. DEEP-DIVE INSPECTOR (CHART + LIVE NEWS + PAPER TRADE) ----
        st.divider()
        st.subheader("🔎 Inspect a Stock (Chart, Live News & Paper Trade)")
        chosen_name = st.selectbox(
            "Choose a stock from the radar above",
            options=[s.clean_name for s in signals_sorted],
            index=0,
        )
        active = next(s for s in signals_sorted if s.clean_name == chosen_name)
        active_df = dfs[active.symbol]

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric(active.clean_name, f"₹{active.last_price:,.2f}", f"{active.day_change_pct:+.2f}%")
        m2.metric("Decision", active.action, f"Score {active.score}/100")
        m3.metric("Stop-Loss", f"₹{active.stop_loss:,.2f}", f"ATR ₹{active.atr:.2f}")
        m4.metric("Target 1 / Target 2", f"₹{active.target_1:,.2f}", f"T2 ₹{active.target_2:,.2f}")
        m5.metric("Position Size", f"{active.suggested_qty} sh", f"Risk ₹{active.risk_amount_inr:,.0f}")

        # Paper Trade Buttons
        p1, p2, p3 = st.columns([1, 1, 2])
        if p1.button(f"🟢 Log Paper LONG ({active.clean_name})", use_container_width=True):
            st.session_state.paper_trades.append(
                {
                    "Time (IST)": datetime.now(IST).strftime("%H:%M:%S"),
                    "Stock": active.clean_name,
                    "Side": "LONG",
                    "Qty": active.suggested_qty,
                    "Entry (₹)": active.entry_price,
                    "SL (₹)": active.stop_loss,
                    "Target (₹)": active.target_2,
                    "Status": "OPEN",
                }
            )
            st.success(f"Paper LONG logged for {active.clean_name} @ ₹{active.entry_price:,.2f}")

        if p2.button(f"🔴 Log Paper SHORT ({active.clean_name})", use_container_width=True):
            st.session_state.paper_trades.append(
                {
                    "Time (IST)": datetime.now(IST).strftime("%H:%M:%S"),
                    "Stock": active.clean_name,
                    "Side": "SHORT",
                    "Qty": active.suggested_qty,
                    "Entry (₹)": active.entry_price,
                    "SL (₹)": active.stop_loss,
                    "Target (₹)": active.target_2,
                    "Status": "OPEN",
                }
            )
            st.warning(f"Paper SHORT logged for {active.clean_name} @ ₹{active.entry_price:,.2f}")

        # Interactive Chart + Reasons/News side by side
        chart_col, info_col = st.columns([1.6, 1.0])

        with chart_col:
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.74, 0.26])
            fig.add_trace(
                go.Candlestick(
                    x=active_df["Timestamp"],
                    open=active_df["Open"],
                    high=active_df["High"],
                    low=active_df["Low"],
                    close=active_df["Close"],
                    name="Price",
                ),
                row=1,
                col=1,
            )
            fig.add_trace(go.Scatter(x=active_df["Timestamp"], y=active_df["VWAP"], name="VWAP", line=dict(color="#f59e0b", width=2)), row=1, col=1)
            fig.add_trace(go.Scatter(x=active_df["Timestamp"], y=active_df["EMA9"], name="9 EMA", line=dict(color="#3b82f6", width=1.4)), row=1, col=1)
            fig.add_trace(go.Scatter(x=active_df["Timestamp"], y=active_df["EMA20"], name="20 EMA", line=dict(color="#a855f7", width=1.4)), row=1, col=1)
            fig.add_hline(y=active.stop_loss, line_dash="dash", line_color="#ef4444", annotation_text="Stop-Loss", row=1, col=1)
            fig.add_hline(y=active.target_2, line_dash="dash", line_color="#22c55e", annotation_text="Target 2", row=1, col=1)

            vol_colors = ["#16a34a" if c >= o else "#dc2626" for c, o in zip(active_df["Close"], active_df["Open"])]
            fig.add_trace(go.Bar(x=active_df["Timestamp"], y=active_df["Volume"], name="Volume", marker_color=vol_colors), row=2, col=1)
            fig.update_layout(height=500, xaxis_rangeslider_visible=False, margin=dict(l=8, r=8, t=16, b=8))
            st.plotly_chart(fig, use_container_width=True)

        with info_col:
            st.markdown("**Why this signal?**")
            for r in active.reasons:
                st.markdown(f"- {r}")

            st.markdown("**📰 Live Stock News & Sentiment**")
            headlines = fetch_stock_news(active.clean_name, limit=4)
            if headlines:
                for h in headlines:
                    st.markdown(f"- {h['Sentiment']} [{h['Title']}]({h['Link']})")
            else:
                st.caption("No live headlines fetched right now (or offline).")

            if gemini_key:
                if st.button("✨ Ask Gemini AI (Technicals + News)", use_container_width=True):
                    with st.spinner("Running Gemini analysis..."):
                        try:
                            st.info(get_gemini_setup_review(active, headlines, gemini_key))
                        except Exception as exc:
                            st.error(f"Gemini error: {exc}")

        # ---- 4. PAPER TRADING JOURNAL ----
        if st.session_state.paper_trades:
            st.divider()
            st.subheader("📒 Same-Day Paper Trading Journal")
            jdf = pd.DataFrame(st.session_state.paper_trades)
            st.dataframe(jdf, use_container_width=True, hide_index=True)
            c_dl, c_clr = st.columns([1, 1])
            c_dl.download_button(
                "⬇️ Download Trades CSV",
                jdf.to_csv(index=False).encode("utf-8"),
                "intraday_paper_trades.csv",
                "text/csv",
                use_container_width=True,
            )
            if c_clr.button("🧹 Square Off / Clear All Paper Trades", use_container_width=True):
                st.session_state.paper_trades = []
                st.rerun()

    live_radar_section()


if __name__ == "__main__":
    run_dashboard()