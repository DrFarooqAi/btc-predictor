import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# ── Try importing TA-Lib, fall back to manual calculations ──────────────────
try:
    import talib
    TALIB_AVAILABLE = True
except ImportError:
    TALIB_AVAILABLE = False

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BTC Oracle — Bitcoin Real-Time Price Predictor",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif !important;
}

.stApp { background: #0A0E1A; }

/* Header */
.btc-header {
    background: linear-gradient(135deg, #0d1117 0%, #111827 50%, #0d1117 100%);
    border: 1px solid #1e293b;
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
}
.btc-header::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -20%;
    width: 300px;
    height: 300px;
    background: radial-gradient(circle, rgba(247,147,26,0.08) 0%, transparent 70%);
    pointer-events: none;
}
.btc-title {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #F7931A, #FFD700);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
}
.btc-subtitle {
    color: #64748b;
    font-size: 0.9rem;
    font-weight: 400;
    margin: 4px 0 0 0;
    font-family: 'JetBrains Mono', monospace !important;
}

/* Metric Cards */
.metric-card {
    background: #111827;
    border: 1px solid #1e293b;
    border-radius: 14px;
    padding: 20px 22px;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s;
}
.metric-card:hover { border-color: #374151; }
.metric-card::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 2px;
    border-radius: 0 0 14px 14px;
}
.metric-card.orange::after { background: #F7931A; }
.metric-card.green::after  { background: #10b981; }
.metric-card.red::after    { background: #ef4444; }
.metric-card.blue::after   { background: #3b82f6; }
.metric-card.purple::after { background: #8b5cf6; }

.metric-label {
    font-size: 0.72rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #4b5563;
    margin-bottom: 8px;
}
.metric-value {
    font-size: 1.65rem;
    font-weight: 700;
    color: #e8eaf0;
    font-family: 'JetBrains Mono', monospace;
    line-height: 1;
}
.metric-sub {
    font-size: 0.78rem;
    margin-top: 6px;
    font-family: 'JetBrains Mono', monospace;
}
.up   { color: #10b981; }
.down { color: #ef4444; }

/* Prediction Box */
.pred-box {
    background: linear-gradient(135deg, #111827, #0f172a);
    border: 1px solid #F7931A44;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
}
.pred-price {
    font-size: 2.8rem;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    color: #F7931A;
    line-height: 1;
}
.pred-label { color: #4b5563; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.1em; }

/* Signal Badge */
.signal-badge {
    display: inline-block;
    padding: 8px 24px;
    border-radius: 50px;
    font-weight: 700;
    font-size: 1rem;
    letter-spacing: 0.05em;
    margin: 12px 0;
}
.signal-up   { background: rgba(16,185,129,0.15); color: #10b981; border: 1px solid #10b98140; }
.signal-down { background: rgba(239, 68, 68,0.15); color: #ef4444; border: 1px solid #ef444440; }

/* RSI gauge colors */
.rsi-ob { color: #ef4444; }
.rsi-os { color: #10b981; }
.rsi-n  { color: #94a3b8; }

/* Section title */
.section-title {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #4b5563;
    border-left: 3px solid #F7931A;
    padding-left: 10px;
    margin: 28px 0 16px 0;
}

/* Sidebar */
.css-1d391kg, [data-testid="stSidebar"] {
    background: #0d1117 !important;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0A0E1A; }
::-webkit-scrollbar-thumb { background: #1e293b; border-radius: 3px; }

/* Forecast table */
.forecast-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 10px 16px;
    border-bottom: 1px solid #1e293b;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.88rem;
}
.forecast-row:last-child { border-bottom: none; }

.disclaimer {
    background: #111827;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 14px 18px;
    font-size: 0.78rem;
    color: #4b5563;
    margin-top: 24px;
}

stButton > button {
    background: #F7931A !important;
    color: #000 !important;
    border: none !important;
    font-weight: 700 !important;
    border-radius: 8px !important;
}

/* LIVE pulsing dot */
.live-dot {
    width: 8px;
    height: 8px;
    background: #ef4444;
    border-radius: 50%;
    display: inline-block;
    animation: livePulse 1.5s ease-in-out infinite;
    box-shadow: 0 0 6px #ef4444;
}
@keyframes livePulse {
    0%, 100% { opacity: 1; box-shadow: 0 0 6px #ef4444; }
    50% { opacity: 0.4; box-shadow: 0 0 2px #ef4444; }
}

/* Cyberpunk name glow */
@keyframes cyberGlow {
    0%, 100% { text-shadow: 0 0 8px #00f0ff, 0 0 20px #00f0ff44; }
    50% { text-shadow: 0 0 12px #00f0ff, 0 0 30px #00f0ff88, 0 0 50px #00f0ff22; }
}
@keyframes cyberGlow2 {
    0%, 100% { text-shadow: 0 0 8px #ff00ff, 0 0 20px #ff00ff44; }
    50% { text-shadow: 0 0 12px #ff00ff, 0 0 30px #ff00ff88, 0 0 50px #ff00ff22; }
}

/* Moving red LIVE strip at the very top */
.live-strip {
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 3px;
    z-index: 99999;
    overflow: hidden;
    background: #1a0000;
}
.live-strip::after {
    content: '';
    position: absolute;
    top: 0;
    left: -40%;
    width: 40%;
    height: 100%;
    background: linear-gradient(90deg, transparent, #ef4444, #ff6b6b, #ef4444, transparent);
    animation: liveSlide 2s linear infinite;
}
@keyframes liveSlide {
    0% { left: -40%; }
    100% { left: 100%; }
}
</style>
""", unsafe_allow_html=True)

# ── LIVE red strip at top of page ────────────────────────────────────────────
st.markdown('<div class="live-strip"></div>', unsafe_allow_html=True)

# ── Manual indicator functions (fallback if no TA-Lib) ──────────────────────
def calc_rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window=period).mean()
    loss = -delta.clip(upper=0).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def calc_macd(close, fast=12, slow=26, signal=9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    return macd, signal_line

def calc_bbands(close, period=20):
    sma = close.rolling(period).mean()
    std = close.rolling(period).std()
    return sma + 2*std, sma, sma - 2*std

def calc_atr(high, low, close, period=14):
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def calc_stoch(high, low, close, k=14, d=3):
    lowest  = low.rolling(k).min()
    highest = high.rolling(k).max()
    k_pct = 100 * (close - lowest) / (highest - lowest)
    d_pct = k_pct.rolling(d).mean()
    return k_pct, d_pct

# ── Data loader ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def load_data(period="3y"):
    df = yf.download("BTC-USD", period=period, interval="1d", auto_adjust=True)
    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    df = df[["Open","High","Low","Close","Volume"]].dropna()
    return df

def add_indicators(df):
    close = df["Close"]
    high  = df["High"]
    low   = df["Low"]

    if TALIB_AVAILABLE:
        cl = close.values
        hi = high.values
        lo = low.values
        df["SMA_20"]    = talib.SMA(cl, 20)
        df["SMA_50"]    = talib.SMA(cl, 50)
        df["EMA_20"]    = talib.EMA(cl, 20)
        df["RSI"]       = talib.RSI(cl, 14)
        df["MACD"], df["MACD_sig"], df["MACD_hist"] = talib.MACD(cl)
        df["BB_up"], df["BB_mid"], df["BB_lo"]      = talib.BBANDS(cl, 20)
        df["ATR"]       = talib.ATR(hi, lo, cl, 14)
        df["STOCH_K"], df["STOCH_D"] = talib.STOCH(hi, lo, cl)
    else:
        df["SMA_20"]  = close.rolling(20).mean()
        df["SMA_50"]  = close.rolling(50).mean()
        df["EMA_20"]  = close.ewm(span=20, adjust=False).mean()
        df["RSI"]     = calc_rsi(close)
        df["MACD"], df["MACD_sig"] = calc_macd(close)
        df["MACD_hist"] = df["MACD"] - df["MACD_sig"]
        df["BB_up"], df["BB_mid"], df["BB_lo"] = calc_bbands(close)
        df["ATR"]     = calc_atr(high, low, close)
        df["STOCH_K"], df["STOCH_D"] = calc_stoch(high, low, close)

    # Extra features
    df["Returns"]   = close.pct_change()
    df["Vol_20"]    = df["Returns"].rolling(20).std() * np.sqrt(252)
    df["Price_SMA50_ratio"] = close / df["SMA_50"]
    df["BB_width"]  = (df["BB_up"] - df["BB_lo"]) / df["BB_mid"]
    df["Volume_MA"] = df["Volume"].rolling(20).mean()
    df["Vol_ratio"] = df["Volume"] / df["Volume_MA"]

    return df

def train_model(df):
    features = [
        "SMA_20","SMA_50","EMA_20","RSI","MACD","MACD_hist",
        "BB_up","BB_lo","BB_width","ATR","STOCH_K","Vol_20",
        "Price_SMA50_ratio","Vol_ratio","Returns"
    ]
    df2 = df.copy()
    df2["Target"] = df2["Close"].shift(-1)
    df2 = df2.dropna(subset=features + ["Target"])
    X = df2[features]
    y = df2["Target"]

    split = int(len(X) * 0.85)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    model = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=42)
    model.fit(X_train, y_train)

    test_preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, test_preds)
    accuracy_dir = np.mean(np.sign(np.diff(y_test.values)) == np.sign(np.diff(test_preds)))

    return model, features, mae, accuracy_dir * 100

def make_forecast(model, df, features, days=7):
    # Keep a rolling window of recent closes to update indicators
    recent_closes = list(df["Close"].dropna().iloc[-50:].values)
    recent_highs  = list(df["High"].dropna().iloc[-50:].values)
    recent_lows   = list(df["Low"].dropna().iloc[-50:].values)
    recent_vols   = list(df["Volume"].dropna().iloc[-50:].values)

    preds = []
    for _ in range(days):
        row = df[features].dropna().iloc[-1:].copy()

        closes = np.array(recent_closes)
        highs  = np.array(recent_highs)
        lows   = np.array(recent_lows)

        # Update moving averages
        row["SMA_20"] = closes[-20:].mean()
        row["SMA_50"] = closes[-50:].mean() if len(closes) >= 50 else closes.mean()
        row["EMA_20"] = pd.Series(closes).ewm(span=20, adjust=False).mean().iloc[-1]

        # RSI
        deltas = np.diff(closes[-15:])
        gains  = np.mean(deltas[deltas > 0]) if np.any(deltas > 0) else 0
        losses = np.mean(-deltas[deltas < 0]) if np.any(deltas < 0) else 1e-10
        row["RSI"] = 100 - (100 / (1 + gains / losses))

        # MACD
        ema12 = pd.Series(closes).ewm(span=12, adjust=False).mean().iloc[-1]
        ema26 = pd.Series(closes).ewm(span=26, adjust=False).mean().iloc[-1]
        macd_val = ema12 - ema26
        row["MACD"] = macd_val
        row["MACD_hist"] = macd_val - pd.Series(closes).ewm(span=26, adjust=False).mean().iloc[-1] * 0.1  # approx

        # Bollinger Bands
        bb_sma = closes[-20:].mean()
        bb_std = closes[-20:].std()
        row["BB_up"] = bb_sma + 2 * bb_std
        row["BB_lo"] = bb_sma - 2 * bb_std
        row["BB_width"] = (row["BB_up"].values[0] - row["BB_lo"].values[0]) / bb_sma

        # ATR
        tr_vals = np.maximum(highs[-14:] - lows[-14:],
                    np.maximum(np.abs(highs[-14:] - np.roll(closes[-15:], 1)[-14:]),
                               np.abs(lows[-14:] - np.roll(closes[-15:], 1)[-14:])))
        row["ATR"] = tr_vals.mean()

        # Stochastic
        lowest  = lows[-14:].min()
        highest = highs[-14:].max()
        row["STOCH_K"] = 100 * (closes[-1] - lowest) / (highest - lowest + 1e-10)

        # Volatility & ratios
        rets = np.diff(closes[-21:]) / closes[-21:-1]
        row["Vol_20"] = np.std(rets) * np.sqrt(252)
        row["Price_SMA50_ratio"] = closes[-1] / row["SMA_50"].values[0]
        row["Vol_ratio"] = recent_vols[-1] / np.mean(recent_vols[-20:])
        row["Returns"] = (closes[-1] - closes[-2]) / closes[-2]

        p = model.predict(row)[0]
        preds.append(p)

        # Append prediction as next "close" for rolling window
        recent_closes.append(p)
        recent_highs.append(p * 1.005)   # small simulated range
        recent_lows.append(p * 0.995)
        recent_vols.append(recent_vols[-1])  # hold volume steady

    return preds

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 16px 0 20px 0;'>
        <div style='font-size:2.6rem; line-height:1;'>₿</div>
        <div style='margin-top:8px;'>
            <span style='font-weight:300; font-size:1.4rem; color:#94a3b8; letter-spacing:0.15em;'>BIT</span><span style='font-weight:700; font-size:1.4rem; background:linear-gradient(90deg,#F7931A,#FFD700); -webkit-background-clip:text; -webkit-text-fill-color:transparent; background-clip:text; letter-spacing:0.15em;'>COIN</span>
        </div>
        <div style='font-size:0.65rem; color:#374151; margin-top:4px; letter-spacing:0.2em; text-transform:uppercase;'>Real-Time Price Predictor</div>
        <div style='display:flex; align-items:center; justify-content:center; gap:6px; margin-top:10px;'>
            <span class='live-dot'></span>
            <span style='font-size:0.7rem; font-weight:600; color:#ef4444; letter-spacing:0.08em;'>LIVE</span>
        </div>
        <div style='margin-top:18px; padding-top:14px; border-top:1px solid #1e293b;'>
            <div style='font-family:"JetBrains Mono",monospace; font-size:0.85rem; letter-spacing:0.12em; text-align:center;'>
                <span style='color:#00f0ff; animation:cyberGlow 2s ease-in-out infinite;'>Dr</span>
                <span style='color:#ff00ff; animation:cyberGlow2 2s ease-in-out infinite 0.5s;'> Farooq</span>
            </div>
            <div style='font-family:"JetBrains Mono",monospace; font-size:0.6rem; letter-spacing:0.18em; text-transform:uppercase; text-align:center; margin-top:4px; color:#00f0ff88;'>Bitcoin App Live</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**Chart Range**")
    period = st.selectbox("Chart Display Range", ["1y","2y","3y","5y"], index=2, label_visibility="collapsed")
    
    st.markdown("**Forecast**")
    forecast_days = st.slider("Days to Predict", 1, 14, 7)

    st.markdown("**Chart Style**")
    chart_type = st.radio("Chart", ["Candlestick", "Line"], horizontal=True)
    show_sma   = st.checkbox("SMA 20/50", True)
    show_bb    = st.checkbox("Bollinger Bands", True)
    show_vol   = st.checkbox("Volume", True)

    refresh = st.button("🔄 Refresh Now", use_container_width=True)

    st.markdown("---")
    mode = "TA-Lib" if TALIB_AVAILABLE else "Built-in"
    st.markdown(f"""
    <div style='font-size:0.72rem; color:#374151; text-align:center;'>
        Engine: {mode}<br>Model: Gradient Boosting<br>Data: Yahoo Finance (free)
    </div>
    """, unsafe_allow_html=True)

# ── Main ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class='btc-header'>
    <p class='btc-title'><span style='font-weight:300;color:#94a3b8;'>Bit</span>coin <span style='font-size:0.5em;vertical-align:middle;opacity:0.6;'>₿</span></p>
    <p class='btc-subtitle'>// Real-Time Price Predictor · Open-Source · Free · <span class='live-dot' style='vertical-align:middle;'></span> <span style='color:#ef4444;font-weight:600;'>LIVE</span></p>
</div>
""", unsafe_allow_html=True)

# Load & process — always train on max data, use period only for chart display
with st.spinner("Fetching live Bitcoin data..."):
    df_full_raw = load_data("5y")
    df_full = add_indicators(df_full_raw.copy())
    df_clean = df_full.dropna()

    # Filtered view for chart display only
    df_raw = load_data(period)
    df = add_indicators(df_raw.copy())

current = float(df_full["Close"].iloc[-1])
prev    = float(df_full["Close"].iloc[-2])
chg     = (current - prev) / prev * 100
rsi_now = float(df_full["RSI"].dropna().iloc[-1])
macd_now = float(df_full["MACD"].dropna().iloc[-1])
vol_now  = float(df_full["Vol_20"].dropna().iloc[-1]) * 100
atr_now  = float(df_full["ATR"].dropna().iloc[-1])

rsi_class = "rsi-ob" if rsi_now > 70 else ("rsi-os" if rsi_now < 30 else "rsi-n")
rsi_label = "Overbought" if rsi_now > 70 else ("Oversold" if rsi_now < 30 else "Neutral")

chg_class = "up" if chg >= 0 else "down"
chg_arrow = "▲" if chg >= 0 else "▼"

# ── Metric Cards ─────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)

with c1:
    st.markdown(f"""
    <div class='metric-card orange'>
        <div class='metric-label'>Bitcoin Price</div>
        <div class='metric-value'>${current:,.0f}</div>
        <div class='metric-sub {chg_class}'>{chg_arrow} {abs(chg):.2f}% 24h</div>
    </div>""", unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class='metric-card {"green" if rsi_now < 30 else "red" if rsi_now > 70 else "blue"}'>
        <div class='metric-label'>RSI (14)</div>
        <div class='metric-value {rsi_class}'>{rsi_now:.1f}</div>
        <div class='metric-sub {rsi_class}'>{rsi_label}</div>
    </div>""", unsafe_allow_html=True)

with c3:
    macd_c = "green" if macd_now >= 0 else "red"
    macd_cls = "up" if macd_now >= 0 else "down"
    st.markdown(f"""
    <div class='metric-card {macd_c}'>
        <div class='metric-label'>MACD</div>
        <div class='metric-value {macd_cls}'>{macd_now:+,.0f}</div>
        <div class='metric-sub {macd_cls}'>{"Bullish" if macd_now>=0 else "Bearish"} Momentum</div>
    </div>""", unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class='metric-card purple'>
        <div class='metric-label'>Volatility (Ann.)</div>
        <div class='metric-value'>{vol_now:.1f}%</div>
        <div class='metric-sub rsi-n'>20-day rolling</div>
    </div>""", unsafe_allow_html=True)

with c5:
    st.markdown(f"""
    <div class='metric-card blue'>
        <div class='metric-label'>ATR (14)</div>
        <div class='metric-value'>${atr_now:,.0f}</div>
        <div class='metric-sub rsi-n'>Daily Range Est.</div>
    </div>""", unsafe_allow_html=True)

# ── Main Chart ───────────────────────────────────────────────────────────────
st.markdown("<div class='section-title'>Price Chart & Technical Indicators</div>", unsafe_allow_html=True)

rows = 3 if show_vol else 2
row_heights = [0.55, 0.25, 0.20] if show_vol else [0.65, 0.35]
specs = [[{"secondary_y": False}]] * rows

fig = make_subplots(
    rows=rows, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.03,
    row_heights=row_heights
)

# Candles or line
if chart_type == "Candlestick":
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="BTC/USD",
        increasing_line_color="#10b981", increasing_fillcolor="rgba(16,185,129,0.27)",
        decreasing_line_color="#ef4444", decreasing_fillcolor="rgba(239,68,68,0.27)"
    ), row=1, col=1)
else:
    fig.add_trace(go.Scatter(
        x=df.index, y=df["Close"], name="BTC/USD",
        line=dict(color="#F7931A", width=2)
    ), row=1, col=1)

if show_sma:
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA_20"], name="SMA 20",
        line=dict(color="#3b82f6", width=1.2, dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA_50"], name="SMA 50",
        line=dict(color="#8b5cf6", width=1.5)), row=1, col=1)

if show_bb:
    fig.add_trace(go.Scatter(x=df.index, y=df["BB_up"], name="BB Upper",
        line=dict(color="#4b5563", width=1, dash="dot"), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["BB_lo"], name="BB Lower",
        line=dict(color="#4b5563", width=1, dash="dot"),
        fill="tonexty", fillcolor="rgba(75,85,99,0.06)", showlegend=False), row=1, col=1)

# RSI
fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI",
    line=dict(color="#F7931A", width=1.5)), row=2, col=1)
fig.add_hline(y=70, line_color="#ef4444", line_dash="dot", line_width=1, row=2, col=1)
fig.add_hline(y=30, line_color="#10b981", line_dash="dot", line_width=1, row=2, col=1)

# Volume
if show_vol:
    colors_vol = ["rgba(16,185,129,0.4)" if df["Close"].iloc[i] >= df["Open"].iloc[i] else "rgba(239,68,68,0.4)"
                  for i in range(len(df))]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume",
        marker_color=colors_vol, showlegend=False), row=3, col=1)

BGCOLOR = "#0A0E1A"
GRID    = "#1e293b"

fig.update_layout(
    height=600,
    margin=dict(l=0, r=0, t=10, b=0),
    plot_bgcolor=BGCOLOR,
    paper_bgcolor=BGCOLOR,
    font=dict(color="#94a3b8", size=11),
    legend=dict(
        bgcolor="#111827", bordercolor="#1e293b", borderwidth=1,
        font=dict(size=11), x=0.01, y=0.99
    ),
    xaxis_rangeslider_visible=False,
    hovermode="x unified",
    hoverlabel=dict(bgcolor="#111827", bordercolor="#1e293b", font=dict(color="#e8eaf0"))
)

for i in range(1, rows + 1):
    fig.update_xaxes(gridcolor=GRID, linecolor=GRID, zeroline=False, row=i, col=1)
    fig.update_yaxes(gridcolor=GRID, linecolor=GRID, zeroline=False, row=i, col=1)

st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# ── Train model & predict ────────────────────────────────────────────────────
st.markdown("<div class='section-title'>AI Price Prediction</div>", unsafe_allow_html=True)

with st.spinner("Training AI model..."):
    model, features, mae, dir_acc = train_model(df_clean)
    forecast = make_forecast(model, df_clean, features, forecast_days)

tomorrow = forecast[0]
delta_pct = (tomorrow - current) / current * 100
signal_up = tomorrow > current

col_pred, col_forecast = st.columns([1, 2])

with col_pred:
    signal_cls   = "signal-up"   if signal_up else "signal-down"
    signal_label = "▲ BULLISH"   if signal_up else "▼ BEARISH"
    delta_cls    = "up" if signal_up else "down"

    st.markdown(f"""
    <div class='pred-box'>
        <div class='pred-label'>Tomorrow's Predicted Price</div>
        <div class='pred-price'>${tomorrow:,.0f}</div>
        <div class='metric-sub {delta_cls}' style='font-size:1rem;margin:8px 0;'>{chg_arrow if signal_up else "▼"} {abs(delta_pct):.2f}%</div>
        <div class='signal-badge {signal_cls}'>{signal_label}</div>
        <div style='margin-top:16px; padding-top:16px; border-top:1px solid #1e293b;'>
            <div style='display:flex;justify-content:space-between;font-size:0.78rem;color:#4b5563;margin-bottom:6px;'>
                <span>Model MAE</span><span style='color:#94a3b8;font-family:JetBrains Mono,monospace;'>${mae:,.0f}</span>
            </div>
            <div style='display:flex;justify-content:space-between;font-size:0.78rem;color:#4b5563;'>
                <span>Direction Accuracy</span><span style='color:#F7931A;font-family:JetBrains Mono,monospace;'>{dir_acc:.1f}%</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_forecast:
    import datetime
    today = df_full.index[-1]
    future_dates = [today + datetime.timedelta(days=i+1) for i in range(forecast_days)]

    # Forecast chart — always use full data for recent history
    all_prices  = list(df_full["Close"].iloc[-30:].values) + forecast
    all_dates   = list(df_full.index[-30:]) + future_dates
    is_forecast = [False] * 30 + [True] * forecast_days

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=list(df_full.index[-30:]), y=list(df_full["Close"].iloc[-30:]),
        name="Historical", line=dict(color="#F7931A", width=2.5)
    ))
    fig2.add_trace(go.Scatter(
        x=[df_full.index[-1]] + future_dates,
        y=[current] + forecast,
        name="Forecast",
        line=dict(color="#3b82f6" if signal_up else "#ef4444", width=2.5, dash="dot"),
        mode="lines+markers",
        marker=dict(size=7, color="#3b82f6" if signal_up else "#ef4444")
    ))
    fig2.add_vrect(
        x0=df_full.index[-1], x1=future_dates[-1],
        fillcolor="rgba(59,130,246,0.07)", line_width=0
    )
    fig2.update_layout(
        height=280,
        margin=dict(l=0, r=0, t=8, b=0),
        plot_bgcolor=BGCOLOR, paper_bgcolor=BGCOLOR,
        font=dict(color="#94a3b8", size=11),
        legend=dict(bgcolor="#111827", bordercolor="#1e293b", borderwidth=1, font=dict(size=11)),
        hovermode="x unified",
        xaxis=dict(gridcolor=GRID, linecolor=GRID),
        yaxis=dict(gridcolor=GRID, linecolor=GRID, tickformat="$,.0f")
    )
    st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

    # Day-by-day table
    st.markdown("<div style='background:#111827;border:1px solid #1e293b;border-radius:12px;overflow:hidden;'>", unsafe_allow_html=True)
    for i, (d, p) in enumerate(zip(future_dates, forecast)):
        pct  = (p - current) / current * 100
        cls  = "up" if p > current else "down"
        arrow = "▲" if p > current else "▼"
        day_label = d.strftime("%a, %b %d")
        st.markdown(f"""
        <div class='forecast-row'>
            <span style='color:#64748b;'>Day {i+1} &nbsp; {day_label}</span>
            <span style='color:#e8eaf0;'>${p:,.0f}</span>
            <span class='{cls}'>{arrow} {abs(pct):.2f}%</span>
        </div>""", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ── Indicators panel ─────────────────────────────────────────────────────────
st.markdown("<div class='section-title'>Indicator Dashboard</div>", unsafe_allow_html=True)

i1, i2, i3, i4 = st.columns(4)

bb_up = float(df_full["BB_up"].dropna().iloc[-1])
bb_lo = float(df_full["BB_lo"].dropna().iloc[-1])
stk   = float(df_full["STOCH_K"].dropna().iloc[-1])
std   = float(df_full["STOCH_D"].dropna().iloc[-1])
vol7  = float(df_full["Close"].pct_change().rolling(7).std().dropna().iloc[-1] * np.sqrt(252) * 100)

with i1:
    st.markdown(f"""
    <div class='metric-card blue'>
        <div class='metric-label'>Bollinger Bands</div>
        <div class='metric-value' style='font-size:1.1rem;'>±${(bb_up-bb_lo)/2:,.0f}</div>
        <div class='metric-sub rsi-n'>Upper: ${bb_up:,.0f}</div>
        <div class='metric-sub rsi-n'>Lower: ${bb_lo:,.0f}</div>
    </div>""", unsafe_allow_html=True)

with i2:
    stk_cls = "rsi-ob" if stk > 80 else ("rsi-os" if stk < 20 else "rsi-n")
    st.markdown(f"""
    <div class='metric-card purple'>
        <div class='metric-label'>Stochastic %K/%D</div>
        <div class='metric-value {stk_cls}'>{stk:.1f}</div>
        <div class='metric-sub {stk_cls}'>D: {std:.1f} — {"OB" if stk>80 else "OS" if stk<20 else "Neutral"}</div>
    </div>""", unsafe_allow_html=True)

with i3:
    macd_sig = float(df_full["MACD_sig"].dropna().iloc[-1])
    cross = "Bullish Cross" if macd_now > macd_sig else "Bearish Cross"
    cc = "green" if macd_now > macd_sig else "red"
    cls2 = "up" if macd_now > macd_sig else "down"
    st.markdown(f"""
    <div class='metric-card {cc}'>
        <div class='metric-label'>MACD Signal</div>
        <div class='metric-value {cls2}'>{macd_sig:+,.0f}</div>
        <div class='metric-sub {cls2}'>{cross}</div>
    </div>""", unsafe_allow_html=True)

with i4:
    st.markdown(f"""
    <div class='metric-card orange'>
        <div class='metric-label'>7-Day Volatility</div>
        <div class='metric-value'>{vol7:.1f}%</div>
        <div class='metric-sub rsi-n'>Ann. equiv.</div>
    </div>""", unsafe_allow_html=True)

# ── Disclaimer ───────────────────────────────────────────────────────────────
st.markdown("""
<div class='disclaimer'>
    ⚠️ <strong>Educational Use Only</strong> — This tool is built for learning and exploration.
    Predictions are based on historical patterns and do not constitute financial advice.
    Cryptocurrency markets are highly volatile. Never invest money you cannot afford to lose.
    Past performance does not guarantee future results.
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div style='text-align:center; padding:20px 0 10px; font-size:0.75rem; color:#1e293b;'>
    BTC Oracle · Open Source · Free Forever · Built with Streamlit + TA-Lib + scikit-learn
</div>
""", unsafe_allow_html=True)
