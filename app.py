"""
BharatBond APR30 — AI Price Intelligence Dashboard
Random Forest powered close-price prediction & market analytics
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from datetime import timedelta
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ----------------------------------------------------------------------------
# PATH SETUP — always resolve relative to this script's own folder,
# so it works regardless of the directory Streamlit was launched from.
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "BHARATBOND-APR30_15minute.csv")

# ----------------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="BharatBond APR30 | AI Price Intelligence",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# THEME / CSS — Dark Glassmorphism
# ----------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stApp {
        background: radial-gradient(circle at 15% 0%, #14203a 0%, #0a0e1a 45%, #060810 100%);
        color: #E6EAF2;
    }

    #MainMenu, footer, header { visibility: hidden; }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1220 0%, #090c15 100%);
        border-right: 1px solid rgba(255,255,255,0.06);
    }
    section[data-testid="stSidebar"] * { color: #E6EAF2 !important; }

    /* Glass card */
    .glass-card {
        background: rgba(255, 255, 255, 0.035);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 18px;
        padding: 22px 24px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.35);
        margin-bottom: 18px;
    }

    .hero-title {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(90deg, #7AD7FF 0%, #6C7CFF 45%, #C77DFF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.5px;
        margin-bottom: 0;
    }
    .hero-sub {
        color: #8B95AA;
        font-size: 0.98rem;
        margin-top: 4px;
        font-weight: 400;
    }

    .badge-live {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(46, 213, 115, 0.12);
        border: 1px solid rgba(46, 213, 115, 0.35);
        color: #2ED573;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.4px;
    }
    .dot {
        width: 7px; height: 7px; border-radius: 50%;
        background: #2ED573;
        box-shadow: 0 0 8px #2ED573;
        animation: pulse 1.6s infinite;
    }
    @keyframes pulse { 0%{opacity:1;} 50%{opacity:0.3;} 100%{opacity:1;} }

    /* KPI metric cards */
    .kpi-card {
        background: rgba(255,255,255,0.035);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 18px 20px;
        backdrop-filter: blur(14px);
        transition: 0.25s ease;
        height: 100%;
    }
    .kpi-card:hover {
        border-color: rgba(122, 215, 255, 0.4);
        transform: translateY(-2px);
    }
    .kpi-label {
        color: #8B95AA;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.65rem;
        font-weight: 700;
        color: #F2F5FA;
    }
    .kpi-delta-pos { color: #2ED573; font-size: 0.85rem; font-weight: 600; }
    .kpi-delta-neg { color: #FF4D6A; font-size: 0.85rem; font-weight: 600; }
    .kpi-icon {
        font-size: 1.3rem;
        opacity: 0.8;
    }

    .section-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #F2F5FA;
        margin-bottom: 2px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .section-caption {
        color: #6E7896;
        font-size: 0.82rem;
        margin-bottom: 14px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: rgba(255,255,255,0.03);
        padding: 6px;
        border-radius: 14px;
        border: 1px solid rgba(255,255,255,0.06);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        color: #8B95AA;
        font-weight: 600;
        padding: 8px 18px;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, rgba(122,215,255,0.18), rgba(108,124,255,0.18));
        color: #F2F5FA !important;
        border: 1px solid rgba(122,215,255,0.3);
    }

    div[data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace;
        color: #F2F5FA;
    }

    .stButton > button {
        background: linear-gradient(90deg, #6C7CFF 0%, #7AD7FF 100%);
        color: #05070D;
        border: none;
        border-radius: 12px;
        font-weight: 700;
        padding: 10px 22px;
        transition: 0.2s;
        box-shadow: 0 4px 18px rgba(108,124,255,0.35);
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 24px rgba(122,215,255,0.5);
    }

    .stNumberInput input, .stSelectbox div[data-baseweb="select"], .stDateInput input {
        background: rgba(255,255,255,0.04) !important;
        border-radius: 10px !important;
        color: #F2F5FA !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
    }

    .pred-hero {
        background: linear-gradient(135deg, rgba(108,124,255,0.15), rgba(122,215,255,0.06));
        border: 1px solid rgba(122,215,255,0.25);
        border-radius: 20px;
        padding: 28px;
        text-align: center;
    }
    .pred-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #7AD7FF, #C77DFF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    hr { border-color: rgba(255,255,255,0.08); }
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-thumb { background: rgba(122,215,255,0.25); border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

PLOT_TEMPLATE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#C7CEDE"),
    xaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.06)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.06)"),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
    margin=dict(l=10, r=10, t=40, b=10),
)

ACCENT = "#7AD7FF"
ACCENT2 = "#6C7CFF"
ACCENT3 = "#C77DFF"
GREEN = "#2ED573"
RED = "#FF4D6A"

# ----------------------------------------------------------------------------
# DATA / MODEL LOADING
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"❌ Model file not found at: `{MODEL_PATH}`\n\nMake sure `model.pkl` sits in the same folder as `app.py`.")
        st.stop()
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    if not os.path.exists(DATA_PATH):
        st.error(f"❌ Data file not found at: `{DATA_PATH}`\n\nMake sure the CSV is inside a `data` subfolder next to `app.py`.")
        st.stop()
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["daily_change"] = df["close"] - df["open"]
    df["avg_price"] = (df["open"] + df["high"] + df["low"] + df["close"]) / 4
    df["prev_close"] = df["close"].shift(1)
    df = df.dropna().reset_index(drop=True)
    return df

FEATURES = ["open", "high", "low", "close", "daily_change", "avg_price", "prev_close"]

model = load_model()
df = load_data()

# Model predictions across full history (for charts / metrics)
df["predicted_close"] = model.predict(df[FEATURES])
df["error"] = df["predicted_close"] - df["close"]
df["abs_error"] = df["error"].abs()

latest = df.iloc[-1]
prev = df.iloc[-2]

# ----------------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 💠 BharatBond APR30")
    st.markdown('<span class="badge-live"><span class="dot"></span> LIVE MODEL</span>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("#### 📅 Date Range")
    min_d, max_d = df["date"].min().date(), df["date"].max().date()
    date_range = st.date_input(
        "Select range", value=(max_d - timedelta(days=30), max_d),
        min_value=min_d, max_value=max_d, label_visibility="collapsed"
    )

    st.markdown("#### 🌗 Candle Interval View")
    resample_map = {"15 min (raw)": None, "Hourly": "1h", "Daily": "1D"}
    interval_choice = st.selectbox("Resample", list(resample_map.keys()), index=2, label_visibility="collapsed")

    st.markdown("---")
    st.markdown("#### ℹ️ About")
    st.markdown(
        "<div style='color:#8B95AA; font-size:0.82rem; line-height:1.5;'>"
        "Random Forest Regressor trained on OHLC + engineered features "
        "(daily change, average price, previous close) to predict the "
        "close price of the <b>BharatBond APR30</b> bond ETF at 15-minute "
        "resolution, with data-leakage resolved."
        "</div>", unsafe_allow_html=True
    )
    st.markdown("---")
    st.caption(f"📊 {len(df):,} records · {df['date'].min().date()} → {df['date'].max().date()}")

# ----------------------------------------------------------------------------
# HEADER
# ----------------------------------------------------------------------------
h1, h2 = st.columns([3, 1])
with h1:
    st.markdown('<p class="hero-title">BharatBond APR30 — AI Price Intelligence</p>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub">Random Forest–powered close price prediction & market analytics dashboard</p>', unsafe_allow_html=True)
with h2:
    st.markdown(f"<div style='text-align:right; padding-top:14px; color:#8B95AA; font-size:0.85rem;'>Last updated<br><b style='color:#F2F5FA; font-family:JetBrains Mono;'>{latest['date'].strftime('%d %b %Y, %H:%M')}</b></div>", unsafe_allow_html=True)

st.write("")

# ----------------------------------------------------------------------------
# KPI ROW
# ----------------------------------------------------------------------------
delta_price = latest["close"] - prev["close"]
delta_pct = (delta_price / prev["close"]) * 100
model_mae = df["abs_error"].mean()
model_r2 = r2_score(df["close"], df["predicted_close"])
model_rmse = np.sqrt(mean_squared_error(df["close"], df["predicted_close"]))

k1, k2, k3, k4, k5 = st.columns(5)
kpis = [
    (k1, "💰", "Latest Close", f"₹{latest['close']:.2f}", f"{delta_price:+.2f} ({delta_pct:+.2f}%)", delta_price >= 0),
    (k2, "📈", "Session High", f"₹{df['high'].tail(96).max():.2f}", "Last 24h", None),
    (k3, "📉", "Session Low", f"₹{df['low'].tail(96).min():.2f}", "Last 24h", None),
    (k4, "🎯", "Model R² Score", f"{model_r2:.4f}", "Prediction accuracy", True),
    (k5, "📐", "Model RMSE", f"₹{model_rmse:.4f}", f"MAE ₹{model_mae:.4f}", None),
]
for col, icon, label, value, delta, is_pos in kpis:
    with col:
        delta_html = ""
        if delta is not None:
            if is_pos is None:
                delta_html = f"<div style='color:#8B95AA; font-size:0.8rem; margin-top:4px;'>{delta}</div>"
            else:
                cls = "kpi-delta-pos" if is_pos else "kpi-delta-neg"
                delta_html = f"<div class='{cls}' style='margin-top:4px;'>{delta}</div>"
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label"><span class="kpi-icon">{icon}</span> {label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """, unsafe_allow_html=True)

st.write("")

# ----------------------------------------------------------------------------
# TABS
# ----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(["📊 Market Overview", "🤖 Model Performance", "🔮 Live Prediction", "🧬 Feature Insights"])

# Filter by date range
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = date_range
else:
    start_d, end_d = min_d, max_d
mask = (df["date"].dt.date >= start_d) & (df["date"].dt.date <= end_d)
fdf = df.loc[mask].copy()

freq = resample_map[interval_choice]
if freq and not fdf.empty:
    ohlc = fdf.set_index("date").resample(freq).agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
        "predicted_close": "last"
    }).dropna().reset_index()
else:
    ohlc = fdf

# ---------------- TAB 1: MARKET OVERVIEW ----------------
with tab1:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🕯️ Candlestick Price Action</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-caption">OHLC price movement with AI-predicted close overlay</div>', unsafe_allow_html=True)

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=ohlc["date"], open=ohlc["open"], high=ohlc["high"],
        low=ohlc["low"], close=ohlc["close"],
        increasing_line_color=GREEN, decreasing_line_color=RED,
        name="Actual OHLC"
    ))
    fig.add_trace(go.Scatter(
        x=ohlc["date"], y=ohlc["predicted_close"],
        line=dict(color=ACCENT, width=1.6, dash="dot"),
        name="Model Predicted Close", opacity=0.85
    ))
    fig.update_layout(**PLOT_TEMPLATE, height=460, xaxis_rangeslider_visible=False,
                       hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">📈 Close Price Trend</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-caption">Smoothed price trajectory over selected range</div>', unsafe_allow_html=True)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=ohlc["date"], y=ohlc["close"], fill="tozeroy",
            line=dict(color=ACCENT2, width=2),
            fillcolor="rgba(108,124,255,0.12)", name="Close"
        ))
        fig2.update_layout(**PLOT_TEMPLATE, height=320)
        fig2.update_yaxes(range=[ohlc["close"].min() * 0.998, ohlc["close"].max() * 1.002])
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🎯 Price Distribution</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-caption">Close price histogram</div>', unsafe_allow_html=True)
        fig3 = px.histogram(fdf, x="close", nbins=30, color_discrete_sequence=[ACCENT3])
        fig3.update_layout(**PLOT_TEMPLATE, height=320, showlegend=False, bargap=0.05)
        st.plotly_chart(fig3, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📋 Recent Records</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-caption">Latest 15-minute candles in selected range</div>', unsafe_allow_html=True)
    show_cols = ["date", "open", "high", "low", "close", "predicted_close", "error"]
    st.dataframe(
        fdf[show_cols].tail(15).sort_values("date", ascending=False).style.format({
            "open": "{:.2f}", "high": "{:.2f}", "low": "{:.2f}",
            "close": "{:.2f}", "predicted_close": "{:.2f}", "error": "{:+.4f}"
        }).background_gradient(subset=["error"], cmap="RdYlGn_r"),
        use_container_width=True, height=400
    )
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- TAB 2: MODEL PERFORMANCE ----------------
with tab2:
    m1, m2, m3, m4 = st.columns(4)
    for col, label, val in [
        (m1, "R² Score", f"{model_r2:.4f}"),
        (m2, "MAE", f"₹{model_mae:.4f}"),
        (m3, "RMSE", f"₹{model_rmse:.4f}"),
        (m4, "Max Abs Error", f"₹{df['abs_error'].max():.4f}"),
    ]:
        with col:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{val}</div>
            </div>""", unsafe_allow_html=True)

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🎯 Predicted vs Actual</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-caption">Model fit across full dataset</div>', unsafe_allow_html=True)
        sample = df.sample(min(600, len(df)), random_state=42)
        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(
            x=sample["close"], y=sample["predicted_close"], mode="markers",
            marker=dict(color=ACCENT, size=6, opacity=0.55, line=dict(width=0)),
            name="Predictions"
        ))
        lims = [df["close"].min(), df["close"].max()]
        fig4.add_trace(go.Scatter(x=lims, y=lims, mode="lines",
                                   line=dict(color=RED, dash="dash", width=1.5), name="Perfect Fit"))
        fig4.update_layout(**PLOT_TEMPLATE, height=380,
                            xaxis_title="Actual Close (₹)", yaxis_title="Predicted Close (₹)")
        st.plotly_chart(fig4, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">📐 Residual Distribution</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-caption">Prediction error (predicted − actual)</div>', unsafe_allow_html=True)
        fig5 = px.histogram(df, x="error", nbins=40, color_discrete_sequence=[ACCENT2])
        fig5.add_vline(x=0, line_dash="dash", line_color=RED)
        fig5.update_layout(**PLOT_TEMPLATE, height=380, showlegend=False, bargap=0.05,
                            xaxis_title="Error (₹)")
        st.plotly_chart(fig5, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">⏱️ Error Over Time</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-caption">Absolute prediction error across the timeline</div>', unsafe_allow_html=True)
    fig6 = go.Figure()
    fig6.add_trace(go.Scatter(x=df["date"], y=df["abs_error"], line=dict(color=ACCENT3, width=1.2),
                               fill="tozeroy", fillcolor="rgba(199,125,255,0.1)"))
    fig6.update_layout(**PLOT_TEMPLATE, height=300, yaxis_title="Abs Error (₹)")
    st.plotly_chart(fig6, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- TAB 3: LIVE PREDICTION ----------------
with tab3:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🔮 Predict Next Close Price</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-caption">Enter OHLC values to get an AI-estimated close price</div>', unsafe_allow_html=True)

    prefill = latest
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        in_open = st.number_input("Open (₹)", value=float(prefill["open"]), format="%.2f")
    with c2:
        in_high = st.number_input("High (₹)", value=float(prefill["high"]), format="%.2f")
    with c3:
        in_low = st.number_input("Low (₹)", value=float(prefill["low"]), format="%.2f")
    with c4:
        in_prevclose = st.number_input("Previous Close (₹)", value=float(prefill["close"]), format="%.2f")

    in_close_guess = st.slider(
        "Reference Close (₹) — current candle estimate",
        min_value=float(df["close"].min()), max_value=float(df["close"].max()),
        value=float(prefill["close"]), step=0.01
    )

    predict_btn = st.button("⚡ Run Prediction", use_container_width=False)
    st.markdown('</div>', unsafe_allow_html=True)

    if predict_btn:
        daily_change = in_close_guess - in_open
        avg_price = (in_open + in_high + in_low + in_close_guess) / 4
        X_new = pd.DataFrame([[in_open, in_high, in_low, in_close_guess,
                                daily_change, avg_price, in_prevclose]], columns=FEATURES)
        y_pred = model.predict(X_new)[0]

        tree_preds = np.array([t.predict(X_new)[0] for t in model.estimators_])
        conf_low, conf_high = np.percentile(tree_preds, [10, 90])

        r1, r2 = st.columns([1, 1])
        with r1:
            st.markdown(f"""
            <div class="pred-hero">
                <div style="color:#8B95AA; font-size:0.85rem; letter-spacing:1px; text-transform:uppercase;">Predicted Close</div>
                <div class="pred-value">₹{y_pred:.2f}</div>
                <div style="color:#8B95AA; margin-top:10px; font-size:0.85rem;">
                    90% confidence band: ₹{conf_low:.2f} – ₹{conf_high:.2f}
                </div>
            </div>
            """, unsafe_allow_html=True)
        with r2:
            fig7 = go.Figure()
            fig7.add_trace(go.Histogram(x=tree_preds, marker_color=ACCENT, opacity=0.75, nbinsx=25))
            fig7.add_vline(x=y_pred, line_color=ACCENT3, line_width=2, line_dash="dash")
            fig7.update_layout(**PLOT_TEMPLATE, height=230, title="Tree Vote Distribution (300 estimators)",
                                title_font_size=13, showlegend=False)
            st.plotly_chart(fig7, use_container_width=True)

    st.write("")
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🧪 Quick Scenario Backtest</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-caption">Compare predictions against the most recent N candles</div>', unsafe_allow_html=True)
    n_candles = st.slider("Number of recent candles", 10, 200, 50, step=10)
    tail = df.tail(n_candles)
    fig8 = go.Figure()
    fig8.add_trace(go.Scatter(x=tail["date"], y=tail["close"], name="Actual",
                               line=dict(color=GREEN, width=2)))
    fig8.add_trace(go.Scatter(x=tail["date"], y=tail["predicted_close"], name="Predicted",
                               line=dict(color=ACCENT, width=2, dash="dot")))
    fig8.update_layout(**PLOT_TEMPLATE, height=340, hovermode="x unified")
    st.plotly_chart(fig8, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- TAB 4: FEATURE INSIGHTS ----------------
with tab4:
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🧬 Feature Importance</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-caption">Relative contribution of each feature to model predictions</div>', unsafe_allow_html=True)
        imp = pd.DataFrame({
            "feature": FEATURES,
            "importance": model.feature_importances_
        }).sort_values("importance", ascending=True)
        fig9 = go.Figure(go.Bar(
            x=imp["importance"], y=imp["feature"], orientation="h",
            marker=dict(color=imp["importance"], colorscale=[[0, ACCENT2], [1, ACCENT]]),
        ))
        fig9.update_layout(**PLOT_TEMPLATE, height=380, xaxis_title="Importance")
        st.plotly_chart(fig9, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🔗 Feature Correlation</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-caption">Pairwise correlation heatmap</div>', unsafe_allow_html=True)
        corr = df[FEATURES].corr()
        fig10 = go.Figure(go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.columns,
            colorscale=[[0, "#0d1220"], [0.5, ACCENT2], [1, ACCENT3]],
            zmin=-1, zmax=1, text=np.round(corr.values, 2), texttemplate="%{text}"
        ))
        fig10.update_layout(**PLOT_TEMPLATE, height=380)
        st.plotly_chart(fig10, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🌲 Model Configuration</div>', unsafe_allow_html=True)
    cfg1, cfg2, cfg3, cfg4 = st.columns(4)
    cfg_items = [
        ("Algorithm", "Random Forest Regressor"),
        ("Estimators", f"{model.n_estimators}"),
        ("Max Depth", f"{model.max_depth if model.max_depth else 'None'}"),
        ("Features Used", f"{len(FEATURES)}"),
    ]
    for col, (label, val) in zip([cfg1, cfg2, cfg3, cfg4], cfg_items):
        with col:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value" style="font-size:1.2rem;">{val}</div>
            </div>""", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown(
    "<div style='text-align:center; color:#4C5670; font-size:0.78rem; padding:24px 0 8px;'>"
    "BharatBond APR30 AI Dashboard · Random Forest Model · For research & educational purposes only</div>",
    unsafe_allow_html=True
)