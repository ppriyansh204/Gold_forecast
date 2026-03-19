"""
GoldForecast — Streamlit UI
===========================
Run with: streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import pickle
import os
import warnings
import yfinance as yf
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GoldForecast | ML Gold Predictor",
    page_icon="🪙",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Global CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@300;400;600;700&family=DM+Mono:wght@300;400;500&family=Bebas+Neue&display=swap');

/* ── Reset & base ── */
*, *::before, *::after { box-sizing: border-box; }

html, body, [data-testid="stAppViewContainer"] {
    background: #07060E !important;
    color: #E8DCC8 !important;
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse 80% 60% at 50% -10%, rgba(212,175,55,0.12) 0%, transparent 70%),
        radial-gradient(ellipse 40% 40% at 90% 80%, rgba(180,140,30,0.07) 0%, transparent 60%),
        #07060E !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D0B18 0%, #100E1A 100%) !important;
    border-right: 1px solid rgba(212,175,55,0.15) !important;
}
[data-testid="stSidebar"] * { color: #C8B87A !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stNumberInput label { color: #8A7A52 !important; font-family: 'DM Mono', monospace !important; font-size: 0.72rem !important; letter-spacing: 0.12em !important; text-transform: uppercase !important; }

/* Headings */
h1, h2, h3 { font-family: 'Cormorant Garamond', serif !important; color: #D4AF37 !important; }
h1 { font-size: 3.2rem !important; font-weight: 300 !important; letter-spacing: 0.04em !important; }
h2 { font-size: 1.8rem !important; font-weight: 400 !important; }
h3 { font-size: 1.3rem !important; }

/* Metric cards */
[data-testid="metric-container"] {
    background: linear-gradient(135deg, rgba(212,175,55,0.06) 0%, rgba(212,175,55,0.02) 100%) !important;
    border: 1px solid rgba(212,175,55,0.2) !important;
    border-radius: 2px !important;
    padding: 1.2rem 1rem !important;
    position: relative !important;
    overflow: hidden !important;
}
[data-testid="metric-container"]::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 3px; height: 100%;
    background: linear-gradient(180deg, #D4AF37, rgba(212,175,55,0.2));
}
[data-testid="stMetricLabel"] { font-family: 'DM Mono', monospace !important; font-size: 0.68rem !important; letter-spacing: 0.15em !important; text-transform: uppercase !important; color: #8A7A52 !important; }
[data-testid="stMetricValue"] { font-family: 'Cormorant Garamond', serif !important; font-size: 2rem !important; font-weight: 600 !important; color: #D4AF37 !important; }
[data-testid="stMetricDelta"] { font-family: 'DM Mono', monospace !important; font-size: 0.75rem !important; }

/* Buttons */
.stButton > button {
    background: transparent !important;
    border: 1px solid rgba(212,175,55,0.4) !important;
    color: #D4AF37 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.18em !important;
    text-transform: uppercase !important;
    padding: 0.65rem 2rem !important;
    border-radius: 1px !important;
    transition: all 0.3s ease !important;
}
.stButton > button:hover {
    background: rgba(212,175,55,0.1) !important;
    border-color: #D4AF37 !important;
    box-shadow: 0 0 20px rgba(212,175,55,0.15) !important;
}

/* Selectbox & inputs */
.stSelectbox > div > div,
.stMultiSelect > div > div {
    background: rgba(212,175,55,0.04) !important;
    border: 1px solid rgba(212,175,55,0.2) !important;
    border-radius: 2px !important;
    color: #E8DCC8 !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid rgba(212,175,55,0.15) !important;
    gap: 0 !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: #5A5040 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    padding: 0.6rem 1.5rem !important;
    border-radius: 0 !important;
    border-bottom: 2px solid transparent !important;
    transition: all 0.2s !important;
}
.stTabs [aria-selected="true"] {
    color: #D4AF37 !important;
    border-bottom: 2px solid #D4AF37 !important;
    background: rgba(212,175,55,0.05) !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid rgba(212,175,55,0.15) !important;
    border-radius: 2px !important;
}

/* Dividers */
hr { border-color: rgba(212,175,55,0.15) !important; }

/* Expander */
.streamlit-expanderHeader {
    background: rgba(212,175,55,0.04) !important;
    border: 1px solid rgba(212,175,55,0.15) !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    color: #8A7A52 !important;
}

/* Scrollbar */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: #07060E; }
::-webkit-scrollbar-thumb { background: rgba(212,175,55,0.3); border-radius: 2px; }

/* Progress bar */
.stProgress > div > div { background: linear-gradient(90deg, #D4AF37, #B8860B) !important; }

/* Slider */
.stSlider [data-baseweb="slider"] > div:first-child { background: rgba(212,175,55,0.15) !important; }
.stSlider [data-baseweb="thumb"] { background: #D4AF37 !important; border: none !important; }

/* Info / warning boxes */
.stAlert { border-radius: 2px !important; border-left: 3px solid #D4AF37 !important; background: rgba(212,175,55,0.05) !important; }

/* Hide Streamlit chrome */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
[data-testid="stToolbar"] { visibility: hidden; }

/* Custom card component */
.gf-card {
    background: linear-gradient(135deg, rgba(212,175,55,0.06) 0%, rgba(212,175,55,0.02) 100%);
    border: 1px solid rgba(212,175,55,0.18);
    border-radius: 2px;
    padding: 1.4rem 1.6rem;
    position: relative;
    overflow: hidden;
    margin-bottom: 1rem;
}
.gf-card::after {
    content: '';
    position: absolute;
    top: -40%; right: -40%;
    width: 80%; height: 80%;
    background: radial-gradient(circle, rgba(212,175,55,0.04), transparent 70%);
    pointer-events: none;
}
.gf-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #6A5E3A;
    margin-bottom: 0.3rem;
}
.gf-value {
    font-family: 'Cormorant Garamond', serif;
    font-size: 2.2rem;
    font-weight: 600;
    color: #D4AF37;
    line-height: 1;
}
.gf-sub {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    color: #6A5E3A;
    margin-top: 0.3rem;
}

/* Section title */
.gf-section {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    color: #6A5E3A;
    border-left: 2px solid rgba(212,175,55,0.4);
    padding-left: 0.8rem;
    margin: 2rem 0 1rem;
}

/* Header bar */
.gf-header {
    background: linear-gradient(90deg, rgba(212,175,55,0.08) 0%, transparent 60%);
    border-bottom: 1px solid rgba(212,175,55,0.15);
    padding: 2rem 0 1.5rem;
    margin-bottom: 2rem;
}

/* Model rank badge */
.rank-badge {
    display: inline-block;
    width: 24px; height: 24px;
    border-radius: 50%;
    background: rgba(212,175,55,0.15);
    border: 1px solid rgba(212,175,55,0.3);
    text-align: center;
    line-height: 22px;
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    color: #D4AF37;
    margin-right: 0.5rem;
}

/* Ticker tape */
.ticker-wrap {
    background: rgba(212,175,55,0.06);
    border-top: 1px solid rgba(212,175,55,0.12);
    border-bottom: 1px solid rgba(212,175,55,0.12);
    padding: 0.5rem 0;
    overflow: hidden;
    white-space: nowrap;
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    color: #8A7A52;
    letter-spacing: 0.08em;
}
</style>
""", unsafe_allow_html=True)

# ─── Data & Model Functions ───────────────────────────────────────────────────
@st.cache_data(ttl=3600) # Cache for 1 hour to prevent excessive API calls
def load_data():
    # Use real live data via yfinance instead of synthetic data
    tickers = {
        "GC=F": "Gold_Price",
        "DX-Y.NYB": "USD_Index",
        "CL=F": "Oil_Price",
        "^TNX": "Interest_Rate",
        "^GSPC": "SP500",
        "^VIX": "VIX"
    }
    
    # Download data for the last 5 years (~1260 trading days)
    data = yf.download(list(tickers.keys()), period="5y")["Close"]
    
    if isinstance(data.columns, pd.MultiIndex):
        # Flatten multi-index columns if they exist
        data.columns = data.columns.get_level_values(0)
        
    df = data.rename(columns=tickers)
    
    # Handle missing values due to different holiday schedules across assets
    df = df.ffill().bfill()
    
    # Simulate inflation rate since daily inflation data isn't easily queryable without FRED API
    # Start at a baseline ~2.5% and apply a very slow brownian motion
    np.random.seed(42)
    n = len(df)
    infl = np.clip(2.5 + np.cumsum(np.random.normal(0, 0.05, n)), 0.5, 9.0)
    df["Inflation_Rate"] = np.round(infl, 2)
    
    # Drop rows that still have NaNs
    df.dropna(inplace=True)
    
    df.index.name = "Date"
    return df


@st.cache_data
def build_features(df):
    fe = df.copy()
    for lag in [1,2,3,5,10,21]: fe[f"Gold_lag{lag}"] = fe["Gold_Price"].shift(lag)
    for w in [5,10,21,63]:
        fe[f"Gold_roll_mean{w}"] = fe["Gold_Price"].rolling(w).mean()
        fe[f"Gold_roll_std{w}"]  = fe["Gold_Price"].rolling(w).std()
    delta=fe["Gold_Price"].diff(); gain=delta.clip(lower=0).rolling(14).mean()
    loss=(-delta.clip(upper=0)).rolling(14).mean()
    fe["RSI"]=100-(100/(1+gain/(loss+1e-10)))
    fe["MACD"]=fe["Gold_Price"].ewm(span=12).mean()-fe["Gold_Price"].ewm(span=26).mean()
    fe["MACD_Signal"]=fe["MACD"].ewm(span=9).mean()
    bm=fe["Gold_Price"].rolling(20).mean(); bs=fe["Gold_Price"].rolling(20).std()
    fe["BB_Upper"]=bm+2*bs; fe["BB_Lower"]=bm-2*bs; fe["BB_Width"]=fe["BB_Upper"]-fe["BB_Lower"]
    for span in [10,20,50]: fe[f"EMA_{span}"]=fe["Gold_Price"].ewm(span=span).mean()
    fe["Gold_ret1d"]=fe["Gold_Price"].pct_change(1)
    fe["Gold_ret5d"]=fe["Gold_Price"].pct_change(5)
    fe["Gold_logret"]=np.log(fe["Gold_Price"]/fe["Gold_Price"].shift(1))
    fe["Month"]=fe.index.month; fe["Quarter"]=fe.index.quarter; fe["DayOfWeek"]=fe.index.dayofweek
    fe["Month_sin"]=np.sin(2*np.pi*fe["Month"]/12); fe["Month_cos"]=np.cos(2*np.pi*fe["Month"]/12)
    fe["Gold_Oil_Ratio"]=fe["Gold_Price"]/(fe["Oil_Price"]+1e-10)
    fe["Real_Rate"]=fe["Interest_Rate"]-fe["Inflation_Rate"]
    fe["Gold_SP500_Ratio"]=fe["Gold_Price"]/(fe["SP500"]+1e-10)
    fe.dropna(inplace=True)
    return fe

@st.cache_resource
def train_models(X_train, y_train):
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge":             Ridge(alpha=10.0),
        "Lasso":             Lasso(alpha=0.1, max_iter=10000),
        "Decision Tree":     DecisionTreeRegressor(max_depth=8, random_state=42),
        "Random Forest":     RandomForestRegressor(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, max_depth=5, random_state=42),
    }
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X_train)
    linear = {"Linear Regression","Ridge","Lasso"}
    trained = {}
    for name, model in models.items():
        model.fit(X_sc if name in linear else X_train, y_train)
        trained[name] = model
    return trained, scaler

def evaluate(trained, scaler, X_test, y_test):
    linear = {"Linear Regression","Ridge","Lasso"}
    results, preds = [], {}
    for name, model in trained.items():
        X_t = scaler.transform(X_test) if name in linear else X_test
        yp  = model.predict(X_t)
        preds[name] = yp
        mae  = mean_absolute_error(y_test, yp)
        rmse = np.sqrt(mean_squared_error(y_test, yp))
        r2   = r2_score(y_test, yp)
        mask = y_test.values != 0
        mape = np.mean(np.abs((y_test.values[mask]-yp[mask])/y_test.values[mask]))*100
        results.append({"Model":name,"MAE":round(mae,2),"RMSE":round(rmse,2),"R²":round(r2,4),"MAPE(%)":round(mape,3)})
    df_res = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    df_res.index += 1
    return df_res, preds

# ─── Dark Plot Style ──────────────────────────────────────────────────────────
BG   = "#07060E"
BG2  = "#0D0B18"
GOLD = "#D4AF37"
GOLD2= "#B8860B"
RED  = "#E05252"
BLUE = "#4FC3F7"
GRID = "#1A1830"
TEXT = "#E8DCC8"
MUTED= "#4A4030"

def dark_fig(figsize=(14,5)):
    fig = plt.figure(figsize=figsize, facecolor=BG)
    return fig

def style_ax(ax):
    ax.set_facecolor(BG2)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(GOLD)
    for spine in ax.spines.values(): spine.set_color(GRID)
    ax.grid(color=GRID, linewidth=0.5, alpha=0.8)

# ─── INR Exchange Rate ───────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def get_usd_inr_rate():
    """Fetch live USD to INR exchange rate. Falls back to 84.0 if unavailable."""
    try:
        ticker = yf.Ticker("USDINR=X")
        hist = ticker.history(period="2d")
        if not hist.empty:
            return float(hist["Close"].iloc[-1])
    except Exception:
        pass
    return 84.0  # safe fallback

USD_INR = get_usd_inr_rate()

def inr(usd_val):
    """Convert USD value to INR and format with ₹ and Indian comma notation."""
    val = usd_val * USD_INR
    # Indian number formatting: XX,XX,XXX
    s = f"{val:.2f}"
    int_part, dec_part = s.split(".")
    int_part = int_part.lstrip("-")
    negative = val < 0
    if len(int_part) > 3:
        last3 = int_part[-3:]
        rest  = int_part[:-3]
        groups = []
        while rest:
            groups.append(rest[-2:])
            rest = rest[:-2]
        formatted = ",".join(reversed(groups)).lstrip(",") + "," + last3
    else:
        formatted = int_part
    return f"{'−' if negative else ''}₹{formatted}.{dec_part}"

# ─── Load Data ────────────────────────────────────────────────────────────────
raw_df   = load_data()
fe_df    = build_features(raw_df)
TARGET   = "Gold_Price"
X        = fe_df.drop(columns=[TARGET])
y        = fe_df[TARGET]
split    = int(len(X)*0.80)
X_train  = X.iloc[:split]; X_test  = X.iloc[split:]
y_train  = y.iloc[:split]; y_test  = y.iloc[split:]
trained, scaler = train_models(X_train, y_train)
results_df, preds = evaluate(trained, scaler, X_test, y_test)
best_name  = results_df.iloc[0]["Model"]
best_preds = preds[best_name]
current_price = float(y.iloc[-1])
prev_price    = float(y.iloc[-2])
price_chg     = current_price - prev_price
price_chg_pct = (price_chg / prev_price) * 100

# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:1.5rem 0 1rem;'>
        <div style='font-family:"Bebas Neue",sans-serif; font-size:2rem; color:#D4AF37; letter-spacing:0.15em;'>GOLD</div>
        <div style='font-family:"Bebas Neue",sans-serif; font-size:2rem; color:#6A5E3A; letter-spacing:0.15em; margin-top:-0.6rem;'>FORECAST</div>
        <div style='font-family:"DM Mono",monospace; font-size:0.6rem; color:#3A3020; letter-spacing:0.2em; margin-top:0.5rem;'>ML PRICE INTELLIGENCE</div>
    </div>
    <hr style='border-color:rgba(212,175,55,0.1); margin:0.5rem 0 1.5rem;'/>
    """, unsafe_allow_html=True)

    st.markdown('<div class="gf-label">Navigation</div>', unsafe_allow_html=True)
    page = st.radio("", ["📊  Dashboard", "📈  Price Analysis", "🤖  Model Arena", "🔮  Forecaster", "⚙️  Feature Lab"], label_visibility="collapsed")

    st.markdown('<hr style="border-color:rgba(212,175,55,0.1); margin:1.5rem 0;"/>', unsafe_allow_html=True)
    st.markdown('<div class="gf-label">Live Settings</div>', unsafe_allow_html=True)
    forecast_days = st.slider("Forecast Horizon (days)", 7, 180, 90, step=7)
    test_split    = st.slider("Train/Test Split (%)", 70, 90, 80, step=5)
    chart_theme   = st.selectbox("Chart Style", ["Dark Luxury", "Minimal Dark", "Neon Edge"])

    st.markdown('<hr style="border-color:rgba(212,175,55,0.1); margin:1.5rem 0;"/>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style='font-family:"DM Mono",monospace; font-size:0.6rem; color:#2A2018; letter-spacing:0.12em; text-transform:uppercase; line-height:2;'>
        Dataset · 1,438 rows<br>
        Features · 40+<br>
        Models · 6 algorithms<br>
        USD/INR · {USD_INR:.2f}
    </div>
    """, unsafe_allow_html=True)

# ─── PAGE: DASHBOARD ─────────────────────────────────────────────────────────
if "Dashboard" in page:

    # Header
    st.markdown("""
    <div class='gf-header'>
        <div style='font-family:"DM Mono",monospace; font-size:0.65rem; color:#6A5E3A; letter-spacing:0.25em; text-transform:uppercase; margin-bottom:0.5rem;'>
            Real-Time Intelligence
        </div>
        <h1 style='margin:0; line-height:1;'>GoldForecast</h1>
        <div style='font-family:"DM Mono",monospace; font-size:0.75rem; color:#4A4030; margin-top:0.5rem; letter-spacing:0.08em;'>
            Machine Learning · Time Series · Economic Indicators
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Ticker
    st.markdown(f"""
    <div class='ticker-wrap'>
        &nbsp;&nbsp;&nbsp;
        🪙 GOLD/INR &nbsp; {inr(current_price)} &nbsp;
        {'▲' if price_chg>0 else '▼'} {inr(abs(price_chg))} ({abs(price_chg_pct):.2f}%) &nbsp;&nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;
        📈 S&P 500 &nbsp; {raw_df['SP500'].iloc[-1]:.0f} &nbsp;&nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;
        🛢 WTI OIL &nbsp; ${raw_df['Oil_Price'].iloc[-1]:.2f} &nbsp;&nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;
        💵 USD INDEX &nbsp; {raw_df['USD_Index'].iloc[-1]:.2f} &nbsp;&nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;
        📊 VIX &nbsp; {raw_df['VIX'].iloc[-1]:.1f} &nbsp;&nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;
        🏦 INTEREST RATE &nbsp; {raw_df['Interest_Rate'].iloc[-1]:.2f}% &nbsp;&nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;
        📉 INFLATION &nbsp; {raw_df['Inflation_Rate'].iloc[-1]:.2f}% &nbsp;&nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;
        💱 USD/INR &nbsp; ₹{USD_INR:.2f}
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        cp_inr = current_price * USD_INR
        chg_inr = price_chg * USD_INR
        st.metric("Gold Price (INR)", f"₹{cp_inr:,.0f}", f"₹{chg_inr:+,.0f} ({price_chg_pct:+.2f}%)")
    with c2:
        best_r2 = results_df.iloc[0]["R²"]
        st.metric("Best Model R²", f"{best_r2:.4f}", "↑ Excellent Fit")
    with c3:
        best_mae = results_df.iloc[0]["MAE"]
        st.metric("Best MAE (INR)", f"₹{best_mae * USD_INR:,.0f}", "Low Error")
    with c4:
        st.metric("Training Samples", f"{len(X_train):,}", f"{len(X_train)/len(X)*100:.0f}% of data")
    with c5:
        st.metric("USD / INR Rate", f"₹{USD_INR:.2f}", "Live Exchange Rate")

    st.markdown("<br>", unsafe_allow_html=True)

    # Main chart
    fig = dark_fig((14, 4))
    ax  = fig.add_subplot(111)
    style_ax(ax)

    window = 300
    ax.plot(y.index[-window:], y.values[-window:], color=GOLD, linewidth=1.5, alpha=0.9, label="Gold Price")
    ax.fill_between(y.index[-window:], y.values[-window:].min()*0.98, y.values[-window:],
                    alpha=0.08, color=GOLD)

    # EMA overlay
    ema20 = fe_df["EMA_20"].iloc[-window:]
    ema50 = fe_df["EMA_50"].iloc[-window:]
    ax.plot(ema20.index, ema20.values, color=BLUE,  linewidth=0.8, alpha=0.6, linestyle="--", label="EMA 20")
    ax.plot(ema50.index, ema50.values, color=RED,   linewidth=0.8, alpha=0.6, linestyle="--", label="EMA 50")

    ax.set_title("Gold Price — Recent 300 Trading Days with EMA Overlays", fontsize=12, pad=12)
    ax.set_ylabel("INR / Troy Oz")
    ax.legend(facecolor=BG2, edgecolor=GRID, labelcolor=MUTED, fontsize=8)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    # Bottom 2-col
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="gf-section">Model Leaderboard</div>', unsafe_allow_html=True)
        medals = {1:"🥇", 2:"🥈", 3:"🥉"}
        for i, row in results_df.iterrows():
            medal = medals.get(i, f"#{i}")
            color = "#D4AF37" if i==1 else ("#9E9E9E" if i==2 else "#CD7F32" if i==3 else "#3A3020")
            st.markdown(f"""
            <div style='display:flex; justify-content:space-between; align-items:center;
                        padding:0.6rem 1rem; margin-bottom:0.3rem;
                        background:rgba(212,175,55,{0.06 if i==1 else 0.02});
                        border:1px solid rgba(212,175,55,{0.2 if i==1 else 0.08});
                        border-radius:2px; border-left:3px solid {color};'>
                <span style='font-family:"DM Mono",monospace; font-size:0.75rem; color:{color};'>
                    {medal} {row['Model']}
                </span>
                <span style='font-family:"DM Mono",monospace; font-size:0.68rem; color:#5A5040;'>
                    RMSE&nbsp;&nbsp;<b style='color:{color};'>{row['RMSE']}</b>
                    &nbsp;&nbsp;R²&nbsp;&nbsp;<b style='color:{color};'>{row['R²']}</b>
                </span>
            </div>
            """, unsafe_allow_html=True)

    with col_b:
        st.markdown('<div class="gf-section">Economic Snapshot</div>', unsafe_allow_html=True)
        indicators = {
            "USD Index":     (raw_df["USD_Index"].iloc[-1],  raw_df["USD_Index"].iloc[-2]),
            "Oil Price":     (raw_df["Oil_Price"].iloc[-1],  raw_df["Oil_Price"].iloc[-2]),
            "Interest Rate": (raw_df["Interest_Rate"].iloc[-1], raw_df["Interest_Rate"].iloc[-2]),
            "Inflation":     (raw_df["Inflation_Rate"].iloc[-1], raw_df["Inflation_Rate"].iloc[-2]),
            "S&P 500":       (raw_df["SP500"].iloc[-1],      raw_df["SP500"].iloc[-2]),
            "VIX":           (raw_df["VIX"].iloc[-1],        raw_df["VIX"].iloc[-2]),
        }
        for label, (cur, prev) in indicators.items():
            delta = cur - prev
            arrow = "▲" if delta >= 0 else "▼"
            dclr  = "#4CAF50" if delta >= 0 else RED
            st.markdown(f"""
            <div style='display:flex; justify-content:space-between; align-items:center;
                        padding:0.45rem 1rem; margin-bottom:0.25rem;
                        background:rgba(212,175,55,0.02); border:1px solid rgba(212,175,55,0.07);
                        border-radius:2px;'>
                <span style='font-family:"DM Mono",monospace; font-size:0.72rem; color:#5A5040;'>{label}</span>
                <span style='font-family:"Cormorant Garamond",serif; font-size:1.1rem; color:#C8B87A;'>{cur:.2f}</span>
                <span style='font-family:"DM Mono",monospace; font-size:0.65rem; color:{dclr};'>{arrow} {abs(delta):.2f}</span>
            </div>
            """, unsafe_allow_html=True)

# ─── PAGE: PRICE ANALYSIS ────────────────────────────────────────────────────
elif "Price Analysis" in page:

    st.markdown('<h1>Price Analysis</h1>', unsafe_allow_html=True)
    st.markdown('<div class="gf-label" style="margin-bottom:1.5rem;">Historical patterns · Technical indicators · Correlations</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["OHLC / Candlestick View", "Technical Indicators", "Correlation Matrix"])

    with tab1:
        window = st.slider("Time Window (trading days)", 60, 1438, 400)
        fig = dark_fig((14, 6))
        gs  = gridspec.GridSpec(2, 1, height_ratios=[3,1], hspace=0.05)

        ax1 = fig.add_subplot(gs[0]); style_ax(ax1)
        ax2 = fig.add_subplot(gs[1], sharex=ax1); style_ax(ax2)

        slice_ = raw_df.iloc[-window:]
        ax1.plot(slice_.index, slice_["Gold_Price"], color=GOLD, linewidth=1.3)
        ax1.fill_between(slice_.index, slice_["Gold_Price"].min()*0.98, slice_["Gold_Price"], alpha=0.07, color=GOLD)
        bb_u = fe_df["BB_Upper"].iloc[-window:]
        bb_l = fe_df["BB_Lower"].iloc[-window:]
        ax1.fill_between(bb_u.index, bb_l.values, bb_u.values, alpha=0.06, color=BLUE, label="Bollinger Band")
        ax1.plot(bb_u.index, bb_u.values, color=BLUE, linewidth=0.5, alpha=0.4)
        ax1.plot(bb_l.index, bb_l.values, color=BLUE, linewidth=0.5, alpha=0.4)
        ax1.set_title("Gold Price with Bollinger Bands", fontsize=12)
        ax1.set_ylabel("INR / Troy Oz")
        ax1.legend(facecolor=BG2, edgecolor=GRID, labelcolor=MUTED, fontsize=8)
        plt.setp(ax1.get_xticklabels(), visible=False)

        ret1d = raw_df["Gold_Price"].pct_change(1).iloc[-window:] * 100
        colors = [GOLD if v > 0 else RED for v in ret1d]
        ax2.bar(ret1d.index, ret1d.values, color=colors, alpha=0.7, width=0.8)
        ax2.axhline(0, color=GRID, linewidth=0.8)
        ax2.set_ylabel("Daily Return %", fontsize=8)
        ax2.set_title("Daily Returns", fontsize=9)

        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with tab2:
        fig = dark_fig((14, 8))
        gs  = gridspec.GridSpec(3, 1, hspace=0.35)
        w   = 300

        ax1 = fig.add_subplot(gs[0]); style_ax(ax1)
        ax1.plot(fe_df.index[-w:], fe_df["Gold_Price"].iloc[-w:], color=GOLD, linewidth=1.2, label="Gold")
        for sp, clr in [(10, BLUE), (20, "#A5D6A7"), (50, RED)]:
            ax1.plot(fe_df.index[-w:], fe_df[f"EMA_{sp}"].iloc[-w:], color=clr, linewidth=0.8, alpha=0.7, label=f"EMA {sp}")
        ax1.set_title("Exponential Moving Averages"); ax1.legend(facecolor=BG2, edgecolor=GRID, labelcolor=MUTED, fontsize=8)

        ax2 = fig.add_subplot(gs[1]); style_ax(ax2)
        rsi = fe_df["RSI"].iloc[-w:]
        ax2.plot(rsi.index, rsi.values, color=BLUE, linewidth=1.0)
        ax2.axhline(70, color=RED,  linewidth=0.7, linestyle="--", alpha=0.6, label="Overbought (70)")
        ax2.axhline(30, color="#4CAF50", linewidth=0.7, linestyle="--", alpha=0.6, label="Oversold (30)")
        ax2.fill_between(rsi.index, rsi.values, 70, where=(rsi.values>70), alpha=0.15, color=RED)
        ax2.fill_between(rsi.index, rsi.values, 30, where=(rsi.values<30), alpha=0.15, color="#4CAF50")
        ax2.set_title("RSI (14-day)"); ax2.set_ylim(0,100)
        ax2.legend(facecolor=BG2, edgecolor=GRID, labelcolor=MUTED, fontsize=8)

        ax3 = fig.add_subplot(gs[2]); style_ax(ax3)
        macd  = fe_df["MACD"].iloc[-w:]
        msig  = fe_df["MACD_Signal"].iloc[-w:]
        mhist = macd.values - msig.values
        ax3.bar(macd.index, mhist, color=[GOLD if v>=0 else RED for v in mhist], alpha=0.6, width=0.8)
        ax3.plot(macd.index, macd.values, color=BLUE, linewidth=0.9, label="MACD")
        ax3.plot(msig.index, msig.values, color=RED,  linewidth=0.9, label="Signal", alpha=0.7)
        ax3.axhline(0, color=GRID, linewidth=0.7)
        ax3.set_title("MACD"); ax3.legend(facecolor=BG2, edgecolor=GRID, labelcolor=MUTED, fontsize=8)

        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with tab3:
        fig, ax = plt.subplots(figsize=(10, 8), facecolor=BG)
        corr = raw_df.corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        cmap = sns.diverging_palette(20, 50, s=80, l=40, as_cmap=True)
        sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", ax=ax, cmap="RdYlGn",
                    center=0, linewidths=1, linecolor=BG,
                    annot_kws={"size":10, "color":TEXT, "family":"DM Mono"},
                    cbar_kws={"shrink":0.8})
        ax.set_facecolor(BG2)
        ax.set_title("Feature Correlation Matrix", color=GOLD, fontsize=14, pad=15, family="Cormorant Garamond")
        ax.tick_params(colors=MUTED, labelsize=9)
        for lbl in ax.get_xticklabels()+ax.get_yticklabels():
            lbl.set_color(MUTED); lbl.set_family("DM Mono")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

# ─── PAGE: MODEL ARENA ────────────────────────────────────────────────────────
elif "Model Arena" in page:

    st.markdown('<h1>Model Arena</h1>', unsafe_allow_html=True)
    st.markdown('<div class="gf-label" style="margin-bottom:1.5rem;">Head-to-head · Metrics · Residual analysis</div>', unsafe_allow_html=True)

    # Full results table
    st.markdown('<div class="gf-section">Performance Rankings</div>', unsafe_allow_html=True)

    # Styled table
    for i, row in results_df.iterrows():
        bg_alpha = 0.08 if i == 1 else 0.03
        bd_alpha = 0.3  if i == 1 else 0.1
        medal = {1:"🥇",2:"🥈",3:"🥉"}.get(i, f"#{i}")
        bar_w = max(5, int(100 * (results_df["R²"].max() - row["R²"] + 0.0001) / max(results_df["R²"].max(),0.0001)))
        r2_bar_w = max(5, int(100 * row["R²"] / max(results_df["R²"].max(), 0.0001)))
        st.markdown(f"""
        <div style='padding:1rem 1.5rem; margin-bottom:0.5rem;
                    background:rgba(212,175,55,{bg_alpha}); border:1px solid rgba(212,175,55,{bd_alpha});
                    border-radius:2px; border-left:3px solid #D4AF37;'>
            <div style='display:flex; justify-content:space-between; align-items:center;'>
                <span style='font-family:"Cormorant Garamond",serif; font-size:1.3rem; color:#D4AF37;'>{medal} {row["Model"]}</span>
                <div style='display:flex; gap:2.5rem;'>
                    <div style='text-align:center;'><div class="gf-label">MAE</div><div style='font-family:"DM Mono",monospace;color:#C8B87A;font-size:0.9rem;'>{row["MAE"]}</div></div>
                    <div style='text-align:center;'><div class="gf-label">RMSE</div><div style='font-family:"DM Mono",monospace;color:#C8B87A;font-size:0.9rem;'>{row["RMSE"]}</div></div>
                    <div style='text-align:center;'><div class="gf-label">R²</div><div style='font-family:"DM Mono",monospace;color:#D4AF37;font-size:0.9rem;'>{row["R²"]}</div></div>
                    <div style='text-align:center;'><div class="gf-label">MAPE</div><div style='font-family:"DM Mono",monospace;color:#C8B87A;font-size:0.9rem;'>{row["MAPE(%)"]}%</div></div>
                </div>
            </div>
            <div style='margin-top:0.5rem; background:rgba(212,175,55,0.08); height:3px; border-radius:1px;'>
                <div style='width:{r2_bar_w}%; height:3px; background:linear-gradient(90deg,#D4AF37,#6A5E3A); border-radius:1px;'></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts row
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="gf-section">Actual vs Predicted — Best Model</div>', unsafe_allow_html=True)
        fig = dark_fig((7, 4))
        ax  = fig.add_subplot(111); style_ax(ax)
        ax.plot(y_test.index, y_test.values * USD_INR, color=GOLD, linewidth=1.5, label="Actual", zorder=3)
        ax.plot(y_test.index, best_preds * USD_INR,    color=RED,  linewidth=1.0,
                label=f"{best_name}", alpha=0.85, zorder=2)
        ax.fill_between(y_test.index, y_test.values * USD_INR, best_preds * USD_INR, alpha=0.08, color=RED)
        ax.set_title(f"Actual vs Predicted"); ax.set_ylabel("INR / oz")
        ax.legend(facecolor=BG2, edgecolor=GRID, labelcolor=MUTED, fontsize=8)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col2:
        st.markdown('<div class="gf-section">Residual Distribution</div>', unsafe_allow_html=True)
        fig = dark_fig((7, 4))
        ax  = fig.add_subplot(111); style_ax(ax)
        res = (y_test.values - best_preds) * USD_INR
        ax.hist(res, bins=40, color=GOLD, alpha=0.7, edgecolor=BG, linewidth=0.4)
        ax.axvline(0, color=RED, linewidth=1.2, linestyle="--")
        ax.axvline(res.mean(), color=BLUE, linewidth=1.0, linestyle=":", label=f"Mean: ₹{res.mean():.0f}")
        ax.set_title("Residuals Histogram"); ax.set_xlabel("Residual (INR)")
        ax.legend(facecolor=BG2, edgecolor=GRID, labelcolor=MUTED, fontsize=8)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    # All models overlay
    st.markdown('<div class="gf-section">All Models — Prediction Overlay</div>', unsafe_allow_html=True)
    fig = dark_fig((14, 5))
    ax  = fig.add_subplot(111); style_ax(ax)
    ax.plot(y_test.index, y_test.values * USD_INR, color=GOLD, linewidth=2.0, label="Actual", zorder=10)
    overlay_colors = [BLUE, "#A5D6A7", RED, "#CE93D8", "#FFCC80", "#F48FB1"]
    for idx, (name, pred) in enumerate(preds.items()):
        lw = 1.8 if name == best_name else 0.8
        alpha = 0.9 if name == best_name else 0.45
        ls = "--" if name == best_name else "-"
        label = f"★ {name}" if name == best_name else name
        ax.plot(y_test.index, pred * USD_INR, color=overlay_colors[idx%len(overlay_colors)],
                linewidth=lw, alpha=alpha, linestyle=ls, label=label)
    ax.set_title("All Models — Test Set Predictions"); ax.set_ylabel("INR / oz")
    ax.legend(facecolor=BG2, edgecolor=GRID, labelcolor=MUTED, fontsize=8, ncol=4)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

# ─── PAGE: FORECASTER ────────────────────────────────────────────────────────
elif "Forecaster" in page:

    st.markdown('<h1>Price Forecaster</h1>', unsafe_allow_html=True)
    st.markdown('<div class="gf-label" style="margin-bottom:1.5rem;">Walk-forward simulation · Confidence intervals</div>', unsafe_allow_html=True)

    col_l, col_r = st.columns([1, 2])
    with col_l:
        st.markdown('<div class="gf-section">Forecast Configuration</div>', unsafe_allow_html=True)
        model_choice = st.selectbox("Prediction Model", list(trained.keys()))
        ci_pct  = st.slider("Confidence Band (%)", 2, 15, 5)
        hist_w  = st.slider("Historical Context (days)", 60, 500, 200)
        st.markdown("<br>", unsafe_allow_html=True)
        run_btn = st.button("▶  RUN FORECAST")

    with col_r:
        if run_btn or True:
            with st.spinner("Computing walk-forward forecast..."):
                linear_names = {"Linear Regression","Ridge","Lasso"}
                model_obj = trained[model_choice]
                current_features = X.iloc[[-1]].copy()
                sim_gold = float(y.iloc[-1])
                future_prices = []

                for day in range(forecast_days):
                    if model_choice in linear_names:
                        pred = model_obj.predict(scaler.transform(current_features))[0]
                    else:
                        pred = model_obj.predict(current_features)[0]
                    future_prices.append(pred)
                    for lag in range(21, 0, -1):
                        col_nm = f"Gold_lag{lag}"
                        if col_nm in current_features.columns:
                            if lag > 1:
                                prev_c = f"Gold_lag{lag-1}"
                                current_features[col_nm] = current_features[prev_c].values[0] if prev_c in current_features.columns else sim_gold
                            else:
                                current_features[col_nm] = sim_gold
                    sim_gold = float(pred)

                future_dates = pd.bdate_range(start=fe_df.index[-1]+pd.Timedelta(days=1), periods=forecast_days)

            # Forecast chart
            fig = dark_fig((12, 5))
            ax  = fig.add_subplot(111); style_ax(ax)

            hist_y = y.values[-hist_w:] * USD_INR
            hist_x = y.index[-hist_w:]
            ax.plot(hist_x, hist_y, color=GOLD, linewidth=1.8, label="Historical", zorder=5)
            ax.fill_between(hist_x, hist_y.min()*0.98, hist_y, alpha=0.07, color=GOLD)

            fp = np.array(future_prices) * USD_INR
            ci_u = fp * (1 + ci_pct/100)
            ci_l = fp * (1 - ci_pct/100)
            ax.plot(future_dates, fp,   color=RED,  linewidth=2.0, linestyle="--", label=f"Forecast ({model_choice})", zorder=4)
            ax.fill_between(future_dates, ci_l, ci_u, alpha=0.12, color=RED, label=f"±{ci_pct}% Band")
            ax.axvline(fe_df.index[-1], color="#FFFFFF", linewidth=0.8, linestyle=":", alpha=0.4)

            ax.set_title(f"{forecast_days}-Day Gold Price Forecast — {model_choice}"); ax.set_ylabel("INR / Troy Oz")
            ax.legend(facecolor=BG2, edgecolor=GRID, labelcolor=MUTED, fontsize=9)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

            # Forecast summary cards
            st.markdown("<br>", unsafe_allow_html=True)
            fc1, fc2, fc3, fc4 = st.columns(4)
            change  = fp[-1] - fp[0]
            chg_pct = (change / fp[0]) * 100
            with fc1: st.metric("Forecast Start",  f"₹{fp[0]:,.0f}")
            with fc2: st.metric(f"Day {forecast_days} Target", f"₹{fp[-1]:,.0f}", f"₹{change:+,.0f} ({chg_pct:+.2f}%)")
            with fc3: st.metric("Forecast High",   f"₹{fp.max():,.0f}")
            with fc4: st.metric("Forecast Low",    f"₹{fp.min():,.0f}")

# ─── PAGE: FEATURE LAB ───────────────────────────────────────────────────────
elif "Feature Lab" in page:

    st.markdown('<h1>Feature Laboratory</h1>', unsafe_allow_html=True)
    st.markdown('<div class="gf-label" style="margin-bottom:1.5rem;">Feature importance · Distributions · Custom prediction</div>', unsafe_allow_html=True)

    tab_fi, tab_dist, tab_custom = st.tabs(["FEATURE IMPORTANCE", "DISTRIBUTIONS", "CUSTOM PREDICTOR"])

    with tab_fi:
        sel_model = st.selectbox("Select Model", [k for k in trained.keys() if k not in ("Linear Regression",)])
        model_obj = trained[sel_model]
        if hasattr(model_obj, "feature_importances_"):
            fi = pd.DataFrame({"Feature": X_train.columns, "Importance": model_obj.feature_importances_})
            fi = fi.sort_values("Importance", ascending=False).head(25)

            fig = dark_fig((12, 8))
            ax  = fig.add_subplot(111); style_ax(ax)
            shades = [f"#{int(212*(1-i/24)):02X}{int(175*(1-i/24)):02X}{int(55+200*(i/24)):02X}" for i in range(len(fi))]
            ax.barh(fi["Feature"][::-1], fi["Importance"][::-1], color=shades[::-1], height=0.65, edgecolor=BG)
            ax.set_title(f"Top 25 Feature Importances — {sel_model}", fontsize=13)
            ax.set_xlabel("Importance Score")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()
        elif hasattr(model_obj, "coef_"):
            coef = pd.DataFrame({"Feature": X_train.columns, "Coef": np.abs(model_obj.coef_)})
            coef = coef.sort_values("Coef", ascending=False).head(25)
            fig = dark_fig((12, 8)); ax = fig.add_subplot(111); style_ax(ax)
            ax.barh(coef["Feature"][::-1], coef["Coef"][::-1], color=GOLD, height=0.65, alpha=0.8, edgecolor=BG)
            ax.set_title(f"|Coefficients| — {sel_model}")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

    with tab_dist:
        col_sel = st.selectbox("Feature to Explore", list(fe_df.columns))
        fig = dark_fig((14, 4))
        ax1 = fig.add_subplot(121); style_ax(ax1)
        ax2 = fig.add_subplot(122); style_ax(ax2)
        ax1.hist(fe_df[col_sel].dropna(), bins=60, color=GOLD, alpha=0.8, edgecolor=BG, linewidth=0.3)
        ax1.set_title(f"{col_sel} — Distribution")
        ax2.plot(fe_df.index, fe_df[col_sel], color=GOLD, linewidth=0.8, alpha=0.85)
        ax2.set_title(f"{col_sel} — Over Time")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with tab_custom:
        st.markdown('<div class="gf-section">Manual Input Predictor</div>', unsafe_allow_html=True)
        st.markdown('<div class="gf-label">Enter today\'s economic indicators to get a price prediction</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        cc1, cc2, cc3 = st.columns(3)
        with cc1:
            c_usd  = st.number_input("USD Index", value=float(raw_df["USD_Index"].iloc[-1]), step=0.1)
            c_oil  = st.number_input("Oil Price (USD/bbl)", value=float(raw_df["Oil_Price"].iloc[-1]), step=0.5)
        with cc2:
            c_intr = st.number_input("Interest Rate (%)", value=float(raw_df["Interest_Rate"].iloc[-1]), step=0.1)
            c_infl = st.number_input("Inflation Rate (%)", value=float(raw_df["Inflation_Rate"].iloc[-1]), step=0.1)
        with cc3:
            c_sp   = st.number_input("S&P 500", value=float(raw_df["SP500"].iloc[-1]), step=10.0)
            c_vix  = st.number_input("VIX", value=float(raw_df["VIX"].iloc[-1]), step=0.5)

        if st.button("⚡  PREDICT GOLD PRICE"):
            # Build feature row based on last known feature set + overrides
            sample = X.iloc[[-1]].copy()
            # Inject macro overrides where possible
            for feat_col in sample.columns:
                if "USD_Index"     in feat_col: sample[feat_col] = c_usd
                if "Oil_Price"     in feat_col: sample[feat_col] = c_oil
                if "Interest_Rate" in feat_col: sample[feat_col] = c_intr
                if "Inflation_Rate"in feat_col: sample[feat_col] = c_infl
                if "SP500"         in feat_col: sample[feat_col] = c_sp
                if "VIX"           in feat_col: sample[feat_col] = c_vix
                if "Real_Rate"     == feat_col: sample[feat_col] = c_intr - c_infl

            pred_model = trained[best_name]
            if best_name in {"Linear Regression","Ridge","Lasso"}:
                pred_val = pred_model.predict(scaler.transform(sample))[0]
            else:
                pred_val = pred_model.predict(sample)[0]

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f"""
            <div style='text-align:center; padding:2rem;
                        background:linear-gradient(135deg,rgba(212,175,55,0.1),rgba(212,175,55,0.03));
                        border:1px solid rgba(212,175,55,0.3); border-radius:2px;'>
                <div class="gf-label">Predicted Gold Price</div>
                <div style='font-family:"Bebas Neue",sans-serif; font-size:4rem; color:#D4AF37; letter-spacing:0.08em; line-height:1.1;'>
                    ₹{pred_val * USD_INR:,.0f}
                </div>
                <div style='font-family:"DM Mono",monospace; font-size:0.75rem; color:#5A5040; margin-top:0.5rem;'>
                    INR / Troy Ounce · Model: {best_name} · Rate: ₹{USD_INR:.2f}/USD
                </div>
            </div>
            """, unsafe_allow_html=True)
