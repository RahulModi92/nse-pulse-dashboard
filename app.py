
import time, json, math
import requests
import pandas as pd
import numpy as np
import yfinance as yf
import streamlit as st

st.set_page_config(page_title="NSE Market Pulse — Hidden Stage Detection", layout="wide")

INDEX_TICKER = "^NSEI"  # Yahoo NIFTY50
SECTOR_INDEX_NAMES = [
    "NIFTY BANK","NIFTY IT","NIFTY FMCG","NIFTY PHARMA","NIFTY AUTO",
    "NIFTY REALTY","NIFTY METAL","NIFTY ENERGY","NIFTY MEDIA","NIFTY INFRA","NIFTY PSU BANK"
]

SENS = {
    "Conservative": {"mcc_z":2.2, "sync":0.65, "seeds":3, "stall_sync":0.60},
    "Moderate":     {"mcc_z":1.8, "sync":0.55, "seeds":2, "stall_sync":0.55},
    "Aggressive":   {"mcc_z":1.3, "sync":0.45, "seeds":1, "stall_sync":0.50},
}

st.sidebar.title("Controls")
sensitivity = st.sidebar.selectbox("Signal sensitivity", list(SENS.keys()), index=1)
refresh_secs = st.sidebar.slider("Auto-refresh (seconds)", 30, 120, 60)
show_diag = st.sidebar.checkbox("Show diagnostics", value=True)
st.sidebar.caption("Data: NSE public JSON (free) + Yahoo fallback.")

NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.nseindia.com/",
    "Cache-Control": "no-cache"
}

@st.cache_data(ttl=30, show_spinner=False)
def nse_get_equity_stockIndices(index_name: str):
    url = "https://www.nseindia.com/api/equity-stockIndices"
    params = {"index": index_name}
    try:
        r = requests.get(url, params=params, headers=NSE_HEADERS, timeout=10)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None

def parse_constituents(j):
    rows = []
    if not j or "data" not in j: 
        return pd.DataFrame(columns=["symbol","lastPrice","prevClose","pChange","volume","turnover","sector"])
    for d in j.get("data", []):
        sym = d.get("symbol") or d.get("symbolName") or d.get("identifier") or ""
        lp  = d.get("lastPrice") or d.get("last") or d.get("ltp") or None
        pc  = d.get("pChange") if "pChange" in d else d.get("perChange") if "perChange" in d else None
        prc = d.get("previousClose") or d.get("prevClose") or None
        vol = d.get("totalTradedVolume") or d.get("volume") or None
        tov = d.get("totalTradedValue") or d.get("turnover") or None
        sec = d.get("industry") or d.get("sector") or ""
        def tofloat(x):
            try:
                if isinstance(x, str): x = x.replace(",","")
                return float(x)
            except: return np.nan
        rows.append({
            "symbol": sym,
            "lastPrice": tofloat(lp),
            "prevClose": tofloat(prc),
            "pChange": tofloat(pc),
            "volume": tofloat(vol),
            "turnover": tofloat(tov),
            "sector": sec
        })
    return pd.DataFrame(rows)

@st.cache_data(ttl=30, show_spinner=False)
def get_index_constituents(index_name: str) -> pd.DataFrame:
    j = nse_get_equity_stockIndices(index_name)
    return parse_constituents(j)

@st.cache_data(ttl=45, show_spinner=False)
def fetch_index_series():
    try:
        df = yf.download(INDEX_TICKER, period="1d", interval="1m", progress=False, auto_adjust=False, threads=True)
        if df is None or df.empty: return None
        df["ret"] = df["Close"].pct_change().fillna(0.0)
        return df
    except Exception:
        return None

st.markdown("### NSE Market Pulse — Hidden Stage Detection (Free)")

with st.spinner("Fetching NIFTY 500 snapshot from NSE..."):
    nifty500_df = get_index_constituents("NIFTY 500")
    if nifty500_df.empty:
        st.warning("Could not fetch NIFTY 500 from NSE right now. Falling back to a small demo universe (NIFTY 50 subset).")
        tickers = ["RELIANCE.NS","TCS.NS","HDFCBANK.NS","ICICIBANK.NS","INFY.NS","ITC.NS","SBIN.NS","BHARTIARTL.NS","LT.NS","AXISBANK.NS"]
        data = yf.download(tickers=" ".join(tickers), period="1d", interval="1m", group_by='ticker', progress=False, threads=True, auto_adjust=False)
        last = {}
        for t in tickers:
            df = data[t].dropna()
            last[t] = (df['Close'].iloc[-1] - df['Close'].iloc[-2]) / df['Close'].iloc[-2] * 100 if len(df)>=2 else 0.0
        nifty500_df = pd.DataFrame({"symbol": list(last.keys()), "pChange": list(last.values())})
        nifty500_df["sector"] = ""

total = len(nifty500_df)
adv = int((nifty500_df["pChange"]>0).sum())
dec = int((nifty500_df["pChange"]<0).sum())
eqw_change = nifty500_df["pChange"].replace([np.inf,-np.inf], np.nan).dropna().mean()

hist = st.session_state.get("breadth_hist", [])
hist.append({"ts": time.time(), "adv": adv, "dec": dec, "total": total, "eqw": eqw_change})
hist = hist[-120:]
st.session_state["breadth_hist"] = hist
hist_df = pd.DataFrame(hist)

if not hist_df.empty:
    net = (hist_df["adv"] - hist_df["dec"]).astype(float)
    ema_short = net.ewm(span=19, adjust=False).mean()
    ema_long  = net.ewm(span=39, adjust=False).mean()
    mcc = ema_short - ema_long
    mcc_z = (mcc - mcc.rolling(50).mean()) / (mcc.rolling(50).std() + 1e-9)
    mcc_z_last = float(mcc_z.iloc[-1]) if not mcc_z.isna().all() else 0.0
else:
    mcc_z_last = 0.0

def sector_summary():
    out = []
    seeds_cyc = 0
    up_count = 0
    for name in SECTOR_INDEX_NAMES:
        df = get_index_constituents(name)
        if df.empty:
            out.append({"Sector": name, "AD_pct": np.nan, "Avg_pChange": np.nan})
            continue
        cnt = len(df)
        advs = int((df["pChange"]>0).sum())
        ad_pct = (advs/cnt*100.0) if cnt>0 else np.nan
        avg = df["pChange"].replace([np.inf,-np.inf], np.nan).dropna().mean()
        out.append({"Sector": name.replace("NIFTY ",""), "AD_pct": ad_pct, "Avg_pChange": avg})
        if avg>0: up_count += 1
        if any(k in name.upper() for k in ["BANK","AUTO","METAL","ENERGY","REALTY","INFRA"]):
            if avg>0: seeds_cyc += 1
    return pd.DataFrame(out), up_count, seeds_cyc

with st.spinner("Fetching sector constituents..."):
    sec_df, sectors_up, cyc_seeds = sector_summary()
sync_ratio = sectors_up / max(1, len(SECTOR_INDEX_NAMES))

idx_df = fetch_index_series()
index_ret_bar = float(idx_df["ret"].iloc[-1]) if idx_df is not None and len(idx_df)>=1 else 0.0
ew_over_cw = (eqw_change/100.0) - index_ret_bar

thr = SENS[sensitivity]
thrust = (mcc_z_last > thr["mcc_z"]) and (sync_ratio >= thr["sync"])
rev_brew = ((adv - dec) > 0) and (ew_over_cw > 0) and (cyc_seeds >= thr["seeds"])
if idx_df is not None and len(idx_df)>=6 and len(hist_df)>=6:
    idx_slope = (idx_df["Close"].iloc[-1] - idx_df["Close"].iloc[-6]) / max(1e-9, idx_df["Close"].iloc[-6])
    mcc_slope = (mcc_z_last - float((mcc_z if 'mcc_z' in locals() else pd.Series([0])).iloc[-6])) if len(hist_df)>=6 else 0.0
else:
    idx_slope, mcc_slope = 0.0, 0.0
stall = (idx_slope > 0) and (mcc_slope <= 0) and (sync_ratio < thr["stall_sync"])
dist = (index_ret_bar >= -0.001) and (ew_over_cw < 0) and ((adv - dec) <= 0)

if thrust:
    stage, reason = "THRUST", "Momentum & synchronized breadth jump"
elif stall:
    stage, reason = "STALL", "Price up but breadth momentum stalling; sync weak"
elif dist:
    stage, reason = "DISTRIBUTION", "Index masking weakness (EW<CW & breadth \u2264 0)"
elif rev_brew:
    stage, reason = "REVERSAL BREWING", "Breadth flips positive; EW leading; cyclical seeds"
elif (adv - dec) < -0.3*total:
    stage, reason = "SHOCK", "Broad negative participation"
else:
    stage, reason = "CONTROLLED", "Steady participation, no strong signal"

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("Stage", stage, help=reason)
with c2:
    st.metric("Adv / Dec", f"{adv} / {dec}", delta=f"{(adv/max(1,total))*100:.1f}% adv")
with c3:
    st.metric("EW - CW (bar)", f"{ew_over_cw*100:.2f}%")
with c4:
    st.metric("Sector sync", f"{sectors_up}/{len(SECTOR_INDEX_NAMES)} ({sync_ratio*100:.0f}%)")

st.caption(f"Sensitivity: {sensitivity}  |  NIFTY500 symbols: {total}  |  Auto-refresh: {refresh_secs}s")

st.divider()

st.markdown("#### Sector Heatmap (A/D %, Avg pChange)")
if not sec_df.empty:
    show = sec_df.sort_values("AD_pct", ascending=False).reset_index(drop=True)
    st.dataframe(show.style.format({"AD_pct":"{:.0f}%","Avg_pChange":"{:+.2f}"}), use_container_width=True)
else:
    st.info("Sector data unavailable from NSE at the moment.")

st.divider()

st.markdown("#### Index vs Breadth")
if idx_df is not None and not hist_df.empty:
    c1, c2 = st.columns([2,3])
    with c1:
        idx_chg = (idx_df["Close"].iloc[-1] - idx_df["Close"].iloc[0]) / idx_df["Close"].iloc[0] * 100
        adl_chg = ( (hist_df['adv']-hist_df['dec']).iloc[-1] - (hist_df['adv']-hist_df['dec']).iloc[0] ) / max(1, total) * 100
        st.write(f"NIFTY50: **{idx_chg:.2f}%** | Net breadth: **{adl_chg:.2f}%**")
        st.write(f"McClellan z: **{mcc_z_last:.2f}** | Seeds (cyclical): **{cyc_seeds}**")
    with c2:
        st.write(reason)
else:
    st.info("Index or breadth history not available yet.")

if show_diag:
    st.divider()
    st.markdown("#### Diagnostics")
    st.write(pd.DataFrame({
        "Metric":["mcc_z","sync_ratio","cyc_seeds","ew_over_cw","idx_slope","mcc_slope"],
        "Value":[mcc_z_last, sync_ratio, cyc_seeds, ew_over_cw, idx_slope, mcc_slope],
        "Threshold":[SENS[sensitivity]['mcc_z'], SENS[sensitivity]['sync'], SENS[sensitivity]['seeds'], 0.0, SENS[sensitivity]['stall_sync'], 0.0]
    }))

# Auto-refresh loop
place = st.empty()
place.info("Auto-refresher active. This page will refresh automatically.")
time.sleep(refresh_secs)
st.experimental_rerun()
