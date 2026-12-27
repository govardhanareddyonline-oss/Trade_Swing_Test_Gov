#!/usr/bin/env python3
"""
Supertrend (10,3) + EMA 23 — Green-Regime Highest-Value & Flat-ST Breakout Dashboard
Monitors ALL stocks from:
  https://chartink.com/screener/supertrend-flat-green-side-15-up-from-52-week-low

Core Rules:
  1. Green Supertrend Starting Point: Finds the exact bar where the current
     GREEN Supertrend started (flipped from Red to Green).
  2. Reference Highest Candle Value: Takes the highest candle High from that
     Green Supertrend starting point up to the prior candle (e.g. 1663 on VDC).
  3. Flat Supertrend Check:
       - 5/5 Days Horizontal Green ST -> SWING (5/5)
       - 3 or 4 Days Horizontal Green ST -> Ready for swing in few days
  4. UP / BUY Verification:
       - Only marked as UP (CROSSED — NEED TO BUY) when:
           (a) Flat Green Supertrend has started,
           (b) Latest candle CROSSED the Green-ST Reference Highest Value, AND
           (c) Candle is on top of BOTH Supertrend (10,3) and EMA 23.
       - Otherwise marked as WAIT (if above ST & EMA 23 but not yet crossed)
         or DOWN (if below ST or EMA 23).
"""

import html
import math
import os
import re
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from bs4 import BeautifulSoup

# ==============================================================================
# PAGE SETUP & CONSTANTS
# ==============================================================================
st.set_page_config(
    page_title="Green-ST Breakout Memory & Flat Swing Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CHARTINK_URL = (
    "https://chartink.com/screener/"
    "supertrend-flat-green-side-15-up-from-52-week-low"
)
CHARTINK_PROCESS_URL = "https://chartink.com/screener/process"

FALLBACK_SCAN_CLAUSE = (
    "( {cash} ( "
    "latest close > latest supertrend( 10 , 3 ) and "
    "latest supertrend( 10 , 3 ) = 1 day ago supertrend( 10 , 3 ) and "
    "1 day ago supertrend( 10 , 3 ) = 2 days ago supertrend( 10 , 3 ) and "
    "market cap >= 2000 and "
    "latest close > 1 day ago min( 252 , latest low ) * 1.15 "
    ") )"
)

IST = timezone(timedelta(hours=5, minutes=30))
YF_CHUNK_SIZE = 50


# ==============================================================================
# 1. TECHNICAL INDICATORS (Exact Wilder RMA Supertrend + EMA 23)
# ==============================================================================
def wilder_rma(series: pd.Series, length: int) -> pd.Series:
    vals = series.to_numpy(dtype=float)
    rma = np.full(len(vals), np.nan, dtype=float)
    valid = np.where(~np.isnan(vals))[0]
    if len(valid) == 0 or valid[0] + length > len(vals):
        return pd.Series(rma, index=series.index)

    start = valid[0]
    rma[start + length - 1] = np.mean(vals[start : start + length])
    alpha = 1.0 / length
    for i in range(start + length, len(vals)):
        rma[i] = alpha * vals[i] + (1.0 - alpha) * rma[i - 1]
    return pd.Series(rma, index=series.index)


def compute_supertrend(
    df: pd.DataFrame, period: int = 10, factor: float = 3.0
) -> tuple[pd.Series, pd.Series]:
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)
    prev_close = close.shift(1)

    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = wilder_rma(tr, period)

    hl2 = (high + low) / 2.0
    upper_basic = (hl2 + factor * atr).to_numpy()
    lower_basic = (hl2 - factor * atr).to_numpy()
    c = close.to_numpy()

    n = len(df)
    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    st_val = np.full(n, np.nan)
    direction = np.full(n, np.nan)  # -1 = Green (Uptrend), 1 = Red (Downtrend)

    valid = np.where(~np.isnan(upper_basic))[0]
    if len(valid) == 0:
        return (
            pd.Series(st_val, index=df.index),
            pd.Series(direction, index=df.index),
        )

    start = valid[0]
    upper[start] = upper_basic[start]
    lower[start] = lower_basic[start]
    direction[start] = -1 if c[start] >= lower[start] else 1
    st_val[start] = lower[start] if direction[start] == -1 else upper[start]

    for i in range(start + 1, n):
        lower[i] = (
            lower_basic[i]
            if (lower_basic[i] > lower[i - 1] or c[i - 1] < lower[i - 1])
            else lower[i - 1]
        )
        upper[i] = (
            upper_basic[i]
            if (upper_basic[i] < upper[i - 1] or c[i - 1] > upper[i - 1])
            else upper[i - 1]
        )
        if st_val[i - 1] == upper[i - 1]:
            direction[i] = -1 if c[i] > upper[i] else 1
        else:
            direction[i] = 1 if c[i] < lower[i] else -1

        st_val[i] = lower[i] if direction[i] == -1 else upper[i]

    return (
        pd.Series(st_val, index=df.index),
        pd.Series(direction, index=df.index),
    )


def flat_streak_at(
    st_vals: np.ndarray, st_dirs: np.ndarray, end_idx: int
) -> int:
    """Counts consecutive horizontal green Supertrend bars ending at end_idx."""
    if end_idx < 0 or np.isnan(st_vals[end_idx]) or st_dirs[end_idx] >= 0:
        return 0
    ref = float(st_vals[end_idx])
    tol = max(0.05, ref * 0.0005)
    cnt = 0
    for i in range(end_idx, -1, -1):
        if (
            not np.isnan(st_vals[i])
            and st_dirs[i] < 0
            and abs(st_vals[i] - ref) <= tol
        ):
            cnt += 1
        else:
            break
    return cnt


def find_green_regime_start(st_dirs: np.ndarray) -> int:
    """
    Finds the starting index where the current GREEN Supertrend began
    (walk backward from latest bar while direction < 0).
    Returns -1 if the latest bar is not Green.
    """
    n = len(st_dirs)
    if n == 0 or np.isnan(st_dirs[-1]) or st_dirs[-1] >= 0:
        return -1
    idx = n - 1
    while idx > 0 and not np.isnan(st_dirs[idx - 1]) and st_dirs[idx - 1] < 0:
        idx -= 1
    return idx



def detect_fresh_green_flat_cross(
    df: pd.DataFrame,
    st_vals: np.ndarray,
    st_dirs: np.ndarray,
    green_start_idx: int,
    min_flat_days: int = 3,
    cross_mode: str = "Candle Close > Ref High (Confirmed)",
    max_bars_since_flip: int = 20,
    max_bars_since_cross: int = 2,
) -> tuple[bool, str, float, str, int]:
    """
    Strictly detects ONLY fresh reversals (excluding already-extended uptrends like NAVINFLUOR):
      1. A prior downtrend (red Supertrend) ended right before green_start_idx.
      2. The current Green ST regime is STILL FRESH (bars since flip <= max_bars_since_flip).
      3. It uses the FIRST flat green Supertrend base right after the red-to-green flip.
      4. Price crossed the highest candle High on that initial flat base RECENTLY
         (within the last `max_bars_since_cross` bars, NOT weeks ago).
    Returns: (is_fresh_cross, summary_str, ref_high_val, cross_date, flat_start_days)
    """
    n = len(df)
    if (
        green_start_idx <= 0
        or green_start_idx >= n
        or np.isnan(st_vals[-1])
        or st_dirs[-1] >= 0
    ):
        return False, "No", np.nan, "—", 0

    # 1. Confirm prior bar before green_start_idx was Red (downtrend ended)
    if not bool(st_dirs[green_start_idx - 1] > 0):
        return False, "No", np.nan, "—", 0

    # 2. Exclude stocks already deep into an existing uptrend
    bars_since_flip = n - green_start_idx
    if bars_since_flip > max_bars_since_flip:
        return (
            False,
            f"No (Already UP {bars_since_flip}D)",
            np.nan,
            "—",
            0,
        )

    # 3. Find the FIRST flat green Supertrend base starting after the red-to-green flip
    fresh_flat_idx = -1
    run_flat = 1
    flat_start_days = 0
    for idx_k in range(green_start_idx + 1, n):
        tol_k = max(0.05, abs(st_vals[idx_k]) * 0.0005)
        if (
            st_dirs[idx_k] < 0
            and st_dirs[idx_k - 1] < 0
            and abs(st_vals[idx_k] - st_vals[idx_k - 1]) <= tol_k
        ):
            run_flat += 1
        else:
            run_flat = 1

        if run_flat >= min_flat_days and fresh_flat_idx == -1:
            fresh_flat_idx = idx_k
            flat_start_days = run_flat
            break

    if fresh_flat_idx == -1:
        return False, "No", np.nan, "—", 0

    # 4. Reference High = highest candle High from green_start_idx up to prior bar before cross
    ref_slice = (
        df.iloc[green_start_idx : n - 1]
        if n - 1 > green_start_idx
        else df.iloc[green_start_idx:n]
    )
    green_regime_high = float(ref_slice["High"].max())

    use_high = cross_mode == "Candle High > Ref High (Intraday)"

    # Find the FIRST bar >= fresh_flat_idx that crossed the rolling high since green_start_idx
    running_high = float(df["High"].iloc[green_start_idx])
    first_cross_idx = -1
    first_cross_ref = np.nan
    for idx_k in range(green_start_idx + 1, n):
        px_k = float(
            df["High"].iloc[idx_k] if use_high else df["Close"].iloc[idx_k]
        )
        if idx_k >= fresh_flat_idx and px_k > running_high and first_cross_idx == -1:
            first_cross_idx = idx_k
            first_cross_ref = running_high
            break
        if float(df["High"].iloc[idx_k]) > running_high:
            running_high = float(df["High"].iloc[idx_k])

    if first_cross_idx == -1:
        return False, "No", green_regime_high, "—", flat_start_days

    bars_since_first_cross = (n - 1) - first_cross_idx
    cross_date = pd.Timestamp(df.index[first_cross_idx]).strftime("%d-%b")

    # 5. Reject if the first cross happened too long ago (already in uptrend!)
    if bars_since_first_cross > max_bars_since_cross:
        return (
            False,
            f"No (Crossed {cross_date}, already UP)",
            first_cross_ref,
            cross_date,
            flat_start_days,
        )

    flat_dt = pd.Timestamp(df.index[fresh_flat_idx]).strftime("%d-%b")
    tag = "YES (Today)" if bars_since_first_cross == 0 else f"YES ({cross_date})"
    summary = f"{tag} | Flat {flat_dt} | High ₹{first_cross_ref:,.2f}"
    return True, summary, first_cross_ref, cross_date, flat_start_days


def build_5d_pattern(st_vals: np.ndarray, st_dirs: np.ndarray) -> str:
    """Builds a 5-day visual strip (oldest -> today): ━ flat, ↗ rising, 🔴 red."""
    if len(st_vals) < 5 or np.isnan(st_vals[-1]):
        return "🔴 🔴 🔴 🔴 🔴"
    ref = float(st_vals[-1])
    tol = max(0.05, ref * 0.0005)
    out = []
    for v, d in zip(st_vals[-5:], st_dirs[-5:]):
        if np.isnan(v) or d >= 0:
            out.append("🔴")
        elif abs(v - ref) <= tol:
            out.append("━")
        else:
            out.append("↗")
    return " ".join(out)


# ==============================================================================
# 2. CACHED DATA PIPELINE (Scans ALL Stocks Under the Chartink Link)
# ==============================================================================
def extract_scan_clause_from_html(page_html: str) -> str | None:
    patterns = [
        r'scan_clause["\']?\s*[:=]\s*["\'](\(\s*\{[^"\']+\})["\']',
        r':scan-clause=["\'](\(\s*\{[^"\']+\})["\']',
    ]
    for pat in patterns:
        match = re.search(pat, page_html)
        if match:
            return html.unescape(match.group(1)).replace(r"\/", "/")
    return None


def extract_single_df(
    batch_data: pd.DataFrame, ticker: str, single: bool
) -> pd.DataFrame:
    if batch_data is None or batch_data.empty:
        return pd.DataFrame()
    if single:
        sub = batch_data.copy()
        if isinstance(sub.columns, pd.MultiIndex):
            sub.columns = sub.columns.get_level_values(0)
        return sub.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    if (
        isinstance(batch_data.columns, pd.MultiIndex)
        and ticker in batch_data.columns.get_level_values(0)
    ):
        return batch_data[ticker].dropna(
            subset=["Open", "High", "Low", "Close", "Volume"]
        )
    return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def load_all_chartink_stocks(
    st_period: int = 10,
    st_factor: float = 3.0,
    ema_len: int = 23,
    min_turnover_cr: float = 0.0,
    chartink_cookie: str = "",
    max_bars_since_flip: int = 20,
    max_bars_since_cross: int = 2,
) -> tuple[pd.DataFrame, dict, dict]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36"
        ),
        "Referer": CHARTINK_URL,
        "X-Requested-With": "XMLHttpRequest",
    }
    if chartink_cookie.strip():
        headers["Cookie"] = chartink_cookie.strip()

    with requests.Session() as session:
        page_resp = session.get(CHARTINK_URL, headers=headers, timeout=20)
        page_resp.raise_for_status()

        soup = BeautifulSoup(page_resp.text, "html.parser")
        csrf_meta = soup.find("meta", {"name": "csrf-token"})
        if not csrf_meta or not csrf_meta.get("content"):
            raise RuntimeError("Could not locate Chartink CSRF token.")

        headers["x-csrf-token"] = csrf_meta["content"]
        scan_clause = (
            extract_scan_clause_from_html(page_resp.text)
            or FALLBACK_SCAN_CLAUSE
        )

        proc_resp = session.post(
            CHARTINK_PROCESS_URL,
            headers=headers,
            data={"scan_clause": scan_clause},
            timeout=25,
        )
        proc_resp.raise_for_status()
        rows = proc_resp.json().get("data", [])

    meta = {
        "fetched_at": datetime.now(IST).strftime("%d %b %Y, %I:%M:%S %p IST"),
        "total_chartink": len(rows),
        "scanned_count": 0,
    }
    if not rows:
        return pd.DataFrame(), {}, meta

    ci_df = pd.DataFrame(rows)
    for col in ("close", "per_chg", "volume"):
        if col in ci_df.columns:
            ci_df[col] = pd.to_numeric(ci_df[col], errors="coerce")

    ci_df["turnover_cr"] = (ci_df["close"] * ci_df["volume"]) / 1e7
    if min_turnover_cr > 0:
        filtered_df = ci_df[ci_df["turnover_cr"] >= min_turnover_cr].copy()
    else:
        filtered_df = ci_df.copy()

    if filtered_df.empty:
        return pd.DataFrame(), {}, meta

    chg_map = dict(zip(filtered_df["nsecode"], filtered_df["per_chg"]))
    turnover_map = dict(
        zip(filtered_df["nsecode"], filtered_df["turnover_cr"])
    )
    symbols = filtered_df["nsecode"].dropna().unique().tolist()

    records = []
    history_map = {}

    total_batches = math.ceil(len(symbols) / YF_CHUNK_SIZE)
    progress_bar = st.progress(
        0, text=f"Scanning all {len(symbols)} stocks from Chartink..."
    )

    for batch_idx, i in enumerate(
        range(0, len(symbols), YF_CHUNK_SIZE), start=1
    ):
        chunk = symbols[i : i + YF_CHUNK_SIZE]
        yf_tickers = [f"{s}.NS" for s in chunk]
        done_cnt = min(i + len(chunk), len(symbols))
        progress_bar.progress(
            min(batch_idx / max(total_batches, 1), 1.0),
            text=(
                f"Batch {batch_idx}/{total_batches} "
                f"({done_cnt}/{len(symbols)} stocks)..."
            ),
        )
        try:
            batch = yf.download(
                yf_tickers,
                period="15mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=False,
                threads=True,
                progress=False,
            )
        except Exception:
            continue

        single = len(yf_tickers) == 1
        for sym, yft in zip(chunk, yf_tickers):
            df = extract_single_df(batch, yft, single)
            if df.empty or len(df) < max(40, ema_len + 10):
                continue

            st_s, st_dir = compute_supertrend(df, st_period, st_factor)
            ema_s = df["Close"].ewm(span=ema_len, adjust=False).mean()
            vol_sma20 = df["Volume"].rolling(20).mean()

            st_vals = st_s.to_numpy(dtype=float)
            st_dirs = st_dir.to_numpy(dtype=float)
            n = len(df)

            c = float(df["Close"].iloc[-1])
            h = float(df["High"].iloc[-1])
            l = float(df["Low"].iloc[-1])
            o = float(df["Open"].iloc[-1])
            st_now = float(st_vals[-1])
            ema_now = float(ema_s.iloc[-1])
            v = float(df["Volume"].iloc[-1])
            vsma_now = float(vol_sma20.iloc[-1])

            if any(np.isnan([c, h, l, st_now, ema_now])):
                continue

            is_green = bool(st_dirs[-1] < 0)
            curr_streak = flat_streak_at(st_vals, st_dirs, n - 1)
            prev_streak = flat_streak_at(st_vals, st_dirs, n - 2)

            # Track historical flat-green streaks across the current Green ST regime
            green_start_idx = find_green_regime_start(st_dirs)
            regime_streaks = []
            max_regime_flat = 0
            last_flat_st_val = np.nan
            last_flat_st_date = "N/A"
            prev_st_vals_list = []

            if green_start_idx >= 0:
                green_start_date = pd.Timestamp(
                    df.index[green_start_idx]
                ).strftime("%d-%b-%y")
                green_days_count = n - green_start_idx
                regime_slice = (
                    df.iloc[green_start_idx : n - 1]
                    if green_start_idx < n - 1
                    else df.iloc[green_start_idx:n]
                )
                green_ref_high = float(regime_slice["High"].max())
                green_high_date = pd.Timestamp(
                    regime_slice["High"].idxmax()
                ).strftime("%d-%b")

                # Compute per-bar flat streak inside the current Green ST regime
                run_flat = 0
                for idx_k in range(green_start_idx, n):
                    if idx_k == green_start_idx:
                        run_flat = 1
                    else:
                        tol_k = max(0.05, abs(st_vals[idx_k]) * 0.0005)
                        if (
                            st_dirs[idx_k] < 0
                            and st_dirs[idx_k - 1] < 0
                            and abs(st_vals[idx_k] - st_vals[idx_k - 1]) <= tol_k
                        ):
                            run_flat += 1
                        else:
                            run_flat = 1
                    regime_streaks.append(run_flat)
                    if run_flat >= 3 and run_flat > max_regime_flat:
                        max_regime_flat = run_flat
                        last_flat_st_val = float(st_vals[idx_k])
                        last_flat_st_date = pd.Timestamp(
                            df.index[idx_k]
                        ).strftime("%d-%b")

                # Check if a prior flat-green breakout already occurred inside this Green regime
                # using rolling prior-bar reference highs (fixes the VDC-style bug!)
                regime_broke_ref = False
                regime_break_date = "—"
                regime_break_ref_val = np.nan
                running_ref_high = float(df["High"].iloc[green_start_idx])
                running_flat = 1
                for idx_k in range(green_start_idx + 1, n):
                    tol_k = max(0.05, abs(st_vals[idx_k]) * 0.0005)
                    if (
                        st_dirs[idx_k] < 0
                        and st_dirs[idx_k - 1] < 0
                        and abs(st_vals[idx_k] - st_vals[idx_k - 1]) <= tol_k
                    ):
                        running_flat += 1
                    else:
                        running_flat = 1

                    # Check close-based and high-based cross against prior regime high once flat started
                    if running_flat >= 3 and (
                        float(df["Close"].iloc[idx_k]) > running_ref_high
                        or float(df["High"].iloc[idx_k]) > running_ref_high
                    ):
                        regime_broke_ref = True
                        regime_break_ref_val = running_ref_high
                        regime_break_date = pd.Timestamp(
                            df.index[idx_k]
                        ).strftime("%d-%b")

                    if float(df["High"].iloc[idx_k]) > running_ref_high:
                        running_ref_high = float(df["High"].iloc[idx_k])

                # Previous 5-day Supertrend values summary for audit
                st_slice_5 = st_vals[max(green_start_idx, n - 5) : n]
                prev_st_vals_list = [round(float(x), 2) for x in st_slice_5 if not np.isnan(x)]
            else:
                green_start_date = "N/A"
                green_days_count = 0
                green_ref_high = np.nan
                green_high_date = "N/A"
                max_regime_flat = 0
                last_flat_st_val = np.nan
                last_flat_st_date = "N/A"
                regime_broke_ref = False
                regime_break_date = "—"
                regime_break_ref_val = np.nan

            # SWING (5/5): current 5D flat OR prior 5D flat OR prior 5D flat inside this Green ST regime
            is_swing_5_5 = (
                (curr_streak >= 5)
                or (prev_streak >= 5 and is_green)
                or (max_regime_flat >= 5 and is_green)
            )
            flat_days_5d = 5 if is_swing_5_5 else min(max(curr_streak, max_regime_flat), 5)
            pattern_5d = build_5d_pattern(st_vals, st_dirs)
            prev_st_summary = " → ".join(f"{x:.2f}" for x in prev_st_vals_list) if prev_st_vals_list else "N/A"

            # Store enough history to show from Green ST start (up to last 60 days)
            tail_start = max(0, min(n - 20, green_start_idx if green_start_idx >= 0 else n - 20))
            tail_start = max(tail_start, n - 60)
            tail_df = df.iloc[tail_start:].copy()
            tail_df["Supertrend"] = st_s.iloc[tail_start:]
            tail_df["ST_Dir"] = st_dir.iloc[tail_start:]
            tail_df["EMA 23"] = ema_s.iloc[tail_start:]
            history_map[sym] = tail_df

            vol_ratio = (
                (v / vsma_now)
                if (not np.isnan(vsma_now) and vsma_now > 0)
                else np.nan
            )

            (
                fresh_cross,
                fresh_summary,
                fresh_ref_high,
                fresh_cross_date,
                fresh_flat_days,
            ) = detect_fresh_green_flat_cross(
                df=df,
                st_vals=st_vals,
                st_dirs=st_dirs,
                green_start_idx=green_start_idx,
                min_flat_days=3,
                cross_mode="Candle Close > Ref High (Confirmed)",
                max_bars_since_flip=int(max_bars_since_flip),
                max_bars_since_cross=int(max_bars_since_cross),
            )

            records.append(
                {
                    "Symbol": sym,
                    "Open": o,
                    "High": h,
                    "Low": l,
                    "Close": c,
                    "Chg %": float(chg_map.get(sym, 0.0)),
                    "Turnover Cr": float(turnover_map.get(sym, 0.0)),
                    "Supertrend": st_now,
                    "ST Green": is_green,
                    "EMA 23": ema_now,
                    "Flat Days (5D)": flat_days_5d,
                    "Total Flat Days": max(
                        curr_streak, prev_streak if is_swing_5_5 else 0
                    ),
                    "Is SWING 5/5": is_swing_5_5,
                    "5D ST Pattern": pattern_5d,
                    "Green ST Start": green_start_date,
                    "Green ST Days": green_days_count,
                    "Green Ref High": green_ref_high,
                    "Ref High Date": green_high_date,
                    "Vol Ratio": vol_ratio,
                    "Max Regime Flat": max_regime_flat,
                    "Flat ST Val": last_flat_st_val,
                    "Flat ST Date": last_flat_st_date,
                    "Regime Broke Ref": regime_broke_ref,
                    "Regime Break Date": regime_break_date,
                    "Regime Break Ref": regime_break_ref_val,
                    "Prev 5D ST Vals": prev_st_summary,
                    "Fresh Green Flat Cross": fresh_cross,
                    "Fresh Flat Cross": fresh_summary,
                    "Fresh Cross Date": fresh_cross_date,
                    "Fresh Flat Days": fresh_flat_days,
                }
            )

    progress_bar.empty()
    meta["scanned_count"] = len(records)
    return pd.DataFrame(records), history_map, meta


# ==============================================================================
# 3. GREEN-REGIME HIGH CROSS, FLAT-ST CHECK & UP/DOWN REPORT
# ==============================================================================
def build_report_df(raw_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    if raw_df.empty:
        return pd.DataFrame()

    df = raw_df.copy()
    layout_slug = cfg["tv_layout_id"].strip()
    if layout_slug:
        base_tv = f"https://www.tradingview.com/chart/{layout_slug}/?symbol=NSE%3A"
    else:
        base_tv = "https://www.tradingview.com/chart/?symbol=NSE%3A"

    # 1. Verify if latest candle crossed the Green-ST Reference Highest Value
    if cfg["cross_mode"] == "Candle High > Ref High (Intraday)":
        df["Crossed Ref High"] = (
            df["Green Ref High"].notna() & (df["High"] > df["Green Ref High"])
        )
    else:
        df["Crossed Ref High"] = (
            df["Green Ref High"].notna() & (df["Close"] > df["Green Ref High"])
        )

    df["Wick Crossed Only"] = (
        df["Green Ref High"].notna()
        & (df["High"] > df["Green Ref High"])
        & (df["Close"] <= df["Green Ref High"])
    )
    df["Dist to Ref High %"] = np.where(
        df["Green Ref High"] > 0,
        ((df["Close"] - df["Green Ref High"]) / df["Green Ref High"]) * 100.0,
        np.nan,
    )

    # 2. Check if candle is on top of BOTH Supertrend & EMA 23
    if cfg["candle_top_mode"] == "Full Candle (Low > ST & EMA 23)":
        df["Above ST & EMA23"] = (
            (df["Low"] > df["Supertrend"])
            & (df["Low"] > df["EMA 23"])
            & (df["Close"] > df["Supertrend"])
            & (df["Close"] > df["EMA 23"])
        )
    else:
        df["Above ST & EMA23"] = (
            (df["Close"] > df["Supertrend"]) & (df["Close"] > df["EMA 23"])
        )

    # 3. Flat Supertrend started check (configurable min flat days, default 5)
    min_flat = int(cfg["min_flat_days"])
    df["Flat Started"] = (
        df["Is SWING 5/5"]
        if min_flat >= 5
        else (df["ST Green"] & (df["Total Flat Days"] >= min_flat))
    )

    # 4. UP Rule: Current cross OR (if enabled) prior breakout inside the same Green-ST regime
    # while price remains above Supertrend & EMA 23
    if cfg.get("keep_regime_up", True):
        df["Effective Crossed"] = (
            df["Crossed Ref High"]
            | (df["ST Green"] & df["Regime Broke Ref"])
        )
    else:
        df["Effective Crossed"] = df["Crossed Ref High"]

    df["Is UP"] = (
        df["Flat Started"] & df["Effective Crossed"] & df["Above ST & EMA23"]
    )

    df["Trend Signal"] = np.where(
        df["Is UP"],
        "🟢 UP",
        np.where(
            df["Flat Started"] & df["Above ST & EMA23"],
            "⏳ WAIT (Not Crossed)",
            "🔴 DOWN",
        ),
    )

    df["Cross Status"] = np.where(
        df["Crossed Ref High"],
        "✅ CROSSED",
        np.where(df["Wick Crossed Only"], "🟡 WICK ONLY", "⏳ NOT CROSSED"),
    )

    # 5. Position Sizing (1% Risk Using Supertrend SL)
    df["Effective SL"] = df["Supertrend"] * (1.0 - cfg["sl_buffer_pct"] / 100.0)
    df["Risk / Share"] = df["Close"] - df["Effective SL"]
    df["SL Dist %"] = np.where(
        df["Close"] > 0,
        (df["Risk / Share"] / df["Close"]) * 100.0,
        np.nan,
    )

    risk_budget = cfg["capital"] * (cfg["risk_pct"] / 100.0)
    max_pos_val = cfg["capital"] * (cfg["max_alloc_pct"] / 100.0)

    def calc_qty(row):
        if not row["ST Green"] or row["Risk / Share"] <= 0 or row["Close"] <= 0:
            return 0
        raw_q = math.floor(risk_budget / row["Risk / Share"])
        cap_q = math.floor(max_pos_val / row["Close"])
        return int(max(0, min(raw_q, cap_q)))

    df["Qty"] = df.apply(calc_qty, axis=1)
    df["Capital Used"] = df["Qty"] * df["Close"]
    df["Target"] = np.where(
        df["Risk / Share"] > 0,
        df["Close"] + (df["Risk / Share"] * cfg["rr_multiple"]),
        np.nan,
    )

    # 6. Final Action Report
    def classify_action(row):
        if row["Is UP"]:
            return "🚀 UP — CROSSED (NEED TO BUY)"
        if row["Flat Started"]:
            if row["Crossed Ref High"] and not row["Above ST & EMA23"]:
                return "⚠️ CROSSED (Below EMA23 — DOWN)"
            if not row["Crossed Ref High"] and row["Above ST & EMA23"]:
                return f"⏳ WAIT (Cross > ₹{row['Green Ref High']:,.2f})"
            return "🔻 NOT CROSSED (DOWN)"
        if row["Flat Days (5D)"] in (3, 4) and row["ST Green"]:
            return "🟡 Ready for swing in few days (3–4D)"
        return "Monitor (<3D Flat)"

    df["Action Report"] = df.apply(classify_action, axis=1)
    df["TradingView"] = base_tv + df["Symbol"]
    return df


def send_telegram_report(
    buy_df: pd.DataFrame, token: str, chat_id: str
) -> str:
    if buy_df.empty:
        return "No UP — CROSSED (NEED TO BUY) stocks right now."

    now_str = datetime.now(IST).strftime("%d-%b %H:%M IST")
    lines = [f"🚀 *FLAT GREEN-ST BREAKOUT — UP / NEED TO BUY ({now_str})*\n"]
    for _, r in buy_df.head(20).iterrows():
        lines.append(
            f"• `{r['Symbol']}` @ ₹{r['Close']:,.2f} "
            f"({r['Chg %']:+.2f}%) | *UP*\n"
            f"  Crossed Green-ST High: ₹{r['Green Ref High']:,.2f} "
            f"({r['Ref High Date']}) | ST Start: {r['Green ST Start']}\n"
            f"  ST SL: ₹{r['Supertrend']:,.2f} | EMA23: ₹{r['EMA 23']:,.2f} "
            f"| Qty: *{int(r['Qty'])} sh*\n"
            f"  Target: ₹{r['Target']:,.2f} | [Open Chart]({r['TradingView']})"
        )
    resp = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={
            "chat_id": chat_id,
            "text": "\n".join(lines),
            "parse_mode": "Markdown",
            "disable_web_page_preview": True,
        },
        timeout=15,
    )
    resp.raise_for_status()
    return f"Sent {len(buy_df)} UP — NEED TO BUY trade(s) to Telegram."


# ==============================================================================
# 4. SIDEBAR CONTROLS
# ==============================================================================
with st.sidebar:
    st.header("🎯 Green-ST High & Flat Rules")
    st_period = st.number_input("Supertrend ATR Period", 5, 30, 10, 1)
    st_factor = st.number_input("Supertrend Multiplier", 1.0, 5.0, 3.0, 0.5)
    ema_len = st.number_input("EMA Period", 5, 200, 23, 1)

    min_flat_days = st.slider(
        "Min Flat Green ST Days Required",
        min_value=3,
        max_value=5,
        value=5,
        step=1,
        help="5 = Full SWING (5/5) horizontal base; 3 or 4 = looser flat check.",
    )
    cross_mode = st.radio(
        "Green-ST Highest Value Cross Rule",
        options=[
            "Candle Close > Ref High (Confirmed)",
            "Candle High > Ref High (Intraday)",
        ],
        index=0,
    )
    only_fresh_flat_cross = st.checkbox(
        "Show ONLY Fresh Downtrend-Ended → Flat → Crossed Stocks",
        value=True,
        help="Excludes stocks already extended in an uptrend (like NAVINFLUOR). Shows only fresh reversals after a red-to-green flip.",
    )
    max_bars_since_flip = st.slider(
        "Max Days Since Red→Green Flip (Fresh Reversal)",
        min_value=5,
        max_value=40,
        value=20,
        step=1,
        help="Excludes stocks that flipped green too long ago (already in an established uptrend).",
    )
    max_bars_since_cross = st.slider(
        "Max Days Since First Flat-Base Cross",
        min_value=0,
        max_value=5,
        value=2,
        step=1,
        help="0 = crossed today only; 2 = crossed within last 3 trading sessions.",
    )
    keep_regime_up = st.checkbox(
        "Keep UP if already crossed in this Green-ST run",
        value=False,
        help="Matches charts where price already crossed a flat-ST reference high earlier in the current Green ST regime and stays above ST & EMA 23.",
    )
    candle_top_mode = st.radio(
        "Candle Top of ST & EMA 23 Rule",
        options=[
            "Close > ST & EMA 23",
            "Full Candle (Low > ST & EMA 23)",
        ],
        index=0,
    )

    st.divider()
    st.header("💰 Live 1%-Risk Position Sizer")
    capital = st.slider(
        "Total Trading Capital (₹)",
        50_000,
        5_000_000,
        500_000,
        50_000,
        format="₹%d",
    )
    risk_pct = st.slider(
        "Risk Per Trade (%)", 0.25, 3.00, 1.00, 0.25, format="%.2f%%"
    )
    sl_buffer_pct = st.slider(
        "SL Slippage Buffer (% below ST)",
        0.00,
        2.00,
        0.00,
        0.25,
        format="%.2f%%",
    )
    max_alloc_pct = st.slider(
        "Max Single-Position Cap (%)", 10, 50, 25, 5, format="%d%%"
    )
    rr_multiple = st.slider(
        "Target R:R Multiple", 1.5, 4.0, 2.0, 0.5, format="1:%.1f"
    )

    st.divider()
    st.header("⚙️ Screener Scope & Alerts")
    min_turnover_cr = st.number_input(
        "Min Turnover Filter (₹ Cr, 0 = ALL)", 0.0, 100.0, 0.0, 1.0
    )
    tv_layout_id = st.text_input(
        "TradingView Layout ID (Optional)", placeholder="e.g. AbCdEf12"
    )
    chartink_cookie = st.text_input(
        "Chartink Premium Cookie (Optional)",
        value=os.getenv("CHARTINK_COOKIE", ""),
        type="password",
    )

    if st.button(
        "🔄 Refresh All Chartink Stocks",
        use_container_width=True,
        type="primary",
    ):
        st.cache_data.clear()
        st.rerun()

    with st.expander("📲 Telegram BUY Report"):
        tg_token = st.text_input(
            "Bot Token",
            value=os.getenv("TELEGRAM_BOT_TOKEN", "9283168632:AAGnJN0JGxEbMArVrrjFEp5UUOjRqD3aUAQ"),
            type="password",
        )
        tg_chat = st.text_input(
            "Chat ID", value=os.getenv("TELEGRAM_CHAT_ID", "1247642055")
        )
        send_tg_clicked = st.button(
            "Send UP — NEED TO BUY List", use_container_width=True
        )


# ==============================================================================
# 5. MAIN DASHBOARD LAYOUT
# ==============================================================================
st.title("📈 Green-ST Highest-Value Breakout & Flat Swing Report")
st.markdown(
    f"Scans **all stocks** from [Chartink]({CHARTINK_URL}): takes the **highest candle value since Supertrend turned GREEN**, "
    "checks if **Supertrend is flat**, and marks **🟢 UP (NEED TO BUY)** **only when price crosses that highest value** while above **Supertrend & EMA 23**."
)

try:
    raw_df, history_map, meta = load_all_chartink_stocks(
        st_period=int(st_period),
        st_factor=float(st_factor),
        ema_len=int(ema_len),
        min_turnover_cr=float(min_turnover_cr),
        chartink_cookie=chartink_cookie,
        max_bars_since_flip=int(max_bars_since_flip),
        max_bars_since_cross=int(max_bars_since_cross),
    )
except Exception as exc:
    st.error(f"Failed to load data: {exc}")
    st.stop()

cfg = {
    "capital": float(capital),
    "risk_pct": float(risk_pct),
    "sl_buffer_pct": float(sl_buffer_pct),
    "max_alloc_pct": float(max_alloc_pct),
    "rr_multiple": float(rr_multiple),
    "min_flat_days": int(min_flat_days),
    "cross_mode": cross_mode,
    "candle_top_mode": candle_top_mode,
    "keep_regime_up": keep_regime_up,
    "only_fresh_flat_cross": only_fresh_flat_cross,
    "tv_layout_id": tv_layout_id,
}

report_df = build_report_df(raw_df, cfg)

if not report_df.empty:
    flat_df = report_df[report_df["Flat Started"]].copy()
else:
    flat_df = pd.DataFrame()

if not flat_df.empty:
    buy_now_df = flat_df[flat_df["Is UP"]].sort_values(
        ["Dist to Ref High %", "Turnover Cr"], ascending=[False, False]
    )
    wait_flat_df = flat_df[~flat_df["Is UP"]].sort_values(
        ["Above ST & EMA23", "Dist to Ref High %"], ascending=[False, False]
    )
else:
    buy_now_df = pd.DataFrame()
    wait_flat_df = pd.DataFrame()

if not report_df.empty:
    ready_3_4_df = report_df[
        (~report_df["Flat Started"])
        & report_df["Flat Days (5D)"].isin([3, 4])
        & report_df["ST Green"]
    ].sort_values(
        ["Above ST & EMA23", "Flat Days (5D)", "Turnover Cr"],
        ascending=[False, False, False],
    )
else:
    ready_3_4_df = pd.DataFrame()

if send_tg_clicked:
    if not tg_token or not tg_chat:
        st.sidebar.warning("Enter both Bot Token and Chat ID first.")
    else:
        try:
            st.sidebar.success(
                send_telegram_report(buy_now_df, tg_token, tg_chat)
            )
        except Exception as exc:
            st.sidebar.error(f"Telegram failed: {exc}")

# Top KPI Bar
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    "Total Chartink Stocks",
    f"{meta['total_chartink']}",
    f"{meta['scanned_count']} reviewed",
)
k2.metric(f"Flat Green ST (>={min_flat_days}D)", f"{len(flat_df)}")
k3.metric("🚀 UP — CROSSED (BUY)", f"{len(buy_now_df)}")
k4.metric("⏳ Flat & Waiting to Cross", f"{len(wait_flat_df)}")
k5.metric("🟡 Ready Soon (3–4D Flat)", f"{len(ready_3_4_df)}")

st.caption(
    f"Last synced: **{meta['fetched_at']}** | "
    f"UP Rule: **Flat Green ST (>={min_flat_days}D) + Crossed Green-ST Highest Value + {candle_top_mode}**"
)

COL_CONFIG = {
    "TradingView": st.column_config.LinkColumn(
        "Chart", display_text="Open Chart ↗"
    ),
    "Close": st.column_config.NumberColumn("Close (₹)", format="₹%.2f"),
    "High": st.column_config.NumberColumn("Today High (₹)", format="₹%.2f"),
    "Green Ref High": st.column_config.NumberColumn(
        "Green-ST Ref High (₹)", format="₹%.2f"
    ),
    "Dist to Ref High %": st.column_config.NumberColumn(
        "vs Ref High", format="%+.2f%%"
    ),
    "Supertrend": st.column_config.NumberColumn(
        f"ST ({int(st_period)},{st_factor:g})", format="₹%.2f"
    ),
    "EMA 23": st.column_config.NumberColumn(
        f"EMA {int(ema_len)} (₹)", format="₹%.2f"
    ),
    "SL Dist %": st.column_config.NumberColumn("SL Dist %", format="%.2f%%"),
    "Qty": st.column_config.NumberColumn("1% Qty", format="%d"),
    "Target": st.column_config.NumberColumn(
        f"1:{rr_multiple:.1f} Tgt (₹)", format="₹%.2f"
    ),
    "Chg %": st.column_config.NumberColumn("Chg %", format="%+.2f%%"),
    "Turnover Cr": st.column_config.NumberColumn(
        "Turnover", format="₹%.1f Cr"
    ),
    "Total Flat Days": st.column_config.NumberColumn(
        "Flat Streak", format="%dD"
    ),
}

REPORT_COLS = [
    "Symbol",
    "Action Report",
    "Fresh Flat Cross",
    "Trend Signal",
    "Cross Status",
    "TradingView",
    "Green ST Start",
    "Green Ref High",
    "Ref High Date",
    "Close",
    "High",
    "Dist to Ref High %",
    "Supertrend",
    "EMA 23",
    "Total Flat Days",
    "Prev 5D ST Vals",
    "Regime Break Date",
    "Qty",
    "Target",
    "Turnover Cr",
]

fresh_cross_df = (
    report_df[report_df["Fresh Green Flat Cross"] & report_df["ST Green"]]
    .sort_values(["Dist to Ref High %", "Turnover Cr"], ascending=[False, False])
    if not report_df.empty
    else pd.DataFrame()
)
if cfg.get("only_fresh_flat_cross", True) and not buy_now_df.empty:
    buy_now_df = buy_now_df[buy_now_df["Fresh Green Flat Cross"]].copy()

tab_fresh, tab_buy, tab_flat_all, tab_ready, tab_inspect = st.tabs(
    [
        f"✨ Fresh Flat Cross ({len(fresh_cross_df)})",
        f"🚀 UP — CROSSED NEED TO BUY ({len(buy_now_df)})",
        f"📊 All Flat Green ST Trades ({len(flat_df)})",
        f"⏳ Ready in Few Days — 3–4D ({len(ready_3_4_df)})",
        "🔍 Green-ST Regime & High Verifier",
    ]
)

with tab_fresh:
    if fresh_cross_df.empty:
        st.info(
            "No stocks currently match: prior downtrend ended → fresh flat Green ST started → crossed Green-ST highest value."
        )
    else:
        st.success(
            f"**{len(fresh_cross_df)} stock(s)** ended a prior downtrend, started a fresh flat Green ST, and crossed the Green-ST highest value."
        )
        st.dataframe(
            fresh_cross_df[REPORT_COLS],
            column_config=COL_CONFIG,
            hide_index=True,
            use_container_width=True,
        )

with tab_buy:
    if buy_now_df.empty:
        st.info(
            "No Flat Green Supertrend stocks have crossed their Green-ST Reference "
            "Highest Value yet. Check the 'All Flat Green ST Trades' tab to see "
            "stocks sitting right below their reference breakout level."
        )
    else:
        st.success(
            f"**{len(buy_now_df)} trade(s)** have a Flat Green Supertrend AND "
            "**CROSSED their Green-ST Highest Value** while above Supertrend & EMA 23 → **🟢 UP (NEED TO BUY)**."
        )
        st.dataframe(
            buy_now_df[REPORT_COLS],
            column_config=COL_CONFIG,
            hide_index=True,
            use_container_width=True,
        )
        st.download_button(
            "⬇️ Download UP — NEED TO BUY Report (CSV)",
            data=buy_now_df[REPORT_COLS].to_csv(index=False).encode("utf-8"),
            file_name=(
                f"green_st_up_buy_{datetime.now(IST).strftime('%Y%m%d')}.csv"
            ),
            mime="text/csv",
        )

with tab_flat_all:
    if flat_df.empty:
        st.warning(
            f"No stocks currently meet the >={min_flat_days}D flat green Supertrend rule."
        )
    else:
        f1, f2, f3 = st.columns([2, 1, 1])
        with f1:
            q_sym = (
                st.text_input(
                    "Search Flat Green ST Symbol", placeholder="e.g. VDC, LAURUSLABS"
                )
                .strip()
                .upper()
            )
        with f2:
            trend_pick = st.multiselect(
                "Trend Signal",
                ["🟢 UP", "⏳ WAIT (Not Crossed)", "🔴 DOWN"],
                default=["🟢 UP", "⏳ WAIT (Not Crossed)", "🔴 DOWN"],
            )
        with f3:
            cross_pick = st.multiselect(
                "Cross Status",
                ["✅ CROSSED", "🟡 WICK ONLY", "⏳ NOT CROSSED"],
                default=["✅ CROSSED", "🟡 WICK ONLY", "⏳ NOT CROSSED"],
            )

        sub_flat = flat_df[
            flat_df["Trend Signal"].isin(trend_pick)
            & flat_df["Cross Status"].isin(cross_pick)
        ]
        if q_sym:
            sub_flat = sub_flat[sub_flat["Symbol"].str.contains(q_sym)]

        sub_flat = sub_flat.sort_values(
            ["Is UP", "Dist to Ref High %", "Turnover Cr"],
            ascending=[False, False, False],
        )
        st.dataframe(
            sub_flat[REPORT_COLS],
            column_config=COL_CONFIG,
            hide_index=True,
            use_container_width=True,
        )
        st.download_button(
            "⬇️ Download All Flat Green ST Report (CSV)",
            data=sub_flat[REPORT_COLS].to_csv(index=False).encode("utf-8"),
            file_name=(
                f"flat_green_st_report_{datetime.now(IST).strftime('%Y%m%d')}.csv"
            ),
            mime="text/csv",
        )

with tab_ready:
    if ready_3_4_df.empty:
        st.info(
            "No stocks currently have a 3-day or 4-day horizontal green Supertrend line."
        )
    else:
        st.warning(
            f"**{len(ready_3_4_df)} stock(s)** have 3–4 days of horizontal "
            "green Supertrend → **Ready for swing in few days**."
        )
        ready_cols = [
            "Symbol",
            "Action Report",
            "TradingView",
            "Green ST Start",
            "Green Ref High",
            "Ref High Date",
            "Close",
            "Dist to Ref High %",
            "Supertrend",
            "EMA 23",
            "5D ST Pattern",
            "Turnover Cr",
        ]
        st.dataframe(
            ready_3_4_df[ready_cols],
            column_config=COL_CONFIG,
            hide_index=True,
            use_container_width=True,
        )

with tab_inspect:
    if flat_df.empty and report_df.empty:
        st.info("No stocks available to inspect.")
    else:
        pool_df = flat_df if not flat_df.empty else report_df
        ordered_syms = pool_df.sort_values(
            ["Is UP", "Dist to Ref High %"],
            ascending=[False, False],
        )["Symbol"].tolist()
        sel_sym = st.selectbox(
            "Inspect Green-ST Starting Point, Reference High & Flat Base for:",
            ordered_syms,
        )
        r = report_df[report_df["Symbol"] == sel_sym].iloc[0]
        hist_df = history_map.get(sel_sym, pd.DataFrame())

        if r["Is UP"]:
            st.success(
                f"**{sel_sym}** → **🟢 UP — CROSSED (NEED TO BUY)** | "
                f"Green ST Started: **{r['Green ST Start']}** | "
                f"Green-ST Ref High: **₹{r['Green Ref High']:,.2f}** ({r['Ref High Date']}) | "
                f"Latest Close: **₹{r['Close']:,.2f}** ({r['Dist to Ref High %']:+.2f}%) | "
                f"Flat Streak: **{int(r['Total Flat Days'])}D** | 1% Qty: **{int(r['Qty'])}**"
            )
        else:
            st.warning(
                f"**{sel_sym}** → **{r['Action Report']}** | "
                f"Green ST Started: **{r['Green ST Start']}** | "
                f"Green-ST Ref High: **₹{r['Green Ref High']:,.2f}** ({r['Ref High Date']}) | "
                f"Latest Close: **₹{r['Close']:,.2f}** ({r['Dist to Ref High %']:+.2f}%) | "
                f"Flat Streak: **{int(r['Total Flat Days'])}D** | "
                f"ST: ₹{r['Supertrend']:,.2f} | EMA {int(ema_len)}: ₹{r['EMA 23']:,.2f}"
            )

        if not hist_df.empty:
            last10 = hist_df.iloc[-10:].copy()
            verify_tbl = pd.DataFrame(
                {
                    "Date": last10.index.strftime("%d-%b-%Y"),
                    "Open": last10["Open"].round(2).values,
                    "High": last10["High"].round(2).values,
                    "Low": last10["Low"].round(2).values,
                    "Close": last10["Close"].round(2).values,
                    "Supertrend": last10["Supertrend"].round(2).values,
                    f"EMA {int(ema_len)}": last10["EMA 23"].round(2).values,
                    "vs Ref High": np.where(
                        last10["Close"] > r["Green Ref High"],
                        "✅ CROSSED",
                        np.where(
                            last10["High"] == r["Green Ref High"],
                            "⭐ REF HIGH",
                            "—",
                        ),
                    ),
                }
            )

            st.caption(
                f"Previous 5D Supertrend values: **{r['Prev 5D ST Vals']}** | "
                f"Peak Flat ST in Regime: **₹{r['Flat ST Val'] if pd.notna(r['Flat ST Val']) else 0:,.2f}** ({r['Flat ST Date']}) | "
                f"Prior Regime Breakout: **{'Yes on ' + str(r['Regime Break Date']) if r['Regime Broke Ref'] else 'No'}**"
            )
            c1, c2 = st.columns([1.25, 1.0])
            with c1:
                st.subheader(f"Recent 10 Daily Candles — {sel_sym}")
                st.dataframe(
                    verify_tbl, hide_index=True, use_container_width=True
                )
                st.link_button("📈 Open on TradingView ↗", r["TradingView"])
            with c2:
                st.subheader(
                    f"Green-ST Regime: Close vs Ref High (₹{r['Green Ref High']:,.2f}), EMA {int(ema_len)} & ST"
                )
                chart_df = hist_df[["Close", "EMA 23", "Supertrend"]].copy()
                chart_df["Green-ST Ref High"] = r["Green Ref High"]
                chart_df.index = chart_df.index.strftime("%d-%b")
                st.line_chart(chart_df)
