"""Penny-stock movers (+20%) -> Kinetic Gaussian turns green on 30m / 1h -> Telegram alert.

Run:   python kinetic_alert.py            (loop)
       python kinetic_alert.py --once     (one cycle, then exit)
       python kinetic_alert.py --check SYM   (print Gaussian state/flips to compare with TradingView)
       python kinetic_alert.py --get-chat-id (find your Telegram chat id)
       python kinetic_alert.py --test-telegram
"""
import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

HERE = Path(__file__).parent
ET = ZoneInfo("America/New_York")
INTERVALS = {"30m": pd.Timedelta(minutes=30), "60m": pd.Timedelta(minutes=60)}
LABEL = {"30m": "30분", "60m": "1시간"}


# ---------------------------------------------------------------- config
def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env(HERE / ".env")


def env(name, default, cast=str):
    v = os.environ.get(name)
    return default if v in (None, "") else cast(v)


TG_TOKEN = env("TELEGRAM_BOT_TOKEN", "")
TG_CHAT = env("TELEGRAM_CHAT_ID", "")
MIN_CHANGE = env("MIN_CHANGE_PCT", 20.0, float)   # day % change to enter the watchlist
MAX_PRICE = env("MAX_PRICE", 5.0, float)          # "penny" = below this price
MIN_VOLUME = env("MIN_VOLUME", 500_000, int)      # day volume filter (kills illiquid junk)
INCLUDE_OTC = env("INCLUDE_OTC", 0, int)
MAX_WATCH = env("MAX_WATCH", 150, int)            # 🚀 alerts per trading day (overnight included)
POLL = env("POLL_SECONDS", 60, int)
USE_FORMING_BAR = env("USE_FORMING_BAR", 1, int)  # 1 = alert intrabar (live), 0 = only on bar close
FLIP_LOOKBACK = env("FLIP_LOOKBACK_BARS", 2, int)  # also catch flips within the last N bars
PREPOST = env("PREPOST", 1, int)                  # include pre/after-hours bars
MOVER_ALERTS = env("MOVER_ALERTS", 1, int)        # alert when a penny stock first hits +MIN_CHANGE
KINETIC_ALERTS = env("KINETIC_ALERTS", 1, int)    # Kinetic Gaussian red->green flips (30m / 1h) for the watch-list stocks
R2_ALERTS = env("R2_ALERTS", 1, int)            # alert when a watch-list stock trades above the 3-minute Pivot R2
R2_MIN_RANGE_PCT = env("R2_MIN_RANGE_PCT", 0.5, float)  # skip if the previous 3m bar's (high-low)/close is below this %
R2_MAX_AGE_SEC = env("R2_MAX_AGE_SEC", 240, int)  # the last trade must be this recent (no alert on a stale price)
CUSTOM_ALERTS = env("CUSTOM_ALERTS", 1, int)      # tickers you type in Telegram -> alert when price goes above the 3m "5H"
CUSTOM_COOLDOWN_SEC = env("CUSTOM_COOLDOWN_SEC", 300, int)   # min seconds between two alerts for the same ticker
CUSTOM_MAX = env("CUSTOM_MAX", 30, int)           # max tickers you can watch at once
CUSTOM_MSG_MAX_AGE_SEC = env("CUSTOM_MSG_MAX_AGE_SEC", 10800, int)  # ignore chat messages older than this (3 h)
PDH_ALERTS = env("PDH_ALERTS", 1, int)            # alert: up >= PDH_MIN_CHANGE, price above yesterday's high, yesterday's Pivot near that high
PDH_MIN_CHANGE = env("PDH_MIN_CHANGE", 16.0, float)   # day % change for the candidate list
PDH_PIVOT_NEAR_PCT = env("PDH_PIVOT_NEAR_PCT", 10.0, float)  # "near" = yesterday's Pivot is within this % of yesterday's high
WR1_ALERTS = env("WR1_ALERTS", 1, int)            # alert: up >= WR1_MIN_CHANGE and price at/above last week's Pivot R1
WR1_MIN_CHANGE = env("WR1_MIN_CHANGE", 16.0, float)
GMMA_SHORT, GMMA_LONG = (3, 5, 8, 10, 12, 15), (30, 35, 40, 45, 50, 60)  # 1-hour EMA groups shown in the 〽️ alert
PH_ALERTS = env("PH_ALERTS", 1, int)              # alert: up >= PH_MIN_CHANGE and price at/above the previous 1-hour high
PH_MIN_CHANGE = env("PH_MIN_CHANGE", 16.0, float)
PH_DAYS = env("PH_DAYS", 10, int)                 # "previous high" = highest 1-hour bar of this many trading days before today
PV_ALERTS = env("PV_ALERTS", 0, int)              # off since 2026-12-28 (1 = on).  alert: up >= PV_MIN_CHANGE, price breaks the daily Pivot P upward, 1-hour P near it
PV_MIN_CHANGE = env("PV_MIN_CHANGE", 16.0, float)
PV_NEAR_PCT = env("PV_NEAR_PCT", 5.0, float)      # |1-hour P - daily P| within this % of the daily P
PN_ALERTS = env("PN_ALERTS", 0, int)              # 👀 off since 2026-12-29 (1 = on).  alert: up >= PN_MIN_CHANGE and the Pivot R1 within PN_R1_PCT % above the Pivot P
PN_MIN_CHANGE = env("PN_MIN_CHANGE", 16.0, float)
PN_R1_PCT = env("PN_R1_PCT", 10.0, float)
PB_ALERTS = env("PB_ALERTS", 0, int)              # off since 2026-12-25 (1 = on).  alert: a stock that got the 👀/😎 alert pulls back between its daily P and 1-hour P
CB_ALERTS = env("CB_ALERTS", 0, int)              # off since 2026-12-29 (1 = on).  🤩 alert: oversold WaveTrend up-cross ("big dot") + Heikin Ashi Supertrend Buy
CB_INTERVAL_MIN = env("CB_INTERVAL_MIN", 60, int)  # chart used by the 🤩 alert, in minutes (5, 15, 30 or 60)
CB_WINDOW = env("CB_WINDOW", 30, int)             # the dot and the Buy must be at most this many bars apart
CB_DOT_LEVEL = env("CB_DOT_LEVEL", -60.0, float)  # the up-cross counts as a big dot when WT2 is at or below this
DIP_ALERTS = env("DIP_ALERTS", 0, int)            # off since 2026-12-29 (1 = on).  🎯 alert: a stock that got the 🤩 alert comes back down to the daily Pivot P
DIP_P_PCT = env("DIP_P_PCT", 3.0, float)          # it fires this % above P, leaving time to place an order at P
EMA_ALERTS = env("EMA_ALERTS", 0, int)            # off since 2026-12-29 (1 = on).  🔄 alert: an alerted stock's 3-minute EMA 8 crosses back above EMA 21
EMA_FAST = env("EMA_FAST", 8, int)
EMA_SLOW = env("EMA_SLOW", 21, int)
EMA_MIN_BELOW = env("EMA_MIN_BELOW", 3, int)      # the pullback: this many 3-minute bars with EMA 8 at or below EMA 21
EMA_MAX_AGE_SEC = env("EMA_MAX_AGE_SEC", 360, int)  # a cross older than this (from the bar's close) is not sent
TP_ALERTS = env("TP_ALERTS", 1, int)                # ⚡ alert: yesterday's last 10m and 60m Pivots close together, and up TP_MIN_CHANGE today
TP_MIN_CHANGE = env("TP_MIN_CHANGE", 15.0, float)
TP_NEAR_PCT = env("TP_NEAR_PCT", 5.0, float)        # "close together" = the two Pivots differ by at most this %
TP_BREAK = env("TP_BREAK", 1, int)                  # 1 = ⚡ stocks are only watched; the message goes out on the 10-minute breakout
TP_BREAK_BARS = env("TP_BREAK_BARS", 3, int)        # breakout = a 10-minute close above the highs of this many bars before it
TP_BREAK_MAX_AGE_SEC = env("TP_BREAK_MAX_AGE_SEC", 900, int)  # a breakout bar that closed longer ago than this is not sent
MIN_AVG_VOL = env("MIN_AVG_VOL", 0, int)  # pre/post-market universe: 3-month avg volume floor (0 = none, 2026-12-03)
MIN_EXT_VOLUME = env("MIN_EXT_VOLUME", 50_000, int)  # pre-market volume floor (only if Yahoo reports it)
MIN_BARS = 60
PERIOD = "58d"  # Yahoo caps 30m data at 60 days
QUOTE_URL = "https://query1.finance.yahoo.com/v7/finance/quote"

# Kinetic Stocks Gaussian settings (same as the Pine defaults)
G_LENGTH, G_POLES, G_SMOOTH, G_FLATTEN = 260, 2, 26, 10
ST_FACTOR, ST_ATR = 0.15, 21

STATE_FILE = HERE / "state.json"


def log(msg):
    print(f"[{datetime.now(ET):%m-%d %H:%M:%S ET}] {msg}", flush=True)


# ---------------------------------------------------------------- indicator (port of the Pine code)
def gaussian_alpha(length, order):
    f = 2.0 * np.pi / length
    b = (1.0 - np.cos(f)) / (1.414 ** (2.0 / order) - 1.0)
    return -b + np.sqrt(b * b + 2.0 * b)


def gaussian_filter(x, poles, a):
    # Pine starts the recursion from 0; seeding with the first close is the converged equivalent
    # (the filter has unity DC gain) and avoids a huge startup transient on short histories.
    n, om = len(x), 1.0 - a
    y = np.empty(n)
    for i in range(n):
        h = [y[i - k] if i >= k else x[0] for k in (1, 2, 3, 4)]
        if poles == 1:
            y[i] = a * x[i] + om * h[0]
        elif poles == 2:
            y[i] = a**2 * x[i] + 2 * om * h[0] - om**2 * h[1]
        elif poles == 3:
            y[i] = a**3 * x[i] + 3 * om * h[0] - 3 * om**2 * h[1] + om**3 * h[2]
        else:
            y[i] = a**4 * x[i] + 4 * om * h[0] - 6 * om**2 * h[1] + 4 * om**3 * h[2] - om**4 * h[3]
    return y


def linreg(y, length, offset):
    n = len(y)
    out = np.full(n, np.nan)
    xs = np.arange(length, dtype=float)
    xm = xs.mean()
    sxx = ((xs - xm) ** 2).sum()
    for i in range(length - 1, n):
        w = y[i - length + 1 : i + 1]
        wm = w.mean()
        slope = ((xs - xm) * (w - wm)).sum() / sxx
        out[i] = (wm - slope * xm) + slope * (length - 1 - offset)
    return out


def atr_rma(h, l, c, length):
    n = len(c)
    tr = np.empty(n)
    tr[0] = h[0] - l[0]
    tr[1:] = np.maximum(h[1:] - l[1:], np.maximum(abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1])))
    atr = np.full(n, np.nan)
    if n >= length:
        atr[length - 1] = tr[:length].mean()
        for i in range(length, n):
            atr[i] = (atr[i - 1] * (length - 1) + tr[i]) / length
    return atr


def supertrend(src, factor, atr):
    n = len(src)
    lower = np.full(n, np.nan)
    upper = np.full(n, np.nan)
    st = np.full(n, np.nan)
    d = np.ones(n, dtype=int)
    for i in range(n):
        lo = src[i] - factor * atr[i]
        up = src[i] + factor * atr[i]
        p_lo = 0.0 if i == 0 or np.isnan(lower[i - 1]) else lower[i - 1]
        p_up = 0.0 if i == 0 or np.isnan(upper[i - 1]) else upper[i - 1]
        s1 = src[i - 1] if i > 0 else np.nan
        # comparisons with NaN are False, exactly like Pine's na handling
        lo = lo if (lo > p_lo or s1 < p_lo) else p_lo
        up = up if (up < p_up or s1 > p_up) else p_up
        lower[i], upper[i] = lo, up
        if i == 0 or np.isnan(atr[i - 1]):
            d[i] = 1
        elif st[i - 1] == p_up:
            d[i] = -1 if src[i] > up else 1
        else:
            d[i] = 1 if src[i] < lo else -1
        st[i] = lo if d[i] == -1 else up
    return st


def kinetic_gaussian(df):
    """Return (line, trend[+1 green / -1 red], valid) for one OHLC frame."""
    c = df["Close"].to_numpy(float)
    h = df["High"].to_numpy(float)
    l = df["Low"].to_numpy(float)
    line = linreg(gaussian_filter(c, G_POLES, gaussian_alpha(G_LENGTH, G_POLES)), G_SMOOTH, G_FLATTEN)
    st = supertrend(line, ST_FACTOR, atr_rma(h, l, c, ST_ATR))
    trend = np.where(line > st, 1, -1)
    valid = ~np.isnan(line) & ~np.isnan(st)
    return line, trend, valid


def analyze(df, interval):
    """Drop the forming bar if configured, then report current trend and recent green flips."""
    if len(df) and not USE_FORMING_BAR:
        if datetime.now(ET) < df.index[-1].tz_convert(ET) + INTERVALS[interval]:
            df = df.iloc[:-1]
    if len(df) < MIN_BARS:
        return None
    _, trend, valid = kinetic_gaussian(df)
    last = len(df) - 1
    flips = []
    for j in range(max(1, last - FLIP_LOOKBACK + 1), last + 1):
        if valid[j] and valid[j - 1] and trend[j] == 1 and trend[j - 1] == -1:
            flips.append((df.index[j], last - j))
    return {"trend": int(trend[last]) if valid[last] else 0, "flips": flips, "close": float(df["Close"].iloc[-1]), "bars": len(df)}


# ---------------------------------------------------------------- data
def screen_movers(min_change=None):
    """Penny stocks up >= MIN_CHANGE% today (Yahoo screener)."""
    from yfinance import EquityQuery

    conds = [
        EquityQuery("eq", ["region", "us"]),
        EquityQuery("gte", ["percentchange", MIN_CHANGE if min_change is None else min_change]),
        EquityQuery("lt", ["intradayprice", MAX_PRICE]),
        EquityQuery("gte", ["dayvolume", MIN_VOLUME]),
    ]
    if not INCLUDE_OTC:
        conds.append(EquityQuery("is-in", ["exchange", "NMS", "NCM", "NGM", "NYQ", "ASE", "BTS"]))
    rows = []
    for off in range(0, 1000, 250):              # without a volume floor there can be more than one page of movers
        res = yf.screen(EquityQuery("and", conds), sortField="percentchange", sortAsc=False, size=250, offset=off)
        page = res.get("quotes", [])
        rows += page
        if len(page) < 250:
            break
    out = []
    for q in rows:
        sym = q.get("symbol", "")
        if not sym or "-" in sym or "=" in sym or q.get("quoteType", "EQUITY") != "EQUITY":
            continue
        if len(sym) == 5 and sym[-1] in "WRU":  # Nasdaq warrant / right / unit suffix
            continue
        out.append({
            "sym": sym,
            "name": q.get("shortName") or q.get("longName") or "",
            "price": q.get("regularMarketPrice"),
            "chg": q.get("regularMarketChangePercent"),
            "vol": q.get("regularMarketVolume"),
        })
    return out


def market_phase():
    """overnight 20:00-04:00 ET (trading from 21:00), pre 04:00-09:30, regular 09:30-16:00, post 16:00-20:00
    (override with FORCE_PHASE for testing)."""
    forced = os.environ.get("FORCE_PHASE")
    if forced in ("overnight", "pre", "regular", "post"):
        return forced
    t = datetime.now(ET)
    m = t.hour * 60 + t.minute
    if m >= 1200 or m < 240:
        return "overnight"
    return "pre" if m < 570 else ("regular" if m < 960 else "post")


def trading_date(t=None):
    """The trading day a moment belongs to.  It starts at 20:00 ET of the evening before (Nasdaq 23/5):
    Sunday 21:00 ET is already Monday's session."""
    return ((t or datetime.now(ET)) + timedelta(hours=4)).date()


_universe = {"t": 0.0, "syms": []}


def load_universe():
    """Penny-ish US stocks with enough average volume; refreshed every 30 minutes."""
    if _universe["syms"] and time.time() - _universe["t"] < 1800:
        return _universe["syms"]
    from yfinance import EquityQuery

    conds = [
        EquityQuery("eq", ["region", "us"]),
        EquityQuery("lt", ["intradayprice", MAX_PRICE * 2]),  # a $2.5 stock can be a $5 stock by +100%
    ]
    if MIN_AVG_VOL > 0:
        conds.append(EquityQuery("gte", ["avgdailyvol3m", MIN_AVG_VOL]))
    if not INCLUDE_OTC:
        conds.append(EquityQuery("is-in", ["exchange", "NMS", "NCM", "NGM", "NYQ", "ASE", "BTS"]))
    q, syms = EquityQuery("and", conds), []
    for off in range(0, 7000, 250):  # up to 7000 symbols (about 4600 at MAX_PRICE $10 with no volume floor)
        res = yf.screen(q, offset=off, size=250, sortField="avgdailyvol3m", sortAsc=False)
        rows = res.get("quotes", [])
        syms += [r["symbol"] for r in rows if r.get("quoteType", "EQUITY") == "EQUITY"]
        if len(rows) < 250:
            break
    _universe.update(t=time.time(), syms=syms)
    log(f"universe refreshed: {len(syms)} symbols")
    return syms


_yf_data = None


def batch_quotes(symbols, overnight=False):
    global _yf_data
    from yfinance.data import YfData

    if _yf_data is None:
        _yf_data = YfData()  # handles Yahoo cookie + crumb
    out = []
    for i in range(0, len(symbols), 150):
        params = {"symbols": ",".join(symbols[i : i + 150]), "formatted": "false"}
        if overnight:
            params["overnightPrice"] = "true"  # without it Yahoo leaves the overnight fields out
        r = _yf_data.get(QUOTE_URL, params=params)
        out += r.json().get("quoteResponse", {}).get("result", [])
    return out


def extended_movers(phase, min_change=None):
    """Overnight / pre-market / after-hours movers: % change vs the last regular close."""
    floor = MIN_CHANGE if min_change is None else min_change
    out = []
    today = trading_date()
    n_night = 0
    for q in batch_quotes(load_universe(), overnight=phase == "overnight"):
        sym = q.get("symbol", "")
        if not sym or "-" in sym or "=" in sym or (len(sym) == 5 and sym[-1] in "WRU"):
            continue
        reg = q.get("regularMarketChangePercent") or 0.0
        ts = None
        if phase == "overnight":
            # Yahoo has no overnight volume and no overnight 1-minute bars: only the last price and its time
            price, chg, vol = q.get("overnightMarketPrice"), q.get("overnightMarketChangePercent"), None
            stamp = q.get("overnightMarketTime")
            if not stamp:
                continue
            ts = datetime.fromtimestamp(stamp, ET)
            if trading_date(ts) != today:     # left over from an earlier night
                continue
            n_night += 1
        elif phase == "pre":
            price, chg, vol = q.get("preMarketPrice"), q.get("preMarketChangePercent"), q.get("preMarketVolume")
            if vol is not None and vol < MIN_EXT_VOLUME:
                continue
        else:
            price, post, vol = q.get("postMarketPrice"), q.get("postMarketChangePercent"), q.get("regularMarketVolume")
            chg = ((1 + reg / 100) * (1 + post / 100) - 1) * 100 if post is not None else None
            if vol is not None and vol < MIN_VOLUME:
                continue
        if price is None or chg is None or chg < floor or price >= MAX_PRICE:
            continue
        row = {"sym": sym, "name": q.get("shortName") or q.get("longName") or "", "price": price, "chg": chg, "vol": vol}
        if ts:
            row["ts"] = ts.isoformat()
        out.append(row)
    if phase == "overnight":
        log(f"overnight quotes: {n_night} symbols traded tonight, movers {len(out)}")
    return out


def find_movers(min_change=None):
    """Regular hours: screener. Overnight and pre-market: extended quotes. After-hours: both, merged by symbol."""
    phase = market_phase()
    found = {}
    if phase in ("regular", "post"):
        for m in screen_movers(min_change):
            found[m["sym"]] = m
    if phase in ("overnight", "pre", "post"):
        try:
            for m in extended_movers(phase, min_change):
                if m["sym"] not in found or (m["chg"] or 0) > (found[m["sym"]]["chg"] or 0):
                    found[m["sym"]] = m
        except Exception as e:
            log(f"extended movers failed: {e!r}")
    return sorted(found.values(), key=lambda m: -(m["chg"] or 0))


def fetch_bars(symbols, interval):
    out = {}
    for k in range(0, len(symbols), 40):
        chunk = symbols[k : k + 40]
        raw = yf.download(chunk, period=PERIOD, interval=interval, prepost=bool(PREPOST), group_by="ticker",
                          auto_adjust=False, threads=False, progress=False)
        if raw is None or raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            present = set(raw.columns.get_level_values(0))
            for s in chunk:
                if s in present:
                    d = raw[s].dropna(subset=["Close"])
                    if len(d):
                        out[s] = d
        else:
            out[chunk[0]] = raw.dropna(subset=["Close"])
    return out


# ---------------------------------------------------------------- telegram
def send(text):
    if not TG_TOKEN or not TG_CHAT:
        print("\n--- (Telegram not configured; console only) ---\n" + text + "\n")
        return
    try:
        r = requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage", timeout=15, data={
            "chat_id": TG_CHAT, "text": text, "parse_mode": "HTML", "disable_web_page_preview": "true"})
        if not r.ok:
            log(f"Telegram error {r.status_code}: {r.text[:200]}")
    except requests.RequestException as e:
        log(f"Telegram request failed: {type(e).__name__}")  # no URL: it contains the bot token


def fmt_vol(v):
    if not v:
        return "-"
    return f"{v/1e6:.1f}M" if v >= 1e6 else f"{v/1e3:.0f}K"


def link(sym):
    return f'<a href="https://www.tradingview.com/symbols/{sym}/">차트</a>'


# ---------------------------------------------------------------- state
def load_state():
    today = trading_date().isoformat()
    carry = {}
    if STATE_FILE.exists():
        try:
            s = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if s.get("date") == today:
                return s
            # a new day resets the movers watch-list, but your own tickers and the Telegram read position carry over
            carry = {k: s[k] for k in ("custom", "tg_offset") if k in s}
        except Exception:
            pass
    return {"date": today, "watch": {}, "sent": [], **carry}


def save_state(s):
    STATE_FILE.write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")


def session_open(t=None):
    """Nasdaq 23/5: Sunday 21:00 ET to Friday 20:00 ET, closed 20:00-21:00 every evening."""
    t = t or datetime.now(ET)
    return t.hour != 20 and trading_date(t).weekday() < 5


# The week is run as back-to-back jobs.  Each job stops at the next of these ET clock times and then starts the next one:
#   overnight -> 04:00 ET (18:00 KST in winter) | pre-market -> 09:20 (23:20) | regular -> 14:30 (04:30) | after-hours -> 20:00 (10:00)
PHASE_ENDS = ["04:00", "09:20", "14:30", "20:00"]
UNTIL_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
WAIT_MAX_SEC = 150 * 60  # a job waits for the open at most this long


def resolve_until(arg, now):
    """--until-et value -> the 'HH:MM' (ET) this job stops at, or None.
    'auto' = the first phase end after now (after the next open, if the market is closed now)."""
    if not arg:
        return None
    if UNTIL_RE.match(arg):
        return arg
    cur = (now + timedelta(seconds=seconds_to_open(now))).strftime("%H:%M")
    return next((p for p in PHASE_ENDS if p > cur), PHASE_ENDS[0])  # after 20:00 -> the overnight job, ends 04:00


def end_time(until, now):
    """The next moment the clock shows `until` (the overnight job runs past midnight)."""
    h, m = map(int, until.split(":"))
    end = now.replace(hour=h, minute=m, second=0, microsecond=0)
    return end if end > now else end + timedelta(days=1)


def seconds_to_open(now=None):
    """Seconds until the market is open again (0 = it is open)."""
    t = now or datetime.now(ET)
    if session_open(t):
        return 0
    opening = t.replace(hour=21, minute=0, second=0, microsecond=0)
    while opening <= t or not session_open(opening):
        opening += timedelta(days=1)
    return (opening - t).total_seconds()


def chain_next(now, until):
    """The 'until' the NEXT job should use, '' = do not start one (the weekend has begun)."""
    if not until or seconds_to_open(now) > WAIT_MAX_SEC:
        return ""
    return resolve_until("auto", now)


# ---------------------------------------------------------------- 3-minute Pivot R2
def bars_3m(rows):
    return bars_nm(rows, 3)


def bars_nm(rows, n):
    """1-minute rows [(ts, o, h, l, c, v)] (ascending, aware ET) -> n-minute bars aligned to the clock (04:00, 04:03, ...).
    A minute without trades has no row, so a bar is built only from minutes that exist (nothing is invented)."""
    out = []
    for ts, o, h, l, c, v in rows:
        key = ts.replace(minute=ts.minute - ts.minute % n, second=0, microsecond=0)
        if out and out[-1]["t"] == key:
            b = out[-1]
            b["h"], b["l"], b["c"], b["v"] = max(b["h"], h), min(b["l"], l), c, b["v"] + v
        else:
            out.append({"t": key, "o": o, "h": h, "l": l, "c": c, "v": v})
    return out


def pivot_levels(h, l, c):
    """Classic (Standard) pivot points from one bar's high / low / close."""
    p = (h + l + c) / 3.0
    return {"P": p, "R1": 2 * p - l, "R2": p + (h - l), "S1": 2 * p - h, "S2": p - (h - l)}


def r2_state(rows, now):
    """Latest price vs. R2 of the PREVIOUS (completed) 3-minute bar.  None = cannot be judged."""
    if not rows:
        return None
    last = rows[-1]
    if (now - last[0]).total_seconds() > R2_MAX_AGE_SEC:
        return None                                   # no recent trade: never alert on a stale price
    b3 = bars_3m(rows)
    if len(b3) < 2 or b3[-2]["t"].date() != b3[-1]["t"].date():
        return None
    prev, cur = b3[-2], b3[-1]
    if prev["c"] <= 0:
        return None
    range_pct = (prev["h"] - prev["l"]) / prev["c"] * 100.0
    lv = pivot_levels(prev["h"], prev["l"], prev["c"])
    price = last[4]
    # a previous bar with (almost) no range puts R2 right on its high: any uptick would "break" it, so skip
    return {"price": price, "price_ts": last[0], "levels": lv, "prev": prev, "cur_t": cur["t"], "range_pct": range_pct,
            "above": range_pct >= R2_MIN_RANGE_PCT and price > lv["R2"]}


def fmt_px(x):
    return f"{x:.4f}" if x < 1 else f"{x:.2f}"


def fetch_1m_rows(symbols, period="1d"):
    out = {}
    for k in range(0, len(symbols), 40):
        chunk = symbols[k : k + 40]
        raw = yf.download(chunk, period=period,interval="1m", prepost=bool(PREPOST), group_by="ticker",
                          auto_adjust=False, threads=False, progress=False)
        if raw is None or raw.empty:
            continue
        frames = {}
        if isinstance(raw.columns, pd.MultiIndex):
            present = set(raw.columns.get_level_values(0))
            frames = {s: raw[s] for s in chunk if s in present}
        else:
            frames = {chunk[0]: raw}
        for s, d in frames.items():
            d = d.dropna(subset=["Close"])
            if len(d):
                out[s] = [(ts.tz_convert(ET).to_pydatetime(), float(o), float(h), float(l), float(c), float(v) if v == v else 0.0)
                          for ts, o, h, l, c, v in zip(d.index, d["Open"], d["High"], d["Low"], d["Close"], d["Volume"])]
    return out


def r2_message(sym, info, st):
    lv, prev = st["levels"], st["prev"]
    chg = info.get("chg")
    head = f"🔥 <b>{sym}</b> 3분봉 Pivot R2 돌파" + (f" (당일 +{chg:.1f}%)" if chg is not None else "")
    return (f"{head}\n"
            f"현재가 <b>${fmt_px(st['price'])}</b> > R2 <b>${fmt_px(lv['R2'])}</b>  (마지막 체결 {st['price_ts']:%H:%M:%S} ET)\n"
            f"기준: 직전 3분봉 {prev['t']:%H:%M} · H {fmt_px(prev['h'])} L {fmt_px(prev['l'])} C {fmt_px(prev['c'])}\n"
            f"P {fmt_px(lv['P'])} | R1 {fmt_px(lv['R1'])} | R2 {fmt_px(lv['R2'])} | S1 {fmt_px(lv['S1'])}\n"
            f"{info.get('name', '')}\n{link(sym)}")


def check_r2(state):
    """Watch-list stocks (already up >= MIN_CHANGE): alert once per day when the last price is above R2."""
    watch = state["watch"]
    sent = state.setdefault("r2_sent", [])
    syms = [s for s in watch if s not in sent]
    if not syms:
        return
    now = datetime.now(ET)
    rows = fetch_1m_rows(syms)
    n_above = 0
    for s in syms:
        st = r2_state(rows.get(s), now)
        if st and st["above"]:
            n_above += 1
            sent.append(s)                      # recorded first: a send problem must not cause a repeat storm
            send(r2_message(s, watch[s], st))
    log(f"r2 check: {len(syms)} symbols, 1m data for {len(rows)}, above R2: {n_above}")


# ---------------------------------------------------------------- previous-day-high breakout (+16%) with the Pivot near it
def fetch_prev_day_levels(symbols):
    """Previous trading day's high / low / close (pre- and after-hours included) and its Classic Pivot levels, from 5 days of 1-minute bars."""
    out = {}
    today = trading_date()
    for k in range(0, len(symbols), 40):
        chunk = symbols[k : k + 40]
        raw = yf.download(chunk, period="5d", interval="1m", prepost=bool(PREPOST), group_by="ticker",
                          auto_adjust=False, threads=False, progress=False)
        if raw is None or raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            present = set(raw.columns.get_level_values(0))
            frames = {s: raw[s] for s in chunk if s in present}
        else:
            frames = {chunk[0]: raw}
        for s, d in frames.items():
            d = d.dropna(subset=["Close"])
            if d.empty:
                continue
            d = d.copy()
            d.index = d.index.tz_convert(ET)
            prev_days = sorted({ts.date() for ts in d.index if ts.date() < today})
            if not prev_days:
                continue
            x = d[[ts.date() == prev_days[-1] for ts in d.index]]
            h, l, c = float(x["High"].max()), float(x["Low"].min()), float(x["Close"].iloc[-1])
            if h > 0:
                out[s] = {"date": prev_days[-1].isoformat(), "h": h, "l": l, "c": c, **pivot_levels(h, l, c)}
    return out


def pdh_state(rows, lv, now):
    """Latest price vs. yesterday's high; is yesterday's Pivot near that high.  None = cannot be judged (no / stale price)."""
    if not rows or not lv:
        return None
    last = rows[-1]
    if (now - last[0]).total_seconds() > R2_MAX_AGE_SEC or trading_date(last[0]) != trading_date(now):
        return None
    near_pct = abs(lv["P"] - lv["h"]) / lv["h"] * 100.0
    return {"price": last[4], "price_ts": last[0], "above": last[4] > lv["h"], "near_pct": near_pct,
            "near": near_pct <= PDH_PIVOT_NEAR_PCT}


def pdh_message(sym, info, lv, st):
    night = "🌙 " if info.get("ts") else ""     # only overnight quotes carry their own time stamp
    return (f"{night}⭐🚨 <b>{sym}</b> 전일고가 돌파 (${fmt_px(lv['h'])}) Pivot (${fmt_px(lv['P'])})\n"
            f"ENTRY R1 {fmt_px(lv['R1'])}")


def check_pdh(state, movers_all):
    """Candidates = penny movers up >= PDH_MIN_CHANGE.  Alert once per day when the price is above yesterday's high
    AND yesterday's Pivot is within PDH_PIVOT_NEAR_PCT % of that high."""
    sent = state.setdefault("pdh_sent", [])
    levels = state.setdefault("pdh_levels", {})
    now = datetime.now(ET)
    cands = [m for m in movers_all if m["sym"] not in sent and (m.get("chg") or 0) >= PDH_MIN_CHANGE]
    if not cands:
        return
    need = [m["sym"] for m in cands if m["sym"] not in levels]
    if need:
        levels.update(fetch_prev_day_levels(need))
        for s in need:
            levels.setdefault(s, None)                  # no data: do not refetch every minute
    syms = [m["sym"] for m in cands if levels.get(m["sym"])]
    # overnight there are no 1-minute bars: the quote's last trade stands in for the latest bar
    night = {m["sym"]: [(datetime.fromisoformat(m["ts"]), *[m["price"]] * 4, 0.0)] for m in cands if m.get("ts")}
    day_syms = [s for s in syms if s not in night]
    rows = {**(fetch_1m_rows(day_syms) if day_syms else {}), **night}
    n_hit = 0
    for m in cands:
        lv = levels.get(m["sym"])
        st = pdh_state(rows.get(m["sym"]), lv, now)
        if st and st["above"] and st["near"]:
            sent.append(m["sym"])                       # recorded first: a send problem must not cause a repeat storm
            n_hit += 1
            send(pdh_message(m["sym"], m, lv, st))
    log(f"pdh check: candidates {len(cands)}, with levels {len(syms)}, alerts {n_hit}")


# ---------------------------------------------------------------- weekly Pivot R1 (+16%)
def fetch_week_levels(symbols):
    """Last completed week's high / low / close and its Classic Pivot levels (Yahoo weekly bars)."""
    out = {}
    td = trading_date()
    week_start = td - timedelta(days=td.weekday())     # Monday of this trading week
    for k in range(0, len(symbols), 40):
        chunk = symbols[k : k + 40]
        raw = yf.download(chunk, period="1mo", interval="1wk", group_by="ticker",
                          auto_adjust=False, threads=False, progress=False)
        if raw is None or raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            present = set(raw.columns.get_level_values(0))
            frames = {s: raw[s] for s in chunk if s in present}
        else:
            frames = {chunk[0]: raw}
        for s, d in frames.items():
            d = d.dropna(subset=["Close"])
            d = d[[ts.date() < week_start for ts in d.index]]
            if d.empty:
                continue
            b = d.iloc[-1]
            h, l, c = float(b["High"]), float(b["Low"]), float(b["Close"])
            if h > 0:
                out[s] = {"week": d.index[-1].date().isoformat(), "h": h, "l": l, "c": c, **pivot_levels(h, l, c)}
    return out


def hour_r2(rows):
    """Pivot R2 of the previous (completed) 1-hour bar, from 1-minute rows.  None = not enough data."""
    b = bars_nm(rows or [], 60)
    if len(b) < 2 or b[-2]["c"] <= 0:
        return None
    return pivot_levels(b[-2]["h"], b[-2]["l"], b[-2]["c"])["R2"]


def ribbon_averages(closes, price, now):
    """1-hour Guppy (GMMA) group averages: (short, long, gap %).  closes = ET-indexed 1-hour closes from Yahoo.
    Yahoo has no overnight bars (21:00-04:00 ET) while TradingView does, so those hours are filled with the price
    before them; the result is therefore an estimate.  None = not enough history."""
    if len(closes) < max(GMMA_LONG):
        return None
    hour = now.replace(minute=0, second=0, microsecond=0)
    days = {trading_date(t) for t in closes.index} | {trading_date(now)}
    extra = {}
    for d in sorted(days):
        if d.weekday() >= 5:
            continue
        start = datetime(d.year, d.month, d.day, tzinfo=ET) - timedelta(hours=3)    # 21:00 of the evening before
        for i in range(7):
            t = start + timedelta(hours=i)
            k = closes.index.searchsorted(t, side="right")
            if t <= hour and k and closes.index[k - 1] != t:
                extra[t] = float(closes.iloc[k - 1])
    s = pd.concat([closes, pd.Series(extra, dtype=float)]).sort_index() if extra else closes.copy()
    if s.index[-1] + timedelta(hours=1) <= now:         # regular-hours bars start at :30, so compare with the bar's end
        s = pd.concat([s, pd.Series({hour: price}, dtype=float)])
    else:
        s.iloc[-1] = price                              # the latest price is the close of the forming bar
    short, long_ = (float(np.mean([s.ewm(span=n, adjust=False).mean().iloc[-1] for n in g]))
                    for g in (GMMA_SHORT, GMMA_LONG))
    return short, long_, (short - long_) / long_ * 100.0


def fetch_ribbon(sym, price, now):
    d = yf.download([sym], period="3mo", interval="1h", prepost=True, group_by="ticker",
                    auto_adjust=False, threads=False, progress=False)
    if d is None or d.empty:
        return None
    if isinstance(d.columns, pd.MultiIndex):
        d = d[sym]
    c = d["Close"].dropna()
    if c.empty:
        return None
    c.index = c.index.tz_convert(ET)
    return ribbon_averages(c, price, now)


def ribbon_line(ribbon):
    if not ribbon:
        return "💥 -  🔵S - · 🟠L -"
    short, long_, gap = ribbon
    return f"💥 {gap:+.1f}%  🔵S ${fmt_px(short)} · 🟠L ${fmt_px(long_)}"


def safe_ribbon(sym, price, now):
    try:
        return fetch_ribbon(sym, price, now)
    except Exception as e:                              # the averages are extra information: never lose the alert
        log(f"{sym} 1h averages failed: {e!r}")
        return None


def wr1_message(sym, info, lv, price, r2, ribbon=None):
    night = "🌙 " if info.get("ts") else ""
    chg = info.get("chg")
    gmma = ribbon_line(ribbon)
    return (f"{night}〽️ <b>{sym}</b> 주봉 R1 돌파" + (f" (당일 +{chg:.1f}%)" if chg is not None else "") + "\n"
            f"🧱 <b>${fmt_px(lv['R1'])}</b> · 💵 <b>${fmt_px(price)}</b> · 🕐 {'$' + fmt_px(r2) if r2 else '-'}\n"
            f"{gmma}\n"
            f"{info.get('name', '')}\n{link(sym)}")


def check_wr1(state, movers_all):
    """Candidates = penny movers up >= WR1_MIN_CHANGE.  Alert once per day when the latest price is at or above
    last week's Pivot R1."""
    sent = state.setdefault("wr1_sent", [])
    levels = state.setdefault("wr1_levels", {})
    now = datetime.now(ET)
    cands = [m for m in movers_all if m["sym"] not in sent and (m.get("chg") or 0) >= WR1_MIN_CHANGE]
    if not cands:
        return
    need = [m["sym"] for m in cands if m["sym"] not in levels]
    if need:
        levels.update(fetch_week_levels(need))
        for s in need:
            levels.setdefault(s, None)                  # no data: do not refetch every minute
    cands = [m for m in cands if levels.get(m["sym"])]
    # overnight there are no 1-minute bars: the quote's last trade is the price, and there is no 1-hour R2
    day_syms = [m["sym"] for m in cands if not m.get("ts")]
    rows = fetch_1m_rows(day_syms) if day_syms else {}
    n_hit = 0
    for m in cands:
        s, lv = m["sym"], levels[m["sym"]]
        if m.get("ts"):
            price, r2 = m["price"], None
            if (now - datetime.fromisoformat(m["ts"])).total_seconds() > R2_MAX_AGE_SEC:
                continue
        else:
            r = rows.get(s)
            if not r or (now - r[-1][0]).total_seconds() > R2_MAX_AGE_SEC:
                continue                                # no recent trade: never alert on a stale price
            price, r2 = r[-1][4], hour_r2(r)
        if price is not None and price >= lv["R1"]:
            sent.append(s)                              # recorded first: a send problem must not cause a repeat storm
            n_hit += 1
            send(wr1_message(s, m, lv, price, r2, safe_ribbon(s, price, now)))
    log(f"weekly R1 check: candidates {len(cands)}, alerts {n_hit}")


# ---------------------------------------------------------------- previous high on the 1-hour chart (+16%)
def fetch_hour_highs(symbols):
    """Highest 1-hour bar (pre- and after-hours included) of the last PH_DAYS trading days before today."""
    out = {}
    today = trading_date()
    for k in range(0, len(symbols), 40):
        chunk = symbols[k : k + 40]
        raw = yf.download(chunk, period="1mo", interval="1h", prepost=bool(PREPOST), group_by="ticker",
                          auto_adjust=False, threads=False, progress=False)
        if raw is None or raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            present = set(raw.columns.get_level_values(0))
            frames = {s: raw[s] for s in chunk if s in present}
        else:
            frames = {chunk[0]: raw}
        for s, d in frames.items():
            d = d.dropna(subset=["High"])
            if d.empty:
                continue
            days = [trading_date(ts) for ts in d.index.tz_convert(ET)]
            keep = set(sorted({x for x in days if x < today})[-PH_DAYS:])
            if not keep:
                continue
            h = float(d["High"][[x in keep for x in days]].max())
            if h > 0:
                out[s] = {"h": h, "from": min(keep).isoformat(), "to": max(keep).isoformat()}
    return out


def ph_message(sym, info, lv, price, ribbon=None):
    night = "🌙 " if info.get("ts") else ""
    chg = info.get("chg")
    return (f"{night}🚩 <b>{sym}</b> 1시간봉 전고점 돌파" + (f" (당일 +{chg:.1f}%)" if chg is not None else "") + "\n"
            f"전고점 <b>${fmt_px(lv['h'])}</b>  현재가 <b>${fmt_px(price)}</b>\n"
            f"{ribbon_line(ribbon)}\n"
            f"{info.get('name', '')}\n{link(sym)}")


def check_ph(state, movers_all):
    """Candidates = penny movers up >= PH_MIN_CHANGE.  Alert once per day when the latest price is at or above
    the previous 1-hour high."""
    sent = state.setdefault("ph_sent", [])
    levels = state.setdefault("ph_levels", {})
    now = datetime.now(ET)
    cands = [m for m in movers_all if m["sym"] not in sent and (m.get("chg") or 0) >= PH_MIN_CHANGE]
    if not cands:
        return
    need = [m["sym"] for m in cands if m["sym"] not in levels]
    if need:
        levels.update(fetch_hour_highs(need))
        for s in need:
            levels.setdefault(s, None)                  # no data: do not refetch every minute
    cands = [m for m in cands if levels.get(m["sym"])]
    # overnight there are no 1-minute bars: the quote's last trade is the price
    day_syms = [m["sym"] for m in cands if not m.get("ts")]
    rows = fetch_1m_rows(day_syms) if day_syms else {}
    n_hit = 0
    for m in cands:
        s, lv = m["sym"], levels[m["sym"]]
        if m.get("ts"):
            price = m["price"]
            if (now - datetime.fromisoformat(m["ts"])).total_seconds() > R2_MAX_AGE_SEC:
                continue
        else:
            r = rows.get(s)
            if not r or (now - r[-1][0]).total_seconds() > R2_MAX_AGE_SEC:
                continue                                # no recent trade: never alert on a stale price
            price = r[-1][4]
        if price is not None and price >= lv["h"]:
            sent.append(s)                              # recorded first: a send problem must not cause a repeat storm
            n_hit += 1
            send(ph_message(s, m, lv, price, safe_ribbon(s, price, now)))
    log(f"previous-high check: candidates {len(cands)}, alerts {n_hit}")


# ---------------------------------------------------------------- upward break of the daily Pivot, with the 1-hour Pivot near it
def fetch_day_pivots(symbols):
    """Pivot P and close of the last completed daily bar (regular session) before today's trading date."""
    out = {}
    today = trading_date()
    for k in range(0, len(symbols), 40):
        chunk = symbols[k : k + 40]
        raw = yf.download(chunk, period="1mo", interval="1d", group_by="ticker",
                          auto_adjust=False, threads=False, progress=False)
        if raw is None or raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            present = set(raw.columns.get_level_values(0))
            frames = {s: raw[s] for s in chunk if s in present}
        else:
            frames = {chunk[0]: raw}
        for s, d in frames.items():
            d = d.dropna(subset=["Close"])
            d = d[[ts.date() < today for ts in d.index]]
            if d.empty:
                continue
            b = d.iloc[-1]
            h, l, c = float(b["High"]), float(b["Low"]), float(b["Close"])
            if h > 0:
                out[s] = {"date": d.index[-1].date().isoformat(), "close": c, **pivot_levels(h, l, c)}
    return out


def fetch_hour_pivots(symbols, now):
    """Pivot P of the last completed 1-hour bar (pre- and after-hours included; Yahoo has no overnight bars)."""
    out = {}
    for k in range(0, len(symbols), 40):
        chunk = symbols[k : k + 40]
        raw = yf.download(chunk, period="5d", interval="1h", prepost=bool(PREPOST), group_by="ticker",
                          auto_adjust=False, threads=False, progress=False)
        if raw is None or raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            present = set(raw.columns.get_level_values(0))
            frames = {s: raw[s] for s in chunk if s in present}
        else:
            frames = {chunk[0]: raw}
        for s, d in frames.items():
            d = d.dropna(subset=["Close"])
            if d.empty:
                continue
            if d.index[-1] + timedelta(hours=1) > now:          # the bar that is still forming
                d = d.iloc[:-1]
            if d.empty:
                continue
            b = d.iloc[-1]
            out[s] = float((b["High"] + b["Low"] + b["Close"]) / 3.0)
    return out


def pv_message(sym, info, level, price, ribbon=None):
    night = "🌙 " if info.get("ts") else ""
    return (f"{night}😎 <b>{sym}</b> 일봉 P 돌파\n"
            f"🧱 P <b>${fmt_px(level['P'])}</b> · 💵 <b>${fmt_px(price)}</b>\n"
            f"{ribbon_line(ribbon)}\n{link(sym)}")


def check_pv(state, movers_all):
    """Candidates = penny movers up >= PV_MIN_CHANGE.  Alert once per day when the price has come from below the
    daily Pivot P to at/above it AND the 1-hour Pivot is within PV_NEAR_PCT % of that daily P."""
    sent = state.setdefault("pv_sent", [])
    levels = state.setdefault("pv_levels", {})
    hours = state.setdefault("pv_h1", {})
    lows = state.setdefault("pv_low", {})
    now = datetime.now(ET)
    cands = [m for m in movers_all if m["sym"] not in sent and (m.get("chg") or 0) >= PV_MIN_CHANGE]
    if not cands:
        return
    need = [m["sym"] for m in cands if m["sym"] not in levels]
    if need:
        levels.update(fetch_day_pivots(need))
        for s in need:
            levels.setdefault(s, None)                  # no data: do not refetch every minute
    cands = [m for m in cands if levels.get(m["sym"])]
    # overnight there are no 1-minute bars: the quote's last trade is the price
    day_syms = [m["sym"] for m in cands if not m.get("ts")]
    rows = fetch_1m_rows(day_syms) if day_syms else {}
    crossed = []
    for m in cands:
        s, lv = m["sym"], levels[m["sym"]]
        if m.get("ts"):
            price = low = m["price"]
            if price is None or (now - datetime.fromisoformat(m["ts"])).total_seconds() > R2_MAX_AGE_SEC:
                continue
        else:
            r = rows.get(s)
            if not r or (now - r[-1][0]).total_seconds() > R2_MAX_AGE_SEC:
                continue                                # no recent trade: never alert on a stale price
            price = r[-1][4]
            low = min(x[3] for x in r if trading_date(x[0]) == trading_date(now))
        lows[s] = low = min(low, lows.get(s, low))
        # "upward": it was below P today (or closed below it last time) and is at/above it now
        if price >= lv["P"] and min(low, lv["close"]) < lv["P"]:
            crossed.append((m, price))
    key = f"{now:%d %H}{now.minute >= 30}"              # 1-hour bars complete on the hour or the half hour
    need = [m["sym"] for m, _ in crossed if hours.get(m["sym"], [None])[0] != key]
    if need:
        got = fetch_hour_pivots(need, now)
        for s in need:
            hours[s] = [key, got.get(s)]
    n_hit = 0
    for m, price in crossed:
        s, lv, p60 = m["sym"], levels[m["sym"]], hours[m["sym"]][1]
        if p60 and abs(p60 - lv["P"]) / lv["P"] * 100.0 <= PV_NEAR_PCT:
            sent.append(s)                              # recorded first: a send problem must not cause a repeat storm
            n_hit += 1
            send(pv_message(s, m, lv, price, safe_ribbon(s, price, now)))
    log(f"daily-P check: candidates {len(cands)}, crossed {len(crossed)}, alerts {n_hit}")


# ---------------------------------------------------------------- up >= 16% with the daily and 1-hour Pivots close together
def pn_message(sym, info, p_day, r1, price, ribbon=None):
    night = "🌙 " if info.get("ts") else ""
    return (f"{night}👀 <b>{sym}</b> 당일 +{info['chg']:.1f}%\n"
            f"🧱 P <b>${fmt_px(p_day)}</b> · 🎯 R1 <b>${fmt_px(r1)}</b> ({(r1 - p_day) / p_day * 100:+.1f}%) · 💵 <b>${fmt_px(price)}</b>\n"
            f"{ribbon_line(ribbon)}\n{info.get('name') or ''}\n{link(sym)}")


def check_pn(state, movers_all):
    """Alert once per day for a penny mover up >= PN_MIN_CHANGE % whose Pivot R1 is within PN_R1_PCT % above its Pivot P
    (the Toss chart's Pivot / R1 lines: the last completed day), at the moment it qualifies (no break of any level
    needed).  A stock that already got the daily-P break alert (😎) is skipped: that alert says the same and more."""
    sent = state.setdefault("pn_sent", [])
    skip = set(sent) | set(state.get("pv_sent", []))
    levels = state.setdefault("pv_levels", {})
    now = datetime.now(ET)
    cands = [m for m in movers_all if m["sym"] not in skip and (m.get("chg") or 0) >= PN_MIN_CHANGE and m.get("price")]
    if not cands:
        return
    need = [m["sym"] for m in cands if m["sym"] not in levels]
    if need:
        levels.update(fetch_day_pivots(need))
        for s in need:
            levels.setdefault(s, None)                  # no data: do not refetch every minute
    cands = [m for m in cands if levels.get(m["sym"])]
    n_hit = 0
    for m in cands:
        s, p_day, r1 = m["sym"], levels[m["sym"]]["P"], levels[m["sym"]]["R1"]
        if p_day > 0 and (r1 - p_day) / p_day * 100.0 <= PN_R1_PCT:
            sent.append(s)                              # recorded first: a send problem must not cause a repeat storm
            n_hit += 1
            send(pn_message(s, m, p_day, r1, m["price"], safe_ribbon(s, m["price"], now)))
    log(f"P-near check: candidates {len(cands)}, alerts {n_hit}")


# ---------------------------------------------------------------- pullback between the daily P and the 1-hour P
def pb_message(sym, name, chg, p_day, p60, price, ribbon=None, night=False):
    return (f"{'🌙 ' if night else ''}↩️ <b>{sym}</b> 되돌림 (당일 {chg:+.1f}%)\n"
            f"🧱 일봉 P <b>${fmt_px(p_day)}</b> · 🕐 60분 P <b>${fmt_px(p60)}</b> · 💵 <b>${fmt_px(price)}</b>\n"
            f"{ribbon_line(ribbon)}\n{name or ''}\n{link(sym)}")


def check_pb(state, movers_all):
    """Stocks that already got the 👀 or 😎 alert today: alert once when the price comes back down into the band between
    the daily Pivot P and the last completed 1-hour Pivot.  It has to have been above the band first (armed), so a stock
    that was already inside the band when it was announced does not alert at once.  The stock may be far below +16%
    by then, so its price is read here, not from the movers list."""
    sent = state.setdefault("pb_sent", [])
    armed = state.setdefault("pb_armed", [])
    levels = state.setdefault("pv_levels", {})
    hours = state.setdefault("pv_h1", {})
    names = {m["sym"]: m.get("name", "") for m in movers_all}
    tracked = [s for s in dict.fromkeys(state.get("pn_sent", []) + state.get("pv_sent", [])) if s not in sent and levels.get(s)]
    if not tracked:
        return
    now = datetime.now(ET)
    key = f"{now:%d %H}{now.minute >= 30}"
    need = [s for s in tracked if hours.get(s, [None])[0] != key]
    if need:
        got = fetch_hour_pivots(need, now)
        for s in need:
            hours[s] = [key, got.get(s)]
    night = market_phase() == "overnight"
    price_of = {}                                       # sym -> (last price, lowest price since the last minutes)
    if night:
        for q in batch_quotes(tracked, overnight=True):
            stamp, px = q.get("overnightMarketTime"), q.get("overnightMarketPrice")
            if px and stamp and (now - datetime.fromtimestamp(stamp, ET)).total_seconds() <= R2_MAX_AGE_SEC:
                price_of[q["symbol"]] = (float(px), float(px), float(px))
    else:
        for s, r in fetch_1m_rows(tracked).items():
            if r and (now - r[-1][0]).total_seconds() <= R2_MAX_AGE_SEC:   # no recent trade: never alert on a stale price
                recent = [x for x in r if (now - x[0]).total_seconds() <= 180] or [r[-1]]  # last trade 3-4 min old
                price_of[s] = (r[-1][4], min(x[3] for x in recent), max(x[2] for x in recent))
    n_hit = 0
    for s in tracked:
        p60, got = hours.get(s, [None, None])[1], price_of.get(s)
        if not p60 or not got:
            continue
        price, lo_px, hi_px = got
        p_day = levels[s]["P"]
        lo, hi = min(p_day, p60), max(p_day, p60)
        if price > hi and s not in armed:
            armed.append(s)
        if s in armed and lo_px <= hi and hi_px >= lo:   # the price (or this minute's range) touches the band
            sent.append(s)                              # recorded first: a send problem must not cause a repeat storm
            n_hit += 1
            chg = (price / levels[s]["close"] - 1.0) * 100.0
            send(pb_message(s, names.get(s, ""), chg, p_day, p60, price, safe_ribbon(s, price, now), night))
    log(f"pullback check: tracked {len(tracked)}, alerts {n_hit}")


# ---------------------------------------------------------------- 🤩: big dot + Buy (same rules as the TradingView script)
def cb_signals(d):
    """Per completed bar: dot (WaveTrend up-cross at/below CB_DOT_LEVEL), buy (Heikin Ashi Supertrend 10/3 turns up),
    combo (the second of the two arrives within CB_WINDOW bars of the first)."""
    ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
    src = (d["High"] + d["Low"] + d["Close"]) / 3.0
    esa = ema(src, 9)
    ci = ((src - esa) / (0.015 * ema((src - esa).abs(), 9))).replace([np.inf, -np.inf], np.nan)
    wt1 = ema(ci, 12)
    wt2 = wt1.rolling(3).mean()
    dot = ((wt1 > wt2) & (wt1.shift() <= wt2.shift()) & (wt2 <= CB_DOT_LEVEL)).to_numpy()

    o, h, l, c = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    hc = (o + h + l + c) / 4.0
    ho = np.empty(len(d))
    ho[0] = (o[0] + c[0]) / 2.0
    for i in range(1, len(d)):
        ho[i] = (ho[i - 1] + hc[i - 1]) / 2.0
    hh = np.maximum.reduce([h, ho, hc])
    hl = np.minimum.reduce([l, ho, hc])
    prev = np.concatenate([[hc[0]], hc[:-1]])
    tr = np.maximum.reduce([hh - hl, np.abs(hh - prev), np.abs(hl - prev)])
    atr = pd.Series(tr).ewm(alpha=1 / 10, adjust=False).mean().to_numpy()

    buy = np.zeros(len(d), dtype=bool)
    combo = np.zeros(len(d), dtype=bool)
    up = dn = None
    trend, last_dot, last_buy = 1, None, None
    for i in range(len(d)):
        bu, bd = (hh[i] + hl[i]) / 2.0 + 3.0 * atr[i], (hh[i] + hl[i]) / 2.0 - 3.0 * atr[i]
        up = bu if up is None or bu < up or prev[i] > up else up
        dn = bd if dn is None or bd > dn or prev[i] < dn else dn
        old = trend
        if trend == 1 and hc[i] < dn:
            trend = -1
        elif trend == -1 and hc[i] > up:
            trend = 1
        buy[i] = old == -1 and trend == 1
        if dot[i]:
            last_dot = i
        if buy[i]:
            last_buy = i
        combo[i] = ((buy[i] and last_dot is not None and i - last_dot <= CB_WINDOW)
                    or (dot[i] and trend == 1 and last_buy is not None and i - last_buy <= CB_WINDOW))
    return pd.DataFrame({"dot": dot, "buy": buy, "combo": combo}, index=d.index)


def cb_choch(d, n=5):
    """The bullish CHoCH line as of the last bar of d (swing = n bars each side, break on a close):
    (level, "대기") while the structure is down and that swing high is still unbroken,
    (level, "돌파") once the structure has turned up through it, None when there is no such line."""
    h, l, c = (d[k].to_numpy(float) for k in ("High", "Low", "Close"))
    hi = lo = broken = None
    trend = 0
    for i in range(len(d)):
        j = i - n                                      # a swing is confirmed n bars later
        if j >= n:
            if h[j] == h[j - n : i + 1].max():
                hi = h[j]
            if l[j] == l[j - n : i + 1].min():
                lo = l[j]
        if hi is not None and c[i] > hi:
            if trend == -1:
                broken = hi
            trend, hi = 1, None
        if lo is not None and c[i] < lo:
            trend, lo = -1, None
    if trend == -1:
        return None if hi is None else (float(hi), "대기")
    return None if trend == 0 or broken is None else (float(broken), "돌파")


def cb_bar_end(t):
    """When the bar starting at t (ET) closes, or None for a row that is not on the bar grid (Yahoo's live row).
    1-hour bars start on the hour before and after the regular session and at :30 inside it (09:30, 10:30, ...),
    so the 09:00 and 15:30 bars are only half an hour long."""
    n = CB_INTERVAL_MIN
    step = timedelta(minutes=n)
    if t.second:
        return None
    if n != 60:
        return t + step if t.minute % n == 0 else None
    regular = 570 <= t.hour * 60 + t.minute < 960
    if t.minute != (30 if regular else 0):
        return None
    if not regular and t.hour == 9:
        return t + timedelta(minutes=30)
    if regular and t.hour == 15:
        return t + timedelta(minutes=30)
    return t + step


def cb_state(d, now):
    """The signal on one of the last two completed bars of today's session, or None."""
    step = timedelta(minutes=CB_INTERVAL_MIN)
    d = d.copy()
    d.index = d.index.tz_convert(ET)
    ends = [cb_bar_end(t) for t in d.index]
    keep = [e is not None and e <= now for e in ends]  # completed bars only
    d, ends = d[keep], [e for e, k in zip(ends, keep) if k]
    if len(d) < MIN_BARS:
        return None
    sig = cb_signals(d)
    for i in (len(d) - 1, len(d) - 2):
        t = d.index[i]
        if not sig["combo"].iloc[i] or trading_date(t) != trading_date(now) or now - ends[i] > step:
            continue                                   # no signal, or too old to be news (e.g. right after a restart)
        return {"price": float(d["Close"].iloc[i]), "bar": t, "choch": cb_choch(d.iloc[: i + 1])}
    return None


def cb_message(sym, info, st):
    chg = info.get("chg")
    bar = "1시간봉" if CB_INTERVAL_MIN == 60 else f"{CB_INTERVAL_MIN}분봉"
    choch = f"${fmt_px(st['choch'][0])} ({st['choch'][1]})" if st["choch"] else "-"
    return (f"🤩 <b>{sym}</b> · + Buy · {bar}" + (f" (당일 +{chg:.1f}%)" if chg is not None else "") + "\n"
            f"💵 <b>${fmt_px(st['price'])}</b> · CHoCh {choch}\n"
            f"{info.get('name') or ''}\n{link(sym)}")


def check_cb(state):
    """Watch-list stocks (up >= MIN_CHANGE today): alert once per day when the big dot and the Buy are both there."""
    if market_phase() == "overnight":                   # Yahoo has no overnight bars
        return
    watch = state["watch"]
    sent = state.setdefault("cb_sent", [])
    slots = state.setdefault("cb_slot", {})
    now = datetime.now(ET)
    # bars only change when one closes: read once at the close and once 2 minutes later (late data).
    # 1-hour bars close on the hour or the half hour, so they are read on the half-hour grid.
    n = CB_INTERVAL_MIN
    grid = min(n, 30)
    key = f"{now:%d %H} {now.minute // grid} {now.minute % grid >= 2}"
    syms = [s for s in watch if s not in sent and slots.get(s) != key]
    if not syms:
        return
    n_hit = n_data = 0
    for k in range(0, len(syms), 40):
        chunk = syms[k : k + 40]
        raw = yf.download(chunk, period="3mo" if n == 60 else "1mo", interval=f"{n}m", prepost=bool(PREPOST), group_by="ticker",
                          auto_adjust=False, threads=False, progress=False)
        if raw is None or raw.empty:
            continue
        for s in chunk:
            if not isinstance(raw.columns, pd.MultiIndex):
                d = raw
            elif s in set(raw.columns.get_level_values(0)):
                d = raw[s]
            else:
                continue
            d = d.dropna(subset=["Close"])
            if d.empty:
                continue
            n_data += 1
            slots[s] = key
            st = cb_state(d, datetime.now(ET))
            if st:
                sent.append(s)                          # recorded first: a send problem must not cause a repeat storm
                n_hit += 1
                send(cb_message(s, watch[s], st))
    log(f"dot+Buy check ({n}m): {len(syms)} symbols, data for {n_data}, alerts {n_hit}")


# ---------------------------------------------------------------- 🎯 pullback to the daily Pivot after a 🤩
def dip_message(sym, info, p_day, price):
    return (f"🎯 <b>{sym}</b> · 눌림 · 일봉 P\n"
            f"💵 <b>${fmt_px(price)}</b> · P <b>${fmt_px(p_day)}</b>\n"
            f"{info.get('name') or ''}\n{link(sym)}")


def check_dip(state):
    """Stocks that got the 🤩 alert today: alert once when the price comes back down to DIP_P_PCT % above the daily
    Pivot P.  The price has to be seen above that line first; only trades after that moment count as the pullback."""
    sent = state.setdefault("dip_sent", [])
    armed = state.setdefault("dip_armed", {})           # sym -> when it was first seen above the line
    levels = state.setdefault("dip_levels", {})
    tracked = [s for s in state.get("cb_sent", []) if s not in sent]
    if not tracked:
        return
    need = [s for s in tracked if s not in levels]
    if need:
        got = fetch_day_pivots(need)
        for s in need:
            if s in got:
                levels[s] = got[s]                      # a stock without data is tried again next time
    tracked = [s for s in tracked if s in levels and levels[s]["P"] > 0]
    if not tracked:
        return
    rows = fetch_1m_rows(tracked)
    now = datetime.now(ET)
    n_hit = 0
    for s in tracked:
        r = rows.get(s)
        if not r or (now - r[-1][0]).total_seconds() > R2_MAX_AGE_SEC:
            continue                                    # no recent trade: never alert on a stale price
        price, p_day = r[-1][4], levels[s]["P"]
        line = p_day * (1 + DIP_P_PCT / 100)
        if s not in armed:
            if price > line:
                armed[s] = now.isoformat()
            continue
        since = datetime.fromisoformat(armed[s])
        low = min([price] + [x[3] for x in r if x[0] > since and (now - x[0]).total_seconds() <= 180])
        if low <= line:
            sent.append(s)                              # recorded first: a send problem must not cause a repeat storm
            n_hit += 1
            send(dip_message(s, state["watch"].get(s, {}), p_day, price))
    log(f"pullback-to-P check: tracked {len(tracked)}, alerts {n_hit}")


# ---------------------------------------------------------------- 🔄 8 EMA back above 21 EMA after a pullback (3-minute chart)
def ema_cross(rows, since, now):
    """rows = 1-minute rows over several days (warm-up for the averages).  A hit is a completed 3-minute bar, closing
    after `since` and within the last EMA_MAX_AGE_SEC, on which EMA 8 closes above EMA 21 after at least EMA_MIN_BELOW
    bars at or below it (the pullback), and EMA 8 is still above on the latest completed bar.
    Returns {"bar", "ema8", "ema21"} or None."""
    done = [b for b in bars_3m(rows) if b["t"] + timedelta(minutes=3) <= now]
    if len(done) < 2 * EMA_SLOW:
        return None
    closes = pd.Series([b["c"] for b in done])
    fast, slow = (closes.ewm(span=n, adjust=False).mean().tolist() for n in (EMA_FAST, EMA_SLOW))
    if fast[-1] <= slow[-1]:
        return None
    for i in (len(done) - 1, len(done) - 2):
        end = done[i]["t"] + timedelta(minutes=3)
        if end <= since or (now - end).total_seconds() > EMA_MAX_AGE_SEC:
            continue
        if fast[i] > slow[i] and all(fast[i - k] <= slow[i - k] for k in range(1, EMA_MIN_BELOW + 1)):
            return {"bar": done[i]["t"], "ema8": fast[i], "ema21": slow[i]}
    return None


def ema_message(sym, info, mark, price, ema21):
    return (f"🔄 <b>{sym}</b> · 눌림 후 8/21 EMA 돌파 · 3분봉\n"
            f"💵 <b>${fmt_px(price)}</b> · 21EMA <b>${fmt_px(ema21)}</b> · {mark} 종목\n"
            f"{info.get('name') or ''}\n{link(sym)}")


def check_ema(state):
    """Stocks that got the 👀 / 😎 / 🤩 alert today: alert once when EMA 8 crosses back above EMA 21 on the 3-minute
    chart after that alert.  Overnight there are no 1-minute bars, so nothing is judged then."""
    sent = state.setdefault("ema_sent", [])
    since = state.setdefault("ema_since", {})           # sym -> when its first alert was seen
    source = {}
    for key, mark in (("pn_sent", "👀"), ("pv_sent", "😎"), ("cb_sent", "🤩")):
        for s in state.get(key, []):
            source[s] = mark
    now = datetime.now(ET)
    tracked = [s for s in source if s not in sent]
    for s in tracked:
        since.setdefault(s, now.isoformat())
    if not tracked or market_phase() == "overnight":
        return
    rows = fetch_1m_rows(tracked, period="5d")
    now = datetime.now(ET)
    n_hit = 0
    for s in tracked:
        r = rows.get(s)
        hit = ema_cross(r, datetime.fromisoformat(since[s]), now) if r else None
        if hit:
            sent.append(s)                              # recorded first: a send problem must not cause a repeat storm
            n_hit += 1
            send(ema_message(s, state["watch"].get(s, {}), source[s], r[-1][4], hit["ema21"]))
    log(f"8/21 EMA check: tracked {len(tracked)}, data for {sum(1 for s in tracked if s in rows)}, alerts {n_hit}")


# ---------------------------------------------------------------- your own tickers (typed in Telegram) -> 3m "5H" breakout
# ---------------------------------------------------------------- ⚡ 10m / 60m Pivots close together, then +15%
def session_pivots(d):
    """(P of the last 10-minute bar, P of the last 60-minute bar) of one regular session, from its 5-minute bars
    (index in ET).  10-minute bars sit on the clock, 60-minute bars start at 09:30 as on a regular-hours chart; a bar
    without trades does not exist, so "last" is the last one that traded."""
    mins = np.asarray(d.index.hour * 60 + d.index.minute) - 570
    out = []
    for n in (10, 60):
        key = mins // n
        b = d[key == key[-1]]
        out.append((float(b["High"].max()) + float(b["Low"].min()) + float(b["Close"].iloc[-1])) / 3.0)
    return out


def fetch_close_pivots(symbols):
    """The two Pivots the chart shows before the open: from the last regular session before today's trading date."""
    out = {}
    today = trading_date()
    for k in range(0, len(symbols), 40):
        chunk = symbols[k : k + 40]
        raw = yf.download(chunk, period="5d", interval="5m", prepost=False, group_by="ticker",
                          auto_adjust=False, threads=False, progress=False)
        if raw is None or raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            present = set(raw.columns.get_level_values(0))
            frames = {s: raw[s] for s in chunk if s in present}
        else:
            frames = {chunk[0]: raw}
        for s, d in frames.items():
            d = d.dropna(subset=["Close"])
            if d.empty:
                continue
            d.index = d.index.tz_convert(ET)
            d = d[[x < today for x in d.index.date]]
            if d.empty:
                continue
            day = d.index.date[-1]
            p10, p60 = session_pivots(d[d.index.date == day])
            if p10 > 0 and p60 > 0:
                out[s] = {"date": day.isoformat(), "p10": p10, "p60": p60, "close": float(d["Close"].iloc[-1])}
    return out


def tp_message(sym, info, lv, price):
    night = "🌙 " if info.get("ts") else ""
    gap = (max(lv["p10"], lv["p60"]) / min(lv["p10"], lv["p60"]) - 1) * 100
    return (f"{night}⚡ <b>{sym}</b> 당일 +{info['chg']:.1f}%\n"
            f"🧱 10분 P <b>${fmt_px(lv['p10'])}</b> · 60분 P <b>${fmt_px(lv['p60'])}</b> ({gap:.1f}%) · "
            f"💵 <b>${fmt_px(price)}</b>\n{info.get('name') or ''}\n{link(sym)}")


def check_tp(state, movers_all):
    """Watch = stocks whose 10-minute and 60-minute Pivots at yesterday's close were within TP_NEAR_PCT % of each
    other; once per day when such a stock is up TP_MIN_CHANGE % or more, put it on the breakout list (TP_BREAK) or
    alert right away.  Only movers need to be looked up."""
    sent = state.setdefault("tp_sent", [])
    watching = state.setdefault("br_watch", {})
    levels = state.setdefault("tp_levels", {})
    now = datetime.now(ET)
    if TP_BREAK:
        for s in sent:                                  # already messaged earlier today: watch those for a breakout too
            watching.setdefault(s, {"since": now.isoformat(), "name": state.get("watch", {}).get(s, {}).get("name", "")})
    done = watching if TP_BREAK else sent
    cands = [m for m in movers_all if m["sym"] not in done and (m.get("chg") or 0) >= TP_MIN_CHANGE and m.get("price")]
    if not cands:
        return
    need = [m["sym"] for m in cands if m["sym"] not in levels]
    if need:
        levels.update(fetch_close_pivots(need))
        for s in need:
            levels.setdefault(s, None)                  # no data: do not refetch every minute
    n_hit = 0
    for m in cands:
        s, lv = m["sym"], levels.get(m["sym"])
        if not lv:
            continue
        if m.get("ts") and (now - datetime.fromisoformat(m["ts"])).total_seconds() > R2_MAX_AGE_SEC:
            continue                                    # overnight: never alert on a stale price
        # Yahoo keeps showing yesterday's % change for a stock that has not traded yet today: measure it ourselves
        if m["price"] < lv["close"] * (1 + TP_MIN_CHANGE / 100):
            continue
        if (max(lv["p10"], lv["p60"]) / min(lv["p10"], lv["p60"]) - 1) * 100 <= TP_NEAR_PCT:
            n_hit += 1
            if TP_BREAK:
                watching[s] = {"since": now.isoformat(), "name": m.get("name") or ""}
                continue
            sent.append(s)                              # recorded first: a send problem must not cause a repeat storm
            send(tp_message(s, m, lv, m["price"]))
    log(f"10m/60m Pivot check: candidates {len(cands)}, {'added to breakout watch' if TP_BREAK else 'alerts'} {n_hit}")


def break_state(d, since, now):
    """d = 5-minute bars (index in ET).  The first fresh, completed 10-minute bar of today (from 04:00 ET) that ended
    after `since` and closed above the highest high of the TP_BREAK_BARS 10-minute bars before it, as
    (bar end, close, level), else None.  A 10-minute slot without trades does not exist."""
    d = d[(d.index >= now.replace(hour=4, minute=0, second=0, microsecond=0)) & (d.index <= now)]
    if d.empty:
        return None
    g = d.groupby(d.index.floor("10min"))
    high, close = g["High"].max(), g["Close"].last()
    level = high.shift(1).rolling(TP_BREAK_BARS).max()
    for t, c, lv in zip(close.index, close, level):
        end = t + timedelta(minutes=10)
        if end <= since or end + timedelta(seconds=60) > now:    # 60 s for the last 5-minute bar to arrive
            continue
        if (now - end).total_seconds() <= TP_BREAK_MAX_AGE_SEC and c > lv:
            return end, float(c), float(lv)
    return None


def news_since(now):
    """16:00 ET of the last weekday before now's trading date: news from then on counts as today's."""
    d = trading_date(now) - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return datetime(d.year, d.month, d.day, 16, tzinfo=ET)


# headline words: good = something concrete happened; bad = dilution, listing or legal trouble (wins over good)
NEWS_GOOD_RE = re.compile(
    r"\b(contract|subcontract|agreement|award(s|ed)?|purchase orders?|secures?d?|wins?|won|partnership|partners with|"
    r"collaboration|acquires?d?|to be acquired|merger|approv(al|ed|es)|clearance|cleared|patent|prevails?|"
    r"record (revenue|sales|quarter|results)|raises? guidance|profitab(le|ility)|positive|repurchase|buyback|"
    r"strategic investment|regains?|regained)\b", re.I)
NEWS_BAD_RE = re.compile(
    r"offering|registered direct|private placement|securities purchase|sales agreement|at-the-market|\bpric(ed|ing)\b|"
    r"warrant|dilut|reverse (stock )?split|share consolidation|delist|deficiency|non-?compliance|investigat|class action|"
    r"investor alert|bankrupt|chapter 11|going concern|\bmiss(es|ed)\b|downgrade|terminat|suspen(d|sion)|resign|"
    r"non-binding|letter of intent|inducement", re.I)


def has_good_news(sym):
    """True when Yahoo lists good news about this stock (not a market round-up) since the last regular close: at
    least one headline with a NEWS_GOOD_RE word and none with a NEWS_BAD_RE word."""
    try:
        news = yf.Search(sym, max_results=1, news_count=10).news or []
    except Exception as e:                          # no tag rather than no alert
        log(f"{sym} news lookup failed: {type(e).__name__}")
        return False
    since = news_since(datetime.now(ET)).timestamp()
    titles = [n.get("title") or "" for n in news
              if sym in (n.get("relatedTickers") or []) and len(n["relatedTickers"]) <= 2
              and (n.get("providerPublishTime") or 0) >= since]
    return any(NEWS_GOOD_RE.search(t) for t in titles) and not any(NEWS_BAD_RE.search(t) for t in titles)


def break_message(sym, ent, close, level, base, news=False):
    day = f" · 당일 {(close / base - 1) * 100:+.1f}%" if base else ""
    tag = " · News ❤️" if news else ""
    return (f"⚡ <b>{sym}</b> 10분봉 {TP_BREAK_BARS}봉 돌파{day}{tag}\n"
            f"💵 <b>${fmt_px(close)}</b> · 돌파선 <b>${fmt_px(level)}</b>\n{ent.get('name') or ''}\n{link(sym)}")


def check_break(state):
    """Alert once per day when a watched ⚡ stock closes a 10-minute bar above the highs of the bars before it."""
    now = datetime.now(ET)
    if market_phase() == "overnight" or now.minute % 10 < 1:        # Yahoo has no overnight bars
        return
    watching = state.get("br_watch") or {}
    sent = state.setdefault("br_sent", [])
    slots = state.setdefault("br_slot", {})
    # bars only close every 10 minutes: read at 1 minute past and once more from 3 minutes past (late data)
    key = f"{now:%d %H} {now.minute // 10} {now.minute % 10 >= 3}"
    syms = [s for s in watching if s not in sent and slots.get(s) != key]
    if not syms:
        return
    n_hit = n_data = 0
    for k in range(0, len(syms), 40):
        chunk = syms[k : k + 40]
        raw = yf.download(chunk, period="5d", interval="5m", prepost=True, group_by="ticker",
                          auto_adjust=False, threads=False, progress=False)
        if raw is None or raw.empty:
            continue
        for s in chunk:
            if not isinstance(raw.columns, pd.MultiIndex):
                d = raw
            elif s in set(raw.columns.get_level_values(0)):
                d = raw[s]
            else:
                continue
            d = d.dropna(subset=["Close"])
            if d.empty:
                continue
            d = d.copy()
            d.index = d.index.tz_convert(ET)
            n_data += 1
            slots[s] = key
            hit = break_state(d, datetime.fromisoformat(watching[s]["since"]), datetime.now(ET))
            if hit:
                sent.append(s)                              # recorded first: a send problem must not cause a repeat storm
                n_hit += 1
                base = (state.get("tp_levels", {}).get(s) or {}).get("close")
                send(break_message(s, watching[s], hit[1], hit[2], base, has_good_news(s)))
    log(f"10m breakout check: watching {len(watching)}, read {len(syms)}, data for {n_data}, alerts {n_hit}")


TICKER_RE = re.compile(r"^\$?([A-Za-z]{1,5}(?:[.\-][A-Za-z]{1,2})?)$")
REMOVE_WORDS = {"삭제", "제거", "remove", "del", "delete", "rm"}
LIST_WORDS = {"목록", "리스트", "list", "상태"}
HELP_WORDS = {"도움말", "help", "?"}
IGNORE_WORDS = {"hi", "hello", "hey", "ok", "okay", "yes", "no", "go", "thx", "thanks", "test", "start", "stop", "시작", "중지"}
HELP_TEXT = ("사용법\n• 티커를 보내면 감시 시작 (여러 개는 띄어쓰기): GYGY ABCD\n• 삭제 GYGY\n• 목록\n"
             "3분봉 '5H'(직전 완성된 3분봉 5개의 최고 고가) 위로 올라오면 알려 드립니다.")


def parse_command(text):
    """Telegram text -> ('add'|'remove'|'list'|'help', [tickers]) or None when it is not a command."""
    t = (text or "").strip()
    if not t or len(t) > 80:
        return None
    parts = [p for p in re.split(r"[\s,;]+", t) if p]
    if not parts:
        return None
    head = parts[0].lower()
    if head in HELP_WORDS and len(parts) == 1:
        return ("help", [])
    if head in LIST_WORDS and len(parts) == 1:
        return ("list", [])
    if head in REMOVE_WORDS:
        syms = [m.group(1).upper() for p in parts[1:] if (m := TICKER_RE.match(p))]
        return ("remove", syms) if syms and len(syms) == len(parts) - 1 else None
    if len(parts) > 15 or any(p.lower() in IGNORE_WORDS for p in parts):
        return None
    syms = []
    for p in parts:
        m = TICKER_RE.match(p)
        if not m:
            return None
        syms.append(m.group(1).upper())
    return ("add", syms)


def five_high_state(rows, now, n=5):
    """Last price vs. the 3-minute 'nH': the highest HIGH of the previous n COMPLETED 3-minute bars.
    The bar that is still forming is excluded, otherwise the price could never be above its own high."""
    if not rows:
        return None
    last = rows[-1]
    out = {"price": last[4], "price_ts": last[0], "stale": (now - last[0]).total_seconds() > R2_MAX_AGE_SEC,
           "level": None, "above": None, "span": None}
    b3 = bars_3m(rows)
    recent = b3[-(n + 1):]
    if len(recent) < n + 1 or any(b["t"].date() != recent[-1]["t"].date() for b in recent):
        return out                                    # not enough completed bars yet today
    done = recent[:-1]
    out["level"] = max(b["h"] for b in done)
    out["above"] = last[4] > out["level"]
    out["span"] = (done[0]["t"], done[-1]["t"])
    return out


def symbol_exists(sym):
    try:
        return len(yf.Ticker(sym).history(period="5d")) > 0
    except Exception:
        return False


def tg_get_updates(offset):
    params = {"timeout": 0, "allowed_updates": json.dumps(["message"])}
    if offset:
        params["offset"] = offset
    try:
        r = requests.get(f"https://api.telegram.org/bot{TG_TOKEN}/getUpdates", params=params, timeout=15)
    except requests.RequestException as e:
        log(f"telegram getUpdates failed: {type(e).__name__}")     # no URL: it contains the bot token
        return None
    if r.status_code == 409:
        log("telegram getUpdates 409 (a webhook is set?) - ticker commands are off")
        return None
    if not r.ok:
        log(f"telegram getUpdates HTTP {r.status_code}")
        return None
    return r.json().get("result", [])


def add_custom(state, sym):
    custom = state.setdefault("custom", {})
    if sym in custom:
        send(f"ℹ️ <b>{sym}</b> 이미 감시 중입니다.")
        return
    if len(custom) >= CUSTOM_MAX:
        send(f"⚠️ 감시 종목이 {CUSTOM_MAX}개라 더 추가할 수 없습니다. '삭제 티커'로 정리해 주세요.")
        return
    now = datetime.now(ET)
    rows = fetch_1m_rows([sym]).get(sym)
    if not rows:
        if not symbol_exists(sym):
            send(f"❌ <b>{sym}</b>: 종목을 찾을 수 없습니다. 티커를 확인해 주세요.")
            return
        custom[sym] = {"added": now.isoformat(), "above": None, "last_alert": None}
        send(f"✅ <b>{sym}</b> 감시 시작 (오늘 거래 데이터가 아직 없어서 거래가 생기면 판정합니다)")
        return
    st = five_high_state(rows, now)
    custom[sym] = {"added": now.isoformat(), "above": st["above"] if st and not st["stale"] else None, "last_alert": None}
    if st["level"] is None:
        send(f"✅ <b>{sym}</b> 감시 시작 · 현재가 ${fmt_px(st['price'])} (완성된 3분봉이 5개 미만이라 5H 계산 대기)")
        return
    pos = "5H <b>위</b>" if st["above"] else "5H 아래"
    note = "  ※ 마지막 체결이 오래됨" if st["stale"] else ""
    extra = "\n이미 위에 있어서, 아래로 내려갔다가 다시 올라올 때 알려 드립니다." if st["above"] else ""
    send(f"✅ <b>{sym}</b> 감시 시작 · 현재가 ${fmt_px(st['price'])} · 3분봉 5H ${fmt_px(st['level'])} → {pos}{note}{extra}")


def handle_command(state, cmd):
    kind, syms = cmd
    custom = state.setdefault("custom", {})
    if kind == "help":
        send(HELP_TEXT)
    elif kind == "list":
        if not custom:
            send("감시 중인 종목이 없습니다. 티커를 보내 주세요. (예: GYGY)")
            return
        rows = fetch_1m_rows(list(custom))
        now = datetime.now(ET)
        lines = []
        for s in custom:
            st = five_high_state(rows.get(s), now)
            if not st or st["level"] is None:
                lines.append(f"• {s}: 5H 계산 대기")
            else:
                lines.append(f"• {s}: ${fmt_px(st['price'])} / 5H ${fmt_px(st['level'])} → {'위' if st['above'] else '아래'}")
        send("📋 감시 목록\n" + "\n".join(lines))
    elif kind == "remove":
        gone = [s for s in syms if custom.pop(s, None) is not None]
        miss = [s for s in syms if s not in gone]
        send((f"🗑 삭제: {', '.join(gone)}" if gone else "") + (("\n" if gone else "") + f"목록에 없음: {', '.join(miss)}" if miss else ""))
    elif kind == "add":
        for s in syms:
            add_custom(state, s)


def process_telegram(state):
    """Read new messages from YOUR chat only and run add / remove / list commands."""
    if not TG_TOKEN or not TG_CHAT:
        return
    updates = tg_get_updates(state.get("tg_offset") or None)
    if not updates:
        return
    now_ts = time.time()
    for u in updates:
        state["tg_offset"] = u["update_id"] + 1
        m = u.get("message") or {}
        if str((m.get("chat") or {}).get("id")) != str(TG_CHAT):
            continue                                  # anyone else who finds the bot is ignored
        if (m.get("from") or {}).get("is_bot") or now_ts - m.get("date", 0) > CUSTOM_MSG_MAX_AGE_SEC:
            continue
        cmd = parse_command(m.get("text"))
        if cmd:
            try:
                handle_command(state, cmd)
            except Exception as e:                    # one bad command must not stop the others
                log(f"command failed: {e!r}")


def check_custom(state):
    """Alert when a ticker you added goes from BELOW to ABOVE its 3-minute 5H."""
    custom = state.get("custom") or {}
    if not custom:
        return
    now = datetime.now(ET)
    rows = fetch_1m_rows(list(custom))
    n_alert = 0
    for sym, ent in custom.items():
        st = five_high_state(rows.get(sym), now)
        if not st or st["level"] is None or st["stale"]:
            continue                                  # cannot judge: keep the previous state
        if ent.get("above") is False and st["above"]:
            last = ent.get("last_alert")
            if not last or (now - datetime.fromisoformat(last)).total_seconds() >= CUSTOM_COOLDOWN_SEC:
                a, b = st["span"]
                send(f"🔼 <b>{sym}</b> 3분봉 5H 돌파\n현재가 <b>${fmt_px(st['price'])}</b> > 5H <b>${fmt_px(st['level'])}</b>  "
                     f"(마지막 체결 {st['price_ts']:%H:%M:%S} ET)\n기준: 직전 완성된 3분봉 5개({a:%H:%M}~{b:%H:%M})의 최고 고가\n{link(sym)}")
                ent["last_alert"] = now.isoformat()
                n_alert += 1
        ent["above"] = st["above"]
    log(f"custom check: {len(custom)} tickers, 1m data for {len(rows)}, alerts: {n_alert}")


# ---------------------------------------------------------------- one cycle
def cycle(state):
    try:
        movers_all = find_movers(min([MIN_CHANGE] + [PDH_MIN_CHANGE] * bool(PDH_ALERTS) + [WR1_MIN_CHANGE] * bool(WR1_ALERTS)
                                      + [PH_MIN_CHANGE] * bool(PH_ALERTS) + [PV_MIN_CHANGE] * bool(PV_ALERTS)
                                      + [PN_MIN_CHANGE] * bool(PN_ALERTS) + [TP_MIN_CHANGE] * bool(TP_ALERTS)))
    except Exception as e:  # keep running on transient Yahoo errors
        log(f"screener failed: {e!r}")
        movers_all = []
    movers = [m for m in movers_all if (m.get("chg") or 0) >= MIN_CHANGE]

    watch = state["watch"]
    fresh = []
    for m in movers:
        if m["sym"] in watch:
            watch[m["sym"]].update({k: m[k] for k in ("price", "chg", "vol")})
        elif len(watch) < MAX_WATCH:
            watch[m["sym"]] = {**m, "first_seen": datetime.now(ET).isoformat()}
            fresh.append(m)
    if fresh and MOVER_ALERTS:
        night = "🌙 " if fresh[0].get("ts") else ""
        if len(fresh) <= 3:
            for m in fresh:
                vol = "야간장" if night else f"거래량 {fmt_vol(m['vol'])}"
                send(f"{night}🚀 <b>{m['sym']}</b> +{m['chg']:.1f}% · ${m['price']:.2f} · {vol}\n{m['name']}\n{link(m['sym'])}")
        else:
            rows = "\n".join(f"• <b>{m['sym']}</b> +{m['chg']:.1f}% ${m['price']:.2f}"
                             + ("" if night else f" ({fmt_vol(m['vol'])})") for m in fresh)
            send(f"{night}🚀 페니 +{MIN_CHANGE:.0f}% 신규 {len(fresh)}종목\n{rows}")
    log(f"movers={len(movers)} new={len(fresh)} watchlist={len(watch)}")
    if CUSTOM_ALERTS:
        try:
            process_telegram(state)
            check_custom(state)
        except Exception as e:                  # never let this stop the main alerts
            log(f"custom watch failed: {e!r}")
    if R2_ALERTS and watch:
        try:
            check_r2(state)
        except Exception as e:                  # never let the R2 check stop the main alerts
            log(f"r2 check failed: {e!r}")
    if PDH_ALERTS:
        try:
            check_pdh(state, movers_all)
        except Exception as e:                  # never let this check stop the main alerts
            log(f"pdh check failed: {e!r}")
    if WR1_ALERTS:
        try:
            check_wr1(state, movers_all)
        except Exception as e:                  # never let this check stop the main alerts
            log(f"weekly R1 check failed: {e!r}")
    if PH_ALERTS:
        try:
            check_ph(state, movers_all)
        except Exception as e:                  # never let this check stop the main alerts
            log(f"previous-high check failed: {e!r}")
    if PV_ALERTS:
        try:
            check_pv(state, movers_all)
        except Exception as e:                  # never let this check stop the main alerts
            log(f"daily-P check failed: {e!r}")
    if PN_ALERTS:
        try:
            check_pn(state, movers_all)
        except Exception as e:                  # never let this check stop the main alerts
            log(f"P-near check failed: {e!r}")
    if TP_ALERTS:
        try:
            check_tp(state, movers_all)
        except Exception as e:                  # never let this check stop the main alerts
            log(f"10m/60m Pivot check failed: {e!r}")
        if TP_BREAK:
            try:
                check_break(state)
            except Exception as e:              # never let this check stop the main alerts
                log(f"10m breakout check failed: {e!r}")
    if PB_ALERTS:
        try:
            check_pb(state, movers_all)
        except Exception as e:                  # never let this check stop the main alerts
            log(f"pullback check failed: {e!r}")
    if CB_ALERTS and watch:
        try:
            check_cb(state)
        except Exception as e:                  # never let this check stop the main alerts
            log(f"dot+Buy check failed: {e!r}")
    if DIP_ALERTS:
        try:
            check_dip(state)
        except Exception as e:                  # never let this check stop the main alerts
            log(f"pullback-to-P check failed: {e!r}")
    if EMA_ALERTS:
        try:
            check_ema(state)
        except Exception as e:                  # never let this check stop the main alerts
            log(f"8/21 EMA check failed: {e!r}")
    if not watch or not KINETIC_ALERTS:
        return

    syms = list(watch)
    res = {s: {} for s in syms}
    for iv in INTERVALS:
        bars = fetch_bars(syms, iv)
        for s, df in bars.items():
            try:
                res[s][iv] = analyze(df, iv)
            except Exception as e:
                log(f"{s} {iv} analyze failed: {e!r}")

    sent = set(state["sent"])
    for s in syms:
        for iv, r in res[s].items():
            if not r:
                continue
            for ts, ago in r["flips"]:
                key = f"{s}|{iv}|{ts.isoformat()}"
                if key in sent:
                    continue
                sent.add(key)
                info = watch[s]
                trends = {i: (res[s].get(i) or {}).get("trend", 0) for i in INTERVALS}
                both = all(t == 1 for t in trends.values())
                mark = lambda t: "🟢" if t == 1 else ("🔴" if t == -1 else "⚪")
                when = "지금" if ago == 0 else f"{ago}봉 전"
                chg = f"+{info['chg']:.1f}%" if info.get("chg") is not None else "-"
                send(
                    f"🟢 <b>{s}</b> Kinetic Gaussian GREEN — <b>{LABEL[iv]}봉</b> ({when})\n"
                    f"${r['close']:.2f} ({chg}) · 거래량 {fmt_vol(info.get('vol'))}\n"
                    f"30분 {mark(trends['30m'])} | 1시간 {mark(trends['60m'])}"
                    + ("\n⭐ 30분·1시간 동시 green" if both else "")
                    + f"\n{link(s)}"
                )
    state["sent"] = sorted(sent)


# ---------------------------------------------------------------- commands
def cmd_check(sym):
    global USE_FORMING_BAR, FLIP_LOOKBACK
    USE_FORMING_BAR, FLIP_LOOKBACK = 1, 10**6
    for iv in INTERVALS:
        df = fetch_bars([sym], iv).get(sym)
        if df is None or len(df) < MIN_BARS:
            print(f"{sym} {iv}: not enough bars ({0 if df is None else len(df)})")
            continue
        _, trend, valid = kinetic_gaussian(df)
        print(f"\n{sym} {iv}: {len(df)} bars, now {'GREEN' if trend[-1] == 1 else 'RED'}")
        idx = [j for j in range(1, len(df)) if valid[j] and valid[j - 1] and trend[j] != trend[j - 1]]
        for j in idx[-8:]:
            print(f"  {df.index[j].tz_convert(ET):%m-%d %H:%M ET}  -> {'GREEN' if trend[j] == 1 else 'RED'}  close {df['Close'].iloc[j]:.4f}")


def cmd_get_chat_id():
    if not TG_TOKEN:
        sys.exit("Set TELEGRAM_BOT_TOKEN in .env first, send any message to your bot, then rerun.")
    r = requests.get(f"https://api.telegram.org/bot{TG_TOKEN}/getUpdates", timeout=15).json()
    seen = {u["message"]["chat"]["id"]: u["message"]["chat"].get("first_name", "") for u in r.get("result", []) if "message" in u}
    print(seen or "No messages yet - send your bot a message first.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--always", action="store_true", help="run even when the market is closed")
    ap.add_argument("--max-minutes", type=float, default=0, help="exit gracefully after N minutes (CI jobs)")
    ap.add_argument("--exit-when-closed", action="store_true", help="exit instead of sleeping when the market is closed (CI)")
    ap.add_argument("--until-et", default=None, metavar="HH:MM|auto", help="stop at this ET clock time ('auto' = end of the current phase) and report the next phase")
    ap.add_argument("--check", metavar="SYM")
    ap.add_argument("--get-chat-id", action="store_true")
    ap.add_argument("--test-telegram", action="store_true")
    a = ap.parse_args()

    if a.check:
        return cmd_check(a.check.upper())
    if a.get_chat_id:
        return cmd_get_chat_id()
    if a.test_telegram:
        return send("✅ Kinetic penny alert: Telegram 연결 테스트")

    log(f"start: +{MIN_CHANGE:.0f}% / <${MAX_PRICE} / vol>={fmt_vol(MIN_VOLUME)} / forming_bar={USE_FORMING_BAR} / poll={POLL}s")
    deadline = time.time() + a.max_minutes * 60 if a.max_minutes else None
    until = resolve_until(a.until_et, datetime.now(ET))
    stop_at = end_time(until, datetime.now(ET)) if until else None
    if until:
        log(f"this job stops at {until} ET")

    def keep_running():
        return (deadline is None or time.time() < deadline) and (stop_at is None or datetime.now(ET) < stop_at)

    while keep_running():
        if a.always or a.once or session_open():
            state = load_state()
            try:
                cycle(state)
            except Exception as e:  # never let one bad cycle kill a long-running job
                log(f"cycle failed: {e!r}")
            finally:
                save_state(state)
            if a.once:
                return
            time.sleep(POLL)
        else:
            wait = seconds_to_open()
            # waiting up to 150 min lets a job that GitHub starts early be ready when the market opens
            # (the week opens Sunday 21:00 ET = Monday 01:00 UTC in summer time, 02:00 UTC in winter time)
            if a.exit_when_closed and wait > WAIT_MAX_SEC:
                return log("market closed - exiting")
            # sleep in 5-minute steps, but wake exactly at the open
            nap = 300 if wait > 300 else max(1, wait)
            log(f"market closed (open Sun 21:00 - Fri 20:00 ET, break 20:00-21:00) - sleeping {nap:.0f}s")
            time.sleep(nap)
    nxt = chain_next(datetime.now(ET), until)
    log(f"exiting for handoff (max runtime or phase end); next job's end time: {nxt or 'none'}")
    out = os.environ.get("GITHUB_OUTPUT")          # the workflow reads this and starts the next job
    if out and nxt:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"next_until={nxt}\n")


if __name__ == "__main__":
    main()
