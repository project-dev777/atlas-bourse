"""Téléchargement des cours (convertis en EUR), des fondamentaux et du contexte macro."""
import os, pickle, time, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import logging
import yfinance as yf
from .config import HISTORY_START, MACRO

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

warnings.filterwarnings("ignore")
CACHE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
os.makedirs(CACHE, exist_ok=True)


def _cached(name, fn, max_age_h=12):
    p = os.path.join(CACHE, name + ".pkl")
    if os.path.exists(p) and time.time() - os.path.getmtime(p) < max_age_h * 3600:
        with open(p, "rb") as f:
            return pickle.load(f)
    obj = fn()
    with open(p, "wb") as f:
        pickle.dump(obj, f)
    return obj


def _cached_merge(name, tickers, fn, refresh=False, max_age_h=12):
    """Cache par titre : ne télécharge que les titres absents (ou tout si le cache a expiré)."""
    p = os.path.join(CACHE, name + ".pkl")
    obj = {}
    if not refresh and os.path.exists(p) and time.time() - os.path.getmtime(p) < max_age_h * 3600:
        with open(p, "rb") as f:
            obj = pickle.load(f)
    missing = [t for t in tickers if t not in obj]
    if missing:
        obj.update(fn(missing))
        with open(p, "wb") as f:
            pickle.dump(obj, f)
    return {t: obj[t] for t in tickers if t in obj}


def _info(tk):
    t = yf.Ticker(tk)
    out = {"info": {}, "income": None, "calendar": None}
    try:
        out["info"] = t.info or {}
    except Exception:
        pass
    try:
        out["income"] = t.income_stmt
    except Exception:
        pass
    try:
        out["calendar"] = t.calendar
    except Exception:
        pass
    return out


def fundamentals(tickers, refresh=False):
    def go(tks):
        with ThreadPoolExecutor(8) as ex:
            return dict(zip(tks, ex.map(_info, tks)))
    return _cached_merge("fund", tickers, go, refresh)


def fx_series(cur, index):
    """Série 'cur par 1 EUR' alignée sur index (pour convertir local -> EUR : prix / fx)."""
    if cur in (None, "EUR"):
        return pd.Series(1.0, index=index)
    s = yf.download(f"EUR{cur}=X", start=HISTORY_START, progress=False, auto_adjust=True)["Close"]
    s = s.squeeze()
    s.index = s.index.tz_localize(None)
    return s.reindex(index.union(s.index)).ffill().reindex(index)


def fx_spot(src, dst):
    if src == dst or src is None or dst is None:
        return 1.0
    try:
        s = yf.download(f"{src}{dst}=X", period="5d", progress=False, auto_adjust=True)["Close"].squeeze()
        return float(s.dropna().iloc[-1])
    except Exception:
        return np.nan


def prices(tickers, fund, refresh=False):
    """OHLCV ajustés (dividendes réinvestis) convertis en EUR. Retourne dict ticker -> DataFrame."""
    def go(tks):
        raw = yf.download(tks, start=HISTORY_START, progress=False, auto_adjust=True, group_by="ticker")
        if not isinstance(raw.columns, pd.MultiIndex):
            raw = pd.concat({tks[0]: raw}, axis=1)
        out = {}
        # fraîcheur : un titre dont la dernière séance manque (téléchargement groupé incomplet) est retéléchargé seul
        last_all = max(raw[tk]["Close"].dropna().index.max() for tk in tks if tk in raw.columns.get_level_values(0) and raw[tk]["Close"].notna().any())
        for tk in tks:
            if tk not in raw.columns.get_level_values(0):
                continue
            df = raw[tk].dropna(how="all").copy()
            if df["Close"].dropna().index.max() < last_all:
                try:
                    one = yf.download(tk, start=HISTORY_START, progress=False, auto_adjust=True)
                    if isinstance(one.columns, pd.MultiIndex):
                        one.columns = one.columns.get_level_values(0)
                    if one["Close"].dropna().index.max() > df["Close"].dropna().index.max():
                        df = one.dropna(how="all").copy()
                except Exception:
                    pass
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            if tk.endswith(("-USD", "-EUR")):               # crypto : cotée 7 j/7 → jours ouvrés seulement, comme les actions
                df = df[df.index.dayofweek < 5]
            cur = fund.get(tk, {}).get("info", {}).get("currency", "EUR")
            if cur == "GBp":
                df[["Open", "High", "Low", "Close"]] /= 100; cur = "GBP"
            fx = fx_series(cur, df.index)
            for c in ["Open", "High", "Low", "Close"]:
                df[c] = df[c] / fx
            df["Local"] = df["Close"] * fx
            df["Currency"] = cur
            out[tk] = df.dropna(subset=["Close"])
        return out
    return _cached_merge("prices", tickers, go, refresh)


def macro(refresh=False):
    def go():
        d = yf.download(list(MACRO.values()), start=HISTORY_START, progress=False, auto_adjust=True)["Close"]
        d.index = d.index.tz_localize(None)
        return d.rename(columns={v: k for k, v in MACRO.items()}).ffill()
    if refresh:
        p = os.path.join(CACHE, "macro.pkl")
        if os.path.exists(p):
            os.remove(p)
    return _cached("macro", go)
