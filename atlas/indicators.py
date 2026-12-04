"""Indicateurs techniques, supports/résistances, Fibonacci, figures chartistes."""
import numpy as np
import pandas as pd


def sma(s, n): return s.rolling(n, min_periods=n).mean()
def ema(s, n): return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def macd(s, f=12, sl=26, sg=9):
    m = ema(s, f) - ema(s, sl)
    sig = ema(m, sg)
    return m, sig, m - sig


def stoch(df, n=14, d=3):
    lo, hi = df["Low"].rolling(n).min(), df["High"].rolling(n).max()
    k = 100 * (df["Close"] - lo) / (hi - lo)
    return k, k.rolling(d).mean()


def atr(df, n=14):
    pc = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def adx(df, n=14):
    up, dn = df["High"].diff(), -df["Low"].diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(df, n)
    pdi = 100 * pd.Series(pdm, df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * pd.Series(mdm, df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    return dx.ewm(alpha=1 / n, adjust=False).mean(), pdi, mdi


def bollinger(s, n=20, k=2):
    m, sd = sma(s, n), s.rolling(n).std()
    return m - k * sd, m, m + k * sd


def obv(df):
    return (np.sign(df["Close"].diff()).fillna(0) * df["Volume"]).cumsum()


def pivots(s, w=10):
    """Extrema locaux (fenêtre centrée de 2w+1)."""
    hi = s[(s == s.rolling(2 * w + 1, center=True).max())]
    lo = s[(s == s.rolling(2 * w + 1, center=True).min())]
    return hi, lo


def levels(df, lookback=504, tol=0.025):
    """Supports/résistances par regroupement des pivots (force = nb de touches)."""
    d = df.iloc[-lookback:]
    hi, lo = pivots(d["High"], 8)[0], pivots(d["Low"], 8)[1]
    pts = sorted(list(hi.values) + list(lo.values))
    clusters = []
    for p in pts:
        if clusters and abs(p / np.mean(clusters[-1]) - 1) < tol:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    lv = [(float(np.mean(c)), len(c)) for c in clusters]
    price = float(df["Close"].iloc[-1])
    sup = sorted([l for l in lv if l[0] < price], key=lambda x: -x[0])[:4]
    res = sorted([l for l in lv if l[0] > price], key=lambda x: x[0])[:4]
    return sup, res


def fibonacci(df, lookback=252):
    d = df.iloc[-lookback:]
    hi, lo = float(d["High"].max()), float(d["Low"].min())
    up = d["High"].idxmax() > d["Low"].idxmin()   # swing haussier ?
    rng = hi - lo
    ratios = [0.236, 0.382, 0.5, 0.618, 0.786]
    if up:
        retr = {f"{r:.1%}": hi - r * rng for r in ratios}
        ext = {"127.2%": lo + 1.272 * rng, "161.8%": lo + 1.618 * rng}
    else:
        retr = {f"{r:.1%}": lo + r * rng for r in ratios}
        ext = {"127.2%": hi - 1.272 * rng, "161.8%": hi - 1.618 * rng}
    return {"swing": "haussier" if up else "baissier", "haut": hi, "bas": lo, "retracements": retr, "extensions": ext}


def patterns(df):
    """Détection simplifiée de figures (sur 1 an). Indicatif : à confirmer visuellement."""
    out = []
    c = df["Close"]
    d = df.iloc[-252:]
    hi, lo = pivots(d["Close"], 10)
    price = float(c.iloc[-1])
    if len(hi) >= 2:
        a, b = hi.iloc[-2], hi.iloc[-1]
        trough = d["Close"].loc[hi.index[-2]:hi.index[-1]].min()
        if abs(a / b - 1) < 0.03 and trough < 0.93 * min(a, b):
            out.append(f"Double top potentiel ~{max(a, b):.2f} € (ligne de cou {trough:.2f} €)"
                       + (" — CONFIRMÉ (cassure)" if price < trough else ""))
    if len(lo) >= 2:
        a, b = lo.iloc[-2], lo.iloc[-1]
        peak = d["Close"].loc[lo.index[-2]:lo.index[-1]].max()
        if abs(a / b - 1) < 0.03 and peak > 1.07 * max(a, b):
            out.append(f"Double bottom potentiel ~{min(a, b):.2f} € (ligne de cou {peak:.2f} €)"
                       + (" — CONFIRMÉ (cassure)" if price > peak else ""))
    if len(hi) >= 3:
        h = hi.iloc[-3:].values
        if h[1] > h[0] * 1.03 and h[1] > h[2] * 1.03 and abs(h[0] / h[2] - 1) < 0.05:
            out.append("Épaule-tête-épaule potentielle (3 derniers sommets)")
    # Triangle / compression : sommets décroissants + creux croissants
    if len(hi) >= 2 and len(lo) >= 2 and hi.iloc[-1] < hi.iloc[-2] and lo.iloc[-1] > lo.iloc[-2]:
        out.append("Triangle symétrique / compression de volatilité (sommets ↓, creux ↑)")
    # Drapeau : forte hausse 3 mois puis consolidation étroite 3 semaines
    if len(c) > 80:
        r3m = c.iloc[-15] / c.iloc[-78] - 1
        rng = (d["High"].iloc[-15:].max() / d["Low"].iloc[-15:].min()) - 1
        if r3m > 0.25 and rng < 0.08:
            out.append("Drapeau haussier possible (forte hausse puis consolidation serrée)")
    s50, s200 = sma(c, 50), sma(c, 200)
    cross = (s50 > s200).astype(int).diff()
    last = cross[cross != 0].dropna()
    if len(last) and last.index[-1] >= c.index[-60]:
        out.append(("Golden Cross" if last.iloc[-1] > 0 else "Death Cross") + f" le {last.index[-1]:%d/%m/%Y}")
    if price >= float(df["High"].iloc[-252:].max()) * 0.98:
        out.append("Proche/sur plus haut 52 semaines (cassure de résistance)")
    return out or ["Aucune figure nette détectée"]


def snapshot(df):
    """Toutes les mesures techniques à date."""
    c = df["Close"]
    m, sig, hist = macd(c)
    k, dd = stoch(df)
    lb, mb, ub = bollinger(c)
    a = atr(df)
    ad, pdi, mdi = adx(df)
    r = rsi(c)
    o = obv(df)
    price = float(c.iloc[-1])
    s20, s50, s200 = (float(sma(c, n).iloc[-1]) for n in (20, 50, 200))
    lr = np.log(c).diff()

    def trend(n):
        sl = np.polyfit(np.arange(n), np.log(c.iloc[-n:].values), 1)[0] * 252
        return "haussière" if sl > 0.10 else "baissière" if sl < -0.10 else "latérale", sl

    vol20 = df["Volume"].iloc[-20:].mean(); vol100 = df["Volume"].iloc[-100:].mean()
    obv_slope = (o.iloc[-1] - o.iloc[-21]) / (abs(o.iloc[-21]) + 1)
    px20 = c.iloc[-1] / c.iloc[-21] - 1
    if obv_slope > 0 and px20 < 0:
        vol_read = "Divergence positive (OBV ↑, prix ↓) : accumulation probable"
    elif obv_slope < 0 and px20 > 0:
        vol_read = "Divergence négative (OBV ↓, prix ↑) : distribution probable"
    else:
        vol_read = "Volumes confirment le mouvement du prix" if np.sign(obv_slope) == np.sign(px20) else "Neutre"
    sup, res = levels(df)
    return {
        "price": price, "sma20": s20, "sma50": s50, "sma200": s200,
        "rsi": float(r.iloc[-1]), "macd": float(m.iloc[-1]), "macd_sig": float(sig.iloc[-1]),
        "macd_hist": float(hist.iloc[-1]), "macd_hist_prev": float(hist.iloc[-6]),
        "stoch_k": float(k.iloc[-1]), "stoch_d": float(dd.iloc[-1]),
        "bb_low": float(lb.iloc[-1]), "bb_mid": float(mb.iloc[-1]), "bb_up": float(ub.iloc[-1]),
        "bb_width": float((ub.iloc[-1] - lb.iloc[-1]) / mb.iloc[-1]),
        "bb_width_pct": float(((ub - lb) / mb).iloc[-504:].rank(pct=True).iloc[-1]),
        "atr": float(a.iloc[-1]), "atr_pct": float(a.iloc[-1] / price),
        "adx": float(ad.iloc[-1]), "pdi": float(pdi.iloc[-1]), "mdi": float(mdi.iloc[-1]),
        "vol21": float(lr.iloc[-21:].std() * np.sqrt(252)), "vol63": float(lr.iloc[-63:].std() * np.sqrt(252)),
        "vol252": float(lr.iloc[-252:].std() * np.sqrt(252)),
        "vol_ratio": float(vol20 / vol100) if vol100 else np.nan, "volume_read": vol_read,
        "trend_ct": trend(21), "trend_mt": trend(63), "trend_lt": trend(252),
        "hi52": float(df["High"].iloc[-252:].max()), "lo52": float(df["Low"].iloc[-252:].min()),
        "ret": {k_: float(c.iloc[-1] / c.iloc[-n - 1] - 1) for k_, n in
                {"1s": 5, "1m": 21, "3m": 63, "6m": 126, "1a": 252}.items() if len(c) > n},
        "mom_12_1": float(c.iloc[-22] / c.iloc[-253] - 1) if len(c) > 253 else np.nan,
        "maxdd_3y": float((c.iloc[-756:] / c.iloc[-756:].cummax() - 1).min()),
        "supports": sup, "resistances": res, "fibo": fibonacci(df), "patterns": patterns(df),
    }
