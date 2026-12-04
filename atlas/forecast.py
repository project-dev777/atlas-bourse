"""Prévisions probabilistes multi-horizons, macro, scores, prix d'achat/vente.

Modèle de rendement (log) pour un horizon h :
  mu_h = w(h) * E_fondamental * h/252 + (1 - w(h)) * prior_marché * h/252 + excès_conditionnel(h)
  - E_fondamental : rendement actionnaire + croissance + revalorisation vers la juste valeur (sur 5 ans)
  - prior : rendement actions long terme (7 %/an)
  - excès conditionnel : distribution empirique des rendements futurs, mutualisée sur tout l'univers,
    dans le MÊME état de marché (tendance MM200 × momentum 6 mois × zone RSI), normalisée par la vol,
    débiaisée de la moyenne inconditionnelle (anti-biais du survivant) et réduite de 50 % (shrinkage).
  - w(h) = h / (h + 252) : le court terme dépend du momentum, le long terme des fondamentaux.
Volatilité : modèle HAR (21 j / 63 j / 252 j). Quantiles : empiriques (≤ 1 an), normaux (5 ans).
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from .config import HORIZONS, PRIOR_EQUITY_RETURN, STATE_DRIFT, CURRENCY_TILT, VOL_SCALE
from .indicators import sma, rsi


def _state(c):
    st_trend = (c > sma(c, 200)).astype(int)
    st_mom = (c.pct_change(126) > 0).astype(int)
    r = rsi(c, 14)
    st_rsi = pd.cut(r, [-1, 35, 65, 101], labels=[0, 1, 2]).astype(float)
    return st_trend * 6 + st_mom * 3 + st_rsi


def build_analog_table(closes_dict):
    """z-scores des rendements futurs par état et horizon, mutualisés sur l'univers."""
    rows = {h: [] for h in HORIZONS.values() if h <= 252}
    for c in closes_dict.values():
        c = c.dropna()
        if len(c) < 600:
            continue
        lr = np.log(c)
        vol = lr.diff().rolling(63).std()
        st = _state(c)
        for h in rows:
            fwd = lr.shift(-h) - lr
            z = fwd / (vol * np.sqrt(h))
            d = pd.DataFrame({"s": st, "z": z}).dropna()
            rows[h].append(d.iloc[::max(1, h // 5)])   # sous-échantillonnage (chevauchement)
    table = {}
    for h, parts in rows.items():
        d = pd.concat(parts)
        uncond = d["z"].mean()
        table[h] = {"uncond": uncond, "by_state": {s: g["z"].values for s, g in d.groupby("s")}, "all": d["z"].values}
    return table


def har_vol(c):
    lr = np.log(c).diff()
    v21, v63, v252 = (lr.iloc[-n:].var() for n in (21, 63, 252))
    return float(np.sqrt(0.5 * v21 + 0.3 * v63 + 0.2 * v252) * np.sqrt(252)), float(lr.iloc[-1260:].std() * np.sqrt(252))


def forecast(c, exp_ret_lt, table, macro_tilt=0.0):
    c = c.dropna()
    price = float(c.iloc[-1])
    sig_s, sig_l = har_vol(c)
    state = _state(c).iloc[-1]
    mu_f = np.log1p(exp_ret_lt)
    mu_p = PRIOR_EQUITY_RETURN
    out = {}
    for name, h in HORIZONS.items():
        w = h / (h + 252)
        # variance cumulée : vol courante sur les 63 premiers jours, puis retour vers la vol long terme
        sig_h = np.sqrt(sig_s ** 2 * min(h, 63) / 252 + sig_l ** 2 * max(h - 63, 0) / 252) * VOL_SCALE.get(h, 1.0)
        mu = (w * mu_f + (1 - w) * mu_p) * h / 252
        if h <= 252:
            t = table[h]
            zs = t["by_state"].get(state, t["all"])
            if len(zs) < 200:
                zs = t["all"]
            excess_z = 0.5 * (np.mean(zs) - t["uncond"])
            fade = 1.0 if h <= 63 else 0.5
            mu += (excess_z * sig_h * fade if STATE_DRIFT else 0.0) + macro_tilt * h / 252
            zc = zs - np.mean(zs)
            q = {p: np.quantile(zc, p) for p in (0.05, 0.10, 0.25, 0.75, 0.90)}
            pgain = float(np.mean(mu + zc * sig_h > 0))
        else:
            q = {p: norm.ppf(p) for p in (0.05, 0.10, 0.25, 0.75, 0.90)}
            pgain = float(norm.cdf(mu / sig_h))
        out[name] = {
            "h": h, "mu": mu, "sig": sig_h, "median": np.expm1(mu),
            "p05": price * np.exp(mu + q[0.05] * sig_h), "p10": price * np.exp(mu + q[0.10] * sig_h),
            "p25": price * np.exp(mu + q[0.25] * sig_h), "p75": price * np.exp(mu + q[0.75] * sig_h),
            "p90": price * np.exp(mu + q[0.90] * sig_h), "target": price * np.exp(mu), "p_gain": pgain,
            "z": (mu - mu_p * h / 252) / sig_h,
        }
    return out, {"sigma": sig_s, "sigma_lt": sig_l, "state": int(state)}


# ---------------------------------------------------------------- macro

def macro_regime(m):
    last = m.iloc[-1]
    def above(col): return bool(m[col].iloc[-1] > m[col].rolling(200).mean().iloc[-1])
    vix = float(last["vix"])
    d10 = float(m["us10y"].iloc[-1] - m["us10y"].iloc[-63])
    eur_trend = float(m["eurusd"].iloc[-1] / m["eurusd"].iloc[-126] - 1)
    score = 5.0
    score += 1.5 if above("sp500") else -1.5
    score += 1.0 if above("stoxx50") else -1.0
    score += 1.5 if vix < 16 else 0 if vix < 22 else -1.0 if vix < 30 else -2.0
    score += -0.75 if d10 > 0.40 else 0.5 if d10 < -0.25 else 0
    score = float(np.clip(score, 0, 10))
    regime = "Risk-on" if score >= 6.5 else "Neutre" if score >= 4 else "Risk-off / stress"
    return {"score": score, "regime": regime, "vix": vix, "us10y": float(last["us10y"]), "d10y_3m": d10,
            "eurusd": float(last["eurusd"]), "eurusd_6m": eur_trend,
            "sp500_trend": above("sp500"), "stoxx_trend": above("stoxx50"),
            "sp500_1m": float(m["sp500"].iloc[-1] / m["sp500"].iloc[-22] - 1),
            "stoxx_1m": float(m["stoxx50"].iloc[-1] / m["stoxx50"].iloc[-22] - 1)}


def macro_tilt(mac, beta, currency):
    """Inclinaison annuelle du drift court terme selon régime (petite, bornée)."""
    t = (mac["score"] - 5) / 5 * 0.04 * np.clip(beta, 0.5, 2)
    if CURRENCY_TILT and currency == "USD":
        t -= np.clip(mac["eurusd_6m"], -0.1, 0.1) * 0.5   # € fort = vent contraire pour un investisseur €
    return float(np.clip(t, -0.08, 0.08))


# ---------------------------------------------------------------- scores /10

def lin(x, lo, hi):
    if x is None or not np.isfinite(x):
        return 5.0
    return float(np.clip(10 * (x - lo) / (hi - lo), 0, 10))


def scores(tech, fa, fc, mac, qual, mom_pct, beta):
    i = fa["info"]
    gi = lambda k: i.get(k) if isinstance(i.get(k), (int, float)) else np.nan
    p = tech["price"]
    s = {}
    trend_pts = (p > tech["sma50"]) * 3.5 + (p > tech["sma200"]) * 3.5 + (tech["sma50"] > tech["sma200"]) * 3
    rsi_pts = 10 - abs(tech["rsi"] - 55) / 4
    s["Momentum technique"] = 0.5 * mom_pct * 10 + 0.35 * trend_pts + 0.15 * np.clip(rsi_pts, 0, 10)
    if fa["is_etf"]:
        s["Qualité fondamentale"] = 6.0; s["Valorisation"] = lin(fa["exp_ret_lt"], 0.03, 0.12)
        s["Croissance"] = 6.0; s["Solidité du bilan"] = 7.0
    else:
        fcfm = gi("freeCashflow") / gi("totalRevenue") if gi("totalRevenue") else np.nan
        moat = qual.get("moat", 5)
        s["Qualité fondamentale"] = np.nanmean([lin(gi("returnOnEquity"), 0, 0.30), lin(gi("operatingMargins"), 0, 0.35),
                                                lin(fcfm, 0, 0.25), moat])
        if fa["is_bank"]:
            s["Qualité fondamentale"] = np.nanmean([lin(gi("returnOnEquity"), 0.04, 0.14), moat])
        s["Valorisation"] = 0.7 * lin(np.log(fa["fair_ratio"]), -0.35, 0.35) + 0.3 * lin(-gi("forwardPE"), -45, -8)
        s["Croissance"] = np.nanmean([lin(gi("revenueGrowth"), -0.05, 0.30), lin(gi("earningsGrowth"), -0.10, 0.40),
                                      lin(fa["hist"].get("rev_cagr", np.nan), -0.02, 0.25)])
        nd = (gi("totalDebt") - gi("totalCash")) / gi("ebitda") if gi("ebitda") and gi("ebitda") > 0 else np.nan
        s["Solidité du bilan"] = np.nanmean([lin(-nd, -4, 0.5), lin(gi("currentRatio"), 0.6, 2.0)]) if not fa["is_bank"] else 5.0
        fa["net_debt_ebitda"] = nd
    s["Contexte macro"] = float(np.clip(mac["score"] - (beta - 1) * (5 - mac["score"]) * 0.6, 0, 10))
    s["Risque global"] = np.nanmean([lin(-tech["vol252"], -0.60, -0.15), lin(tech["maxdd_3y"], -0.60, -0.10), lin(-beta, -2.0, -0.5)])
    return {k: float(np.clip(v, 0, 10)) for k, v in s.items()}


# ---------------------------------------------------------------- prix d'achat / vente

def trade_levels(tech, fa, fc, quality_score):
    """Zone d'achat = confluence (supports, MM200, juste valeur avec marge de sécurité, bas de distribution 1 mois).
    Zones de vente = confluence (résistances, juste valeur haute, haut de distribution 6-12 mois)."""
    p, a = tech["price"], tech["atr"]
    fv = fa["fair_value"]
    mos = 0.10 + (10 - quality_score) * 0.015          # marge de sécurité 10 % (top qualité) à 25 %
    cands = []
    sup = [s for s, n in tech["supports"] if s > p * 0.80]
    if sup:
        strong = max(tech["supports"][:3], key=lambda x: x[1])[0]
        cands.append(strong if strong > p * 0.80 else sup[0])
    if tech["sma200"] < p:
        cands.append(tech["sma200"])
    cands.append(fc["1 mois"]["p25"])
    if not fa["is_etf"]:
        cands.append(fv * (1 - mos))
    cands = [x for x in cands if x <= p * 1.0]
    buy = float(np.median(cands)) if cands else p - 0.5 * a
    buy = min(buy, p)                        # jamais au-dessus du cours
    if not fa["is_etf"] and fv * (1 - mos) > p:  # sous-évaluée : on accepte le cours actuel - 0,5 ATR
        buy = max(buy, p - 0.5 * a)
    stop = buy - 2.5 * a
    if sup and min(sup) < buy:
        below = [s for s in sup if s < buy]
        if below:
            stop = min(stop, below[0] - a) if below[0] - a > buy - 4 * a else stop
    res = [r for r, n in tech["resistances"]]
    tp1 = float(np.median([x for x in [res[0] if res else None, fc["6 mois"]["p75"]] if x]))
    tp1 = max(tp1, buy * 1.04)
    tp2_c = [fc["1 an"]["p75"]] + ([fv * 1.10] if not fa["is_etf"] else [])
    tp2 = float(max(np.median(tp2_c), tp1 * 1.04))
    rr = (tp1 - buy) / (buy - stop) if buy > stop else np.nan
    return {"buy": buy, "buy_hi": buy + 0.5 * a, "stop": stop, "tp1": tp1, "tp2": tp2, "rr": rr, "mos": mos,
            "dist_buy": buy / p - 1}


def signal(z, strat_pos=None, short=False):
    adj = 0.0
    if short and strat_pos is not None:
        adj = 0.08 if strat_pos > 0.5 else -0.08
    zz = z + adj
    conv = int(np.clip(round(5 + 12 * zz), 1, 10))
    lab = "ACHAT" if zz >= 0.10 else "VENTE" if zz <= -0.10 else "NEUTRE"
    return lab, conv
