"""Analyse fondamentale : ratios, historique 3-4 ans, juste valeur multi-méthodes, DCF inversé.

Toutes les justes valeurs sont calculées en RATIO du prix (devise-neutre) puis appliquées au prix EUR,
ce qui évite les pièges de devise (ADR TSMC en USD avec comptes en TWD, etc.).
"""
import numpy as np
import pandas as pd
from .config import SECTOR_PE, ETFS, BANKS, PRIOR_EQUITY_RETURN
from .data import fx_spot


def g(i, k, default=np.nan):
    v = i.get(k)
    return default if v is None or (isinstance(v, float) and np.isnan(v)) else v


def history_metrics(inc):
    """Marges et CAGR depuis le compte de résultat annuel Yahoo."""
    out = {}
    if inc is None or not isinstance(inc, pd.DataFrame) or inc.empty:
        return out
    inc = inc.loc[:, sorted(inc.columns)]  # chronologique
    def row(*names):
        for n in names:
            if n in inc.index:
                return inc.loc[n].astype(float)
        return None
    rev = row("Total Revenue", "Operating Revenue")
    gp, op = row("Gross Profit"), row("Operating Income", "EBIT")
    ni, eps = row("Net Income", "Net Income Common Stockholders"), row("Diluted EPS", "Basic EPS")
    if rev is None:
        return out
    years = [str(c.year) for c in inc.columns]
    out["years"] = years
    out["revenue"] = rev.values
    for name, s in (("gross_m", gp), ("op_m", op), ("net_m", ni)):
        if s is not None:
            out[name] = (s / rev).values
    r = rev.dropna()
    if len(r) >= 2 and r.iloc[0] > 0:
        out["rev_cagr"] = (r.iloc[-1] / r.iloc[0]) ** (1 / (len(r) - 1)) - 1
    if eps is not None:
        e = eps.dropna()
        if len(e) >= 2 and e.iloc[0] > 0 and e.iloc[-1] > 0:
            out["eps_cagr"] = (e.iloc[-1] / e.iloc[0]) ** (1 / (len(e) - 1)) - 1
    return out


def growth_estimate(i, hist):
    cands = [g(i, "revenueGrowth"), g(i, "earningsGrowth"), hist.get("rev_cagr", np.nan), hist.get("eps_cagr", np.nan)]
    w = [0.30, 0.20, 0.30, 0.20]
    vals = [(c, wi) for c, wi in zip(cands, w) if not np.isnan(c)]
    if not vals:
        return 0.05
    est = sum(np.clip(c, -0.2, 0.6) * wi for c, wi in vals) / sum(wi for _, wi in vals)
    return float(np.clip(est, -0.05, 0.30))


def dcf_ratio(fcf_yield, g1, r, gt=0.025, years=10):
    """Valeur actuelle des flux / capitalisation. Croissance g1 sur 5 ans puis décroissance linéaire vers gt."""
    pv, f = 0.0, fcf_yield
    for t in range(1, years + 1):
        gr = g1 if t <= 5 else g1 + (gt - g1) * (t - 5) / (years - 5)
        f *= 1 + gr
        pv += f / (1 + r) ** t
    tv = f * (1 + gt) / (r - gt)
    return pv + tv / (1 + r) ** years


def reverse_dcf(fcf_yield, r):
    lo, hi = -0.3, 0.8
    if fcf_yield <= 0:
        return np.nan
    for _ in range(60):
        mid = (lo + hi) / 2
        if dcf_ratio(fcf_yield, mid, r) > 1:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def data_quality(i, px_local):
    """Repère les données Yahoo incohérentes ou extrêmes qui faussent la valorisation (à vérifier à la main)."""
    out = []
    fpe, tpe = g(i, "forwardPE"), g(i, "trailingPE")
    if np.isfinite(fpe) and np.isfinite(tpe) and fpe > 0 and tpe > 0 and fpe < 0.45 * tpe:
        out.append(f"PER prévisionnel ({fpe:.1f}) très inférieur au PER actuel ({tpe:.1f})".replace(".", ","))
    for k, lab, lim in (("revenueGrowth", "croissance du CA", 0.8), ("earningsGrowth", "croissance du BPA", 1.5)):
        v = g(i, k)
        if np.isfinite(v) and abs(v) > lim:
            out.append(f"{lab} de {v * 100:+.0f} % sur un an".replace(".", ","))
    tgt = g(i, "targetMeanPrice")
    if px_local and np.isfinite(tgt) and (tgt / px_local > 1.6 or tgt / px_local < 0.6):
        out.append(f"objectif des analystes à {(tgt / px_local - 1) * 100:+.0f} % du cours (borné dans la juste valeur)".replace(".", ","))
    fcf, ocf = g(i, "freeCashflow"), g(i, "operatingCashflow")
    if np.isfinite(fcf) and np.isfinite(ocf) and ocf > 0 and fcf < 0.1 * ocf:
        out.append("free cash-flow très faible par rapport aux flux d'exploitation (investissements massifs)")
    return out


def analyse(tk, f, price_eur, qual):
    i = f.get("info", {}) or {}
    hist = history_metrics(f.get("income"))
    res = {"hist": hist, "info": i, "methods": {}, "is_etf": tk in ETFS, "is_bank": tk in BANKS}
    px_local = g(i, "currentPrice", g(i, "regularMarketPrice", g(i, "navPrice")))
    res["px_local"] = px_local
    if tk in ETFS:
        pe = g(i, "trailingPE")
        res["growth"] = 0.06
        res["fair_ratio"] = 1.0
        res["fair_value"] = price_eur
        res["exp_ret_lt"] = (1 / pe + 0.02) if pe and not np.isnan(pe) and pe > 0 else 0.075
        return res

    res["alertes_donnees"] = data_quality(i, px_local)
    gr = growth_estimate(i, hist)
    res["growth"] = gr
    beta = float(np.clip(g(i, "beta", 1.0), 0.6, 1.6))
    r = float(np.clip(0.04 + beta * 0.05, 0.085, 0.125))
    res["wacc"] = r
    sector = g(i, "sector", "Industrials")
    roe = g(i, "returnOnEquity")

    # 1) Consensus analystes
    tgt = g(i, "targetMeanPrice")
    n_an = g(i, "numberOfAnalystOpinions", 0)
    if tgt and px_local and not np.isnan(tgt) and n_an >= 3:
        res["methods"]["Consensus analystes"] = float(np.clip(tgt / px_local, 0.6, 1.6))

    # 2) Multiples : PER forward vs PER juste (secteur ajusté croissance & qualité)
    fpe = g(i, "forwardPE")
    base = SECTOR_PE.get(sector, 18)
    q_adj = 1.10 if (not np.isnan(roe) and roe > 0.20) else 1.0
    fair_pe = float(np.clip(base * (1 + 1.0 * (gr - 0.06)) * q_adj, 0.7 * base, 1.5 * base))
    res["fair_pe"] = fair_pe
    if fpe and not np.isnan(fpe) and fpe > 0 and tk not in BANKS:
        res["methods"]["Multiples (PER juste)"] = float(np.clip(fair_pe / fpe, 0.5, 2.0))

    # 3) DCF sur free cash-flow (flux convertis dans la devise de cotation)
    fcf, mcap = g(i, "freeCashflow"), g(i, "marketCap")
    if tk not in BANKS and fcf and mcap and not np.isnan(fcf) and fcf > 0:
        fx = fx_spot(g(i, "financialCurrency", g(i, "currency")), g(i, "currency"))
        fy = fcf * fx / mcap
        res["fcf_yield"] = fy
        res["implied_growth"] = reverse_dcf(fy, r)
        res["methods"]["DCF free cash-flow"] = float(np.clip(dcf_ratio(fy, float(np.clip(0.7 * gr, -0.02, 0.15)), r), 0.4, 2.5))

    # 4) Banques : P/B justifié = (ROE - g) / (CoE - g)
    pb = g(i, "priceToBook")
    if tk in BANKS and pb and not np.isnan(pb) and not np.isnan(roe):
        coe, gg = 0.10, 0.03
        res["methods"]["P/B justifié (ROE)"] = max((roe - gg) / (coe - gg), 0.2) / pb
        if fpe and fpe > 0:
            res["methods"]["Multiples (PER juste)"] = SECTOR_PE["Financial Services"] / fpe

    # Combinaison pondérée (méthodes aberrantes exclues)
    W = {"Consensus analystes": 0.25, "Multiples (PER juste)": 0.30, "DCF free cash-flow": 0.40, "P/B justifié (ROE)": 0.40}
    valid = {k: v for k, v in res["methods"].items() if v and 0.25 <= v <= 4}
    if valid:
        # moyenne géométrique pondérée : robuste aux écarts extrêmes
        lw = sum(np.log(v) * W[k] for k, v in valid.items()) / sum(W[k] for k in valid)
        res["fair_ratio"] = float(np.exp(0.75 * lw))   # shrinkage 25 % vers le cours (incertitude de modèle)
    else:
        res["fair_ratio"] = 1.0
    res["fair_value"] = price_eur * res["fair_ratio"]
    res["methods_eur"] = {k: price_eur * v for k, v in res["methods"].items()}

    # Rendement attendu long terme (annuel) = rendement actionnaire + croissance moyenne + revalorisation /5 ans
    dy = g(i, "trailingAnnualDividendYield", g(i, "dividendYield", 0) / 100 if g(i, "dividendYield", 0) else 0)
    dy = 0 if np.isnan(dy) else dy
    g_avg = (np.clip(gr, -0.05, 0.25) + 0.04) / 2
    rerate = float(np.clip(0.5 * np.log(res["fair_ratio"]) / 5, -0.05, 0.05))
    res["div_yield"] = dy
    raw = dy + g_avg + rerate
    res["exp_ret_lt_brut"] = float(raw)
    # composante fondamentale non testable sur l'historique : rétrécie de 50 % vers le rendement de marché (7 %/an)
    res["exp_ret_lt"] = float(np.clip(0.5 * raw + 0.5 * np.expm1(PRIOR_EQUITY_RETURN), -0.02, 0.15))
    return res
