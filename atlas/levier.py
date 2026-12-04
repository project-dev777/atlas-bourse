"""Tendance avec levier sur indice (« Leverage for the Long Run », Gayed & Bilello 2016) — test réaliste.

Règles FIXÉES À L'AVANCE (paramètres de la littérature, aucune optimisation) :
  - signal sur l'indice : clôture > moyenne mobile 200 jours → investi, sinon liquidités ;
  - investi via un ETF à levier quotidien ×2 simulé : r_ETF = 2·r_indice − 1·(taux court + 0,5 %) − frais 0,6 %/an ;
  - exécution le lendemain du signal, frais 0,15 % par sens sur le montant échangé ;
  - liquidités rémunérées au taux court US (T-bill 13 semaines) pour les indices US, 0 % pour l'indice européen (prudent).
Variante « bouclier » : ×2 si au-dessus de la MM200 et volatilité normale, ×1 si volatilité 20 j > 1,5 × vol 1 an.
"""
import numpy as np
import pandas as pd
import yfinance as yf
from .backtest import metrics, deflated_sharpe

FEE = 0.006
SPREAD = 0.005
COST = 0.0015


def load():
    d = yf.download(["^SP500TR", "^NDX", "^GDAXI", "^GSPC", "^IRX", "EURUSD=X"], period="max", progress=False, auto_adjust=True)["Close"]
    d.index = d.index.tz_localize(None)
    return d


def simulate(idx_close, rf_annual, lev=2.0, rule="trend", cash_rate=True, div_yield=0.0):
    """idx_close : indice (rendement total si possible). rf_annual : taux court annuel (fraction), aligné."""
    c = idx_close.dropna()
    r = c.pct_change().fillna(0) + div_yield / 252
    rf = rf_annual.reindex(c.index).ffill().fillna(0) / 252
    lr = np.log(c).diff()
    above = c > c.rolling(200).mean()
    if rule == "bh":
        expo = pd.Series(lev, index=c.index)
    elif rule == "trend":
        expo = above.astype(float) * lev
    elif rule == "shield":
        calm = lr.rolling(20).std() <= 1.5 * lr.rolling(252).std()
        expo = above.astype(float) * np.where(calm, lev, 1.0)
    expo = pd.Series(expo, index=c.index).shift(1).fillna(0)     # exécution le lendemain
    invested = (expo > 0).astype(float)
    lev_ret = expo * r - (expo - 1).clip(lower=0) * (rf + SPREAD / 252) - (expo > 1) * FEE / 252
    cash_ret = (1 - invested) * (rf if cash_rate else 0)
    switches = expo.diff().abs().fillna(0) / lev                 # fraction du portefeuille échangée
    ret = lev_ret + cash_ret - switches * COST
    return ret.iloc[252:], expo.iloc[252:]


def run(d):
    rf = d["^IRX"] / 100
    tests = [
        ("S&P 500 (dividendes inclus)", d["^SP500TR"], True, 0.0),
        ("Nasdaq-100", d["^NDX"], True, 0.0),
        ("DAX (dividendes inclus)", d["^GDAXI"], False, 0.0),
        ("S&P 500 1962-1987 (période réservée, div. 3,5 %/an estimés)", d["^GSPC"].loc["1960":"1987"], True, 0.035),
    ]
    rules = [("Buy & hold ×1", 1.0, "bh"), ("Buy & hold ×2", 2.0, "bh"), ("Tendance MM200 ×1", 1.0, "trend"),
             ("Tendance MM200 ×2", 2.0, "trend"), ("Tendance MM200 ×2 + bouclier", 2.0, "shield")]
    rows, curves = [], {}
    for name, series, cash, dy in tests:
        rets = {}
        for rn, lev, rule in rules:
            ret, expo = simulate(series, rf, lev, rule, cash, dy)
            rets[rn] = (ret, expo)
        srs = [metrics(x[0])["Sharpe"] for x in rets.values()]
        for rn, (ret, expo) in rets.items():
            m = metrics(ret)
            yr = (1 + ret).groupby(ret.index.year).prod() - 1
            m.update({"marché": name, "stratégie": rn, "DSR": deflated_sharpe(ret, srs * 3),
                      "pire année": float(yr.min()), "exposition": float((expo > 0).mean()), "début": ret.index[0].year})
            rows.append(m)
            curves[(name, rn)] = (1 + ret).cumprod()
    return pd.DataFrame(rows), curves


def subperiods(d, a="2004", b="2026"):
    rf = d["^IRX"] / 100
    out = []
    for lab, (s, e) in {"1988-2003": ("1987", "2003"), "2004-2026": ("2003", "2026")}.items():
        for rn, lev, rule in [("Buy & hold ×1", 1.0, "bh"), ("Tendance MM200 ×2", 2.0, "trend"), ("Tendance MM200 ×2 + bouclier", 2.0, "shield")]:
            ret, _ = simulate(d["^SP500TR"].loc[s:e], rf, lev, rule, True)
            m = metrics(ret)
            out.append({"période": lab, "stratégie": rn, **m})
    return pd.DataFrame(out)


MARKETS = {"S&P 500": "^SP500TR", "Nasdaq-100": "^NDX", "DAX": "^GDAXI"}


def current_state(d):
    """Position actuelle de la stratégie « Tendance MM200 ×2 + bouclier » sur chaque indice."""
    out = []
    for name, tk in MARKETS.items():
        c = d[tk].dropna()
        lr = np.log(c).diff()
        m200 = float(c.rolling(200).mean().iloc[-1])
        v20, v252 = float(lr.iloc[-20:].std()), float(lr.iloc[-252:].std())
        above, calm = c.iloc[-1] > m200, v20 <= 1.5 * v252
        expo = 2.0 if (above and calm) else 1.0 if above else 0.0
        etat = {2.0: "investi ×2", 1.0: "investi ×1 (volatilité élevée)", 0.0: "liquidités (sous la MM200)"}[expo]
        # depuis quand
        above_s = c > c.rolling(200).mean()
        calm_s = lr.rolling(20).std() <= 1.5 * lr.rolling(252).std()
        e_s = np.where(above_s & calm_s, 2.0, np.where(above_s, 1.0, 0.0))
        chg = np.where(np.diff(e_s) != 0)[0]
        since = c.index[chg[-1] + 1] if len(chg) else c.index[0]
        out.append({"marche": name, "date": f"{c.index[-1]:%Y-%m-%d}", "niveau": round(float(c.iloc[-1]), 2), "mm200": round(m200, 2),
                    "ecart_mm200_pct": round((float(c.iloc[-1]) / m200 - 1) * 100, 1),
                    "vol_ratio": round(v20 / v252, 2), "exposition": expo, "etat": etat, "depuis": f"{since:%Y-%m-%d}"})
    return out


def verdict(res):
    """Retenue si la stratégie bat le buy & hold ×1 en CAGR, Sharpe et Calmar sur TOUS les marchés testés."""
    v = {}
    for strat in res["stratégie"].unique():
        if strat == "Buy & hold ×1":
            continue
        ok = True
        for mk, g in res.groupby("marché"):
            s = g[g["stratégie"] == strat].iloc[0]; b = g[g["stratégie"] == "Buy & hold ×1"].iloc[0]
            ok &= bool(s["CAGR"] > b["CAGR"] and s["Sharpe"] > b["Sharpe"] and s["Calmar"] > b["Calmar"])
        v[strat] = ok
    return v


# =====================================================================================================
# Variantes PRÉ-ENREGISTRÉES (fixées le 21/11/2026 avant tout test) — perfectionnement de la stratégie
# Une exposition x (0 à 2) est obtenue avec UN seul ETF ×2 : x/2 du portefeuille dans l'ETF, le reste en liquidités.
#   V0  référence actuelle : MM200 ×2, ×1 si volatilité 20 j > 1,5 × vol 1 an, liquidités sous la MM200
#   V1  ensemble de tendances : 2 × part des signaux positifs parmi {MM100, MM150, MM200, rendement 12 mois > 0},
#       divisée par 2 en cas de choc de volatilité (moins d'allers-retours qu'un signal unique)
#   V2  volatilité gérée : sous/au-dessus MM200, exposition = 2 × min(1, vol 1 an / vol 20 j), par paliers de 0,5
#   V3  V1 × volatilité gérée (combinaison de V1 et V2)
# Règle d'adoption fixée à l'avance : une variante remplace V0 seulement si son Sharpe ET son Calmar sont
# supérieurs à ceux de V0 sur au moins 2/3 des marchés (développement + témoins) ET si l'écart médian de Sharpe
# est positif sur les seuls marchés témoins (jamais utilisés auparavant).
# =====================================================================================================
DEV = {"S&P 500": ("^SP500TR", True, 0.0), "Nasdaq-100": ("^NDX", True, 0.0), "DAX": ("^GDAXI", False, 0.0)}
CONTROLS = {"Nikkei 225": ("^N225", False, 0.015), "CAC 40": ("^FCHI", False, 0.03), "FTSE 100": ("^FTSE", False, 0.035),
            "Hang Seng": ("^HSI", False, 0.035), "TSX Canada": ("^GSPTSE", False, 0.025), "ASX 200": ("^AXJO", False, 0.04),
            "S&P 500 1962-1987": ("^GSPC", True, 0.035)}
VARIANTS = ["V0", "V1", "V2", "V3"]
VNAMES = {"BH": "Buy & hold ×1", "V0": "Tendance MM200 ×2 + bouclier", "V1": "Ensemble de tendances ×2",
          "V2": "Tendance MM200 ×2 à volatilité gérée", "V3": "Ensemble de tendances ×2 à volatilité gérée"}


def load_all():
    tks = sorted({v[0] for v in list(DEV.values()) + list(CONTROLS.values())} | {"^IRX"})
    d = yf.download(tks, period="max", progress=False, auto_adjust=True)["Close"]
    d.index = d.index.tz_localize(None)
    return d


def exposure(c, v):
    lr = np.log(c).diff()
    v20, v252 = lr.rolling(20).std(), lr.rolling(252).std()
    shock = v20 > 1.5 * v252
    above = (c > c.rolling(200).mean()).astype(float)
    share = sum((c > c.rolling(n).mean()).astype(float) for n in (100, 150, 200)) + (c.pct_change(252) > 0).astype(float)
    share = share / 4
    rel = (v252 / v20).clip(upper=1.0).fillna(1.0)
    if v == "BH":
        e = pd.Series(1.0, index=c.index)
    elif v == "V0":
        e = pd.Series(np.where(above > 0, np.where(shock, 1.0, 2.0), 0.0), index=c.index)
    elif v == "V1":
        e = 2 * share * np.where(shock, 0.5, 1.0)
    elif v == "V2":
        e = above * 2 * rel
    elif v == "V3":
        e = 2 * share * rel
    e = (np.round(pd.Series(e, index=c.index) * 2) / 2).clip(0, 2)     # paliers de 0,5
    return e


def simulate_v(c, rf_annual, v, cash_rate=True, dy=0.0):
    c = c.dropna()
    r = c.pct_change().fillna(0) + dy / 252
    rf = rf_annual.reindex(c.index).ffill().fillna(0) / 252
    e = exposure(c, v).shift(1).fillna(0)                       # exécution le lendemain
    if v == "BH":
        ret = r                                                 # indice sans levier, sans frais d'ETF
    else:
        etf = 2 * r - (rf + SPREAD / 252) - FEE / 252
        w = e / 2                                               # part du portefeuille dans l'ETF ×2
        ret = w * etf + (1 - w) * (rf if cash_rate else 0) - w.diff().abs().fillna(0) * COST
    return ret.iloc[252:], e.iloc[252:]


def run_variants(d):
    rf = d["^IRX"] / 100
    rows, rets = [], {}
    for group, mk in (("développement", DEV), ("témoin", CONTROLS)):
        for name, (tk, cash, dy) in mk.items():
            s = d[tk].loc["1960":"1987"] if name == "S&P 500 1962-1987" else d[tk]
            for v in ["BH"] + VARIANTS:
                ret, e = simulate_v(s, rf, v, cash, dy)
                rets[(name, v)] = ret
                m = metrics(ret)
                yr = (1 + ret).groupby(ret.index.year).prod() - 1
                rows.append({"groupe": group, "marché": name, "variante": v, "stratégie": VNAMES[v], "début": ret.index[0].year,
                             "CAGR": m["CAGR"], "Vol": m["Vol"], "Sharpe": m["Sharpe"], "MaxDD": m["MaxDD"], "Calmar": m["Calmar"],
                             "pire année": float(yr.min()), "expo_moy": float(e.mean()),
                             "changements/an": float((e.diff().abs() > 0).sum() / (len(e) / 252))})
    df = pd.DataFrame(rows)
    allsr = df[df["variante"] != "BH"]["Sharpe"].tolist()
    df["DSR"] = [deflated_sharpe(rets[(r["marché"], r["variante"])], allsr) for _, r in df.iterrows()]
    return df, rets


def adoption(df):
    out = {}
    base = df[df["variante"] == "V0"].set_index("marché")
    bh = df[df["variante"] == "BH"].set_index("marché")
    for v in VARIANTS:
        x = df[df["variante"] == v].set_index("marché")
        better = ((x["Sharpe"] > base["Sharpe"]) & (x["Calmar"] > base["Calmar"])).mean() if v != "V0" else np.nan
        ctrl = x[x["groupe"] == "témoin"]
        d_ctrl = float((ctrl["Sharpe"] - base.loc[ctrl.index, "Sharpe"]).median()) if v != "V0" else np.nan
        beat_bh = float(((x["Sharpe"] > bh["Sharpe"]) & (x["Calmar"] > bh["Calmar"]) & (x["CAGR"] > bh["CAGR"])).mean())
        out[v] = {"bat_V0": better, "dSharpe_temoins_vs_V0": d_ctrl, "bat_BH_sur_les_3_criteres": beat_bh,
                  "adoptée": v == "V0" or bool(better >= 2 / 3 and d_ctrl > 0)}
    return out


def multi_market(rets, v, markets=("S&P 500", "Nasdaq-100", "DAX")):
    """Portefeuille équipondéré des trois poches investissables en PEA (rééquilibrage quotidien approché)."""
    s = pd.concat({m: rets[(m, v)] for m in markets}, axis=1).dropna()
    b = pd.concat({m: rets[(m, "BH")] for m in markets}, axis=1).dropna()
    return s.mean(axis=1), b.mean(axis=1)
