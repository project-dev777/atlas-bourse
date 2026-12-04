"""Orchestration : données -> technique -> fondamental -> backtests -> prévisions -> scores -> classement."""
import json, os
import numpy as np
import pandas as pd
from .config import UNIVERSE, SCORE_WEIGHTS, HORIZONS
from . import data, indicators, fundamentals, backtest, forecast

QUAL = json.load(open(os.path.join(os.path.dirname(__file__), "qualitative.json")))


def resolve(items):
    if not items:
        return dict(UNIVERSE)
    rev = {v.upper(): k for k, v in UNIVERSE.items()}
    low = {k.lower(): k for k in UNIVERSE}
    out = {}
    for it in items:
        if it.upper() in rev:
            out[rev[it.upper()]] = it.upper()
        elif it.lower() in low:
            out[low[it.lower()]] = UNIVERSE[low[it.lower()]]
        else:
            m = [k for k in UNIVERSE if it.lower() in k.lower()]
            out[m[0] if m else it] = UNIVERSE[m[0]] if m else it.upper()
    return out


def run(items=None, refresh=False, log=print):
    names = resolve(items)
    tks = list(names.values())
    log(f"[1/6] Fondamentaux ({len(tks)} titres)…")
    fund = data.fundamentals(tks, refresh)
    log("[2/6] Cours historiques convertis en EUR…")
    px = data.prices(tks, fund, refresh)
    mac_df = data.macro(refresh)
    mac = forecast.macro_regime(mac_df)
    log("[3/6] Table d'analogues (états de marché mutualisés)…")
    closes = {tk: px[tk]["Close"] for tk in tks if tk in px}
    table = forecast.build_analog_table(closes)

    log("[4/6] Walk-forward des stratégies par titre…")
    R = {}
    for name, tk in names.items():
        if tk not in px or len(px[tk]) < 300:
            log(f"   ! {name} ({tk}) : historique insuffisant, ignoré"); continue
        df = px[tk].copy()
        mk = mac_df["sp500" if df["Currency"].iloc[-1] == "USD" else "stoxx50"]
        df["Mkt"] = mk.reindex(df.index.union(mk.index)).ffill().reindex(df.index)
        tech = indicators.snapshot(df)
        if name == tk and tk not in UNIVERSE.values():   # titre hors univers : nom lisible depuis Yahoo
            inf = fund.get(tk, {}).get("info", {})
            name = inf.get("shortName") or inf.get("longName") or tk
        q = QUAL.get(tk, {"moat": 5, "position": "n.d.", "moat_src": "n.d.", "risks": "n.d.", "catalysts": "n.d."})
        fa = fundamentals.analyse(tk, fund.get(tk, {}), tech["price"], q)
        strat, bt = backtest.walk_forward(df) if len(df) > 252 * 7 else ({}, {})
        R[tk] = {"name": name, "tk": tk, "df": df, "tech": tech, "fa": fa, "qual": q,
                 "strat": strat, "bt": bt, "currency": df["Currency"].iloc[-1],
                 "calendar": fund.get(tk, {}).get("calendar")}
        log(f"   ✓ {name}")

    log("[5/6] Prévisions, scores, niveaux d'achat/vente…")
    moms = pd.Series({tk: r["tech"]["mom_12_1"] for tk, r in R.items()})
    mom_pct = moms.rank(pct=True).fillna(0.5)
    for tk, r in R.items():
        i = r["fa"]["info"]
        beta = float(np.clip(i.get("beta") or 1.0, 0.3, 2.5))
        tilt = forecast.macro_tilt(mac, beta, r["currency"])
        fc, vol = forecast.forecast(r["df"]["Close"], r["fa"]["exp_ret_lt"], table, tilt)
        sc = forecast.scores(r["tech"], r["fa"], fc, mac, r["qual"], float(mom_pct[tk]), beta)
        sc["SCORE GLOBAL ATLAS"] = sum(sc[k] * w for k, w in SCORE_WEIGHTS.items())
        lv = forecast.trade_levels(r["tech"], r["fa"], fc, sc["Qualité fondamentale"])
        valid = {k: v for k, v in r["strat"].items() if v["grade"] != "Rejetée"}
        best = max(valid.items(), key=lambda kv: (kv[1]["grade"] == "Validée A", kv[1]["metrics"]["Sharpe"]))[0] if valid else None
        sp = r["strat"][best]["current_pos"] if best else None
        sigs = {h: forecast.signal(fc[h]["z"], sp, short=fc[h]["h"] <= 21) for h in HORIZONS}
        r.update(fc=fc, vol=vol, scores=sc, levels=lv, best=best, signals=sigs, beta=beta, tilt=tilt)

    log("[6/6] Rotation de portefeuille (walk-forward)…")
    cl = pd.DataFrame({tk: r["df"]["Close"] for tk, r in R.items()}).sort_index()
    port = backtest.portfolio_walk_forward(cl) if cl.shape[1] >= 5 else []
    ranking = sorted(R.values(), key=lambda r: -r["scores"]["SCORE GLOBAL ATLAS"])
    return {"R": R, "ranking": ranking, "macro": mac, "port": port, "asof": cl.index[-1]}
