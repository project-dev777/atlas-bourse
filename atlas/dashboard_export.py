"""Export des résultats ATLAS en fichiers JSON (un tableau d'objets) pour le tableau de bord web."""
import json, os
import numpy as np
import pandas as pd
from .config import HORIZONS, SCORE_WEIGHTS

AVIS, AVIS_DATE = {}, None
HK = {"1 sem": "1s", "15 j": "15j", "1 mois": "1m", "3 mois": "3m", "6 mois": "6m", "1 an": "1a", "5 ans": "5a"}
CK = {"Momentum technique": "sc_momentum", "Qualité fondamentale": "sc_qualite", "Valorisation": "sc_valo",
      "Croissance": "sc_croissance", "Solidité du bilan": "sc_bilan", "Contexte macro": "sc_macro", "Risque global": "sc_risque"}


def _c(x, d=2):
    if x is None:
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, float, np.floating, np.integer)):
        x = float(x)
        return round(x, d) if np.isfinite(x) else None
    return x


def _dump(rows, path):
    with open(path, "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n]\n")


def export(res, outdir):
    global AVIS, AVIS_DATE
    from . import avis_ia
    AVIS, AVIS_DATE, ctx = avis_ia.load()
    d = os.path.join(outdir, "dash")
    os.makedirs(d, exist_ok=True)
    asof = f"{res['asof']:%Y-%m-%d}"
    rows = []
    for n, r in enumerate(res["ranking"], 1):
        t, fa, fc, lv, sc = r["tech"], r["fa"], r["fc"], r["levels"], r["scores"]
        row = {"rang": n, "action": r["name"], "ticker": r["tk"], "date": asof,
               "secteur": fa["info"].get("sector", "ETF"), "devise": r["currency"], "moat": r["qual"].get("moat"),
               "prix": _c(t["price"]), "score": _c(sc["SCORE GLOBAL ATLAS"], 1)}
        for k, v in CK.items():
            row[v] = _c(sc[k], 1)
        row["donnees_a_verifier"] = " · ".join(fa.get("alertes_donnees", [])) or ""
        sv = res.get("sources", {}).get(r["tk"], {})
        row.update({"prix_tr": _c(sv.get("prix_tr")), "ecart_sources_pct": _c(sv.get("ecart_pct"), 1), "sources_statut": sv.get("statut", "non vérifié")})
        from .portfolio import pea_status
        row["pea_eligible"] = pea_status(None, r["tk"], r["name"], "ETF" if fa["is_etf"] else "Action")
        a = AVIS.get(r["tk"], {})
        row.update({"ia_lecture": a.get("lecture", ""), "ia_confiance": a.get("confiance", ""), "ia_texte": a.get("lecture_txt", ""),
                    "ia_actualite": a.get("actualite", ""), "ia_pour": " · ".join(a.get("pour", [])), "ia_contre": " · ".join(a.get("contre", [])),
                    "ia_catalyseurs": " · ".join(a.get("catalyseurs", [])), "ia_donnees": a.get("donnees", ""),
                    "ia_sources": " ".join(a.get("sources", [])), "ia_date": AVIS_DATE or ""})
        row.update({"juste_valeur": _c(fa["fair_value"]), "ecart_jv_pct": _c((fa["fair_ratio"] - 1) * 100, 1),
                    "rdt_lt_pct": _c(fa["exp_ret_lt"] * 100, 1)})
        for h, k in HK.items():
            f = fc[h]
            row[f"pot_{k}"] = _c(f["median"] * 100, 1)
            row[f"p10_{k}"] = _c(f["p10"]); row[f"p90_{k}"] = _c(f["p90"])
            row[f"cible_{k}"] = _c(f["target"])
            row[f"proba_{k}"] = _c(f["p_gain"] * 100, 0)
            row[f"signal_{k}"], row[f"conv_{k}"] = r["signals"][h]
        row.update({"achat": _c(lv["buy"]), "achat_haut": _c(lv["buy_hi"]), "stop": _c(lv["stop"]),
                    "vente1": _c(lv["tp1"]), "vente2": _c(lv["tp2"]), "gain_risque": _c(lv["rr"]),
                    "mm200": _c(t["sma200"]), "rsi": _c(t["rsi"], 0), "vol_1a_pct": _c(t["vol252"] * 100, 0),
                    "perf_1a_pct": _c(t["ret"].get("1a", np.nan) * 100, 1), "plus_haut_52s": _c(t["hi52"]),
                    "plus_bas_52s": _c(t["lo52"])})
        if r["best"]:
            v = r["strat"][r["best"]]
            row.update({"strategie": r["best"], "strat_verdict": v["grade"],
                        "strat_position": "investi" if v["current_pos"] > 0 else "liquidités"})
        else:
            row.update({"strategie": "Aucune validée", "strat_verdict": "—", "strat_position": "buy & hold"})
        rows.append(row)
    _dump(rows, os.path.join(d, "classement.json"))
    if ctx:
        _dump([{"date": AVIS_DATE, "titre": ctx.get("titre", ""), "texte": ctx.get("texte", ""), "lecture": ctx.get("lecture", ""),
                "sources": " ".join(ctx.get("sources", []))}], os.path.join(d, "contexte_ia.json"))

    strat = []
    for r in res["ranking"]:
        bh = r["bt"].get("bh", {}) if r["bt"] else {}
        for name, v in r["strat"].items():
            m = v["metrics"]
            strat.append({"ticker": r["tk"], "action": r["name"], "strategie": name, "verdict": v["grade"],
                          "cagr_pct": _c(m["CAGR"] * 100, 1), "sharpe": _c(m["Sharpe"]), "maxdd_pct": _c(m["MaxDD"] * 100, 0),
                          "calmar": _c(m["Calmar"]), "dsr": _c(m["DSR"]), "trades": m.get("Trades"),
                          "bh_cagr_pct": _c(bh.get("CAGR", np.nan) * 100, 1), "bh_sharpe": _c(bh.get("Sharpe")),
                          "bh_maxdd_pct": _c(bh.get("MaxDD", np.nan) * 100, 0),
                          "ecart_sharpe": _c(m["Sharpe"] - bh.get("Sharpe", np.nan)),
                          "position": "investi" if v["current_pos"] > 0 else "liquidités"})
    _dump(strat, os.path.join(d, "strategies.json"))

    curves, stats = [], []
    if res["port"]:
        ew = res["port"][0]["ew"]
        series = {"Équipondéré (référence)": ew}
        for pf in res["port"]:
            series[pf["label"].split(" (")[0]] = pf["ret"]
            m = pf["metrics"]
            stats.append({"strategie": pf["label"].split(" (")[0], "verdict": pf["grade"], "cagr_pct": _c(m["CAGR"] * 100, 1),
                          "vol_pct": _c(m["Vol"] * 100, 0), "sharpe": _c(m["Sharpe"]), "maxdd_pct": _c(m["MaxDD"] * 100, 0),
                          "calmar": _c(m["Calmar"]), "dsr": _c(m["DSR"])})
        b = res["port"][0]["bh"]
        stats.insert(0, {"strategie": "Équipondéré (référence)", "verdict": "référence", "cagr_pct": _c(b["CAGR"] * 100, 1),
                         "vol_pct": _c(b["Vol"] * 100, 0), "sharpe": _c(b["Sharpe"]), "maxdd_pct": _c(b["MaxDD"] * 100, 0),
                         "calmar": _c(b["Calmar"]), "dsr": None})
        for name, s in series.items():
            eq = (1 + s).cumprod().resample("ME").last() * 100
            curves += [{"date": f"{i:%Y-%m-%d}", "serie": name, "valeur": _c(v, 1)} for i, v in eq.items()]
    _dump(curves, os.path.join(d, "courbes.json"))
    _dump(stats, os.path.join(d, "portefeuilles.json"))

    m = res["macro"]
    _dump([{"date": asof, "regime": m["regime"], "score": _c(m["score"], 1), "vix": _c(m["vix"], 1),
            "us10y": _c(m["us10y"]), "eurusd": _c(m["eurusd"], 4), "eurusd_6m_pct": _c(m["eurusd_6m"] * 100, 1),
            "sp500_1m_pct": _c(m["sp500_1m"] * 100, 1), "stoxx_1m_pct": _c(m["stoxx_1m"] * 100, 1)}],
          os.path.join(d, "macro.json"))
    return d


def _non_cotees():
    """Lignes non cotées lues chez Trade Republic (ex. fonds Private Equity), valorisées au cours Trade Republic s'il existe, sinon au prix de revient."""
    from . import tr_live, sources
    rows = [dict(p) for p in tr_live.SKIPPED if p.get("quantite")]
    if not rows:
        return []
    try:
        q = sources.tr_quotes([r["isin"] for r in rows])
    except Exception:
        q = {}
    out = []
    for r in rows:
        px = (q.get(r["isin"]) or {}).get("prix_tr")
        cout = r["quantite"] * r["pru"]
        val = r["quantite"] * (px or r["pru"])
        out.append({"compte": r["compte"], "action": r["nom"], "ticker": r["isin"], "isin": r["isin"],
                    "type": "Non coté (marché privé)", "devise": "EUR", "quantite": _c(r["quantite"], 4), "pru": _c(r["pru"]),
                    "cours": _c(px or r["pru"]), "valeur": round(val, 2), "cout": round(cout, 2), "pv_eur": round(val - cout, 2),
                    "pv_pct": _c((val / cout - 1) * 100) if cout else None, "pea": "non",
                    "zone": "cours Trade Republic" if px else "au prix de revient"})
    return out


def export_portfolio(pf, outdir):
    d = os.path.join(outdir, "dash")
    os.makedirs(d, exist_ok=True)
    keys = ["compte", "action", "ticker", "isin", "type", "secteur", "devise", "quantite", "pru", "cours", "valeur", "pv_eur", "pv_pct",
            "poids", "poids_compte", "contrib_risque", "score", "signal_1a", "pot_1a", "achat", "stop", "vente1", "vente2", "zone", "pea",
            "strategie", "strat_position"]
    lines = [{k: _c(l.get(k), 4 if k == "quantite" else 2) for k in keys} for l in pf["lines"]]
    for l in lines:
        l["ligne"] = f"{l['compte']}-{l['ticker']}"
    s = dict(pf["summary"])
    nc = _non_cotees()
    if nc:                                            # fonds non cotés (marchés privés) : cours Trade Republic, hors calculs de risque
        for l in nc:
            lines.append({k: l.get(k) for k in keys} | {"ligne": f"{l['compte']}-{l['isin']}"})
            s["total"] += l["valeur"]; s["titres"] += l["valeur"]; s["investi"] += l["cout"]; s["pv_eur"] += l["pv_eur"]
            s["n_lignes"] = (s.get("n_lignes") or 0) + 1
        s["pv_pct"] = s["pv_eur"] / s["investi"] * 100 if s["investi"] else None
        for l in lines:
            if l.get("valeur") is not None:
                l["poids"] = _c(l["valeur"] / s["total"] * 100, 2)
        s["dont_non_cote"] = sum(l["valeur"] for l in nc)
    _dump(lines, os.path.join(d, "portefeuille_lignes.json"))
    _dump([{k: _c(v, 2) for k, v in s.items()}], os.path.join(d, "portefeuille_synthese.json"))
    ex = [{"axe": axe, "categorie": k, "valeur": _c(v), "poids": _c(pc, 1)} for axe, rows in pf["exposures"].items() for k, v, pc in rows]
    _dump(ex, os.path.join(d, "portefeuille_expositions.json"))
    _dump([{"n": i + 1, "niveau": a, "message": t} for i, (a, t) in enumerate(pf["alerts"])], os.path.join(d, "portefeuille_alertes.json"))
    return d
