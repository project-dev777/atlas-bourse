"""Module portefeuille ATLAS : positions PEA / CTO, valorisation en €, risque, expositions, alertes.

Sources de positions (par ordre de priorité) :
  1. Trade Republic en direct via `pytr` (session ouverte par l'utilisateur lui-même : `pytr login --v2 --store_credentials`) ;
  2. fichier `portefeuille.csv` (compte, identifiant, quantite, pru[, nom]) — séparateur , ou ; et décimale , ou .

ATLAS lit uniquement les positions : il ne passe jamais d'ordre.
"""
import csv, io, json, os, re
import numpy as np
import pandas as pd
import yfinance as yf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT, "portefeuille.csv")
MAP_PATH = os.path.join(ROOT, "data", "isin_map.json")

EEA = set("AT BE BG CY CZ DE DK EE ES FI FR GR HR HU IE IT LT LU LV MT NL PL PT RO SE SI SK IS LI NO".split())
EU_SUFFIX = {".PA": "FR", ".AS": "NL", ".MI": "IT", ".DE": "DE", ".F": "DE", ".MC": "ES", ".BR": "BE", ".LS": "PT",
             ".HE": "FI", ".VI": "AT", ".IR": "IE", ".CO": "DK", ".ST": "SE", ".OL": "NO", ".WA": "PL"}
PREF_EXCH = {"FR": ["PAR"], "NL": ["AMS"], "IT": ["MIL"], "DE": ["GER", "FRA"], "ES": ["MCE"], "BE": ["BRU"],
             "US": ["NMS", "NYQ", "NGM", "NCM", "ASE", "PCX", "BTS"], "IE": ["PAR", "AMS", "GER", "MIL", "LSE"],
             "LU": ["PAR", "AMS", "GER", "MIL", "LSE"]}
ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")

COLS = {"compte": ["compte", "account", "enveloppe", "type"],
        "identifiant": ["identifiant", "isin", "ticker", "symbole", "symbol", "instrument"],
        "quantite": ["quantite", "quantité", "qty", "quantity", "shares", "nombre", "netsize"],
        "pru": ["pru", "prix de revient", "prix moyen", "averagebuyin", "average price", "cout moyen", "coût moyen"],
        "nom": ["nom", "name", "libellé", "libelle"]}


# ------------------------------------------------------------------ identifiants

def _load_map():
    try:
        return json.load(open(MAP_PATH))
    except Exception:
        return {}


def resolve_isin(isin, cache):
    """ISIN -> ticker Yahoo, en privilégiant la place de cotation du pays émetteur."""
    if isin in cache:
        return cache[isin]
    try:
        quotes = yf.Search(isin, max_results=8).quotes
    except Exception:
        quotes = []
    quotes = [q for q in quotes if q.get("symbol") and q.get("quoteType") in ("EQUITY", "ETF")]
    tk = None
    for ex in PREF_EXCH.get(isin[:2], []):
        tk = next((q["symbol"] for q in quotes if q.get("exchange") == ex), None)
        if tk:
            break
    tk = tk or (quotes[0]["symbol"] if quotes else None)
    cache[isin] = tk
    return tk


def pea_status(isin, ticker, name, kind):
    """Éligibilité PEA indicative : siège UE/EEE pour une action ; ETF signalé 'PEA' dans son nom."""
    up = (name or "").upper()
    if ticker and ticker.endswith(("-USD", "-EUR")):
        return "non"                                    # crypto-actifs : jamais éligibles au PEA
    if kind == "ETF" or (isin and isin[:2] in ("IE", "LU") and "PEA" in up):
        return ("oui" if "PEA" in up else "à vérifier")
    country = isin[:2] if isin else next((c for s, c in EU_SUFFIX.items() if ticker and ticker.endswith(s)), "US" if ticker and "." not in ticker else None)
    if country is None:
        return "à vérifier"
    return "oui" if country in EEA else "non"


# ------------------------------------------------------------------ sources

def _num(x):
    if x is None:
        return np.nan
    s = str(x).strip().replace(" ", "").replace(" ", "").replace("€", "")
    if s.count(",") == 1 and s.count(".") == 0:
        s = s.replace(",", ".")
    elif s.count(",") >= 1 and s.count(".") == 1 and s.index(",") < s.index("."):
        s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return np.nan


def read_csv(path=CSV_PATH):
    if not os.path.exists(path):
        return None
    raw = open(path, encoding="utf-8-sig").read()
    dialect = csv.Sniffer().sniff(raw.splitlines()[0], delimiters=",;\t")
    rows = list(csv.DictReader(io.StringIO(raw), dialect=dialect))
    out = []
    for r in rows:
        low = {k.strip().lower(): v for k, v in r.items() if k}
        g = lambda key: next((low[c] for c in COLS[key] if c in low and low[c] not in (None, "")), None)
        ident = (g("identifiant") or "").strip().upper()
        if not ident or ident.startswith("#"):
            continue
        out.append({"compte": (g("compte") or "CTO").strip().upper(), "identifiant": ident,
                    "quantite": _num(g("quantite")), "pru": _num(g("pru")), "nom": (g("nom") or "").strip()})
    return out


def read_pytr():
    """Positions Trade Republic en direct via pytr (session déjà ouverte par l'utilisateur).
    Retourne None si pytr n'est pas installé ou si aucune session n'est valide."""
    try:
        from atlas import tr_live
    except Exception:
        return None
    try:
        return tr_live.positions()
    except Exception as e:
        print(f"   ! Trade Republic indisponible ({e}) — repli sur portefeuille.csv")
        return None


def load_positions(csv_path=CSV_PATH):
    live = read_pytr()
    if live:
        return live, "Trade Republic (direct, pytr)"
    rows = read_csv(csv_path)
    if rows:
        return rows, f"fichier {os.path.basename(csv_path)}"
    return [], None


def normalize(positions):
    """Ajoute ticker Yahoo et ISIN à chaque position ; regroupe liquidités."""
    cache = _load_map()
    out = []
    for p in positions:
        ident = p["identifiant"]
        if ident in ("CASH", "LIQUIDITES", "LIQUIDITÉS", "ESPECES", "ESPÈCES"):
            out.append({**p, "type": "cash", "ticker": None, "isin": None}); continue
        isin = ident if ISIN_RE.match(ident) else p.get("isin")
        tk = resolve_isin(isin, cache) if isin else ident
        out.append({**p, "type": "titre", "ticker": tk, "isin": isin})
    os.makedirs(os.path.dirname(MAP_PATH), exist_ok=True)
    json.dump(cache, open(MAP_PATH, "w"), indent=1)
    return out


# ------------------------------------------------------------------ analyse

def _e(x):
    return f"{x:,.2f} €".replace(",", " ").replace(".", ",")


def _n(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def analyse(positions, res, source):
    """Valorisation, P&L, poids, expositions, risque (cov 1 an), VaR, drawdown, corrélations, alertes."""
    R = res["R"]
    lines, cash = [], {}
    for p in positions:
        if p["type"] == "cash":
            cash[p["compte"]] = cash.get(p["compte"], 0) + (p["quantite"] or 0); continue
        r = R.get(p["ticker"])
        if r is None:
            lines.append({**p, "erreur": "cours introuvable"}); continue
        px = r["tech"]["price"]
        q = p["quantite"] or 0
        val = q * px
        info = r["fa"]["info"]
        kind = "ETF" if r["fa"]["is_etf"] or info.get("quoteType") == "ETF" else "Action"
        name = p.get("nom") or r["name"]
        lv, fc = r["levels"], r["fc"]
        if px < lv["stop"]:
            zone = "sous le stop"
        elif px <= lv["buy_hi"]:
            zone = "zone d'achat"
        elif px >= lv["tp2"]:
            zone = "au-dessus vente 2"
        elif px >= lv["tp1"]:
            zone = "au-dessus vente 1"
        else:
            zone = "entre achat et vente"
        lines.append({
            "compte": p["compte"], "action": name, "ticker": p["ticker"], "isin": p.get("isin") or "",
            "type": kind, "secteur": info.get("sector") or ("ETF" if kind == "ETF" else "n.d."),
            "devise": r["currency"], "quantite": q, "pru": p["pru"], "cours": px, "valeur": val,
            "pv_eur": val - q * p["pru"] if np.isfinite(p["pru"]) else np.nan,
            "pv_pct": (px / p["pru"] - 1) * 100 if np.isfinite(p["pru"]) and p["pru"] > 0 else np.nan,
            "score": r["scores"]["SCORE GLOBAL ATLAS"], "signal_1a": r["signals"]["1 an"][0],
            "pot_1a": fc["1 an"]["median"] * 100, "achat": lv["buy"], "stop": lv["stop"], "vente1": lv["tp1"],
            "vente2": lv["tp2"], "zone": zone, "pea": pea_status(p.get("isin"), p["ticker"], name, kind),
            "strategie": r["best"] or "Aucune validée",
            "strat_position": ("investi" if r["strat"][r["best"]]["current_pos"] > 0 else "liquidités") if r["best"] else "buy & hold"})
    ok = [l for l in lines if "erreur" not in l]
    tot_titres = sum(l["valeur"] for l in ok)
    tot_cash = sum(cash.values())
    total = tot_titres + tot_cash
    for l in ok:
        l["poids"] = l["valeur"] / total * 100 if total else np.nan
        acc_tot = sum(x["valeur"] for x in ok if x["compte"] == l["compte"]) + cash.get(l["compte"], 0)
        l["poids_compte"] = l["valeur"] / acc_tot * 100 if acc_tot else np.nan

    # Risque à partir des rendements quotidiens EUR sur 1 an (poids actuels)
    risk = {}
    if ok:
        agg = pd.Series({l["ticker"]: 0.0 for l in ok})
        for l in ok:
            agg[l["ticker"]] += l["valeur"]
        w = agg / total if total else agg * 0
        rets = pd.DataFrame({tk: R[tk]["df"]["Close"].pct_change() for tk in agg.index}).iloc[-756:].dropna(how="all").fillna(0)
        r1 = rets.iloc[-252:]
        cov = r1.cov() * 252
        port_vol = float(np.sqrt(w.values @ cov.values @ w.values))
        indiv_vol = np.sqrt(np.diag(cov.values))
        port_ret = (rets * w).sum(axis=1)
        eq = (1 + port_ret).cumprod()
        mrc = (cov.values @ w.values) * w.values / port_vol if port_vol else w.values * 0
        r21 = port_ret.rolling(21).sum().dropna()
        corr = r1.corr()
        pairs = []
        cols = list(corr.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                if corr.iloc[i, j] > 0.75:
                    pairs.append((cols[i], cols[j], float(corr.iloc[i, j])))
        hhi = float((w ** 2).sum()) * (total / tot_titres) ** 2 if tot_titres else np.nan
        risk = {"vol": port_vol * 100, "var95_1m": float(-np.quantile(r21, 0.05) * 100) if len(r21) > 50 else np.nan,
                "var95_1m_eur": float(-np.quantile(r21, 0.05) * total) if len(r21) > 50 else np.nan,
                "maxdd_3a": float((eq / eq.cummax() - 1).min() * 100),
                "div_ratio": float((w.values @ indiv_vol) / port_vol) if port_vol else np.nan,
                "n_effectif": 1 / hhi if hhi else np.nan,
                "pot_1a": float(sum(l["pot_1a"] * l["valeur"] for l in ok) / total) if total else np.nan,
                "contrib": {tk: float(c / port_vol * 100) if port_vol else 0 for tk, c in zip(agg.index, mrc)},
                "pairs": sorted(pairs, key=lambda x: -x[2])[:8]}
        for l in ok:
            l["contrib_risque"] = risk["contrib"].get(l["ticker"], np.nan) * (l["valeur"] / agg[l["ticker"]]) if agg[l["ticker"]] else np.nan

    def expo(key):
        d = {}
        for l in ok:
            d[l[key]] = d.get(l[key], 0) + l["valeur"]
        if key == "compte":
            for k, v in cash.items():
                d[k] = d.get(k, 0) + v
        elif tot_cash:
            d["Liquidités"] = d.get("Liquidités", 0) + tot_cash
        return sorted(((k, v, v / total * 100 if total else 0) for k, v in d.items()), key=lambda x: -x[1])

    exposures = {"Compte": expo("compte"), "Secteur": expo("secteur"), "Devise": expo("devise")}

    alerts = []
    for l in ok:
        if l["compte"] == "PEA" and l["pea"] == "non":
            alerts.append(("critique", f"{l['action']} est dans le PEA mais semble non éligible (émetteur hors UE/EEE) : à vérifier avec Trade Republic."))
        if l["compte"] == "PEA" and l["pea"] == "à vérifier":
            alerts.append(("info", f"{l['action']} : éligibilité PEA non confirmée automatiquement."))
        if l["zone"] == "sous le stop":
            alerts.append(("critique", f"{l['action']} cote {_e(l['cours'])}, sous le stop modèle ({_e(l['stop'])})."))
        if l["zone"].startswith("au-dessus vente"):
            alerts.append(("attention", f"{l['action']} a dépassé l'objectif de {l['zone'][-7:]} ({_e(l['vente1'])} / {_e(l['vente2'])}) : zone de prise de profit selon le modèle."))
        if l["zone"] == "zone d'achat":
            alerts.append(("info", f"{l['action']} est dans sa zone d'achat modèle ({_e(l['achat'])})."))
        if l["poids"] > 20:
            alerts.append(("attention", f"{l['action']} pèse {l['poids']:.0f} % du portefeuille (concentration)."))
        if l["signal_1a"] == "VENTE" and l["poids"] > 5:
            alerts.append(("attention", f"{l['action']} ({l['poids']:.0f} % du portefeuille) a un rendement attendu à 1 an inférieur au marché selon le modèle (score {_n(l['score'])}/10)."))
    for k, v, pc in exposures["Secteur"]:
        if pc > 40 and k != "Liquidités":
            alerts.append(("attention", f"Secteur {k} : {pc:.0f} % du portefeuille."))
    for k, v, pc in exposures["Devise"]:
        if k == "USD" and pc > 50:
            alerts.append(("info", f"{pc:.0f} % du portefeuille est coté en dollars : exposé au change EUR/USD."))
    for a, b, c in risk.get("pairs", [])[:3]:
        alerts.append(("info", f"{R[a]['name']} et {R[b]['name']} sont très corrélés ({_n(c, 2)}) : diversification limitée entre eux."))
    for l in lines:
        if "erreur" in l:
            alerts.append(("critique", f"{l['identifiant']} : {l['erreur']} (ajouter le ticker Yahoo dans portefeuille.csv)."))
    order = {"critique": 0, "attention": 1, "info": 2}
    alerts.sort(key=lambda a: order[a[0]])

    summary = {"source": source, "date": f"{res['asof']:%Y-%m-%d}", "total": total, "titres": tot_titres, "liquidites": tot_cash,
               "pv_eur": float(np.nansum([l["pv_eur"] for l in ok])),
               "investi": float(np.nansum([l["quantite"] * l["pru"] for l in ok if np.isfinite(l["pru"])])),
               "n_lignes": len(ok), **{k: v for k, v in risk.items() if k not in ("contrib", "pairs")}}
    summary["pv_pct"] = summary["pv_eur"] / summary["investi"] * 100 if summary["investi"] else np.nan
    return {"lines": ok, "errors": [l for l in lines if "erreur" in l], "summary": summary, "exposures": exposures,
            "alerts": alerts, "pairs": risk.get("pairs", [])}
