"""Supports : la stratégie de l'utilisateur (acheter quand le cours redescend sur un support, revendre des jours à des mois plus tard).

1. Détection des supports, sans regarder le futur : creux et sommets locaux (fenêtre de ±10 séances, confirmés 10 séances après),
   regroupés à ±3 % sur les 3 dernières années ; un niveau touché au moins 2 fois est un support (3 fois ou plus : support fort).
2. Test historique de la règle, paramètres fixés à l'avance (aucune optimisation) : le cours, qui était au moins 5 % au-dessus
   dans les 20 séances précédentes et encore au-dessus la veille, touche le support ; achat au niveau du support (comme une
   alerte de prix), frais 0,15 % par sens ; sortie après 5, 20, 60, 120 ou 250 séances. Comparaison avec un achat un jour
   quelconque sur le même titre (rendement moyen sans condition) : l'« avantage » est la différence.
3. État actuel : supports en cours (cours non ajustés des dividendes, comme sur Trade Republic), alertes de prix de
   l'utilisateur lues chez Trade Republic, distance au support, prochaine résistance.
4. Achats passés de l'utilisateur : étaient-ils sur un support ? Résultat 20 et 60 séances plus tard.
"""
import csv, json, os, subprocess
import numpy as np
import pandas as pd
import yfinance as yf

from .config import UNIVERSE, ISINS, COST_PER_SIDE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALARMS = os.path.join(ROOT, "data", "tr_alarmes.csv")
PYTR = os.path.expanduser("~/Library/Python/3.14/bin/pytr")

W, TOL, LOOKBACK = 10, 0.03, 756            # fenêtre des creux, regroupement ±3 %, 3 ans
APPROACH, COOLDOWN = 0.05, 20               # le cours vient d'au moins 5 % au-dessus ; un signal par niveau et par 20 séances
HORIZONS = {"1 semaine": 5, "1 mois": 20, "3 mois": 60, "6 mois": 120, "1 an": 250}
MAIN_H = "3 mois"                            # horizon principal, choisi avant le test
NEAR, WATCH = 0.03, 0.06                     # « au support » ≤ 3 %, « à surveiller » ≤ 6 %

# titres hors univers : alertes de prix et titres déjà achetés par l'utilisateur
EXTRA = {"PayPal": "PYPL", "Allianz": "ALV.DE", "Cloudflare": "NET", "Amazon": "AMZN", "STMicroelectronics": "STMPA.PA",
         "MSCI World (Xtrackers)": "XDWD.DE", "VusionGroup": "VU.PA", "BNP Paribas": "BNP.PA", "L'Oréal": "OR.PA",
         "Nexans": "NEX.PA", "SPIE": "SPIE.PA", "BYD": "1211.HK"}
EXTRA_ISIN = {"DE0008404005": "ALV.DE", "US18915M1071": "NET", "NL0000226223": "STMPA.PA", "IE00BJ0KDQ92": "XDWD.DE",
              "US02079K1079": "GOOGL"}   # Alphabet C : même société que GOOGL (écart de cours < 1 %)


def watchlist():
    w = dict(UNIVERSE)
    w.update({k: v for k, v in EXTRA.items() if v not in w.values()})
    return w


def isin_to_ticker():
    m = {}
    try:
        m.update({k: v for k, v in json.load(open(os.path.join(ROOT, "data", "isin_map.json"))).items() if v})
    except Exception:
        pass
    m.update({v: k for k, v in ISINS.items()})
    m.update(EXTRA_ISIN)
    return m


# ------------------------------------------------------------------ alertes de prix Trade Republic (lecture seule)
def fetch_alarms(timeout=90):
    """Lit les alertes de prix chez Trade Republic (pytr get_price_alarms) ; garde le dernier fichier si la lecture échoue."""
    tmp = ALARMS + ".tmp"
    try:
        r = subprocess.run([PYTR, "get_price_alarms", "--v2", "--store_credentials", "--outputfile", tmp],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
        if r.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp) > 10:
            os.replace(tmp, ALARMS)
            return True, "alertes de prix lues chez Trade Republic"
    except Exception as e:
        return False, f"alertes non lues ({type(e).__name__}) : dernier relevé conservé"
    return False, "alertes non lues : dernier relevé conservé"


def load_alarms():
    """{ticker: [niveaux en €]}, plus la liste des ISIN sans correspondance."""
    if not os.path.exists(ALARMS):
        return {}, []
    m, out, unknown = isin_to_ticker(), {}, []
    with open(ALARMS) as f:
        for row in csv.DictReader(f, delimiter=";"):
            lv = [float(v) for k, v in row.items() if k.startswith("alarm") and v not in (None, "")]
            tk = m.get(row["ISIN"])
            if tk:
                out.setdefault(tk, []).extend(lv)
            else:
                unknown.append(row["ISIN"])
    return {k: sorted(set(v), reverse=True) for k, v in out.items()}, unknown


# ------------------------------------------------------------------ détection des niveaux
def _pivot_table(df):
    lo, hi = df["Low"].values, df["High"].values
    s_lo, s_hi = pd.Series(lo), pd.Series(hi)
    is_lo = (s_lo == s_lo.rolling(2 * W + 1, center=True).min()).values
    is_hi = (s_hi == s_hi.rolling(2 * W + 1, center=True).max()).values
    j = np.r_[np.where(is_lo)[0], np.where(is_hi)[0]]
    v = np.r_[lo[is_lo], hi[is_hi]]
    o = np.argsort(j)
    return j[o], v[o]


def _cluster(vals, pos):
    """Regroupe des prix à ±TOL ; renvoie [(niveau, touches, dernière position)]."""
    if len(vals) == 0:
        return []
    o = np.argsort(vals)
    vals, pos = vals[o], pos[o]
    out, cur_v, cur_p = [], [vals[0]], [pos[0]]
    for v, p in zip(vals[1:], pos[1:]):
        if v / np.median(cur_v) - 1 < TOL:
            cur_v.append(v); cur_p.append(p)
        else:
            out.append((float(np.median(cur_v)), len(cur_v), int(max(cur_p)))); cur_v, cur_p = [v], [p]
    out.append((float(np.median(cur_v)), len(cur_v), int(max(cur_p))))
    return out


def levels_at(piv_j, piv_v, t):
    """Niveaux connus à la séance t : pivots confirmés (j + W < t) des 3 dernières années, touchés au moins 2 fois."""
    m = (piv_j < t - W) & (piv_j >= t - LOOKBACK)
    return [l for l in _cluster(piv_v[m], piv_j[m]) if l[1] >= 2]


# ------------------------------------------------------------------ test historique de la règle
def event_study(df):
    """Liste des achats au support (sans regarder le futur) et rendements après 5 à 250 séances, frais compris."""
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    n = len(df)
    if n < LOOKBACK + 300:
        return pd.DataFrame(), {}
    o, h, l, c = (df[k].values for k in ("Open", "High", "Low", "Close"))
    piv_j, piv_v = _pivot_table(df)
    events, last_ev, lv = [], [], []
    for t in range(LOOKBACK, n):
        if (t - LOOKBACK) % 5 == 0:
            lv = levels_at(piv_j, piv_v, t)
        prev, hi20 = c[t - 1], c[max(0, t - 20):t].max()
        cand = [x for x in lv if prev > x[0] * 1.01 and hi20 >= x[0] * (1 + APPROACH) and l[t] <= x[0] * 1.005]
        if not cand:
            continue
        L, touches, _ = max(cand, key=lambda x: x[0])                    # le premier support touché en descendant
        if any(t - te < COOLDOWN and abs(Le / L - 1) < TOL for te, Le in last_ev):
            continue
        last_ev.append((t, L))
        entry = min(o[t], L * 1.005) * (1 + COST_PER_SIDE)
        ev = {"date": df.index[t], "support": L, "touches": touches, "entree": entry}
        for name, H in HORIZONS.items():
            if t + H < n:
                ev[name] = c[t + H] * (1 - COST_PER_SIDE) / entry - 1
                path = c[t + 1:t + H + 1]
                brk = np.where(path < L * 0.92)[0]
                ev[name + " stop"] = (path[brk[0]] if len(brk) else c[t + H]) * (1 - COST_PER_SIDE) / entry - 1
                ev[name + " casse"] = bool(len(brk))
        events.append(ev)
    base = {name: float(np.nanmean(c[H:] / c[:-H] - 1)) for name, H in HORIZONS.items()}
    return pd.DataFrame(events), base


def stats(ev, base):
    out = {"n": int(len(ev))}
    for name in HORIZONS:
        x = ev[name].dropna() if name in ev else pd.Series(dtype=float)
        if len(x) == 0:
            continue
        out[name] = {"n": int(len(x)), "moyen": float(x.mean()), "base": base[name], "avantage": float(x.mean() - base[name]),
                     "gagnants": float((x > 0).mean()), "casse": float(ev.loc[x.index, name + " casse"].mean()),
                     "avec_stop": float(ev.loc[x.index, name + " stop"].mean())}
    return out


# ------------------------------------------------------------------ cours non ajustés (niveaux comme sur Trade Republic)
def raw_factor(tickers):
    """Facteur cours brut / cours ajusté (dividendes) par séance, pour afficher les niveaux réels."""
    try:
        d = yf.download(tickers, period="4y", progress=False, auto_adjust=False, group_by="ticker")
    except Exception:
        return {}
    out = {}
    for tk in tickers:
        try:
            x = d[tk] if isinstance(d.columns, pd.MultiIndex) else d
            f = (x["Close"] / x["Adj Close"]).dropna()
            f.index = f.index.tz_localize(None) if f.index.tz is not None else f.index
            out[tk] = f
        except Exception:
            pass
    return out


def current(df, factor=None):
    """Supports et résistances en cours, en cours non ajustés."""
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).iloc[-(LOOKBACK + 2 * W + 5):].copy()
    if factor is not None and len(factor):
        f = factor.reindex(df.index).ffill().bfill().fillna(1.0)
        for k in ("Open", "High", "Low", "Close"):
            df[k] = df[k] * f
    piv_j, piv_v = _pivot_table(df)
    t = len(df)
    m = (piv_j < t - W)                                                 # creux et sommets confirmés
    lv = [x for x in _cluster(piv_v[m], piv_j[m]) if x[1] >= 2]
    px = float(df["Close"].iloc[-1])
    hi20 = float(df["Close"].iloc[-21:-1].max())
    sup = sorted([x for x in lv if x[0] < px * (1 + NEAR)], key=lambda x: -x[0])     # support testé : jusqu'à 3 % au-dessus du cours
    res = sorted([x for x in lv if x[0] >= px * (1 + NEAR)], key=lambda x: x[0])
    date = lambda j: f"{df.index[j]:%Y-%m-%d}"
    return px, hi20, [(L, k, date(j)) for L, k, j in sup], [(L, k, date(j)) for L, k, j in res]


# ------------------------------------------------------------------ achats passés de l'utilisateur
def past_buys(trades, px):
    """Pour chaque achat : distance au support le plus proche connu ce jour-là, et rendement après 20 et 60 séances."""
    m = {v: k for k, v in isin_to_ticker().items()}
    tk_of = isin_to_ticker()
    rows = []
    cache = {}
    for _, r in trades[(trades["sens"] == "achat") & trades["type"].isin(["ordre", "plan"])].iterrows():
        tk = tk_of.get(r["isin"])
        df = px.get(tk)
        if df is None or not np.isfinite(r.get("prix", np.nan)):
            continue
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        if tk not in cache:
            cache[tk] = _pivot_table(df)
        piv_j, piv_v = cache[tk]
        t = int(df.index.searchsorted(r["date"].normalize()))
        if t < 300 or t >= len(df):
            continue
        lv = levels_at(piv_j, piv_v, t)
        c = df["Close"].values
        p0 = c[t - 1]                                                   # cours de la veille (ajusté, même échelle que les niveaux)
        below = [x for x in lv if x[0] <= p0 * 1.01]
        d = (p0 / max(below, key=lambda x: x[0])[0] - 1) if below else np.nan
        cat = "sur un support (≤ 3 %)" if d <= NEAR else "proche (3 à 8 %)" if d <= 0.08 else "loin d'un support (> 8 %)" if np.isfinite(d) else "aucun support en dessous"
        row = {"date": f"{r['date']:%Y-%m-%d}", "compte": r["compte"], "action": r["nom"], "ticker": tk, "distance_pct": round(d * 100, 1) if np.isfinite(d) else None,
               "categorie": cat}
        for name, H in (("1 mois", 20), ("3 mois", 60)):
            row[name] = round((c[t + H] / c[t] - 1) * 100, 1) if t + H < len(c) else None
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ synthèse
def run(px, scores=None, ia=None, log=print):
    """px : {ticker: OHLC en €}. scores : {ticker: score ATLAS}. ia : {ticker: lecture}. Renvoie (état, statistiques par titre, agrégat)."""
    alarms, unknown = load_alarms()
    names = {v: k for k, v in watchlist().items()}
    fac = raw_factor(list(px))
    per, allev = {}, []
    for tk, df in px.items():
        ev, base = event_study(df)
        per[tk] = stats(ev, base) if len(ev) else {"n": 0}
        if len(ev):
            e = ev.copy(); e["ticker"] = tk
            for nm, v in base.items():
                e[nm + " base"] = v
            allev.append(e)
    E = pd.concat(allev, ignore_index=True) if allev else pd.DataFrame()
    agg = {}
    for nm, H in HORIZONS.items():
        if nm not in E:
            continue
        x = E[[nm, nm + " base", "date", "ticker"]].dropna()
        ex = x[nm] - x[nm + " base"]
        # observations qui se chevauchent : nombre effectif ≈ événements espacés d'au moins H séances par titre
        n_eff = sum(max(1, int(np.ceil(len(g) * min(1.0, 20 / H)))) for _, g in x.groupby("ticker")) if H > 20 else len(x)
        agg[nm] = {"n": int(len(x)), "moyen": float(x[nm].mean()), "base": float(x[nm + " base"].mean()), "avantage": float(ex.mean()),
                   "gagnants": float((x[nm] > 0).mean()), "t": float(ex.mean() / (ex.std(ddof=1) / np.sqrt(max(n_eff, 2)))),
                   "avec_stop": float(E.loc[x.index, nm + " stop"].mean()), "casse": float(E.loc[x.index, nm + " casse"].mean())}
        # stabilité dans le temps
        for lab, msk in (("avant 2018", x["date"] < "2018-01-01"), ("depuis 2018", x["date"] >= "2018-01-01")):
            if msk.sum() >= 20:
                agg[nm][lab] = float(ex[msk].mean())
    state = []
    for tk, df in px.items():
        try:
            price, hi20, sup, res = current(df, fac.get(tk))
        except Exception:
            continue
        al = alarms.get(tk, [])
        s1 = sup[0] if sup else None
        d_sup = (price / s1[0] - 1) if s1 else np.nan
        pull = bool(s1 and hi20 >= s1[0] * (1 + APPROACH))             # le cours redescend sur le support (règle testée)
        a1 = min(al, key=lambda a: abs(price / a - 1)) if al else None
        d_al = (price / a1 - 1) if a1 else np.nan
        al_hit = np.isfinite(d_al) and -0.05 <= d_al <= NEAR
        st = per.get(tk, {}).get(MAIN_H, {})
        edge = st.get("avantage")
        sc = (scores or {}).get(tk)
        lec = (ia or {}).get(tk)
        dists = [x for x in (d_sup, d_al) if np.isfinite(x) and x > 0]
        if (np.isfinite(d_sup) and -NEAR <= d_sup <= NEAR and pull) or al_hit:
            statut = "au support"
        elif (dists and min(dists) <= WATCH) or (np.isfinite(d_sup) and abs(d_sup) <= NEAR):
            statut = "proche"
        else:
            statut = "loin"
        hist_ok = edge is not None and st.get("n", 0) >= 20 and edge > 0
        tres = statut == "au support" and hist_ok and (sc is None or sc >= 5.5) and lec != "affaiblit"
        r1 = res[0] if res else None
        if statut == "au support":
            pourquoi = (f"ton alerte à {a1:g} € est atteinte" if al_hit else f"redescendu sur un support touché {s1[1]} fois")
        elif statut == "proche" and np.isfinite(d_sup) and abs(d_sup) <= NEAR and not pull:
            pourquoi = "sur un support, sans repli récent de 5 %"
        elif statut == "proche":
            pourquoi = f"à {min(dists) * 100:.1f} % " + ("de ton alerte" if np.isfinite(d_al) and d_al > 0 and d_al == min(dists) else "d'un support")
        elif np.isfinite(d_al) and d_al < -0.05:
            pourquoi = f"sous ton alerte à {a1:g} € ({d_al * 100:.0f} %)"
        else:
            pourquoi = "aucun support sur 3 ans en dessous (plus bas)" if not s1 else "loin de tout support"
        state.append({
            "action": names.get(tk, tk), "ticker": tk, "cours": round(price, 2),
            "support": round(s1[0], 2) if s1 else None, "support_touches": s1[1] if s1 else None, "support_dernier": s1[2] if s1 else None,
            "distance_support_pct": round(d_sup * 100, 1) if np.isfinite(d_sup) else None, "repli_20j": pull,
            "mes_alertes": " / ".join(f"{a:g}" for a in al) if al else "",
            "distance_alerte_pct": round(d_al * 100, 1) if np.isfinite(d_al) else None,
            "resistance": round(r1[0], 2) if r1 else None, "potentiel_resistance_pct": round((r1[0] / price - 1) * 100, 1) if r1 else None,
            "statut": statut, "tres_interessante": bool(tres), "pourquoi": pourquoi,
            "hist_signaux": st.get("n", 0), "hist_rdt_3m_pct": round(st["moyen"] * 100, 1) if st.get("moyen") is not None else None,
            "hist_avantage_3m_pct": round(edge * 100, 1) if edge is not None else None,
            "hist_gagnants_3m_pct": round(st["gagnants"] * 100, 0) if st.get("gagnants") is not None else None,
            "hist_casse_pct": round(st["casse"] * 100, 0) if st.get("casse") is not None else None,
            "score_atlas": sc, "lecture_ia": lec or "",
        })
    order = {"au support": 0, "proche": 1, "loin": 2}
    state.sort(key=lambda s: (not s["tres_interessante"], order[s["statut"]],
                              min([abs(x) for x in (s["distance_support_pct"], s["distance_alerte_pct"]) if x is not None], default=99)))
    return state, per, agg, unknown
