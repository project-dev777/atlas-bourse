#!/usr/bin/env python3
"""ATLAS dans le cloud (GitHub Actions) : analyse complète chaque soir, vérification des supports toutes les 30 min en séance,
notifications ntfy sur iPhone, site public statique (classement + supports, sans données personnelles).

  python cloud_run.py full    # analyse complète + site + notifications
  python cloud_run.py check   # vérification rapide des cours contre les niveaux de la dernière analyse

Variables d'environnement (secrets GitHub) :
  NTFY_TOPIC     canal ntfy secret ; HOLDINGS_JSON  tes lignes (titre, quantité, prix de revient), envoyées depuis ton Mac
  ALARMS_CSV     tes alertes de prix Trade Republic ; SITE_URL  adresse du site (lien des notifications)
Aucune donnée personnelle n'est écrite dans le site : lignes et alertes ne servent qu'aux notifications.
"""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from atlas import supports as S

SITE = os.path.join(HERE, "site")
STATE = os.path.join(SITE, "data", "state.json")
ADJ = {"renforce": 0.5, "confirme": 0.0, "nuance": -0.3, "affaiblit": -1.0}
REPEAT_DAYS = 7                                    # une même alerte n'est renvoyée qu'après 7 jours
TOPIC = os.environ.get("NTFY_TOPIC", "").strip()
SITE_URL = os.environ.get("SITE_URL", "").strip()


# ------------------------------------------------------------------ entrées privées (secrets)
def holdings():
    try:
        return {h["ticker"]: h for h in json.loads(os.environ.get("HOLDINGS_JSON") or "[]") if h.get("ticker")}
    except Exception:
        return {}


def alarms():
    raw = os.environ.get("ALARMS_CSV", "")
    if raw.strip():
        os.makedirs(os.path.dirname(S.ALARMS), exist_ok=True)
        open(S.ALARMS, "w").write(raw)
    return S.load_alarms()[0]


# ------------------------------------------------------------------ notifications
def notify(title, message, priority=3, tags=None):
    if not TOPIC:
        print(f"[notification non envoyée : NTFY_TOPIC absent] {title} — {message}")
        return False
    body = {"topic": TOPIC, "title": title, "message": message, "priority": priority, "tags": tags or []}
    if SITE_URL:
        body["click"] = SITE_URL
    for k in range(3):
        try:
            r = requests.post("https://ntfy.sh/", json=body, timeout=20)
            if r.ok:
                return True
        except Exception:
            pass
        time.sleep(2 * (k + 1))
    return False


def send_once(state, key, title, message, priority=3, tags=None):
    import hashlib
    sent = state.setdefault("envoyes", {})
    key = hashlib.sha256((TOPIC + key).encode()).hexdigest()[:16]     # clé illisible : l'état est public (site)
    today = pd.Timestamp.now(tz="Europe/Paris").normalize().tz_localize(None)
    if key in sent and (today - pd.Timestamp(sent[key])).days < REPEAT_DAYS:
        return
    if notify(title, message, priority, tags):
        sent[key] = f"{today:%Y-%m-%d}"
        print("notification :", title)


# ------------------------------------------------------------------ règles d'alerte (ta stratégie)
def eur(x):
    return f"{x:,.2f} €".replace(",", " ").replace(".", ",")


def pc(x, d=1):
    return f"{x:+.{d}f} %".replace(".", ",")


def evaluate(state, prices, hold, alm):
    """Compare les cours du moment aux niveaux de la dernière analyse et envoie les alertes nouvelles."""
    for tk, s in state["titres"].items():
        p = prices.get(tk)
        if p is None or not np.isfinite(p):
            continue
        name, sup, hi20 = s["action"], s.get("support"), s.get("hi20")
        # 1. achat : le cours redescend sur un support (règle testée sur l'historique)
        if sup and hi20 and -S.NEAR <= p / sup - 1 <= S.NEAR and hi20 >= sup * (1 + S.APPROACH):
            good = s.get("hist_ok") and (s.get("score") is None or s["score"] >= 5.5) and s.get("ia") != "affaiblit"
            hist = (f"Historique sur ce titre : {pc(s['hist_rdt_pct'])} en 6 mois en moyenne après un achat au support "
                    f"({s['hist_gagnants_pct']:.0f} % de gagnants, {s['hist_casse_pct']:.0f} % de supports cassés).") if s.get("hist_rdt_pct") is not None else ""
            res = f" Prochaine résistance : {eur(s['resistance'])} ({pc((s['resistance'] / p - 1) * 100)})." if s.get("resistance") else ""
            extra = f" Score ATLAS {s['score']:.1f}".replace(".", ",") + f", lecture IA « {s['ia']} »." if s.get("score") is not None else ""
            send_once(state, f"achat|{tk}|{round(sup, 2)}",
                      f"{'🔥 Très intéressante' if good else '🎯 Au support'} : {name}",
                      f"{name} à {eur(p)} touche son support de {eur(sup)} (touché {s['support_touches']} fois). {hist}{res}{extra}",
                      priority=5 if good else 2, tags=["chart_with_downwards_trend"])
        # 2. tes alertes de prix Trade Republic
        for a in alm.get(tk, []):
            below = a < s["cours_analyse"]                      # alerte posée sous le cours : on attend une baisse
            if (below and p <= a * 1.003) or (not below and p >= a * 0.997):
                send_once(state, f"alerte|{tk}|{a:g}", f"🔔 Ton alerte {name} : {eur(a)}",
                          f"{name} est à {eur(p)} : ton alerte de prix à {eur(a)} est atteinte"
                          + (f" (support détecté à {eur(sup)})." if sup else "."), priority=4, tags=["bell"])
        # 3. tes lignes : 6 mois de détention atteints (meilleure sortie testée : revente après ~120 séances, labo du 5/12/2026)
        h = hold.get(tk)
        if h and h.get("pru"):
            gain = p / h["pru"] - 1
            da = h.get("date_achat")
            age = (pd.Timestamp.now() - pd.Timestamp(da)).days if da else None
            if age is not None and 182 <= age <= 200:
                send_once(state, f"duree|{tk}|{da}", f"⏳ 6 mois de détention : {name}",
                          f"Ton achat de {name} du {pd.Timestamp(da):%d/%m/%Y} a 6 mois : {pc(gain * 100)} sur ton prix de revient "
                          f"({eur(h['pru'])}, {h['quantite']:g} titres, {h.get('compte', '')}). Sur l'historique, revendre après 6 mois a été "
                          "la meilleure sortie testée pour un achat au support (mieux que viser la résistance ou un objectif de gain).",
                          priority=4, tags=["hourglass"])
        if sup and p < sup * 0.92:
                send_once(state, f"casse|{tk}|{round(sup, 2)}", f"⚠️ Support cassé : {name}",
                          f"{name} à {eur(p)} est passé 8 % sous son support de {eur(sup)} ({pc(gain * 100)} sur ton prix de revient). "
                          "Pour info : sur l'historique, garder après une cassure a en moyenne mieux marché que vendre.", priority=3, tags=["warning"])


# ------------------------------------------------------------------ cours du moment
def live_prices(state):
    tks = list(state["titres"])
    d = yf.download(tks, period="5d", interval="1d", progress=False, auto_adjust=False, group_by="ticker")
    fx = {}
    for cur in {s["devise"] for s in state["titres"].values()} - {"EUR", None}:
        try:
            q = yf.download(f"EUR{cur}=X", period="5d", progress=False)["Close"].squeeze().dropna()
            fx[cur] = float(q.iloc[-1])
        except Exception:
            fx[cur] = state.get("fx", {}).get(cur, np.nan)
    out = {}
    for tk in tks:
        try:
            c = (d[tk] if isinstance(d.columns, pd.MultiIndex) else d)["Close"].dropna()
            cur = state["titres"][tk]["devise"]
            v = float(c.iloc[-1])
            if cur == "GBp":
                v, cur = v / 100, "GBP"
            out[tk] = v if cur in ("EUR", None) else v / fx.get(cur, np.nan)
        except Exception:
            pass
    return out


# ------------------------------------------------------------------ analyse complète
def full():
    from atlas import engine, dashboard_export, avis_ia, data
    t0 = time.time()
    res = engine.run(None, log=lambda *a: None)
    out = os.path.join(HERE, "rapports"); os.makedirs(out, exist_ok=True)
    res["sources"] = {}
    dashboard_export.export(res, out)
    cl = json.load(open(os.path.join(out, "dash", "classement.json")))
    ctx = json.load(open(os.path.join(out, "dash", "contexte_ia.json")))[0] if os.path.exists(os.path.join(out, "dash", "contexte_ia.json")) else {}
    scores = {r["ticker"]: r["score"] for r in cl}
    ia = {k: v.get("lecture") for k, v in avis_ia.load()[0].items()}
    w = S.watchlist(); tks = list(w.values())
    fund = data.fundamentals(tks)
    px = data.prices(tks, fund)
    alm = alarms()
    state_rows, per, agg, _ = S.run(px, scores, ia)
    prev = json.load(open(STATE)) if os.path.exists(STATE) else {}
    titres = {}
    for s in state_rows:
        df = px[s["ticker"]]
        titres[s["ticker"]] = {"action": s["action"], "devise": df["Currency"].iloc[-1], "cours_analyse": s["cours"],
                               "support": s["support"], "support_touches": s["support_touches"], "resistance": s["resistance"],
                               "hi20": None,
                               "score": s["score_atlas"], "ia": s["lecture_ia"],
                               "hist_ok": bool((s["hist_avantage_pct"] or 0) > 0 and s["hist_signaux"] >= 20),
                               "hist_rdt_pct": s["hist_rdt_pct"], "hist_gagnants_pct": s["hist_gagnants_pct"], "hist_casse_pct": s["hist_casse_pct"]}
    # hi20 doit être à la même échelle que les niveaux (cours non ajustés, en €) : on le recalcule depuis supports.current
    fac = S.raw_factor(tks)
    for tk in titres:
        try:
            _, hi20, _, _ = S.current(px[tk], fac.get(tk))
            titres[tk]["hi20"] = hi20
        except Exception:
            pass
    state = {"date": pd.Timestamp.now(tz="Europe/Paris").strftime("%Y-%m-%d %H:%M"), "asof": f"{res['asof']:%Y-%m-%d}",
             "titres": titres, "envoyes": prev.get("envoyes", {}), "indices": indices_signal()}
    notify_indices(state, prev.get("indices"))
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    build_site(cl, state_rows, agg, ctx, state)
    evaluate(state, {tk: t["cours_analyse"] for tk, t in titres.items()}, holdings(), alm)
    json.dump(state, open(STATE, "w"), ensure_ascii=False)
    tres = [s["action"] for s in state_rows if s["tres_interessante"]]
    print(f"Analyse complète en {time.time() - t0:.0f} s · {len(cl)} titres classés · très intéressantes : {', '.join(tres) or 'aucune'}")


def indices_signal():
    """Stratégie validée : tendance MM200 ×2 + bouclier de volatilité sur S&P 500, Nasdaq-100 et DAX (signal à la clôture)."""
    from atlas import levier
    try:
        d = yf.download(list(levier.MARKETS.values()), period="3y", progress=False, auto_adjust=True)["Close"]
        d.index = d.index.tz_localize(None) if d.index.tz is not None else d.index
        # séance en cours ignorée tant qu'elle n'est pas clôturée (le signal se lit à la clôture)
        now = pd.Timestamp.now(tz="UTC")
        close_utc = {"^SP500TR": (21, 15), "^NDX": (21, 15), "^GDAXI": (16, 40)}
        for tk, (hh, mm) in close_utc.items():
            if tk in d and len(d[tk].dropna()) and d[tk].dropna().index[-1].date() == now.date() and (now.hour, now.minute) < (hh, mm):
                d.loc[d[tk].dropna().index[-1], tk] = np.nan
        return levier.current_state(d)
    except Exception as e:
        print(f"signal indices indisponible ({e})")
        return []


def notify_indices(state, prev):
    cur = {x["marche"]: x for x in state.get("indices", [])}
    if not cur:
        return
    if not prev:                                          # première fois : un état des lieux
        send_once(state, "indices|init", "📈 Stratégie sur indices : position actuelle",
                  " · ".join(f"{m} : {x['etat']} depuis le {pd.Timestamp(x['depuis']):%d/%m/%Y}" for m, x in cur.items())
                  + ". Tu seras prévenu à chaque changement.", priority=3, tags=["chart_with_upwards_trend"])
        return
    old = {x["marche"]: x for x in prev}
    for m, x in cur.items():
        o = old.get(m)
        if o and o["exposition"] != x["exposition"]:
            up = x["exposition"] > o["exposition"]
            send_once(state, f"indices|{m}|{x['date']}|{x['exposition']}", f"{'📈' if up else '📉'} Stratégie {m} : {x['etat']}",
                      f"Signal à la clôture du {pd.Timestamp(x['date']):%d/%m/%Y} : {o['etat']} → {x['etat']} "
                      f"(indice {pc(x['ecart_mm200_pct'])} par rapport à sa moyenne 200 jours). "
                      "Selon la règle testée, le changement se fait à la séance suivante (ETF ×2 quand investi ×2, ETF ×1 quand ×1, liquidités sinon). "
                      "Rappel : pertes maximales historiques de −48 % à −81 % selon l'indice.", priority=5, tags=["chart_with_upwards_trend" if up else "chart_with_downwards_trend"])


def check():
    if not os.path.exists(STATE):
        return full()
    state = json.load(open(STATE))
    prices = live_prices(state)
    evaluate(state, prices, holdings(), alarms())
    state["derniere_verification"] = pd.Timestamp.now(tz="Europe/Paris").strftime("%Y-%m-%d %H:%M")
    json.dump(state, open(STATE, "w"), ensure_ascii=False)
    print(f"Vérification : {len(prices)}/{len(state['titres'])} cours lus")


# ------------------------------------------------------------------ site public (statique)
def build_site(cl, sup, agg, ctx, state):
    for r in cl:
        r["score_combine"] = round((r.get("score") or 0) + ADJ.get(r.get("ia_lecture"), 0), 2)
    cl = sorted(cl, key=lambda r: -r["score_combine"])
    pub_cl = [{k: r.get(k) for k in ("action", "ticker", "prix", "score", "score_combine", "ia_lecture", "ia_texte", "ecart_jv_pct",
                                      "juste_valeur", "pea_eligible", "secteur")} for r in cl]
    pub_sup = [{k: s.get(k) for k in ("action", "ticker", "cours", "statut", "tres_interessante", "support", "support_touches",
                                      "distance_support_pct", "resistance", "potentiel_resistance_pct", "hist_signaux", "hist_rdt_pct",
                                      "hist_avantage_pct", "hist_gagnants_pct", "hist_casse_pct", "score_atlas", "lecture_ia")} for s in sup]
    # « pourquoi » sans mention de tes alertes personnelles
    for s, o in zip(sup, pub_sup):
        o["pourquoi"] = s["pourquoi"] if "alerte" not in s["pourquoi"] else ("redescendu sur un support" if s["statut"] == "au support" else "")
    m3 = agg.get(S.MAIN_H, {})
    payload = {"date": state["date"], "asof": state["asof"], "classement": pub_cl, "supports": pub_sup,
               "test": {"n": m3.get("n"), "moyen": m3.get("moyen"), "base": m3.get("base"), "avantage": m3.get("avantage"),
                        "gagnants": m3.get("gagnants"), "casse": m3.get("casse")},
               "contexte": {"titre": ctx.get("titre"), "texte": ctx.get("texte")}, "indices": state.get("indices", [])}
    tpl = open(os.path.join(HERE, "site_template.html"), encoding="utf-8").read()
    os.makedirs(SITE, exist_ok=True)
    open(os.path.join(SITE, "index.html"), "w", encoding="utf-8").write(
        tpl.replace("/*__DATA__*/null", json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")))
    open(os.path.join(SITE, ".nojekyll"), "w").write("")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "test":
        print("ntfy :", notify("✅ ATLAS est connecté", "Les alertes d'achat et de vente arriveront ici.", 3, ["white_check_mark"]))
    else:
        (full if mode == "full" else check)()
