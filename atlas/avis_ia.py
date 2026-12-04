"""Lecture qualitative par l'IA (Claude) : chargement, journal daté et mesure de justesse dans le temps.

La lecture (atlas/avis_ia.json) est rédigée par Claude à partir de l'actualité publique, à la demande. Elle ne peut pas être
testée sur le passé (ce serait regarder l'avenir) : on la teste donc EN AVANT. Chaque lecture est enregistrée avec la date
et le cours dans data/journal_avis_ia.csv ; après 1, 3, 6 et 12 mois, on compare la performance des titres selon la lecture
(« renforce », « confirme », « nuance », « affaiblit ») à celle d'un ETF MSCI World sur la même période.
"""
import csv, json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AVIS = os.path.join(ROOT, "atlas", "avis_ia.json")
JOURNAL = os.path.join(ROOT, "data", "journal_avis_ia.csv")
FIELDS = ["date", "ticker", "lecture", "confiance", "prix_eur", "signal_modele", "score_modele"]
LABELS = {"renforce": "renforce le modèle", "confirme": "confirme le modèle", "nuance": "nuance le modèle", "affaiblit": "affaiblit le modèle"}


def load():
    try:
        d = json.load(open(AVIS))
    except Exception:
        return {}, None, None
    return {k: v for k, v in d.items() if not k.startswith("_")}, d.get("_date"), d.get("_contexte")


def age_days():
    _, date, _ = load()
    return (pd.Timestamp.now().normalize() - pd.Timestamp(date)).days if date else None


def journal_append(res):
    """Ajoute au journal les lectures du jour qui n'y figurent pas encore (une ligne par date et par titre)."""
    avis, date, _ = load()
    if not avis or not date:
        return 0
    os.makedirs(os.path.dirname(JOURNAL), exist_ok=True)
    seen = set()
    if os.path.exists(JOURNAL):
        with open(JOURNAL) as f:
            seen = {(r["date"], r["ticker"]) for r in csv.DictReader(f)}
    new = []
    for tk, a in avis.items():
        r = res["R"].get(tk)
        if r is None or (date, tk) in seen:
            continue
        new.append({"date": date, "ticker": tk, "lecture": a.get("lecture"), "confiance": a.get("confiance"),
                    "prix_eur": round(r["tech"]["price"], 4), "signal_modele": r["signals"]["1 an"][0],
                    "score_modele": round(r["scores"]["SCORE GLOBAL ATLAS"], 2)})
    if new:
        exists = os.path.exists(JOURNAL)
        with open(JOURNAL, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if not exists:
                w.writeheader()
            w.writerows(new)
    return len(new)


def evaluate(px, bench):
    """Performance moyenne des titres par catégorie de lecture, en excès de l'ETF monde, à 1, 3, 6 et 12 mois."""
    if not os.path.exists(JOURNAL):
        return pd.DataFrame()
    j = pd.read_csv(JOURNAL)
    rows = []
    for _, e in j.iterrows():
        s = px.get(e["ticker"])
        if s is None:
            continue
        d0 = pd.Timestamp(e["date"])
        for lab, days in (("1 mois", 30), ("3 mois", 91), ("6 mois", 182), ("12 mois", 365)):
            d1 = d0 + pd.Timedelta(days=days)
            if d1 > s.index[-1]:
                continue
            p0 = float(s[s.index <= d0].iloc[-1]); p1 = float(s[s.index <= d1].iloc[-1])
            b0 = float(bench[bench.index <= d0].iloc[-1]); b1 = float(bench[bench.index <= d1].iloc[-1])
            rows.append({"horizon": lab, "lecture": e["lecture"], "exces": (p1 / p0 - 1) - (b1 / b0 - 1)})
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows)
    return d.groupby(["horizon", "lecture"]).agg(n=("exces", "size"), exces_moyen=("exces", "mean")).reset_index()
