"""Moteur de backtest : stratégies long/flat (compatibles PEA), walk-forward hors échantillon,
Deflated Sharpe Ratio, stress de coûts, rotation de portefeuille multi-actifs.

Règles anti-biais :
- signal calculé à la clôture t, exécuté sur le rendement t+1 (pas de look-ahead) ;
- paramètres choisis UNIQUEMENT sur la fenêtre passée (5 ans), évalués sur l'année suivante ;
- coûts de transaction déduits ; test de robustesse à coûts doublés ;
- correction du data-snooping par le Deflated Sharpe Ratio (nombre d'essais = toutes les combinaisons testées).
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis
from .config import COST_PER_SIDE, WF_TRAIN_YEARS, RISK_FREE, VALID
from .indicators import sma, rsi, bollinger, macd

# ---------------------------------------------------------------- signaux

def _state_machine(entry, exit_):
    e, x = entry.values, exit_.values
    pos = np.zeros(len(e)); inpos = False
    for t in range(len(e)):
        if not inpos and e[t]:
            inpos = True
        elif inpos and x[t]:
            inpos = False
        pos[t] = 1.0 if inpos else 0.0
    return pd.Series(pos, entry.index)


def s_trend_sma(df, n): return (df["Close"] > sma(df["Close"], n)).astype(float)
def s_dual_ma(df, f, s): return (sma(df["Close"], f) > sma(df["Close"], s)).astype(float)
def s_tsmom(df, L): return (df["Close"].pct_change(L) > 0).astype(float)


def s_donchian(df, n, m):
    c = df["Close"]
    return _state_machine(c > df["High"].rolling(n).max().shift(1), c < df["Low"].rolling(m).min().shift(1))


def s_rsi2(df, th):
    c = df["Close"]
    return _state_machine((c > sma(c, 200)) & (rsi(c, 2) < th), (c > sma(c, 5)) | (c < sma(c, 200) * 0.95))


def s_bollinger_mr(df, k):
    c = df["Close"]; lb, mb, _ = bollinger(c, 20, k)
    return _state_machine((c > sma(c, 200)) & (c < lb), c > mb)


def s_macd_trend(df, f):
    c = df["Close"]; m, sig, _ = macd(c, f, f * 2 + 2, 9)
    return ((m > sig) & (c > sma(c, 200))).astype(float)


def s_vol_target(df, target):
    c = df["Close"]
    vol = np.log(c).diff().rolling(20).std() * np.sqrt(252)
    return ((c > sma(c, 200)).astype(float) * (target / vol).clip(upper=1.0)).fillna(0)


def s_ensemble(df, _):
    c = df["Close"]
    parts = [c > sma(c, 200), sma(c, 50) > sma(c, 200), c.pct_change(63) > 0, c.pct_change(126) > 0, c.pct_change(252) > 0]
    return sum(p.astype(float) for p in parts) / len(parts)


def s_vol_managed(df, target):
    """Toujours investi, exposition = vol cible / vol réalisée (Moreira & Muir 2017), plafonnée à 100 %."""
    vol = np.log(df["Close"]).diff().rolling(20).std() * np.sqrt(252)
    return (target / vol).clip(upper=1.0).fillna(0)


def s_dual_regime(df, n):
    """Investi sauf si le titre ET son marché de référence sont sous leur moyenne mobile (moins de faux signaux)."""
    c, m = df["Close"], df["Mkt"] if "Mkt" in df else df["Close"]
    bad = (c < sma(c, n)) & (m < sma(m, 200)).fillna(False)
    return (~bad).astype(float)


def _steps(x, step=0.25):
    """Arrondit l'exposition par paliers pour limiter les frais."""
    return (np.round(x / step) * step).clip(0, 1)


def s_relvol(df, win, floor):
    """Volatilité relative (Moreira-Muir normalisé) : exposition = vol 1 an / vol récente, plafonnée à 100 %,
    plancher `floor`. Reste investi en temps normal, réduit seulement quand la volatilité explose."""
    lr = np.log(df["Close"]).diff()
    x = (lr.rolling(252).std() / lr.rolling(win).std()).clip(lower=floor, upper=1.0)
    return _steps(x.fillna(1.0))


def s_crash_shield(df, k, keep):
    """Bouclier krach : exposition réduite à `keep` seulement si la volatilité 20 j dépasse k fois la vol 1 an
    ET si le cours est sous sa MM200 (les deux à la fois)."""
    c = df["Close"]; lr = np.log(c).diff()
    crash = (lr.rolling(20).std() > k * lr.rolling(252).std()) & (c < sma(c, 200))
    return pd.Series(np.where(crash, keep, 1.0), index=c.index)


def s_buffer_trend(df, x):
    """Tendance à marge : sortie seulement si le cours casse la MM200 de plus de x %, retour au-dessus de la MM200."""
    c = df["Close"]; m = sma(c, 200)
    exit_ = (c < m * (1 - x)).fillna(False)
    entry = (c > m).fillna(True)
    e, xx = entry.values, exit_.values
    pos = np.ones(len(c)); inpos = True
    for t in range(len(c)):
        if inpos and xx[t]:
            inpos = False
        elif not inpos and e[t]:
            inpos = True
        pos[t] = 1.0 if inpos else 0.0
    return pd.Series(pos, c.index)


STRATEGIES = {
    "Tendance MM (Faber)":              (s_trend_sma, [(100,), (150,), (200,)]),
    "Croisement MM":                    (s_dual_ma, [(20, 100), (50, 150), (50, 200)]),
    "Momentum série temporelle":        (s_tsmom, [(63,), (126,), (252,)]),
    "Cassure Donchian (Turtle)":        (s_donchian, [(55, 20), (55, 50), (100, 50)]),
    "Retour moyenne RSI(2) (Connors)":  (s_rsi2, [(5,), (10,), (15,)]),
    "Retour moyenne Bollinger":         (s_bollinger_mr, [(1.5,), (2.0,), (2.5,)]),
    "MACD + filtre MM200":              (s_macd_trend, [(8,), (12,), (19,)]),
    "Tendance à volatilité cible":      (s_vol_target, [(0.15,), (0.25,), (0.35,)]),
    "Ensemble tendance (5 signaux)":    (s_ensemble, [(0,)]),
    "Volatilité gérée (Moreira-Muir)":  (s_vol_managed, [(0.20,), (0.30,), (0.40,)]),
    "Double régime titre + marché":     (s_dual_regime, [(100,), (150,), (200,)]),
    "Volatilité relative (paliers)":    (s_relvol, [(20, 0.0), (20, 0.5), (63, 0.5)]),
    "Bouclier krach":                   (s_crash_shield, [(1.5, 0.5), (2.0, 0.5), (1.5, 0.0)]),
    "Tendance à marge (MM200 −x %)":    (s_buffer_trend, [(0.05,), (0.10,), (0.15,)]),
}

# ---------------------------------------------------------------- métriques

def returns_from_pos(r, pos, cost=COST_PER_SIDE):
    p = pos.shift(1).fillna(0)
    return p * r - p.diff().abs().fillna(p.abs()) * cost


def metrics(ret, pos=None):
    ret = ret.dropna()
    if len(ret) < 20:
        return {}
    eq = (1 + ret).cumprod()
    yrs = len(ret) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1 if eq.iloc[-1] > 0 else -1
    vol = ret.std() * np.sqrt(252)
    ex = ret - RISK_FREE / 252
    sr = ex.mean() / ret.std() * np.sqrt(252) if ret.std() > 0 else 0
    dn = ret[ret < 0].std() * np.sqrt(252)
    mdd = float((eq / eq.cummax() - 1).min())
    out = {"CAGR": cagr, "Vol": vol, "Sharpe": sr, "Sortino": ex.mean() * 252 / dn if dn else 0,
           "MaxDD": mdd, "Calmar": cagr / abs(mdd) if mdd else 0, "Total": eq.iloc[-1] - 1,
           "Années": yrs}
    yr = (1 + ret).groupby(ret.index.year).prod() - 1
    out["Années +"] = float((yr > 0).mean())
    if pos is not None:
        p = pos.reindex(ret.index).fillna(0)
        entries = ((p > 0) & (p.shift(1).fillna(0) == 0)).sum()
        out["Trades"] = int(entries)
        out["Exposition"] = float((p > 0).mean())
        # stats par trade
        tid = ((p > 0) & (p.shift(1).fillna(0) == 0)).cumsum().where(p > 0)
        tr = (1 + ret).groupby(tid).prod() - 1 if tid.notna().any() else pd.Series(dtype=float)
        if len(tr):
            gains, losses = tr[tr > 0].sum(), -tr[tr < 0].sum()
            out["Win rate"] = float((tr > 0).mean())
            out["Profit factor"] = float(gains / losses) if losses > 0 else np.inf
    return out


def deflated_sharpe(ret, sr_trials):
    """DSR : probabilité que le Sharpe observé soit > Sharpe max attendu sous H0 parmi N essais."""
    ret = ret.dropna()
    T = len(ret)
    if T < 60 or ret.std() == 0:
        return np.nan
    sr = (ret.mean() - RISK_FREE / 252) / ret.std()
    sr_t = np.array([s for s in sr_trials if np.isfinite(s)]) / np.sqrt(252)
    N = max(len(sr_t), 2)
    v = np.var(sr_t) if len(sr_t) > 1 else (1 / T)
    em = 0.5772156649
    sr0 = np.sqrt(v) * ((1 - em) * norm.ppf(1 - 1 / N) + em * norm.ppf(1 - 1 / (N * np.e)))
    sk, ku = skew(ret), kurtosis(ret, fisher=False)
    den = np.sqrt(max(1 - sk * sr + (ku - 1) / 4 * sr ** 2, 1e-9))
    return float(norm.cdf((sr - sr0) * np.sqrt(T - 1) / den))


# ---------------------------------------------------------------- walk-forward

def _windows(idx):
    start = idx[0] + pd.DateOffset(years=WF_TRAIN_YEARS)
    yrs = sorted(set(idx[idx >= start].year))
    for y in yrs:
        test = idx[(idx.year == y)]
        train = idx[(idx >= pd.Timestamp(y - WF_TRAIN_YEARS, 1, 1)) & (idx < pd.Timestamp(y, 1, 1))]
        if len(train) > 500 and len(test) > 20:
            yield train, test


def _sharpe(x):
    s = x.std()
    return (x.mean() - RISK_FREE / 252) / s * np.sqrt(252) if s > 0 else -9


def walk_forward(df):
    r = df["Close"].pct_change().fillna(0)
    results, all_sr = {}, []
    bh_pos = pd.Series(1.0, df.index)
    for name, (fn, grid) in STRATEGIES.items():
        pos_by = {p: fn(df, *p).fillna(0) for p in grid}
        ret_by = {p: returns_from_pos(r, pos_by[p]) for p in grid}
        all_sr += [_sharpe(x.iloc[252:]) for x in ret_by.values()]
        oos_pos, chosen = [], []
        for train, test in _windows(df.index):
            best = max(grid, key=lambda p: _sharpe(ret_by[p].loc[train]))
            oos_pos.append(pos_by[best].loc[test]); chosen.append((test[0].year, best))
        if not oos_pos:
            continue
        pos = pd.concat(oos_pos)
        # paramètre actuel = meilleur sur les 5 dernières années
        last_train = df.index[df.index >= df.index[-1] - pd.DateOffset(years=WF_TRAIN_YEARS)]
        cur_p = max(grid, key=lambda p: _sharpe(ret_by[p].loc[last_train]))
        cur_pos_series = pos_by[cur_p]
        since = cur_pos_series[cur_pos_series.diff().fillna(0) != 0].index
        results[name] = {"pos": pos, "chosen": chosen, "current_param": cur_p,
                         "current_pos": float(cur_pos_series.iloc[-1]),
                         "since": since[-1] if len(since) else df.index[0]}
    if not results:
        return {}, {}
    oos_idx = next(iter(results.values()))["pos"].index
    r_oos = r.loc[oos_idx]
    bh = metrics(returns_from_pos(r_oos, bh_pos.loc[oos_idx], 0), bh_pos.loc[oos_idx])
    for name, d in results.items():
        p = d["pos"].reindex(oos_idx).fillna(0)
        ret = returns_from_pos(r_oos, p)
        ret2 = returns_from_pos(r_oos, p, COST_PER_SIDE * 2)
        m = metrics(ret, p)
        m["Sharpe coûts x2"] = metrics(ret2).get("Sharpe", np.nan)
        m["DSR"] = deflated_sharpe(ret, all_sr)
        d["metrics"], d["ret"] = m, ret
        d["grade"] = grade(m, bh)
    return results, {"bh": bh, "oos_start": oos_idx[0], "n_trials": len(all_sr)}


def grade(m, bh):
    if not m:
        return "Rejetée"
    ok_common = m.get("Trades", 0) >= VALID["min_trades"]
    A = (ok_common and m["DSR"] >= VALID["dsr_A"] and m["Sharpe"] > bh["Sharpe"] and m["Calmar"] > bh["Calmar"]
         and m["Années +"] >= VALID["min_pos_years"] and m["Sharpe coûts x2"] > bh["Sharpe"])
    if A:
        return "Validée A"
    B = (ok_common and m["DSR"] >= VALID["dsr_B"] and m["Calmar"] > bh["Calmar"]
         and m["MaxDD"] >= VALID["dd_ratio_B"] * bh["MaxDD"] and m["Sharpe"] >= 0.9 * bh["Sharpe"])
    return "Validée B" if B else "Rejetée"


# ---------------------------------------------------------------- rotation de portefeuille

def rotation(closes, lookback, top_n, rebal="ME"):
    """Momentum transversal ajusté du risque + filtre tendance MM200 + pondération inverse-vol.
    Retourne poids quotidiens (décidés en fin de mois)."""
    lr = np.log(closes).diff()
    vol = lr.rolling(63).std() * np.sqrt(252)
    mom = closes.shift(21) / closes.shift(lookback) - 1
    score = mom / vol
    trend = closes > closes.rolling(200).mean()
    ends = closes.resample(rebal).last().index
    ends = [closes.index[closes.index <= e][-1] for e in ends if (closes.index <= e).any()]
    W = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    last = None
    for d in ends:
        sc = score.loc[d].where(trend.loc[d]).dropna()
        sel = sc.sort_values(ascending=False).index[:top_n]
        w = pd.Series(0.0, index=closes.columns)
        if len(sel):
            iv = 1 / vol.loc[d, sel]
            w[sel] = (iv / iv.sum()) * len(sel) / top_n   # cash si moins de top_n éligibles
        W.loc[d] = w.values; last = d
    W[~W.index.isin(ends)] = np.nan
    return W.ffill().fillna(0)


def _month_end_mask(idx):
    s = pd.Series(idx, index=idx)
    last = s.groupby([idx.year, idx.month]).transform("max")
    return (s == last).values


def rotation_returns(closes, W, cost=COST_PER_SIDE):
    """Poids cibles W (décidés à la clôture) ; entre deux rééquilibrages les poids dérivent avec les cours.
    Rééquilibrage à chaque fin de mois et à chaque changement de cible. Frais sur le volume réellement échangé."""
    r = closes.pct_change().fillna(0).values
    T = W.fillna(0).values
    reb = _month_end_mask(closes.index) | np.r_[True, np.abs(np.diff(T, axis=0)).sum(axis=1) > 1e-9]
    n, k = r.shape
    w = np.zeros(k)
    out = np.zeros(n)
    for t in range(n):
        gross = w * (1 + r[t])                    # rendement du jour sur les poids détenus
        out[t] = gross.sum() - w.sum()
        tot = 1 + out[t]
        w = gross / tot if tot > 0 else gross
        if reb[t]:
            out[t] -= np.abs(T[t] - w).sum() * cost * tot
            w = T[t].copy()
    return pd.Series(out, index=closes.index)


def equal_weight(closes):
    avail = closes.notna() & closes.rolling(200).mean().notna()
    W = avail.astype(float).div(avail.sum(axis=1), axis=0).fillna(0)
    ends = closes.resample("ME").last().index
    ends = [closes.index[closes.index <= e][-1] for e in ends if (closes.index <= e).any()]
    W[~W.index.isin(ends)] = np.nan
    return W.ffill().fillna(0)


def ew_vol_target(closes, target, trend_filter):
    """Équipondéré + gestion de volatilité au niveau portefeuille (Moreira & Muir 2017), sans levier ;
    option : liquidités si le portefeuille équipondéré passe sous sa MM200."""
    W = equal_weight(closes)
    base = rotation_returns(closes, W, 0)
    vol = base.rolling(63).std() * np.sqrt(252)
    k = (target / vol).clip(upper=1.0)
    if trend_filter:
        eq = (1 + base).cumprod()
        k = k * (eq > eq.rolling(200).mean()).astype(float)
    k = k.fillna(0)
    ends = closes.resample("ME").last().index
    ends = [closes.index[closes.index <= e][-1] for e in ends if (closes.index <= e).any()]
    k[~k.index.isin(ends)] = np.nan
    return W.mul(k.ffill().fillna(0), axis=0)


def ew_tilt_shield(closes, k, shield):
    """Équipondéré incliné vers le momentum 12-1 (toujours investi) + bouclier krach optionnel au niveau portefeuille."""
    base = equal_weight(closes)
    mom = (closes.shift(21) / closes.shift(252) - 1).where(base > 0)
    rk = mom.rank(axis=1, pct=True)
    tilt = (1 + k * (2 * rk - 1)).where(base > 0).fillna(0)
    W = tilt.div(tilt.sum(axis=1), axis=0).fillna(0)
    me = _month_end_mask(closes.index)
    W[~me] = np.nan
    W = W.ffill().fillna(0)
    if shield:
        ew = rotation_returns(closes, base, 0)
        eq = (1 + ew).cumprod()
        crash = (ew.rolling(20).std() > 1.5 * ew.rolling(252).std()) & (eq < eq.rolling(200).mean())
        W = W.mul(np.where(crash, 0.5, 1.0), axis=0)
    return W


def _portfolio_wf(closes, W_by, label):
    R_by = {p: rotation_returns(closes, W) for p, W in W_by.items()}
    grid = list(W_by)
    all_sr = [_sharpe(x.iloc[300:]) for x in R_by.values()]
    oos, chosen, idx = [], [], closes.index
    for train, test in _windows(idx):
        best = max(grid, key=lambda p: _sharpe(R_by[p].loc[train]))
        oos.append(R_by[best].loc[test]); chosen.append((test[0].year, best))
    ret = pd.concat(oos)
    ew = rotation_returns(closes, equal_weight(closes)).loc[ret.index]
    last_train = idx[idx >= idx[-1] - pd.DateOffset(years=WF_TRAIN_YEARS)]
    cur = max(grid, key=lambda p: _sharpe(R_by[p].loc[last_train]))
    m = metrics(ret); m["DSR"] = deflated_sharpe(ret, all_sr)
    m["Sharpe coûts x2"] = metrics(rotation_returns(closes, W_by[cur], COST_PER_SIDE * 2).loc[ret.index]).get("Sharpe")
    bh = metrics(ew)
    return {"label": label, "metrics": m, "bh": bh, "ret": ret, "ew": ew, "chosen": chosen, "current_param": cur,
            "weights": W_by[cur].iloc[-1][lambda s: s > 0].sort_values(ascending=False),
            "grade": grade({**m, "Trades": 99}, bh)}


def portfolio_walk_forward(closes):
    closes = closes.ffill(limit=5)
    rot = {(L, n): rotation(closes, L, n) for L in (126, 252) for n in (4, 6, 8)}
    vt = {(t, f): ew_vol_target(closes, t, f) for t in (0.12, 0.15, 0.20) for f in (False, True)}
    tilt = {(k, sh): ew_tilt_shield(closes, k, sh) for k in (0.0, 0.5, 1.0) for sh in (False, True) if (k, sh) != (0.0, False)}
    return [_portfolio_wf(closes, rot, "Rotation momentum ajustée du risque (lookback, N)"),
            _portfolio_wf(closes, vt, "Équipondéré à volatilité cible (cible, filtre MM200)"),
            _portfolio_wf(closes, tilt, "Équipondéré incliné momentum + bouclier krach (inclinaison, bouclier)")]
