"""ATLAS — configuration : univers, horizons, paramètres de coûts et de validation."""

# Nom affiché -> ticker Yahoo Finance
UNIVERSE = {
    "Nvidia": "NVDA",
    "Schneider Electric": "SU.PA",
    "ASML": "ASML.AS",
    "EssilorLuxottica": "EL.PA",
    "LVMH": "MC.PA",
    "Eiffage": "FGR.PA",
    "Air Liquide": "AI.PA",
    "Sanofi": "SAN.PA",
    "Vinci": "DG.PA",
    "Thales": "HO.PA",
    "Dassault Aviation": "AM.PA",
    "Broadcom": "AVGO",
    "Alphabet": "GOOGL",
    "Safran": "SAF.PA",
    "Microsoft": "MSFT",
    "Société Générale": "GLE.PA",
    "Ferrari": "RACE.MI",
    "Airbus": "AIR.PA",
    "Legrand": "LR.PA",
    "PEA Emerging Markets (Amundi)": "PAEEM.PA",
    "Arrow Electronics": "ARW",
    "AMD": "AMD",
    "TSMC": "TSM",
    "Dassault Systèmes": "DSY.PA",
    "SPIE": "SPIE.PA",
    "Nexans": "NEX.PA",
    "Roche": "RO.SW",
    "Rolls-Royce": "RR.L",
    "KGHM Polska Miedź": "KGH.WA",
    "BYD": "1211.HK",
    "Xpeng": "XPEV",
    "Palantir": "PLTR",
    "Apple": "AAPL",
    "Tesla": "TSLA",
    "SK Hynix": "000660.KS",
    "Micron": "MU",
    "Marvell": "MRVL",
    "Bitcoin": "BTC-USD",
}

ETFS = {"PAEEM.PA", "BTC-USD"}         # sans comptes d'entreprise : pas de juste valeur fondamentale
CRYPTO = {"BTC-USD"}
BANKS = {"GLE.PA"}

MACRO = {"sp500": "^GSPC", "stoxx50": "^STOXX50E", "vix": "^VIX", "us10y": "^TNX", "eurusd": "EURUSD=X"}

HISTORY_START = "2004-01-01"          # EURUSD dispo depuis fin 2003

# Horizons (jours de bourse)
HORIZONS = {"1 sem": 5, "15 j": 10, "1 mois": 21, "3 mois": 63, "6 mois": 126, "1 an": 252, "5 ans": 1260}

# Hypothèses de marché (prior bayésien) — rendement actions long terme en EUR, log annuel
PRIOR_EQUITY_RETURN = 0.07
RISK_FREE = 0.02                       # €STR approx. pour Sharpe

# Coûts de transaction par sens (courtage + spread + slippage)
COST_PER_SIDE = 0.0015

# Walk-forward
WF_TRAIN_YEARS = 5
WF_TEST_YEARS = 1

# Critères de validation d'une stratégie (hors échantillon)
VALID = {
    "dsr_A": 0.95,          # Deflated Sharpe Ratio (Bailey & López de Prado)
    "dsr_B": 0.90,
    "min_trades": 10,
    "min_pos_years": 0.55,  # part des années OOS positives
    "dd_ratio_B": 0.75,     # MaxDD stratégie <= 75 % du MaxDD buy & hold
}

# Pondération du score global ATLAS (/10)
SCORE_WEIGHTS = {
    "Momentum technique": 0.15,
    "Qualité fondamentale": 0.20,
    "Valorisation": 0.20,
    "Croissance": 0.15,
    "Solidité du bilan": 0.10,
    "Contexte macro": 0.05,
    "Risque global": 0.15,
}

# PER « juste » de base par secteur Yahoo (moyenne long terme, avant ajustement croissance/qualité)
SECTOR_PE = {
    "Technology": 24, "Communication Services": 20, "Consumer Cyclical": 21,
    "Consumer Defensive": 20, "Healthcare": 16, "Industrials": 20,
    "Basic Materials": 18, "Financial Services": 9, "Energy": 11,
    "Utilities": 15, "Real Estate": 16,
}

# Réglages issus de la validation historique 2010-2026 (atlas_validation.py)
# - l'ajustement de rendement selon l'état technique (analogues) avait un IC négatif à 6-12 mois : désactivé ;
#   la forme empirique des distributions conditionnelles est conservée (bonne couverture des fourchettes).
# - la pénalité « euro fort » sur les titres en USD dégradait le classement à 6 mois : supprimée.
# - couverture P10-P90 mesurée à 85-86 % à 6 mois / 1 an (cible 80 %) : volatilité réduite de moitié de l'écart (x0,94).
STATE_DRIFT = False
CURRENCY_TILT = False
VOL_SCALE = {126: 0.94, 252: 0.94}
# Rendement fondamental long terme : 50 % modèle + 50 % rendement de marché, borné à [−2 %, +15 %] par an (21/11/2026).
# Raison : la composante fondamentale n'est pas testable sur l'historique ; sans rétrécissement, TSMC ou Nvidia
# atteignaient le plafond de 20 %/an, irréaliste sur 5 ans.

# ISIN de chaque titre (pour croiser les cours avec Trade Republic / Lang & Schwarz)
ISINS = {
    "NVDA": "US67066G1040", "SU.PA": "FR0000121972", "ASML.AS": "NL0010273215", "EL.PA": "FR0000121667",
    "MC.PA": "FR0000121014", "FGR.PA": "FR0000130452", "AI.PA": "FR0000120073", "SAN.PA": "FR0000120578",
    "DG.PA": "FR0000125486", "HO.PA": "FR0000121329", "AM.PA": "FR0014004L86", "AVGO": "US11135F1012",
    "GOOGL": "US02079K3059", "SAF.PA": "FR0000073272", "MSFT": "US5949181045", "GLE.PA": "FR0000130809",
    "RACE.MI": "NL0011585146", "AIR.PA": "NL0000235190", "LR.PA": "FR0010307819", "PAEEM.PA": "FR0013412020",
    "ARW": "US0427351004", "AMD": "US0079031078", "TSM": "US8740391003",
    "DSY.PA": "FR0014003TT8", "SPIE.PA": "FR0012757854", "NEX.PA": "FR0000044448", "RO.SW": "CH0012032113",
    "RR.L": "GB00B63H8491", "KGH.WA": "PLKGHM000017", "1211.HK": "CNE100000296", "XPEV": "US98422D1054",
    "PLTR": "US69608A1088", "AAPL": "US0378331005", "TSLA": "US88160R1014", "000660.KS": "KR7000660001",
    "MU": "US5951121038", "MRVL": "US5738741041", "BTC-USD": "XF000BTC0017",
}
