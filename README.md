# ATLAS — analyse d'actions et alertes de supports

Analyse quotidienne d'une liste d'actions (cours en euros, score, juste valeur, lecture de l'actualité) et détection des
supports, avec notifications sur téléphone quand un cours redescend sur un support.

- `cloud_run.py full` : analyse complète, site statique (`site/`), notifications.
- `cloud_run.py check` : vérification rapide des cours contre les niveaux de la dernière analyse.
- Tourne avec GitHub Actions (`.github/workflows/atlas.yml`) ; le site est publié sur GitHub Pages (branche `gh-pages`).

Les données personnelles (lignes du portefeuille, alertes de prix) ne sont jamais dans ce dépôt : elles arrivent par les
secrets chiffrés du dépôt et ne servent qu'aux notifications. Analyse statistique, pas un conseil en investissement.
