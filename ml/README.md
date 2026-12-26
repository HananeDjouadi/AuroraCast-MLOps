# ML et monitoring

Responsable : Leticia

Cette partie prédit le Kp à 1 h et à 3 h, donne la probabilité d'une tempête géomagnétique (Kp ≥ 5) et explique chaque prédiction. Elle surveille aussi le modèle et le réentraîne si besoin.

## Méthode

- **Données** : la table `marts.training_set`, avec les 18 variables de `libs/features.py` et une ligne toutes les 10 minutes.
- **Cible** : le Kp du créneau de 3 h dans lequel on sera dans 1 h ou 3 h. À 14h30, la cible à 1 h est le Kp du créneau 15h-18h.
- **Découpage dans le temps** : entraînement 2015-2022, validation 2023-2024, test 2025-2026.
- **Pas de fuite du futur** : un Kp n'est utilisé qu'une fois son créneau de 3 h terminé.
- **Modèle principal** : LightGBM, expliqué avec SHAP.
- **Comparaison** : persistance (dernier Kp connu), LSTM et TFT simplifié, sur les mêmes dates.
- **Mesures manquantes** : LightGBM les accepte. Pour le LSTM et le TFT, on reprend la dernière mesure connue et on signale le trou.
- **Alerte tempête** : le seuil est choisi sur la validation (score F1), jamais sur le test.

## Fichiers

| Fichier | Rôle |
|---|---|
| `ml/explore_raw.py` | regarde les données brutes : tempêtes par an, mesures manquantes |
| `ml/train.py` | entraîne LightGBM et enregistre les scores dans MLflow |
| `ml/train_lstm.py`, `ml/train_tft.py` | entraînent les modèles de comparaison |
| `ml/compare_noaa.py` | compare LightGBM à la prévision officielle de la NOAA |
| `ml/explain.py` | calcule les explications SHAP |
| `ml/promote.py` | compare le nouveau modèle à celui en production |
| `ml/storm_threshold.py` | choisit le seuil d'alerte tempête |
| `ml/predict.py` | prédit avec les mesures en direct et écrit dans la base |
| `ml/check_live.py` | compare les mesures en direct à l'historique et calcule l'erreur en direct |
| `ml/replay.py` | rejoue la tempête de mai 2024 et écrit les prédictions dans la base |
| `monitoring/make_fake_history.py` | rejoue les prédictions des 30 derniers jours |
| `monitoring/model_error.py` | compare l'erreur récente à l'erreur normale |
| `monitoring/drift_report.py` | cherche une dérive des données (Evidently) |
| `monitoring/fill_observed.py` | note le vrai Kp à côté des prédictions passées |
| `monitoring/exporter.py` | envoie les mesures à Prometheus, affichées dans Grafana |
| `agents/retraining_agent.py` | réentraîne si besoin, déploie après accord humain |
| `orchestration/airflow/dags/modele.py` | prédit toutes les 10 minutes et lance le suivi tous les lundis, avec Airflow |

## Installation

À la racine du projet :

```bash
pip install -r requirements.txt
docker compose up -d
```

La table `marts.training_set` doit être remplie avant l'entraînement (voir `batch/build_training_set.py`).

Evidently n'est pas compatible avec pandas 3. Il a donc son propre environnement, à côté du projet :

```bash
python3 -m venv ../venv-monitoring
../venv-monitoring/bin/pip install -r monitoring/requirements.txt
```

## Utilisation

Entraîner et prédire :

```bash
python -m ml.train
python -m ml.promote --valider
python -m ml.predict
```

Sans `--valider`, `ml.promote` compare les modèles sans toucher à la production.

Expliquer, comparer, tester :

```bash
python -m ml.explain
python -m ml.train_lstm
python -m ml.train_tft
python -m ml.compare_noaa
python -m pytest -q
```

Voir les essais dans MLflow, sur http://localhost:5000 :

```bash
mlflow ui --backend-store-uri sqlite:///data/mlflow.db
```

Surveiller :

```bash
python -m monitoring.make_fake_history
python -m monitoring.model_error
../venv-monitoring/bin/python -m monitoring.drift_report
python -m agents.retraining_agent
```

Ouvrir Grafana, sur http://localhost:3000 (la deuxième commande doit rester ouverte) :

```bash
docker compose -f monitoring/docker-compose.yml up -d
python -m monitoring.exporter
```

Lancer les prédictions et le suivi avec Airflow, sur http://localhost:8080 (Dags `prediction_directe` et `suivi_modele`, à activer) :

```bash
echo "DOSSIER_ML=$PWD" >> .env
sudo chmod -R a+rwX data mlruns
docker compose up -d --build airflow
```

`prediction_directe` lit la dernière ligne de `marts.features_live`. Sans mesure depuis 2 jours, il prend la dernière ligne de `training_set`.

Vérifier le temps réel, quand Kafka et Spark tournent :

```bash
python -m ml.check_live
```

Montrer la tempête du 10 et 11 mai 2024 (démonstration : ces dates font partie de la validation) :

```bash
python -m ml.replay
```

Tous les lundis à 13 h, `suivi_modele` note le vrai Kp, surveille le modèle et le réentraîne s'il y a un problème. Le réentraînement (`python -m ml.train --recent`) apprend aussi sur les années récentes : 6 derniers mois en test, 12 mois avant en validation, tout le reste en train. L'ancien et le nouveau modèle sont comparés sur des dates qu'aucun des deux n'a vues. Le nouveau modèle attend un accord humain : `python -m ml.promote --valider`.

## Tables remplies

- `marts.predictions` : une ligne par date et par horizon, avec `kp_pred` (Kp prédit), `p_kp_ge_5` (probabilité de tempête, de 0 à 1) et `model_version`.
- `marts.prediction_explanations` : une ligne par variable, avec `shap_value`. Une valeur positive fait monter le Kp, une valeur négative le fait baisser.

Il y a alerte à partir de `p_kp_ge_5` = 0,32 à 1 h et 0,23 à 3 h. Le seuil est recalculé à chaque entraînement.

## Résultats

Erreur moyenne sur la période de test (2025-2026, 94 583 lignes), en points de Kp :

| Modèle | 1 h | 3 h | 1 h, tempêtes | 3 h, tempêtes |
|---|---|---|---|---|
| Persistance | 0,74 | 0,86 | 1,22 | 1,53 |
| LightGBM | 0,53 | 0,65 | 0,98 | 1,46 |
| LSTM | 0,54 | 0,65 | 0,82 | 1,45 |
| TFT simplifié | 0,55 | 0,65 | 1,01 | 1,42 |

Les trois modèles sont presque à égalité en moyenne. Le LSTM est meilleur pendant les tempêtes à 1 h. On garde LightGBM : il est plus simple, plus rapide à entraîner et accepte les mesures manquantes.

Alertes tempête avec LightGBM :

| | 1 h | 3 h |
|---|---|---|
| Tempêtes détectées | 64 % | 54 % |
| Alertes justes | 57 % | 41 % |

Comparaison avec la prévision officielle de la NOAA, sur les mêmes dates :

| | NOAA, 1 h | LightGBM, 1 h | NOAA, 3 h | LightGBM, 3 h |
|---|---|---|---|---|
| Erreur moyenne | 1,13 | 0,53 | 1,14 | 0,65 |
| Erreur, tempêtes | 1,56 | 0,98 | 1,73 | 1,46 |
| Tempêtes détectées | 46 % | 64 % | 37 % | 54 % |
| Alertes justes | 19 % | 57 % | 17 % | 41 % |

LightGBM a un avantage : il utilise les dernières mesures, alors que la NOAA publie sa prévision deux fois par jour, pour les 3 jours à venir. De plus, la NOAA donne l'alerte dès Kp 4,67, alors qu'on compte une tempête à partir de Kp 5.

Variables les plus importantes (SHAP) : le dernier Kp connu, le Bz minimum sur 1 h, la pression du vent solaire et la force du champ magnétique.

Surveillance, au 7 décembre 2026 :

- Erreur des 30 derniers jours : 0,52 à 1 h et 0,60 à 3 h, donc pas de dégradation.
- Dérive des données sur 90 jours : 0 variable sur 14.

## Limites et suite

- À 3 h, plus d'une alerte sur deux est fausse.
- Le Soleil était plus calme pendant l'entraînement : 1,8 % de tempêtes, contre 4,5 % pendant le test.
- Vérifier la qualité des prédictions en direct, une fois `features_live` remplie.
- Ajouter la latence de l'API et les retours des utilisateurs au suivi.
