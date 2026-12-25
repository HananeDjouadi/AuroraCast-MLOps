# ML et monitoring

Responsable : Leticia

Cette partie prédit le Kp à 1 h et à 3 h, donne la probabilité d'une tempête géomagnétique (Kp ≥ 5) et explique chaque prédiction. Elle surveille aussi le modèle et le réentraîne si besoin.

> Les résultats actuels viennent de données simulées, en attendant la table `training_set`. Ils servent à vérifier le code, pas à juger le modèle.

## Méthode

- **Entrée** : les 18 variables de `libs/features.py`, une ligne toutes les 10 minutes.
- **Cible** : le Kp du créneau de 3 h dans lequel on sera dans 1 h ou 3 h. À 14h30, la cible à 1 h est le Kp du créneau 15h-18h.
- **Découpage dans le temps** : entraînement 2023-2024, validation de janvier à juin 2025, test de juillet à décembre 2025.
- **Pas de fuite du futur** : un Kp n'est utilisé qu'une fois son créneau de 3 h terminé.
- **Modèle principal** : LightGBM, expliqué avec SHAP.
- **Comparaison** : persistance (dernier Kp connu), LSTM et TFT simplifié, sur les mêmes périodes.
- **Alerte tempête** : le seuil est choisi sur la validation (score F1), jamais sur le test.

## Fichiers

| Fichier | Rôle |
|---|---|
| `ml/make_fake_data.py` | crée les données simulées |
| `ml/train.py` | entraîne LightGBM et enregistre les scores dans MLflow |
| `ml/train_lstm.py`, `ml/train_tft.py` | entraînent les modèles de comparaison |
| `ml/explain.py` | calcule les explications SHAP |
| `ml/promote.py` | compare le nouveau modèle à celui en production |
| `ml/storm_threshold.py` | choisit le seuil d'alerte tempête |
| `ml/predict.py` | prédit et écrit dans la base |
| `monitoring/make_fake_history.py` | crée 30 jours de prédictions simulées |
| `monitoring/model_error.py` | compare l'erreur récente à l'erreur normale |
| `monitoring/drift_report.py` | cherche une dérive des données (Evidently) |
| `monitoring/exporter.py` | envoie les mesures à Prometheus, affichées dans Grafana |
| `agents/retraining_agent.py` | réentraîne si besoin, déploie après accord humain |

## Installation

À la racine du projet :

```bash
pip install -r requirements.txt
docker compose up -d
```

Evidently n'est pas compatible avec pandas 3. Il a donc son propre environnement, à côté du projet :

```bash
python3 -m venv ../venv-monitoring
../venv-monitoring/bin/pip install -r monitoring/requirements.txt
```

## Utilisation

Entraîner et prédire :

```bash
python -m ml.make_fake_data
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

## Tables remplies

- `marts.predictions` : une ligne par date et par horizon, avec `kp_pred` (Kp prédit), `p_kp_ge_5` (probabilité de tempête, de 0 à 1) et `model_version`.
- `marts.prediction_explanations` : une ligne par variable, avec `shap_value`. Une valeur positive fait monter le Kp, une valeur négative le fait baisser.

Il y a alerte à partir de `p_kp_ge_5` = 0,23 à 1 h et 0,12 à 3 h. Ces seuils changeront avec les vraies données.

## Résultats sur données simulées

Erreur moyenne sur la période de test, en points de Kp :

| Modèle | 1 h | 3 h |
|---|---|---|
| Persistance | 1,10 | 1,27 |
| LightGBM | 0,69 | 0,95 |
| LSTM | 0,67 | 0,92 |
| TFT simplifié | 0,66 | 0,93 |

Alertes tempête avec LightGBM :

| | 1 h | 3 h |
|---|---|---|
| Tempêtes détectées | 52 % | 35 % |
| Alertes justes | 49 % | 17 % |

À 3 h, la détection des tempêtes reste faible.

## Limites et suite

- Réentraîner sur le vrai `training_set`, puis refaire le réglage des seuils.
- Comparer à la prévision officielle de la NOAA.
- Prédire en direct à partir de `features_live`.
- Ajouter la latence de l'API et les retours des utilisateurs au suivi.
- Lancer le réentraînement depuis Airflow.
