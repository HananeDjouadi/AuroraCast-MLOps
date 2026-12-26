"""Choisit, pour chaque modèle de tempête, la probabilité à partir de laquelle on donne l'alerte."""
import mlflow
import pandas as pd

from libs.features import FEATURE_COLUMNS
from ml.train import MLFLOW_URI, STORM_KP, TARGETS, compute_storm_scores, load_data

TAG = "storm_threshold"  # étiquette qui garde le seuil dans MLflow, à côté du modèle


def model_periods(client, name, version):
    """Débuts de la validation et du test d'un modèle, notés dans MLflow à l'entraînement."""
    params = client.get_run(client.get_model_version(name, version).run_id).data.params
    return (pd.Timestamp(params.get("valid_start", "2023-01-01")),
            pd.Timestamp(params.get("test_start", "2025-01-01")))


def balance(is_storm, alert):
    """Score F1 : élevé seulement si on voit beaucoup de tempêtes ET qu'on se trompe peu."""
    return 2 * (is_storm & alert).sum() / (is_storm.sum() + alert.sum())


def choose_threshold(is_storm, proba):
    """Essaie tous les seuils de 1 % à 99 % et garde celui qui a le meilleur score."""
    thresholds = [percent / 100 for percent in range(1, 100)]
    return max(thresholds, key=lambda threshold: balance(is_storm, proba >= threshold))


def update_thresholds():
    """Calcule et enregistre le seuil des modèles de tempête en production."""
    client = mlflow.MlflowClient()
    df = load_data()

    for h, target in TARGETS.items():
        name = f"storm_{h}h"
        version = client.get_model_version_by_alias(name, "production").version
        valid_start, test_start = model_periods(client, name, version)
        valid = df[(df.index >= valid_start) & (df.index < test_start)]  # le seuil se choisit ici, jamais sur le test
        test = df[df.index >= test_start]
        model = mlflow.lightgbm.load_model(f"models:/{name}/{version}")

        proba = model.predict_proba(valid[FEATURE_COLUMNS])[:, 1]
        threshold = choose_threshold(valid[target] >= STORM_KP, proba)
        client.set_model_version_tag(name, version, TAG, threshold)

        print(f"\n{name} v{version} : alerte à partir de {threshold:.0%} de risque")
        proba = model.predict_proba(test[FEATURE_COLUMNS])[:, 1]
        for label, value in (("avant", 0.5), ("après", threshold)):
            scores = compute_storm_scores("storm", test[target] >= STORM_KP, proba >= value)
            print(f"  {label} (seuil {value:.0%}) : {scores['storm_detected']:.0%} des tempêtes vues, "
                  f"{scores['storm_correct']:.0%} des alertes justes")


def read_threshold(name, version):
    """Relit le seuil enregistré pour une version d'un modèle."""
    tags = mlflow.MlflowClient().get_model_version(name, version).tags
    if TAG not in tags:
        raise SystemExit(f"Pas de seuil pour {name} v{version}. Lance : python -m ml.storm_threshold")
    return float(tags[TAG])


if __name__ == "__main__":
    mlflow.set_tracking_uri(MLFLOW_URI)
    update_thresholds()