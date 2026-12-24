"""Prédit le Kp et le risque de tempête, avec l'explication, et écrit tout dans la base."""
import os

import mlflow
import pandas as pd
import psycopg

from libs.features import FEATURE_COLUMNS
from ml.explain import compute_shap, explain_one
from ml.storm_threshold import read_threshold
from ml.train import MLFLOW_URI, TARGETS, load_data

# Adresse de la base : compte ml_rw, celui qui a le droit d'écrire les prédictions
DB_URL = os.getenv("DB_URL", "postgresql://ml_rw:ml@localhost:5433/auroracast")

# Si la prédiction existe déjà, on la met à jour au lieu de créer un doublon
INSERT_PREDICTIONS = """
    INSERT INTO marts.predictions (ts, horizon_h, kp_pred, p_kp_ge_5, model_version)
    VALUES (%(ts)s, %(horizon_h)s, %(kp_pred)s, %(p_kp_ge_5)s, %(model_version)s)
    ON CONFLICT (ts, horizon_h) DO UPDATE SET
        kp_pred = EXCLUDED.kp_pred,
        p_kp_ge_5 = EXCLUDED.p_kp_ge_5,
        model_version = EXCLUDED.model_version
"""
INSERT_EXPLANATIONS = """
    INSERT INTO marts.prediction_explanations (ts, horizon_h, feature, feature_value, shap_value)
    VALUES (%(ts)s, %(horizon_h)s, %(feature)s, %(feature_value)s, %(shap_value)s)
    ON CONFLICT (ts, horizon_h, feature) DO UPDATE SET
        feature_value = EXCLUDED.feature_value,
        shap_value = EXCLUDED.shap_value
"""


def load_latest_features():
    """Prend la dernière ligne connue. Plus tard, elle viendra de la table features_live."""
    return load_data()[FEATURE_COLUMNS].tail(1)


def load_model(name):
    """Charge la version en production d'un modèle depuis MLflow. Renvoie le modèle et son numéro."""
    version = int(mlflow.MlflowClient().get_model_version_by_alias(name, "production").version)
    return mlflow.lightgbm.load_model(f"models:/{name}/{version}"), version


def predict(X):
    """Renvoie deux tables : les prédictions et leurs explications."""
    ts = X.index[0]
    predictions, explanations = [], []

    for h in TARGETS:
        kp_model, kp_version = load_model(f"kp_{h}h")
        storm_model, storm_version = load_model(f"storm_{h}h")

        predictions.append({
            "ts": ts,
            "horizon_h": h,
            "kp_pred": kp_model.predict(X).clip(0, 9)[0],
            "p_kp_ge_5": storm_model.predict_proba(X)[0, 1],
            "model_version": f"kp_{h}h:v{kp_version} storm_{h}h:v{storm_version}",
        })
        explanations.append(explain_one(X, compute_shap(kp_model, X), ts, h))

    return pd.DataFrame(predictions), pd.concat(explanations, ignore_index=True)


def to_rows(table):
    """Transforme une table en lignes pour la base (valeur manquante = NULL)."""
    return table.astype(object).where(table.notna(), None).to_dict("records")


def save_to_db(predictions, explanations):
    """Écrit les deux tables dans la base. En cas d'erreur, rien n'est écrit."""
    with psycopg.connect(DB_URL) as connection, connection.cursor() as cursor:
        cursor.executemany(INSERT_PREDICTIONS, to_rows(predictions))
        cursor.executemany(INSERT_EXPLANATIONS, to_rows(explanations))


if __name__ == "__main__":
    mlflow.set_tracking_uri(MLFLOW_URI)
    predictions, explanations = predict(load_latest_features())
    save_to_db(predictions, explanations)

    print(predictions.to_string(index=False, float_format="%.2f"))
    for row in predictions.itertuples():
        name, version = row.model_version.split()[1].split(":v")
        threshold = read_threshold(name, version)
        message = "ALERTE TEMPÊTE" if row.p_kp_ge_5 >= threshold else "pas d'alerte"
        print(f"À {row.horizon_h} h : {message} (risque {row.p_kp_ge_5:.0%}, seuil {threshold:.0%})")
    print(f"\nÉcrit dans la base : {len(predictions)} prédictions, {len(explanations)} explications")
