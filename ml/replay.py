"""Rejoue la tempête du 10 et 11 mai 2024 : le modèle l'aurait-il annoncée ?

Démonstration seulement : mai 2024 fait partie de la validation, ce n'est pas une mesure de qualité.
"""
import mlflow
import pandas as pd
import psycopg

from libs.features import FEATURE_COLUMNS
from ml.explain import compute_shap, explain_one
from ml.predict import load_model, save_to_db
from ml.storm_threshold import read_threshold
from ml.train import DB_URL, MLFLOW_URI, TARGETS, load_data

START, END = "2024-05-10 12:00", "2024-05-11 12:00"

SELECT_REPLAY = f"""
    SELECT ts, {', '.join(FEATURE_COLUMNS)} FROM marts.features_live
    WHERE ts BETWEEN %s AND %s AND kp_last IS NOT NULL
      AND EXTRACT(minute FROM ts)::int %% 10 = 0
    ORDER BY ts
"""
SELECT_KP = """
    SELECT ts, kp FROM raw.kp_observed
    WHERE source = 'gfz' AND ts BETWEEN %s AND %s::timestamp + INTERVAL '3 hours'
"""


def load_storm():
    """Lit la tempête, une ligne toutes les 10 minutes, et le vrai Kp de chaque créneau."""
    with psycopg.connect(DB_URL) as connection:
        rows = connection.execute(SELECT_REPLAY, (START, END)).fetchall()
        kp = pd.Series(dict(connection.execute(SELECT_KP, (START, END)).fetchall()), dtype=float)
    if rows:
        print("Source : features_live (rejeu avec Kafka et Spark)")
        X = pd.DataFrame(rows, columns=["ts", *FEATURE_COLUMNS]).set_index("ts").astype(float)
    else:
        print("Source : training_set (le rejeu Kafka n'a pas été lancé)")
        X = load_data().loc[START:END, FEATURE_COLUMNS].astype(float)
    if X.empty:
        raise SystemExit("Pas de données pour mai 2024 : charger d'abord l'historique")
    return X, kp


def predict_storm(X, kp, h):
    """Prédit toute la tempête. Renvoie les prédictions, leurs explications et le seuil d'alerte."""
    kp_model, kp_version = load_model(f"kp_{h}h")
    storm_model, storm_version = load_model(f"storm_{h}h")
    slots = (X.index + pd.Timedelta(hours=h)).floor("3h")
    predictions = pd.DataFrame({
        "ts": X.index,
        "horizon_h": h,
        "kp_pred": kp_model.predict(X).clip(0, 9),
        "p_kp_ge_5": storm_model.predict_proba(X)[:, 1],
        "model_version": f"kp_{h}h:v{kp_version} storm_{h}h:v{storm_version}",
        "kp_real": kp.reindex(slots).to_numpy(),
    })
    shap_values = compute_shap(kp_model, X)
    explanations = pd.concat([explain_one(X, shap_values, ts, h) for ts in X.index], ignore_index=True)
    return predictions, explanations, read_threshold(f"storm_{h}h", storm_version)


if __name__ == "__main__":
    mlflow.set_tracking_uri(MLFLOW_URI)
    X, kp = load_storm()

    for h in TARGETS:
        predictions, explanations, threshold = predict_storm(X, kp, h)
        save_to_db(predictions, explanations)
        predictions["alert"] = predictions["p_kp_ge_5"] >= threshold

        print(f"\n=== À {h} h : prévision faite à (UTC), une ligne par heure ===")
        print(f"{'':<14}{'Kp prédit':>10}{'vrai Kp':>10}{'risque':>9}")
        for row in predictions[predictions["ts"].dt.minute == 0].itertuples():
            alert = "  ALERTE" if row.alert else ""
            print(f"{row.ts:%d/%m %H:%M}   {row.kp_pred:>10.1f}{row.kp_real:>10.1f}{row.p_kp_ge_5:>9.0%}{alert}")
        alerts = predictions.loc[predictions["alert"], "ts"]
        print("Première alerte :", f"{alerts.iloc[0]:%d/%m à %H:%M}" if len(alerts) else "aucune")
