"""Remplit la base avec 30 jours de FAUSSES prédictions passées, pour tester le suivi."""
import mlflow
import pandas as pd
import psycopg

from libs.features import FEATURE_COLUMNS
from ml.predict import DB_URL, INSERT_PREDICTIONS, load_model, to_rows
from ml.train import MLFLOW_URI, TARGETS, load_data

DAYS = 30

# En vrai, c'est Airflow qui remplira kp_observed quand le Kp sera connu
UPDATE_OBSERVED = """
    UPDATE marts.predictions SET kp_observed = %(kp_observed)s
    WHERE ts = %(ts)s AND horizon_h = %(horizon_h)s
"""


def make_history(df):
    """Refait les prédictions des 30 derniers jours, avec le vrai Kp à côté."""
    X = df[FEATURE_COLUMNS]
    tables = []
    for h, target in TARGETS.items():
        kp_model, kp_version = load_model(f"kp_{h}h")
        storm_model, storm_version = load_model(f"storm_{h}h")
        tables.append(pd.DataFrame({
            "ts": df.index,
            "horizon_h": h,
            "kp_pred": kp_model.predict(X).clip(0, 9),
            "p_kp_ge_5": storm_model.predict_proba(X)[:, 1],
            "model_version": f"kp_{h}h:v{kp_version} storm_{h}h:v{storm_version}",
            "kp_observed": df[target].to_numpy(),
        }))
    return pd.concat(tables, ignore_index=True)


if __name__ == "__main__":
    mlflow.set_tracking_uri(MLFLOW_URI)
    df = load_data()
    history = make_history(df[df.index > df.index.max() - pd.Timedelta(days=DAYS)])

    rows = to_rows(history)
    with psycopg.connect(DB_URL) as connection, connection.cursor() as cursor:
        cursor.executemany(INSERT_PREDICTIONS, rows)
        cursor.executemany(UPDATE_OBSERVED, rows)
    print("Fausses prédictions passées écrites dans la base :", len(rows))