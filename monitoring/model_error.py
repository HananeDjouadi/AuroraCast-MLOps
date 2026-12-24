"""Suit l'erreur du modèle : les prédictions passées étaient-elles bonnes ?"""
import sys

import mlflow
import pandas as pd
import psycopg

from ml.predict import DB_URL
from ml.train import MLFLOW_URI, TARGETS

DAYS = 30           # la période récente à vérifier
ALERT_RATIO = 1.3   # alerte si l'erreur dépasse de 30 % celle du jour de l'entraînement

SELECT_RECENT = """
    SELECT ts, horizon_h, kp_pred, kp_observed
    FROM marts.predictions
    WHERE kp_observed IS NOT NULL
      AND ts > (SELECT max(ts) FROM marts.predictions) - %(days)s * INTERVAL '1 day'
"""


def load_recent():
    """Lit dans la base les prédictions dont on connaît maintenant le vrai Kp."""
    with psycopg.connect(DB_URL) as connection:
        rows = connection.execute(SELECT_RECENT, {"days": DAYS}).fetchall()
    return pd.DataFrame(rows, columns=["ts", "horizon_h", "kp_pred", "kp_observed"])


def expected_error(h):
    """L'erreur normale du modèle : celle notée dans MLflow à l'entraînement."""
    client = mlflow.MlflowClient()
    latest = max(client.search_model_versions(f"name = 'kp_{h}h'"), key=lambda v: int(v.version))
    return client.get_run(latest.run_id).data.metrics["lightgbm_mae"]


if __name__ == "__main__":
    mlflow.set_tracking_uri(MLFLOW_URI)
    recent = load_recent()
    if recent.empty:
        sys.exit("Aucune prédiction avec un vrai Kp dans la base.")
    if "--test" in sys.argv:
        recent["kp_pred"] += 1.5  # on fausse exprès les prédictions, sans toucher à la base

    recent["error"] = (recent["kp_pred"] - recent["kp_observed"]).abs()
    for h in TARGETS:
        error = recent.loc[recent["horizon_h"] == h, "error"].mean()
        normal = expected_error(h)
        status = "ALERTE" if error > ALERT_RATIO * normal else "OK"
        print(f"Kp à {h} h : erreur récente = {error:.2f} | erreur normale = {normal:.2f} -> {status}")