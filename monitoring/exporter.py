"""Donne les chiffres du modèle à Prometheus, sur http://localhost:8001/metrics."""
import time

import mlflow
from prometheus_client import Gauge, start_http_server

from ml.train import MLFLOW_URI, TARGETS
from monitoring.model_error import expected_error, load_recent

PORT = 8001
REFRESH_SECONDS = 60

ERROR = Gauge("aurora_model_error", "Erreur moyenne sur les 30 derniers jours (Kp)", ["horizon"])
NORMAL = Gauge("aurora_model_error_normal", "Erreur mesurée à l'entraînement (Kp)", ["horizon"])
KP_PRED = Gauge("aurora_kp_pred", "Dernier Kp prédit", ["horizon"])
COUNT = Gauge("aurora_predictions_checked", "Prédictions comparées au vrai Kp", ["horizon"])


def update():
    """Relit la base et met les chiffres à jour."""
    recent = load_recent().sort_values("ts")
    for h in TARGETS:
        rows = recent[recent["horizon_h"] == h]
        if rows.empty:
            continue
        ERROR.labels(f"{h}h").set((rows["kp_pred"] - rows["kp_observed"]).abs().mean())
        NORMAL.labels(f"{h}h").set(expected_error(h))
        KP_PRED.labels(f"{h}h").set(rows["kp_pred"].iloc[-1])
        COUNT.labels(f"{h}h").set(len(rows))


if __name__ == "__main__":
    mlflow.set_tracking_uri(MLFLOW_URI)
    start_http_server(PORT)
    print(f"Chiffres disponibles sur http://localhost:{PORT}/metrics (Ctrl+C pour arrêter)")
    while True:
        try:
            update()
        except Exception as error:  # si la base est arrêtée, on réessaie plus tard
            print("Mise à jour impossible :", error)
        time.sleep(REFRESH_SECONDS)
