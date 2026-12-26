"""Vérifie le temps réel : les mesures en direct ressemblent-elles à l'historique, et l'erreur est-elle correcte ?"""
import mlflow
import pandas as pd
import psycopg

from libs.features import FEATURE_COLUMNS
from ml.predict import load_model
from ml.train import DB_URL, MLFLOW_URI, TARGETS, load_data

LIVE_START = "2026-12-01"  # avant : les lignes du rejeu de mai 2024
SELECT_LIVE = f"""
    SELECT ts, {', '.join(FEATURE_COLUMNS)} FROM marts.features_live
    WHERE kp_last IS NOT NULL AND ts >= '{LIVE_START}' ORDER BY ts
"""
# Seulement les créneaux de 3 h terminés. Si un créneau est en double, on garde gfz (valeur définitive)
SELECT_KP = """
    SELECT DISTINCT ON (ts) ts, kp FROM raw.kp_observed
    WHERE kp IS NOT NULL AND ts + INTERVAL '3 hours' <= now() AT TIME ZONE 'UTC'
      AND ts >= %s ORDER BY ts, (source = 'gfz') DESC
"""


def load_live():
    """Lit toutes les mesures en direct et le vrai Kp de la même période."""
    with psycopg.connect(DB_URL) as connection:
        rows = connection.execute(SELECT_LIVE).fetchall()
        if not rows:
            raise SystemExit("features_live est vide : lancer d'abord le direct (Kafka et Spark)")
        live = pd.DataFrame(rows, columns=["ts", *FEATURE_COLUMNS]).set_index("ts").astype(float)
        kp = connection.execute(SELECT_KP, [live.index[0].floor("3h").to_pydatetime()]).fetchall()
    return live, pd.Series(dict(kp), dtype=float)


def compare_features(live, history):
    """Une ligne par variable : moyennes, valeurs manquantes et part du direct hors des valeurs habituelles."""
    low, high = history.quantile(0.005), history.quantile(0.995)
    unusual = ((live < low) | (live > high)).sum() / live.notna().sum()
    return pd.DataFrame({
        "moyenne historique": history.mean(),
        "moyenne direct": live.mean(),
        "manquant %": live.isna().mean() * 100,
        "inhabituel %": unusual * 100,
    })


def live_error(live, kp, h):
    """Erreur moyenne du modèle et de la persistance, là où le vrai Kp est déjà connu."""
    slots = (live.index + pd.Timedelta(hours=h)).floor("3h")
    real = pd.Series(kp.reindex(slots).to_numpy(), index=live.index).dropna()
    if real.empty:
        return 0, None, None
    X = live.loc[real.index]
    predicted = load_model(f"kp_{h}h")[0].predict(X).clip(0, 9)
    return len(real), (real - predicted).abs().mean(), (real - X["kp_last"]).abs().mean()


if __name__ == "__main__":
    mlflow.set_tracking_uri(MLFLOW_URI)
    live, kp = load_live()
    print(f"Direct : {len(live)} lignes, du {live.index[0]} au {live.index[-1]} (UTC)\n")
    print(compare_features(live, load_data()[FEATURE_COLUMNS]).round(2).to_string())

    print("\nErreur en direct (points de Kp)")
    for h in TARGETS:
        count, model, persistence = live_error(live, kp, h)
        if count == 0:
            print(f"À {h} h : le vrai Kp n'est pas encore connu")
        else:
            print(f"À {h} h : modèle {model:.2f}, persistance {persistence:.2f} ({count} lignes)")
