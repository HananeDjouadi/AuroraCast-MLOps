"""Rapport de dérive : les données récentes ressemblent-elles à celles de l'entraînement ?"""
import sys

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

DATA_PATH = "data/fake_training_set.csv"  # à remplacer par les vraies données
REPORT_PATH = "data/drift_report.html"
RECENT_DAYS = 90       # la période récente à vérifier
COLUMN_THRESHOLD = 0.3  # au-dessus, une variable a « dérivé »
ALERT_SHARE = 0.3      # alerte si au moins 30 % des variables ont dérivé

# Les variables surveillées (pas l'heure ni le mois : ils changent toujours, c'est normal)
COLUMNS = [
    "speed_mean_30m", "density_mean_30m", "bz_mean_30m", "bz_min_30m", "bt_mean_30m",
    "pdyn_npa", "ey_mvm", "bz_mean_1h", "bz_min_1h", "speed_max_3h",
    "kp_last", "kp_trend_6h", "kp_lag_24h", "storms_7d",
]


def load_periods():
    """Renvoie les données d'entraînement (référence) et les données récentes."""
    df = pd.read_csv(DATA_PATH, usecols=["ts", "split"] + COLUMNS, parse_dates=["ts"], index_col="ts")
    df = df.dropna()
    reference = df.loc[df["split"] == "train", COLUMNS]
    recent = df.loc[df.index > df.index.max() - pd.DateOffset(days=RECENT_DAYS), COLUMNS]
    return reference, recent


def simulate_drift(recent):
    """Change exprès les données récentes, pour vérifier que l'alerte marche."""
    recent = recent.copy()
    recent["speed_mean_30m"] += 150  # vent plus rapide
    recent["speed_max_3h"] += 150
    recent["pdyn_npa"] *= 1.8
    recent["ey_mvm"] *= 1.8
    recent["kp_last"] = (recent["kp_last"] + 1.5).clip(upper=9)
    return recent


def compute_drift(reference, recent):
    """Compare les deux périodes, enregistre le rapport et renvoie le score de chaque variable."""
    preset = DataDriftPreset(num_method="wasserstein", num_threshold=COLUMN_THRESHOLD, drift_share=ALERT_SHARE)
    result = Report([preset]).run(current_data=recent, reference_data=reference)
    result.save_html(REPORT_PATH)
    scores = {
        metric["config"]["column"]: float(metric["value"])
        for metric in result.dict()["metrics"] if "column" in metric["config"]
    }
    return pd.Series(scores).sort_values(ascending=False)


if __name__ == "__main__":
    reference, recent = load_periods()
    if "--test" in sys.argv:
        recent = simulate_drift(recent)

    scores = compute_drift(reference, recent)
    drifted = scores[scores > COLUMN_THRESHOLD]

    print("Variables qui ont le plus changé (0 = identique) :")
    print(scores.head(5).round(2).to_string())
    print(f"\nVariables en dérive : {len(drifted)} sur {len(scores)}")
    print("ALERTE : les données ont changé" if len(drifted) / len(scores) >= ALERT_SHARE else "OK : pas d'alerte")
    print("Rapport :", REPORT_PATH)