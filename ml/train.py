"""Entraîne le modèle de prévision du Kp et le compare à la persistance."""
import pandas as pd

from libs.features import FEATURE_COLUMNS

DATA_PATH = "data/fake_training_set.csv"  # à remplacer par les vraies données
TARGETS = {1: "kp_target_1h", 3: "kp_target_3h"}  # horizon en heures : colonne cible


def load_data():
    """Lit la table d'entraînement, avec seulement les colonnes utiles."""
    columns = ["ts"] + FEATURE_COLUMNS + list(TARGETS.values()) + ["split"]
    df = pd.read_csv(DATA_PATH, usecols=columns, parse_dates=["ts"], index_col="ts")
    return df.dropna(subset=["kp_last"])  # la persistance a besoin du dernier Kp


def mean_error(y_true, y_pred):
    """Erreur moyenne (MAE) : de combien de points de Kp on se trompe en moyenne."""
    return (y_true - y_pred).abs().mean()


if __name__ == "__main__":
    df = load_data()
    test = df[df["split"] == "test"]
    print("Lignes de test :", len(test))

    for h, target in TARGETS.items():
        storms = test[test[target] >= 5]
        error = mean_error(test[target], test["kp_last"])
        error_storms = mean_error(storms[target], storms["kp_last"])
        print(f"Persistance à {h} h : erreur = {error:.2f} | pendant les tempêtes = {error_storms:.2f}")