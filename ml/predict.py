"""Prédit le Kp et le risque de tempête, avec l'explication, au format des tables d'Esra."""
import mlflow
import pandas as pd

from libs.features import FEATURE_COLUMNS
from ml.explain import compute_shap, explain_one
from ml.train import MLFLOW_URI, TARGETS, load_data


def load_latest_features():
    """Prend la dernière ligne connue. Plus tard, elle viendra de la table features_live."""
    return load_data()[FEATURE_COLUMNS].tail(1)


def load_model(name):
    """Charge la dernière version d'un modèle depuis MLflow. Renvoie le modèle et son numéro."""
    versions = mlflow.MlflowClient().search_model_versions(f"name = '{name}'")
    version = max(int(v.version) for v in versions)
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
            "kp_observed": None,  # rempli plus tard, quand le vrai Kp sera connu
        })
        explanations.append(explain_one(X, compute_shap(kp_model, X), ts, h))

    return pd.DataFrame(predictions), pd.concat(explanations, ignore_index=True)


if __name__ == "__main__":
    mlflow.set_tracking_uri(MLFLOW_URI)
    predictions, explanations = predict(load_latest_features())

    predictions.to_csv("data/fake_predictions.csv", index=False)
    explanations.to_csv("data/fake_prediction_explanations.csv", index=False)

    print("Prédictions :")
    print(predictions.to_string(index=False, float_format="%.2f"))
    print("\nLes 3 raisons principales, par horizon :")
    print(explanations.groupby("horizon_h").head(3).to_string(index=False, float_format="%.2f"))