"""Explique les prédictions du modèle avec SHAP : quelles variables ont compté ?"""
import mlflow
import pandas as pd

from libs.features import FEATURE_COLUMNS
from ml.train import MLFLOW_URI, TARGETS, load_data


def compute_shap(model, X):
    """Valeurs SHAP : une ligne par prédiction, une colonne par variable, plus « base »."""
    values = model.predict(X, pred_contrib=True)  # calcul SHAP intégré à LightGBM
    return pd.DataFrame(values, index=X.index, columns=FEATURE_COLUMNS + ["base"])


def explain_one(X, shap_values, ts, h):
    """Explique une prédiction, au format de la table prediction_explanations."""
    table = pd.DataFrame({
        "ts": ts,
        "horizon_h": h,
        "feature": FEATURE_COLUMNS,
        "feature_value": X.loc[ts, FEATURE_COLUMNS].to_numpy(dtype=float),
        "shap_value": shap_values.loc[ts, FEATURE_COLUMNS].to_numpy(dtype=float),
    })
    # Les variables qui ont le plus compté en premier
    return table.sort_values("shap_value", key=abs, ascending=False)


if __name__ == "__main__":
    mlflow.set_tracking_uri(MLFLOW_URI)
    df = load_data()
    X = df.loc[df["split"] == "test", FEATURE_COLUMNS]

    for h in TARGETS:
        model = mlflow.lightgbm.load_model(f"models:/kp_{h}h/latest")
        shap_values = compute_shap(model, X)

        print(f"\n=== Prévision à {h} h ===")
        print("Variables les plus importantes en général :")
        importance = shap_values[FEATURE_COLUMNS].abs().mean().sort_values(ascending=False)
        print(importance.head(5).round(2).to_string())

        # Exemple : la plus forte prédiction de la période de test
        pred = pd.Series(model.predict(X), index=X.index)
        ts = pred.idxmax()
        base = shap_values.loc[ts, "base"]
        print(f"\nExemple : le {ts}, Kp prédit = {pred[ts]:.2f} (départ : {base:.2f})")
        for row in explain_one(X, shap_values, ts, h).head(5).itertuples():
            print(f"  {row.feature} = {row.feature_value:.2f} -> {row.shap_value:+.2f}")