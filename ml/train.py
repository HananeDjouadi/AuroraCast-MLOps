"""Entraîne le modèle de prévision du Kp et le compare à la persistance."""
import lightgbm as lgb
import mlflow
import pandas as pd

from libs.features import FEATURE_COLUMNS

DATA_PATH = "data/fake_training_set.csv"  # à remplacer par les vraies données
TARGETS = {1: "kp_target_1h", 3: "kp_target_3h"}  # horizon en heures : colonne cible

MLFLOW_URI = "sqlite:///data/mlflow.db"  # le « carnet » MLflow, sur ton PC
EXPERIMENT = "auroracast-kp"

PARAMS = {
    "n_estimators": 1000,   # nombre maximum d'arbres
    "learning_rate": 0.05,  # chaque arbre corrige un petit peu
    "num_leaves": 31,       # taille maximale d'un arbre
    "random_state": 42,     # même résultat à chaque lancement
    "verbose": -1,          # pas de messages techniques
}


def load_data():
    """Lit la table d'entraînement, avec seulement les colonnes utiles."""
    columns = ["ts"] + FEATURE_COLUMNS + list(TARGETS.values()) + ["split"]
    df = pd.read_csv(DATA_PATH, usecols=columns, parse_dates=["ts"], index_col="ts")
    return df.dropna(subset=["kp_last"])  # la persistance a besoin du dernier Kp


def mean_error(y_true, y_pred):
    """Erreur moyenne (MAE) : de combien de points de Kp on se trompe en moyenne."""
    return (y_true - y_pred).abs().mean()


def train_model(train, valid, target):
    """Apprend sur train, et s'arrête quand l'erreur sur valid ne baisse plus."""
    model = lgb.LGBMRegressor(**PARAMS)
    model.fit(
        train[FEATURE_COLUMNS], train[target],
        eval_X=valid[FEATURE_COLUMNS], eval_y=valid[target],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    return model


def compute_scores(name, y_true, y_pred):
    """Calcule l'erreur moyenne, puis l'erreur pendant les tempêtes (Kp >= 5)."""
    storm = y_true >= 5
    return {
        f"{name}_mae": mean_error(y_true, y_pred),
        f"{name}_mae_storms": mean_error(y_true[storm], y_pred[storm]),
    }


if __name__ == "__main__":
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    df = load_data()
    train = df[df["split"] == "train"]
    valid = df[df["split"] == "valid"]
    test = df[df["split"] == "test"]

    for h, target in TARGETS.items():
        with mlflow.start_run(run_name=f"lightgbm_{h}h"):
            model = train_model(train, valid, target)
            pred = pd.Series(model.predict(test[FEATURE_COLUMNS]), index=test.index).clip(0, 9)

            scores = compute_scores("persistence", test[target], test["kp_last"])
            scores.update(compute_scores("lightgbm", test[target], pred))

            # On note tout dans MLflow : réglages, scores et modèle
            mlflow.log_params(PARAMS)
            mlflow.log_params({"horizon_h": h, "data": DATA_PATH, "best_iteration": model.best_iteration_})
            mlflow.log_metrics(scores)
            mlflow.lightgbm.log_model(
                model, name="model",
                registered_model_name=f"kp_{h}h",
                input_example=test[FEATURE_COLUMNS].astype(float).head(3),
            )

        print(f"Prévision à {h} h ({model.best_iteration_} arbres)")
        for name, value in scores.items():
            print(f"  {name:<24} {value:.2f}")