"""Entraîne les modèles (Kp et probabilité de tempête) et les compare à la persistance."""
import io
import os
import sys

import lightgbm as lgb
import mlflow
import pandas as pd
import psycopg

from libs.features import FEATURE_COLUMNS

# Adresse de la base : compte ml_rw, qui lit tout et écrit seulement les prédictions
DB_URL = os.getenv("DB_URL", "postgresql://ml_rw:ml@localhost:5433/auroracast")
DATA_TABLE = "marts.training_set"  # la table préparée par Hanane
TARGETS = {1: "kp_target_1h", 3: "kp_target_3h"}  # horizon en heures : colonne cible

MLFLOW_URI = "sqlite:///data/mlflow.db"  # le « carnet » MLflow, sur ton PC
EXPERIMENT = "auroracast-kp"

STORM_KP = 5  # à partir de Kp = 5, c'est une tempête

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
    query = f"COPY (SELECT {', '.join(columns)} FROM {DATA_TABLE} ORDER BY ts) TO STDOUT (FORMAT csv, HEADER)"
    with psycopg.connect(DB_URL) as connection, connection.cursor().copy(query) as copy:
        file = io.BytesIO(b"".join(copy))
    df = pd.read_csv(file, parse_dates=["ts"], index_col="ts")
    return df.dropna(subset=["kp_last"])  # la persistance a besoin du dernier Kp


def recent_split(df):
    """Découpage pour le réentraînement : 6 derniers mois en test, 12 mois avant en validation, le reste en train."""
    test_start = df.index.max().normalize() - pd.DateOffset(months=6)
    valid_start = test_start - pd.DateOffset(months=12)
    df = df.copy()
    df["split"] = "train"
    df.loc[df.index >= valid_start, "split"] = "valid"
    df.loc[df.index >= test_start, "split"] = "test"
    return df


def mean_error(y_true, y_pred):
    """Erreur moyenne (MAE) : de combien de points de Kp on se trompe en moyenne."""
    return (y_true - y_pred).abs().mean()


def train_model(model, train, valid, y_train, y_valid):
    """Apprend sur train, et s'arrête quand l'erreur sur valid ne baisse plus."""
    model.fit(
        train[FEATURE_COLUMNS], y_train,
        eval_X=valid[FEATURE_COLUMNS], eval_y=y_valid,
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    return model


def compute_scores(name, y_true, y_pred):
    """Calcule l'erreur moyenne, puis l'erreur pendant les tempêtes (Kp >= 5)."""
    storm = y_true >= STORM_KP
    return {
        f"{name}_mae": mean_error(y_true, y_pred),
        f"{name}_mae_storms": mean_error(y_true[storm], y_pred[storm]),
    }


def compute_storm_scores(name, is_storm, alert):
    """detected : part des tempêtes annoncées. correct : part des alertes justes."""
    good_alerts = (is_storm & alert).sum()
    return {
        f"{name}_detected": good_alerts / is_storm.sum(),
        f"{name}_correct": good_alerts / max(alert.sum(), 1),
    }


def save_run(model, h, model_name, scores, example, periods):
    """Note tout dans MLflow : réglages, scores et modèle."""
    with mlflow.start_run(run_name=f"lightgbm_{model_name}"):
        mlflow.log_params(PARAMS)
        mlflow.log_params({"horizon_h": h, "data": DATA_TABLE, "best_iteration": model.best_iteration_})
        mlflow.log_params(periods)
        mlflow.log_metrics(scores)
        mlflow.lightgbm.log_model(
            model, name="model", registered_model_name=model_name, input_example=example,
        )

    print(f"\n{model_name} ({model.best_iteration_} arbres)")
    for name, value in scores.items():
        print(f"  {name:<24} {value:.2f}")


if __name__ == "__main__":
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    df = load_data()
    if "--recent" in sys.argv:
        df = recent_split(df)
    train = df[df["split"] == "train"]
    valid = df[df["split"] == "valid"]
    test = df[df["split"] == "test"]
    X_test = test[FEATURE_COLUMNS]
    example = X_test.astype(float).head(3)
    # Gardé avec le modèle : on ne le note jamais sur des dates qu'il a déjà vues
    periods = {"valid_start": valid.index[0], "test_start": test.index[0]}
    print(f"Apprend jusqu'au {train.index[-1]:%d/%m/%Y}, noté à partir du {test.index[0]:%d/%m/%Y}")

    for h, target in TARGETS.items():
        # Modèle 1 : la valeur du Kp
        model = train_model(
            lgb.LGBMRegressor(**PARAMS), train, valid, train[target], valid[target])
        pred = pd.Series(model.predict(X_test), index=test.index).clip(0, 9)
        scores = compute_scores("persistence", test[target], test["kp_last"])
        scores.update(compute_scores("lightgbm", test[target], pred))
        save_run(model, h, f"kp_{h}h", scores, example, periods)

        # Modèle 2 : la probabilité de tempête (Kp >= 5)
        model = train_model(
            lgb.LGBMClassifier(**PARAMS), train, valid,
            train[target] >= STORM_KP, valid[target] >= STORM_KP)
        proba = pd.Series(model.predict_proba(X_test)[:, 1], index=test.index)
        is_storm = test[target] >= STORM_KP
        scores = compute_storm_scores("persistence", is_storm, test["kp_last"] >= STORM_KP)
        scores.update(compute_storm_scores("lightgbm", is_storm, proba >= 0.5))
        save_run(model, h, f"storm_{h}h", scores, example, periods)