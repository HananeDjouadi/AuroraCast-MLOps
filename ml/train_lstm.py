"""Entraîne un LSTM, pour le comparer à LightGBM sur les mêmes dates."""
import mlflow
import numpy as np
import pandas as pd
import torch
from torch import nn

from libs.features import FEATURE_COLUMNS
from ml.train import DATA_TABLE, EXPERIMENT, MLFLOW_URI, TARGETS, compute_scores, load_data

# La série que le LSTM lit : les 6 dernières heures, un point toutes les 10 min
SERIES = ["speed_mean_30m", "density_mean_30m", "bz_mean_30m", "bt_mean_30m", "kp_last"]
STEPS = 36
INPUTS = len(SERIES) + 1  # les 5 mesures, plus une colonne qui dit s'il y avait un trou

PARAMS = {
    "hidden_size": 32,      # taille de la mémoire du LSTM
    "learning_rate": 0.002,
    "batch_size": 256,      # nombre d'exemples lus à la fois
    "max_epochs": 20,       # nombre maximum de passages sur les données
    "patience": 3,          # on arrête après 3 passages sans progrès
}


class KpLSTM(nn.Module):
    """Lit la série dans l'ordre, puis donne un Kp."""

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(INPUTS, PARAMS["hidden_size"], batch_first=True)
        self.output = nn.Linear(PARAMS["hidden_size"], 1)

    def forward(self, x):
        memory, _ = self.lstm(x)
        return self.output(memory[:, -1]).squeeze(1)  # on garde la mémoire finale


def make_sequences(df):
    """Pour chaque instant, prend les 36 derniers points. Renvoie les séries et leurs dates."""
    is_train = df["split"] == "train"
    mean, std = df.loc[is_train, SERIES].mean(), df.loc[is_train, SERIES].std()
    series = ((df[SERIES] - mean) / std).asfreq("10min")  # une ligne toutes les 10 min, même absente

    # Un trou est rempli avec la dernière mesure connue (jamais la suivante : ce serait le futur)
    missing = series.isna().mean(axis=1)
    values = series.ffill().fillna(0).assign(missing=missing).to_numpy(dtype="float32")

    X = np.lib.stride_tricks.sliding_window_view(values, STEPS, axis=0).transpose(0, 2, 1)
    end = series.index[STEPS - 1:]
    ok = end.isin(df.index)  # on prédit seulement aux dates de la table
    return X[ok], end[ok]


def predict(model, X):
    """Prédit par paquets, pour ne pas remplir la mémoire du PC."""
    model.eval()
    with torch.no_grad():
        return np.concatenate([
            model(torch.from_numpy(X[i:i + 4096].copy())).numpy() for i in range(0, len(X), 4096)
        ])


def train_network(model, X_train, y_train, X_valid, y_valid):
    """Apprend sur train, et garde la version qui a la plus petite erreur sur valid."""
    optimizer = torch.optim.Adam(model.parameters(), lr=PARAMS["learning_rate"])
    best_error, best_weights, waiting = float("inf"), None, 0

    for epoch in range(1, PARAMS["max_epochs"] + 1):
        model.train()
        order = np.random.permutation(len(X_train))
        for i in range(0, len(order), PARAMS["batch_size"]):
            batch = order[i:i + PARAMS["batch_size"]]
            pred = model(torch.from_numpy(X_train[batch]))
            loss = nn.functional.mse_loss(pred, torch.from_numpy(y_train[batch]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        error = np.mean((predict(model, X_valid) - y_valid) ** 2)
        print(f"  passage {epoch:>2} : erreur sur valid = {error:.3f}")
        if error < best_error:
            best_error, waiting = error, 0
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waiting += 1
            if waiting == PARAMS["patience"]:
                break

    model.load_state_dict(best_weights)
    return model


def run_experiment(name, model_class):
    """Entraîne un réseau par horizon et note les scores dans MLflow."""
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    df = load_data()
    X, dates = make_sequences(df)
    df = df.loc[dates]
    train = np.flatnonzero(df["split"] == "train")[::6]  # 1 exemple par heure, pour aller plus vite
    valid = np.flatnonzero(df["split"] == "valid")
    test = np.flatnonzero(df["split"] == "test")
    print("Exemples : train", len(train), "| valid", len(valid), "| test", len(test))

    for h, target in TARGETS.items():
        np.random.seed(42)
        torch.manual_seed(42)
        print(f"\n{name} à {h} h")
        y = df[target].to_numpy(dtype="float32")
        model = train_network(model_class(), X[train], y[train], X[valid], y[valid])

        y_test = df[target].iloc[test]
        pred = pd.Series(predict(model, X[test]), index=y_test.index).clip(0, 9)
        scores = compute_scores("persistence", y_test, df["kp_last"].iloc[test])
        # LightGBM est noté exactement sur les mêmes dates
        lightgbm = mlflow.lightgbm.load_model(f"models:/kp_{h}h/latest")
        pred_lightgbm = lightgbm.predict(df[FEATURE_COLUMNS].iloc[test]).clip(0, 9)
        scores.update(compute_scores("lightgbm", y_test, pred_lightgbm))
        scores.update(compute_scores(name, y_test, pred))

        with mlflow.start_run(run_name=f"{name}_{h}h"):
            mlflow.log_params({**PARAMS, "horizon_h": h, "data": DATA_TABLE, "steps": STEPS})
            mlflow.log_metrics(scores)

        for score, value in scores.items():
            print(f"  {score:<24} {value:.2f}")


if __name__ == "__main__":
    run_experiment("lstm", KpLSTM)