"""Compare le nouveau modèle à celui en production. Un humain valide le remplacement."""
import sys

import mlflow
from mlflow.exceptions import MlflowException

from libs.features import FEATURE_COLUMNS
from ml.storm_threshold import model_periods, update_thresholds
from ml.train import MLFLOW_URI, STORM_KP, TARGETS, load_data


def model_error(name, version, X, y):
    """Erreur d'un modèle sur les données X (plus petit = meilleur)."""
    model = mlflow.lightgbm.load_model(f"models:/{name}/{version}")
    if name.startswith("storm"):
        # Écart entre la probabilité annoncée et la réalité (score de Brier)
        return ((model.predict_proba(X)[:, 1] - (y >= STORM_KP)) ** 2).mean()
    return (model.predict(X).clip(0, 9) - y).abs().mean()


def production_version(client, name):
    """Numéro du modèle en production, ou None s'il n'y en a pas encore."""
    try:
        return int(client.get_model_version_by_alias(name, "production").version)
    except MlflowException:
        return None


def review(client, name, df, target):
    """Met le dernier modèle en « staging » et dit s'il mérite de passer en production."""
    new = max(int(v.version) for v in client.search_model_versions(f"name = '{name}'"))
    client.set_registered_model_alias(name, "staging", new)
    current = production_version(client, name)

    if current == new:
        print(f"{name} : v{new} est déjà en production")
        return None
    # Comparaison juste : seulement des dates qu'aucun des deux modèles n'a vues
    start = max(model_periods(client, name, v)[1] for v in (new, current) if v)
    unseen = df[df.index >= start]
    X, y = unseen[FEATURE_COLUMNS], unseen[target]
    new_error = model_error(name, new, X, y)
    if current is None:
        print(f"{name} : v{new} (erreur {new_error:.3f}), rien en production -> à valider")
        return new
    current_error = model_error(name, current, X, y)
    better = new_error < current_error
    print(f"{name} : depuis le {start:%d/%m/%Y}, v{new} (erreur {new_error:.3f}) contre v{current} en production "
          f"(erreur {current_error:.3f}) -> {'à valider' if better else 'on garde v' + str(current)}")
    return new if better else None


if __name__ == "__main__":
    mlflow.set_tracking_uri(MLFLOW_URI)
    client = mlflow.MlflowClient()
    df = load_data()

    for h, target in TARGETS.items():
        for name in (f"kp_{h}h", f"storm_{h}h"):
            version = review(client, name, df, target)
            if version and "--valider" in sys.argv:
                client.set_registered_model_alias(name, "production", version)
                print(f"  {name} v{version} passe en production")

    if "--valider" in sys.argv:
        update_thresholds()  # chaque modèle de tempête a son propre seuil d'alerte
    else:
        print("\nRien n'a changé en production. Pour accepter : python -m ml.promote --valider")
