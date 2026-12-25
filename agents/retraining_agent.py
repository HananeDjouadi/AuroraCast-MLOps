"""Agent de réentraînement : surveille, réentraîne si besoin, et demande ton accord."""
import os
import subprocess
import sys
from typing import TypedDict

import mlflow
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from libs.features import FEATURE_COLUMNS
from ml.promote import review
from ml.storm_threshold import update_thresholds
from ml.train import MLFLOW_URI, TARGETS, load_data
from monitoring.model_error import ALERT_RATIO, expected_error, load_recent

# Evidently est installé à part, dans venv-monitoring
MONITORING_PYTHON = os.getenv("MONITORING_PYTHON", "../venv-monitoring/bin/python")


class State(TypedDict, total=False):
    """Ce que l'agent retient d'une étape à l'autre."""
    test: bool          # mode test : on simule une dérive
    problems: list      # ce qui ne va pas
    candidates: dict    # nouveaux modèles proposés : nom -> version
    approved: bool      # réponse de l'humain


def run(command):
    """Lance un programme et renvoie ce qu'il affiche. S'il plante, l'agent s'arrête."""
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"Échec de {' '.join(command)} :\n{result.stderr[-1000:]}")
    return result.stdout


def watch(state):
    """1. Regarde si les données ont dérivé et si le modèle se trompe plus qu'avant."""
    print("1. Surveillance...")
    problems = []

    command = [MONITORING_PYTHON, "-m", "monitoring.drift_report"]
    if "ALERTE" in run(command + (["--test"] if state["test"] else [])):
        problems.append("les données ont dérivé")

    recent = load_recent()
    for h in TARGETS:
        rows = recent[recent["horizon_h"] == h]
        error = (rows["kp_pred"] - rows["kp_observed"]).abs().mean()
        if error > ALERT_RATIO * expected_error(h):
            problems.append(f"l'erreur à {h} h est trop grande ({error:.2f})")

    print("   Problèmes :", ", ".join(problems) or "aucun")
    return {"problems": problems}


def retrain(state):
    """2. Réentraîne les modèles."""
    print("2. Réentraînement (environ 30 secondes)...")
    run([sys.executable, "-m", "ml.train"])
    return {}


def compare(state):
    """3. Compare les nouveaux modèles à ceux en production."""
    print("3. Comparaison :")
    client = mlflow.MlflowClient()
    test = load_data().query("split == 'test'")
    candidates = {}
    for h, target in TARGETS.items():
        for name in (f"kp_{h}h", f"storm_{h}h"):
            version = review(client, name, test[FEATURE_COLUMNS], test[target])
            if version is None and state["test"]:  # en test, on propose quand même
                version = int(client.get_model_version_by_alias(name, "staging").version)
            if version:
                candidates[name] = version
    return {"candidates": candidates}


def ask_human(state):
    """4. S'arrête et attend la réponse d'un humain."""
    return {"approved": interrupt(state["candidates"])}


def deploy(state):
    """5. Met les modèles acceptés en production."""
    client = mlflow.MlflowClient()
    for name, version in state["candidates"].items():
        client.set_registered_model_alias(name, "production", version)
        print(f"5. {name} v{version} est maintenant en production")
    update_thresholds()  # chaque modèle de tempête a son propre seuil d'alerte
    return {}


def build_agent():
    """Relie les étapes entre elles."""
    graph = StateGraph(State)
    for step in (watch, retrain, compare, ask_human, deploy):
        graph.add_node(step.__name__, step)
    graph.add_edge(START, "watch")
    graph.add_conditional_edges("watch", lambda s: "retrain" if s["problems"] else END)
    graph.add_edge("retrain", "compare")
    graph.add_conditional_edges("compare", lambda s: "ask_human" if s["candidates"] else END)
    graph.add_conditional_edges("ask_human", lambda s: "deploy" if s["approved"] else END)
    graph.add_edge("deploy", END)
    return graph.compile(checkpointer=InMemorySaver())


if __name__ == "__main__":
    mlflow.set_tracking_uri(MLFLOW_URI)
    agent = build_agent()
    config = {"configurable": {"thread_id": "retraining"}}

    result = agent.invoke({"test": "--test" in sys.argv}, config)
    if "__interrupt__" in result:
        print("4. L'agent propose :", ", ".join(f"{n} v{v}" for n, v in result["candidates"].items()))
        if "--sans-question" in sys.argv:  # lancé par Airflow : personne ne peut répondre
            print("   À valider sur le PC avec : python -m ml.promote --valider")
            sys.exit()
        answer = input("   Mettre en production ? (oui/non) : ")
        result = agent.invoke(Command(resume=answer.strip().lower() == "oui"), config)
        if not result["approved"]:
            print("5. Refusé : la production ne change pas")
    print("Terminé.")