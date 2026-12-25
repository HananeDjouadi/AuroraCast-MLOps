"""Prédiction et suivi automatiques du modèle.

prediction_directe : toutes les 10 minutes, prédit avec les dernières mesures de features_live
suivi_modele       : tous les lundis à 13 h, après mise_a_jour
note le vrai Kp -> surveille, et réentraîne seulement s'il y a un problème.
Un nouveau modèle n'est jamais mis en production tout seul : un humain valide.
"""
import os

import pendulum
from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

DOSSIER = os.getenv("DOSSIER_ML", "/opt/airflow/ml")
CHEMIN = "/home/airflow/ml/bin:/usr/local/bin:/usr/bin:/bin"


def creer_dag(nom, horaire):
    return DAG(
        dag_id=nom,
        schedule=horaire,
        start_date=pendulum.datetime(2026, 12, 1, tz="Europe/Paris"),
        catchup=False,
        max_active_runs=1,
        is_paused_upon_creation=True,  # à activer une fois les modèles entraînés
        tags=["auroracast", "ml"],
    )


def etape(task_id, commande):
    return BashOperator(
        task_id=task_id, bash_command=commande, cwd=DOSSIER,
        env={"PATH": CHEMIN}, append_env=True,
    )


with creer_dag("prediction_directe", "*/10 * * * *"):
    etape("predire", "python -m ml.predict")

with creer_dag("suivi_modele", "0 13 * * 1"):
    vrai_kp = etape("noter_le_vrai_kp", "python -m monitoring.fill_observed")
    agent = etape("surveiller_et_reentrainer", "python -m agents.retraining_agent --sans-question")
    vrai_kp >> agent
