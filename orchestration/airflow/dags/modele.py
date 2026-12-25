"""Suivi automatique du modèle.

suivi_modele : tous les lundis à 13 h, après mise_a_jour
prédit -> note le vrai Kp -> surveille, et réentraîne seulement s'il y a un problème.
Un nouveau modèle n'est jamais mis en production tout seul : un humain valide.
"""
import os

import pendulum
from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

DOSSIER = os.getenv("DOSSIER_ML", "/opt/airflow/ml")
CHEMIN = "/home/airflow/ml/bin:/usr/local/bin:/usr/bin:/bin"

with DAG(
    dag_id="suivi_modele",
    schedule="0 13 * * 1",
    start_date=pendulum.datetime(2026, 12, 1, tz="Europe/Paris"),
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=True,  # à activer une fois les modèles entraînés
    tags=["auroracast", "ml"],
):
    def etape(task_id, commande):
        return BashOperator(
            task_id=task_id, bash_command=commande, cwd=DOSSIER,
            env={"PATH": CHEMIN}, append_env=True,
        )

    predire = etape("predire", "python -m ml.predict")
    vrai_kp = etape("noter_le_vrai_kp", "python -m monitoring.fill_observed")
    agent = etape("surveiller_et_reentrainer", "python -m agents.retraining_agent --sans-question")

    predire >> vrai_kp >> agent
