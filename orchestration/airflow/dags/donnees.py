"""Surveillance des données : toutes les heures, l'agent Données contrôle, répare si possible, sinon alerte.

Vert  : tout va bien.
Rouge : un humain doit regarder, le conseil est écrit dans les logs de la tâche.
"""
import pendulum
from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

with DAG(
    dag_id="surveillance_donnees",
    schedule="30 * * * *",  # à la demie de chaque heure, pour ne pas gêner mise_a_jour à 12 h
    start_date=pendulum.datetime(2026, 12, 1, tz="Europe/Paris"),
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=True,  # à activer quand l'historique est chargé et le direct allumé
    tags=["auroracast"],
):
    BashOperator(
        task_id="agent_donnees",
        bash_command="python -m agents.data_agent",
        cwd="/opt/airflow/projet",
        env={"PATH": "/home/airflow/pipeline/bin:/usr/local/bin:/usr/bin:/bin"},
        append_env=True,
    )