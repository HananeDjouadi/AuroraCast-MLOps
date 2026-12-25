"""Automatisation des données AuroraCast.

chargement_initial : une seule fois, à la main (bouton Trigger) -> tout l'historique
mise_a_jour        : tous les jours à 12 h, tout seul -> seulement les nouveautés
"""
from datetime import timedelta

import pendulum
from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

PROJET = "/opt/airflow/projet"
DBT = f"{PROJET}/warehouse/dbt"
# pandas, psycopg et dbt sont installés dans un environnement à part de celui d'Airflow
CHEMIN = "/home/airflow/pipeline/bin:/usr/local/bin:/usr/bin:/bin"


def creer_dag(nom, horaire, commande_kp, commande_omni, en_pause=False):
    with DAG(
        dag_id=nom,
        schedule=horaire,
        start_date=pendulum.datetime(2026, 12, 1, tz="Europe/Paris"),
        catchup=False,
        max_active_runs=1,
        is_paused_upon_creation=en_pause,
        default_args={"retries": 2, "retry_delay": timedelta(minutes=5)},
        tags=["auroracast"],
    ) as dag:

        def etape(task_id, commande, dossier=PROJET):
            return BashOperator(
                task_id=task_id, bash_command=commande, cwd=dossier,
                env={"PATH": CHEMIN}, append_env=True,
            )

        kp = etape("charger_kp", commande_kp)
        villes = etape("charger_villes", "python batch/load_locations.py")
        omni = etape("charger_vent_solaire", commande_omni)
        nettoyer = etape("dbt_run", "dbt run", DBT)
        verifier = etape("dbt_test", "dbt test", DBT)
        training_set = etape("creer_training_set", "python -m batch.build_training_set")

        [kp, villes, omni] >> nettoyer >> verifier >> training_set
    return dag


chargement_initial = creer_dag(
    "chargement_initial",
    horaire=None,
    commande_kp="python batch/load_kp.py",
    commande_omni="python batch/load_omni.py",
)

mise_a_jour = creer_dag(
    "mise_a_jour",
    horaire="0 12 * * *",
    # on supprime l'ancien fichier Kp pour retélécharger la dernière version
    commande_kp="rm -f data/raw/kp_gfz.txt && python batch/load_kp.py",
    # seulement les 4 derniers mois : le reste ne change plus
    commande_omni="python batch/load_omni.py --debut $(date -d '4 months ago' +%Y-%m)",
    en_pause=True,  # à activer une fois que chargement_initial est fini
)