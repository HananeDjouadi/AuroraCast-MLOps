"""Agent Données : vérifie que les données sont fraîches et complètes, répare si possible, sinon alerte.

Exemples (à la racine du projet) :
    python -m agents.data_agent          vérifie, et répare si besoin
    python -m agents.data_agent --test   fait comme si on était demain, sans rien réparer
"""
import os
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import TypedDict

import psycopg
from langgraph.graph import END, START, StateGraph

DB_URL = os.getenv("BATCH_DB_URL", "postgresql://batch_rw:batch@localhost:5433/auroracast")

DIRECT = "docker compose up -d, puis docker compose logs --tail 30 producer spark"
METEO = "docker compose up -d, puis docker compose logs --tail 30 meteo"

# nom -> (requête qui donne la dernière date, âge maximum en heures, réparable par l'agent ?, conseil)
FRAICHEUR = {
    "vent solaire en direct": (
        "SELECT max(ts) FROM raw.solar_wind_plasma WHERE source = 'noaa_live'", 1, False, DIRECT),
    "champ magnétique en direct": (
        "SELECT max(ts) FROM raw.solar_wind_mag WHERE source = 'noaa_live'", 1, False, DIRECT),
    # le filtre ignore les lignes du rejeu de mai 2024
    "features en direct": (
        "SELECT max(computed_at) FROM marts.features_live WHERE ts > now() - interval '2 days'",
        1, False, DIRECT),
    "météo": (
        "SELECT max(forecast_made_at) FROM raw.weather_forecast", 3, False, METEO),
    # un Kp couvre 3 h et n'est publié qu'à la fin : jusqu'à 6 h d'âge, c'est normal
    "Kp": (
        "SELECT max(ts) FROM raw.kp_observed", 9, True, "le site du GFZ est peut-être en panne"),
    # la NASA publie OMNI avec plusieurs semaines de retard
    "historique OMNI": (
        "SELECT max(ts) FROM staging.stg_solar_wind_1min", 24 * 45, True,
        "la NASA n'a peut-être pas encore publié la suite"),
}

# part des 3 dernières heures de mesures où la vitesse et le Bz sont tous les deux présents
COMPLETUDE = """
    SELECT count(*) / 180.0
    FROM raw.solar_wind_plasma p JOIN raw.solar_wind_mag m USING (ts, source)
    WHERE source = 'noaa_live' AND speed_kms IS NOT NULL AND bz_nt IS NOT NULL
      AND ts > (SELECT max(ts) FROM raw.solar_wind_mag WHERE source = 'noaa_live') - interval '3 hours'
"""
COMPLETUDE_MIN = 0.7


class State(TypedDict, total=False):
    """Ce que l'agent retient d'une étape à l'autre."""
    test: bool        # mode test : on fait comme si on était demain
    problemes: list   # ce qui ne va pas : {"nom", "detail", "reparable", "conseil"}
    repare: bool      # l'agent a déjà essayé de réparer
    statut: str       # "ok" ou "alerte" : c'est ce que lira l'agent manager


def controler(state):
    """1. Regarde l'âge de chaque donnée et compte les mesures manquantes."""
    print("1. Contrôle des données")
    avance = timedelta(days=1) if state.get("test") else timedelta(0)
    problemes = []

    def noter(nom, ok, detail, reparable, conseil):
        print(f"   {'OK      ' if ok else 'PROBLÈME'} {nom} : {detail}")
        if not ok:
            problemes.append({"nom": nom, "detail": detail, "reparable": reparable, "conseil": conseil})

    with psycopg.connect(DB_URL) as conn:
        maintenant = conn.execute("SELECT now() AT TIME ZONE 'utc'").fetchone()[0] + avance
        for nom, (sql, age_max, reparable, conseil) in FRAICHEUR.items():
            derniere = conn.execute(sql).fetchone()[0]
            if derniere is None:
                noter(nom, False, "aucune donnée", reparable, conseil)
                continue
            age = (maintenant - derniere).total_seconds() / 3600
            texte = f"{age * 60:.0f} min" if age < 2 else f"{age:.0f} h" if age < 72 else f"{age / 24:.0f} jours"
            noter(nom, age <= age_max, f"dernière donnée il y a {texte}", reparable, conseil)

        part = float(conn.execute(COMPLETUDE).fetchone()[0])
        noter("mesures complètes", part >= COMPLETUDE_MIN, f"{part:.0%} des 3 dernières heures", False,
              "le satellite a des trous : prévisions moins fiables pour l'instant")
    return {"problemes": problemes}


def choisir(state):
    """Décide de la suite : réparer (une seule fois), ou passer au bilan."""
    if any(p["reparable"] for p in state["problemes"]) and not state.get("repare"):
        return "reparer"
    return "bilan"


def reparer(state):
    """2. Recharge l'historique et refait le nettoyage, puis on contrôle à nouveau."""
    print("2. Réparation : rechargement de l'historique (quelques minutes)")
    if state.get("test"):
        print("   Mode test : rien n'est lancé")
        return {"repare": True}

    noms = {p["nom"] for p in state["problemes"]}
    commandes = []
    if "Kp" in noms:
        Path("data/raw/kp_gfz.txt").unlink(missing_ok=True)  # pour retélécharger la dernière version
        commandes.append(([sys.executable, "batch/load_kp.py"], "."))
    if "historique OMNI" in noms:
        debut = (date.today() - timedelta(days=120)).strftime("%Y-%m")
        commandes.append(([sys.executable, "batch/load_omni.py", "--debut", debut], "."))
    commandes += [(["dbt", "run"], "warehouse/dbt"), (["dbt", "test"], "warehouse/dbt")]

    for commande, dossier in commandes:
        resultat = subprocess.run(commande, cwd=dossier, capture_output=True, text=True)
        nom = " ".join(commande[-2:] if commande[0] == "dbt" else commande[1:])
        if resultat.returncode != 0:
            print(f"   Échec de {nom} :\n{(resultat.stderr or resultat.stdout)[-500:]}")
            break
        print(f"   Fait : {nom}")
    return {"repare": True}


def bilan(state):
    """3. Dit si tout va bien, ou ce qu'un humain doit faire."""
    if not state["problemes"]:
        print("3. Bilan : tout va bien")
        return {"statut": "ok"}
    print("3. Bilan : ALERTE")
    for p in state["problemes"]:
        print(f"   - {p['nom']} ({p['detail']}) -> {p['conseil']}")
    return {"statut": "alerte"}


def build_agent():
    """Relie les étapes entre elles."""
    graph = StateGraph(State)
    for etape in (controler, reparer, bilan):
        graph.add_node(etape.__name__, etape)
    graph.add_edge(START, "controler")
    graph.add_conditional_edges("controler", choisir, ["reparer", "bilan"])
    graph.add_edge("reparer", "controler")
    graph.add_edge("bilan", END)
    return graph.compile()


if __name__ == "__main__":
    resultat = build_agent().invoke({"test": "--test" in sys.argv})
    if resultat["statut"] == "alerte":
        sys.exit(1)  # la tâche devient rouge dans Airflow