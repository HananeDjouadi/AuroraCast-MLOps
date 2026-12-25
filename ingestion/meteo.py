"""Récupère chaque heure les nuages prévus (Open-Meteo) pour les villes de raw.locations."""
import os
import time
from datetime import datetime, timezone

import psycopg
import requests

DB_URL = os.getenv("INGESTION_DB_URL", "postgresql://ingestion_rw:ingestion@localhost:5433/auroracast")
URL = "https://api.open-meteo.com/v1/forecast"
HEURES = 48   # jusqu'où on regarde
PAUSE = 3600  # une lecture par heure


def lire_villes(conn):
    return conn.execute("SELECT location_id, lat, lon FROM raw.locations ORDER BY location_id").fetchall()


def telecharger(villes):
    """Une seule requête pour toutes les villes. Renvoie une prévision par ville, dans le même ordre."""
    reponse = requests.get(URL, timeout=60, params={
        "latitude": ",".join(str(lat) for _, lat, _ in villes),
        "longitude": ",".join(str(lon) for _, _, lon in villes),
        "hourly": "cloud_cover",
        "forecast_hours": HEURES,
        "timezone": "UTC",
    })
    reponse.raise_for_status()
    previsions = reponse.json()
    # avec une seule ville, Open-Meteo renvoie un objet au lieu d'une liste
    return previsions if isinstance(previsions, list) else [previsions]


def enregistrer(conn, villes, previsions, fait_a):
    """Ajoute les prévisions, ou remplace les anciennes par les plus récentes."""
    lignes = [
        (heure, ville[0], nuages, fait_a)
        for ville, prevision in zip(villes, previsions, strict=True)
        for heure, nuages in zip(prevision["hourly"]["time"], prevision["hourly"]["cloud_cover"])
    ]
    with conn.cursor() as cur:
        cur.executemany("""
            INSERT INTO raw.weather_forecast (ts, location_id, cloud_cover_pct, forecast_made_at)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (ts, location_id) DO UPDATE
            SET cloud_cover_pct = EXCLUDED.cloud_cover_pct,
                forecast_made_at = EXCLUDED.forecast_made_at, ingested_at = now()
        """, lignes)
    return len(lignes)


def main():
    while True:
        try:
            with psycopg.connect(DB_URL) as conn:
                villes = lire_villes(conn)
                fait_a = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
                n = enregistrer(conn, villes, telecharger(villes), fait_a)
            print(f"{len(villes)} villes : {n} prévisions enregistrées")
            time.sleep(PAUSE)
        except Exception as erreur:  # une panne ne doit pas arrêter la collecte
            print(f"erreur, nouvel essai dans 5 min ({erreur})")
            time.sleep(300)


if __name__ == "__main__":
    main()