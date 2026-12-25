"""Télécharge le vent solaire historique (OMNI, NASA) et le charge dans RAW.

Exemples :
    python batch/load_omni.py --debut 2024-05 --fin 2024-05   (un seul mois, pour tester)
    python batch/load_omni.py                                 (tout, depuis 2015)
"""
import argparse
import os
from pathlib import Path

import pandas as pd
import psycopg
import requests

URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/monthly_1min/omni_min{mois}.asc"
DOSSIER = Path("data/raw/omni")
DB_URL = os.getenv("BATCH_DB_URL", "postgresql://batch_rw:batch@localhost:5433/auroracast")

# numéro de colonne dans le fichier OMNI -> (nom dans notre contrat, code "valeur manquante")
COLONNES = {
    13: ("bt_nt", 9999.99),
    14: ("bx_nt", 9999.99),
    17: ("by_nt", 9999.99),          # GSM
    18: ("bz_nt", 9999.99),          # GSM
    21: ("speed_kms", 99999.9),
    25: ("density_pcc", 999.99),
    26: ("temperature_k", 9999999.0),
}
PLASMA = ["speed_kms", "density_pcc", "temperature_k"]
MAG = ["bx_nt", "by_nt", "bz_nt", "bt_nt"]


def telecharger(mois):
    """Renvoie le fichier du mois, ou None si la NASA ne l'a pas encore publié."""
    fichier = DOSSIER / f"omni_min{mois:%Y%m}.asc"
    recent = pd.Timestamp.now() - mois.start_time < pd.Timedelta(days=120)
    if fichier.exists() and not recent:  # les mois récents sont encore complétés par la NASA
        return fichier
    reponse = requests.get(URL.format(mois=f"{mois:%Y%m}"), timeout=300)
    if reponse.status_code == 404:
        return None
    reponse.raise_for_status()
    DOSSIER.mkdir(parents=True, exist_ok=True)
    fichier.write_bytes(reponse.content)
    return fichier


def lire(fichier):
    """Renvoie une ligne par minute, avec les noms de colonnes du contrat."""
    brut = pd.read_csv(fichier, sep=r"\s+", header=None, usecols=[0, 1, 2, 3, *COLONNES])
    df = pd.DataFrame()
    # OMNI donne l'année, le jour de l'année (1 à 366), l'heure et la minute
    df["ts"] = (
        pd.to_datetime(brut[0].astype(str) + "-01-01")
        + pd.to_timedelta(brut[1] - 1, unit="D")
        + pd.to_timedelta(brut[2], unit="h")
        + pd.to_timedelta(brut[3], unit="min")
    )
    for numero, (nom, manquant) in COLONNES.items():
        df[nom] = brut[numero].astype(float).where(brut[numero] < manquant)
    return df


def charger(conn, df, table, colonnes):
    df = df[["ts", *colonnes]].dropna(how="all", subset=colonnes)
    noms = ", ".join(colonnes)
    with conn.cursor() as cur:
        cur.execute(f"CREATE TEMP TABLE tmp AS SELECT ts, {noms} FROM {table} LIMIT 0")
        with cur.copy(f"COPY tmp (ts, {noms}) FROM STDIN (FORMAT csv)") as copy:
            copy.write(df.to_csv(index=False, header=False))
        maj = ", ".join(f"{c} = EXCLUDED.{c}" for c in colonnes)
        # relancer le script ne crée pas de doublons : on met à jour
        cur.execute(f"""
            INSERT INTO {table} (ts, {noms}, source)
            SELECT ts, {noms}, 'omni' FROM tmp
            ON CONFLICT (ts, source) DO UPDATE SET {maj}
        """)
        cur.execute("DROP TABLE tmp")
    return len(df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--debut", default="2015-01")
    parser.add_argument("--fin", default=f"{pd.Timestamp.now():%Y-%m}")
    args = parser.parse_args()

    with psycopg.connect(DB_URL) as conn:
        for mois in pd.period_range(args.debut, args.fin, freq="M"):
            fichier = telecharger(mois)
            if fichier is None:
                print(f"{mois} : pas encore publié")
                continue
            df = lire(fichier)
            n_plasma = charger(conn, df, "raw.solar_wind_plasma", PLASMA)
            n_mag = charger(conn, df, "raw.solar_wind_mag", MAG)
            conn.commit()  # chaque mois est enregistré : on peut arrêter et reprendre
            print(f"{mois} : {n_plasma} lignes plasma, {n_mag} lignes mag")