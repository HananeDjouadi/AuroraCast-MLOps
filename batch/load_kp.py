"""Télécharge l'historique du Kp (GFZ Potsdam) et le charge dans raw.kp_observed."""
import os
from pathlib import Path

import pandas as pd
import psycopg
import requests

URL = "https://kp.gfz.de/app/files/Kp_ap_since_1932.txt"
FICHIER = Path("data/raw/kp_gfz.txt")
DB_URL = os.getenv("BATCH_DB_URL", "postgresql://batch_rw:batch@localhost:5433/auroracast")


def telecharger():
    if FICHIER.exists():
        print("Fichier déjà présent, pas de téléchargement")
        return
    print("Téléchargement du Kp...")
    reponse = requests.get(URL, timeout=120)
    reponse.raise_for_status()
    FICHIER.parent.mkdir(parents=True, exist_ok=True)
    FICHIER.write_bytes(reponse.content)


def lire(fichier):
    """Renvoie un tableau ts (début du créneau de 3 h), kp."""
    df = pd.read_csv(
        fichier, sep=r"\s+", comment="#", header=None,
        usecols=[0, 1, 2, 3, 7], names=["year", "month", "day", "hour", "kp"],
    )
    df["ts"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df = df[df["kp"] >= 0]  # GFZ écrit -1 quand la valeur manque
    return df[["ts", "kp"]]


def charger(df):
    with psycopg.connect(DB_URL) as conn, conn.cursor() as cur:
        cur.execute("CREATE TEMP TABLE tmp_kp (ts TIMESTAMP, kp DOUBLE PRECISION)")
        with cur.copy("COPY tmp_kp (ts, kp) FROM STDIN") as copy:
            for ts, kp in df.itertuples(index=False):
                copy.write_row((ts.to_pydatetime(), kp))
        # relancer le script ne crée pas de doublons : on met à jour
        cur.execute("""
            INSERT INTO raw.kp_observed (ts, kp, source)
            SELECT ts, kp, 'gfz' FROM tmp_kp
            ON CONFLICT (ts, source) DO UPDATE SET kp = EXCLUDED.kp
        """)
    print(f"{len(df)} lignes chargées, de {df['ts'].min()} à {df['ts'].max()}")


if __name__ == "__main__":
    telecharger()
    charger(lire(FICHIER))