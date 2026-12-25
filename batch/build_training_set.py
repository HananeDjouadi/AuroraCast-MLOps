"""Construit marts.training_set à partir des tables STAGING et de libs/features.py.

À lancer depuis la racine du projet : python -m batch.build_training_set
"""
import os

import pandas as pd
import psycopg

from libs.features import FEATURE_COLUMNS, compute_features

DB_URL = os.getenv("BATCH_DB_URL", "postgresql://batch_rw:batch@localhost:5433/auroracast")

PREMIERE_ANNEE = 2015
DEBUT_VALID = pd.Timestamp("2023-01-01")  # avant : train
DEBUT_TEST = pd.Timestamp("2025-01-01")   # après : test
COLONNES_SW = ["speed_kms", "density_pcc", "bz_nt", "bt_nt"]
COLONNES_INT = ["hour_utc", "doy", "month"]


def lire_kp(conn):
    lignes = conn.execute("SELECT ts, kp FROM staging.stg_kp_3h WHERE ts >= '2013-01-01' ORDER BY ts").fetchall()
    df = pd.DataFrame(lignes, columns=["ts", "kp"])
    return df.set_index("ts")["kp"].astype(float)


def lire_vent_solaire(conn, debut, fin):
    lignes = conn.execute(
        f"SELECT ts, {', '.join(COLONNES_SW)} FROM staging.stg_solar_wind_1min "
        "WHERE ts >= %s AND ts < %s ORDER BY ts", (debut, fin),
    ).fetchall()
    return pd.DataFrame(lignes, columns=["ts", *COLONNES_SW]).set_index("ts").astype(float)


def ajouter_cibles(df, kp):
    """La réponse à prédire : le Kp du créneau de 3 h où l'on sera dans 1 h et dans 3 h."""
    for h in (1, 3):
        creneau = (df.index + pd.Timedelta(hours=h)).floor("3h")
        df[f"kp_target_{h}h"] = kp.reindex(creneau).to_numpy()
    return df.dropna(subset=["kp_target_1h", "kp_target_3h"])


def ajouter_split(df):
    """Découpage dans le temps, jamais au hasard."""
    df["split"] = "train"
    df.loc[df.index >= DEBUT_VALID, "split"] = "valid"
    df.loc[df.index >= DEBUT_TEST, "split"] = "test"
    return df


def construire_annee(conn, kp, annee):
    debut, fin = pd.Timestamp(annee, 1, 1), pd.Timestamp(annee + 1, 1, 1)
    # on lit 3 h de plus avant le 1er janvier, pour que les fenêtres glissantes soient complètes
    sw = lire_vent_solaire(conn, debut - pd.Timedelta(hours=3), fin)
    if sw.empty:
        return None
    df = compute_features(sw, kp)
    df = df[(df.index >= debut) & (df.index.minute % 10 == 0)]  # 1 ligne toutes les 10 min
    return ajouter_split(ajouter_cibles(df.copy(), kp))


def creer_table(conn):
    colonnes = ", ".join(
        f"{c} {'INT' if c in COLONNES_INT else 'DOUBLE PRECISION'}" for c in FEATURE_COLUMNS
    )
    conn.execute("DROP TABLE IF EXISTS marts.training_set")
    conn.execute(f"""
        CREATE TABLE marts.training_set (
            ts TIMESTAMP PRIMARY KEY, {colonnes},
            kp_target_1h DOUBLE PRECISION NOT NULL,
            kp_target_3h DOUBLE PRECISION NOT NULL,
            split VARCHAR(5) NOT NULL)
    """)
    conn.execute("GRANT SELECT ON marts.training_set TO ingestion_rw, ml_rw, app_rw")


def ecrire(conn, df):
    noms = ", ".join(["ts", *df.columns])
    with conn.cursor() as cur, cur.copy(f"COPY marts.training_set ({noms}) FROM STDIN (FORMAT csv)") as copy:
        copy.write(df.to_csv(header=False))


if __name__ == "__main__":
    # tout se fait dans une seule transaction : si ça plante, l'ancienne table reste intacte
    with psycopg.connect(DB_URL) as conn:
        kp = lire_kp(conn)
        creer_table(conn)
        total = 0
        for annee in range(PREMIERE_ANNEE, pd.Timestamp.now().year + 1):
            df = construire_annee(conn, kp, annee)
            if df is None:
                continue
            ecrire(conn, df)
            total += len(df)
            print(f"{annee} : {len(df)} lignes ({', '.join(df['split'].unique())})")
    print(f"Terminé : {total} lignes dans marts.training_set")