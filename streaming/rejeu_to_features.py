"""Démo : lit le rejeu de mai 2024 dans Kafka et calcule les features comme en direct."""
import tempfile

import pandas as pd
import psycopg
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json

from features_live import BORNES, ecrire_features, lire, nettoyer
from kafka_to_raw import DB_URL, KAFKA
from libs.features import compute_features

TOPIC = "rejeu_mai_2024"
SCHEMA = "ts STRING, " + ", ".join(f"{c} DOUBLE" for c in BORNES)
HISTOIRE = pd.Timedelta(hours=3)  # la feature la plus longue regarde 3 h en arrière

recu = pd.DataFrame()  # les minutes déjà arrivées


def lire_kp(conn, fin):
    """13 mois de Kp avant l'instant rejoué."""
    return lire(conn, """
        SELECT ts, kp FROM raw.kp_observed
        WHERE source = 'gfz' AND ts BETWEEN %s::timestamp - interval '13 months' AND %s
        ORDER BY ts
    """, (fin, fin))["kp"]


def calculer(lot, numero):
    global recu
    lignes = lot.select(from_json(col("value").cast("string"), SCHEMA).alias("m")).select("m.*").collect()
    if not lignes:
        return
    nouveau = pd.DataFrame([l.asDict() for l in lignes])
    nouveau["ts"] = pd.to_datetime(nouveau["ts"])
    nouveau = nouveau.set_index("ts").astype(float).sort_index()
    if not recu.empty and nouveau.index[0] < recu.index[-1]:
        recu = pd.DataFrame()  # le rejeu a été relancé depuis le début
    # pas de décalage ici : OMNI est déjà à l'heure d'arrivée près de la Terre
    recu = pd.concat([recu, nettoyer(nouveau)])
    recu = recu[recu.index > nouveau.index[0] - HISTOIRE]

    with psycopg.connect(DB_URL) as conn:
        features = compute_features(recu, lire_kp(conn, recu.index[-1].to_pydatetime()))
        features = features.loc[nouveau.index]
        ecrire_features(conn, features)
    f = features.iloc[-1]
    print(f"{features.index[-1]:%d/%m/%Y %H:%M} | vitesse {f.speed_mean_30m:4.0f} km/s "
          f"| Bz min 1h {f.bz_min_1h:6.1f} nT | dernier Kp {f.kp_last:.1f}", flush=True)


def main():
    spark = SparkSession.builder.appName("rejeu").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    messages = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", KAFKA)
        .option("subscribe", TOPIC)
        .option("startingOffsets", "latest")
        .load()
    )
    flux = (
        messages.writeStream.foreachBatch(calculer)
        .option("checkpointLocation", tempfile.mkdtemp())
        .trigger(processingTime="3 seconds")
        .start()
    )
    while flux.isActive and not flux.recentProgress:  # la position de départ est fixée au premier passage
        flux.awaitTermination(1)
    print("PRET : lance le rejeu dans un autre terminal", flush=True)
    flux.awaitTermination()


if __name__ == "__main__":
    main()