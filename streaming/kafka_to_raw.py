"""Lit les 3 topics Kafka avec Spark et range les mesures dans les tables RAW."""
import os

import psycopg
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json
from features_live import mettre_a_jour

KAFKA = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
DB_URL = os.getenv("INGESTION_DB_URL", "postgresql://ingestion_rw:ingestion@localhost:5433/auroracast")
CHECKPOINT = os.getenv("CHECKPOINT", "checkpoints/kafka_to_raw")

# topic (= nom de la table dans raw) -> colonnes de mesure
TABLES = {
    "solar_wind_plasma": ["speed_kms", "density_pcc", "temperature_k"],
    "solar_wind_mag": ["bx_nt", "by_nt", "bz_nt", "bt_nt"],
    "kp_observed": ["kp"],
}
rattrapage = [20]  # au démarrage, on recalcule 20 h de features, puis 2 h à chaque lot

def requete(table, colonnes):
    """Ajoute la mesure, ou la met à jour si elle existe déjà (pas de doublon)."""
    noms = ", ".join(colonnes)
    valeurs = ", ".join(["%s"] * len(colonnes))
    maj = ", ".join(f"{c} = EXCLUDED.{c}" for c in colonnes)
    return f"""
        INSERT INTO raw.{table} (ts, {noms}, source)
        VALUES (%s, {valeurs}, 'noaa_live')
        ON CONFLICT (ts, source) DO UPDATE SET {maj}
    """


def ecrire(lot, numero):
    """Appelée par Spark pour chaque petit lot de messages."""
    lot.persist()
    with psycopg.connect(DB_URL) as conn, conn.cursor() as cur:
        for table, colonnes in TABLES.items():
            schema = "ts STRING, " + ", ".join(f"{c} DOUBLE" for c in colonnes)
            lignes = (
                lot.filter(col("topic") == table)
                .orderBy("offset")
                .select(from_json(col("value").cast("string"), schema).alias("m"))
                .select("m.*")
                .filter(col("ts").isNotNull())
                .collect()
            )
            if lignes:
                cur.executemany(requete(table, colonnes), [tuple(l) for l in lignes])
                print(f"lot {numero} : {len(lignes)} lignes dans raw.{table}", flush=True)
        conn.commit()  # les mesures brutes sont enregistrées avant le calcul
        n = mettre_a_jour(conn, heures=rattrapage.pop() if rattrapage else 2)
        print(f"lot {numero} : {n} lignes dans marts.features_live", flush=True)
    lot.unpersist()


def main():
    spark = SparkSession.builder.appName("kafka_to_raw").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    messages = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", KAFKA)
        .option("subscribe", ",".join(TABLES))
        .option("startingOffsets", "earliest")
        .load()
    )
    (
        messages.writeStream.foreachBatch(ecrire)
        .option("checkpointLocation", CHECKPOINT)
        .trigger(processingTime="10 seconds")
        .start()
        .awaitTermination()
    )


if __name__ == "__main__":
    main()