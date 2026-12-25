"""Rejoue la tempête de mai 2024 en accéléré : lit l'historique OMNI et l'envoie dans Kafka."""
import json
import os
import time

import psycopg
from confluent_kafka import Producer

KAFKA = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
DB_URL = os.getenv("INGESTION_DB_URL", "postgresql://ingestion_rw:ingestion@localhost:5433/auroracast")
TOPIC = "rejeu_mai_2024"  # à part, pour ne pas mélanger avec le vrai direct
DEBUT, FIN = "2024-05-10 09:00", "2024-05-11 12:00"
PAQUET = 10  # 10 minutes de 2024 par seconde

COLONNES = ["speed_kms", "density_pcc", "temperature_k", "bx_nt", "by_nt", "bz_nt", "bt_nt"]


def lire_tempete(conn):
    return conn.execute(f"""
        SELECT ts, {", ".join(COLONNES)}
        FROM (SELECT * FROM raw.solar_wind_plasma WHERE source = 'omni') p
        FULL JOIN (SELECT * FROM raw.solar_wind_mag WHERE source = 'omni') m USING (ts)
        WHERE ts BETWEEN %s AND %s ORDER BY ts
    """, (DEBUT, FIN)).fetchall()


def main():
    with psycopg.connect(DB_URL) as conn:
        lignes = lire_tempete(conn)
    print(f"{len(lignes)} minutes à rejouer")
    producer = Producer({"bootstrap.servers": KAFKA})
    for i in range(0, len(lignes), PAQUET):
        for ts, *valeurs in lignes[i:i + PAQUET]:
            message = {"ts": ts.isoformat(), **dict(zip(COLONNES, valeurs))}
            producer.produce(TOPIC, key=message["ts"], value=json.dumps(message))
        if producer.flush(30) > 0:
            raise RuntimeError("Kafka ne répond pas")
        print(f"envoyé jusqu'à {ts:%d/%m/%Y %H:%M}", end="\r")
        time.sleep(1)
    print("\nRejeu terminé")


if __name__ == "__main__":
    main()