"""Lit les mesures NOAA en direct et les envoie dans Kafka, toutes les minutes."""
import json
import os
import time

import requests
from confluent_kafka import Producer

KAFKA = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
PAUSE = 60  # secondes entre deux lectures
BASE = "https://services.swpc.noaa.gov"

# topic -> (adresse NOAA, {nom NOAA: nom dans notre contrat})
SOURCES = {
    "solar_wind_plasma": (
        f"{BASE}/json/rtsw/rtsw_wind_1m.json",
        {"proton_speed": "speed_kms", "proton_density": "density_pcc",
         "proton_temperature": "temperature_k"},
    ),
    "solar_wind_mag": (
        f"{BASE}/json/rtsw/rtsw_mag_1m.json",
        {"bx_gsm": "bx_nt", "by_gsm": "by_nt", "bz_gsm": "bz_nt", "bt": "bt_nt"},
    ),
    "kp_observed": (
        f"{BASE}/products/noaa-planetary-k-index.json",
        {"Kp": "kp"},
    ),
}


def lire(url, colonnes):
    """Télécharge les mesures et les renvoie avec les noms du contrat."""
    reponse = requests.get(url, timeout=30)
    reponse.raise_for_status()
    messages = {}
    for ligne in reponse.json():
        # plusieurs satellites mesurent en même temps : on garde celui que NOAA utilise
        if not ligne.get("active", True):
            continue
        message = {"ts": ligne["time_tag"]}
        for nom_noaa, nom_contrat in colonnes.items():
            message[nom_contrat] = ligne[nom_noaa]
        messages[message["ts"]] = message
    return [messages[ts] for ts in sorted(messages)]


def envoyer(producer, topic, messages, deja_envoyes):
    """Envoie seulement les mesures nouvelles ou corrigées par NOAA."""
    nouveaux = [m for m in messages if deja_envoyes.get(m["ts"]) != m]
    for message in nouveaux:
        producer.produce(topic, key=message["ts"], value=json.dumps(message))
    if producer.flush(30) > 0:
        raise RuntimeError("Kafka ne répond pas")
    deja_envoyes.clear()
    deja_envoyes.update({m["ts"]: m for m in messages})
    return len(nouveaux)


def main():
    producer = Producer({"bootstrap.servers": KAFKA})
    memoire = {topic: {} for topic in SOURCES}
    while True:
        for topic, (url, colonnes) in SOURCES.items():
            try:
                n = envoyer(producer, topic, lire(url, colonnes), memoire[topic])
                print(f"{topic} : {n} messages envoyés")
            except Exception as erreur:  # une panne ne doit pas arrêter le direct
                print(f"{topic} : erreur, nouvel essai dans {PAUSE} s ({erreur})")
        time.sleep(PAUSE)


if __name__ == "__main__":
    main()