# Direct : Kafka, Spark et météo

Responsable : Aldjia

NOAA -> Kafka -> Spark -> tables `raw` -> `marts.features_live`, lue par le modèle.

## Fichiers

| Fichier | Rôle |
|---|---|
| `ingestion/noaa_producer.py` | lit NOAA chaque minute et envoie dans Kafka |
| `ingestion/meteo.py` | enregistre les nuages prévus des 30 villes, chaque heure |
| `ingestion/rejeu.py` | renvoie la tempête de mai 2024 dans Kafka, en accéléré |
| `streaming/kafka_to_raw.py` | écrit les mesures dans `raw` et met à jour les features |
| `streaming/features_live.py` | nettoie, décale et calcule les features |
| `streaming/rejeu_to_features.py` | calcule les features du rejeu |

## Lancer

```bash
docker compose up -d --build
```

## À savoir

- `raw` garde l'heure du satellite. `features_live` utilise l'heure d'arrivée près de la Terre, donc environ 40 minutes plus tard.
- Une valeur impossible devient NULL. Avec moins de 20 mesures sur 30 minutes, la moyenne reste vide.
- Après une panne, Spark reprend où il s'était arrêté. Aucune ligne n'est en double.

## Rejouer la tempête de mai 2024

L'historique OMNI doit être chargé. Créer le topic une seule fois :

```bash
docker exec aurora_kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --if-not-exists --topic rejeu_mai_2024 --partitions 1 --replication-factor 1
```

Terminal 1, attendre `PRET` :

```bash
docker compose exec spark spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.13:4.0.1 streaming/rejeu_to_features.py
```

Terminal 2 :

```bash
docker compose exec producer python ingestion/rejeu.py
```

Les lignes sont écrites dans `marts.features_live` avec les dates de 2024. Mai 2024 fait partie de la validation : c'est une démo, pas une mesure de la qualité du modèle.