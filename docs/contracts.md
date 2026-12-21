# AuroraCast : contrats de données

## Conventions
- Horodatage : `ts` en UTC, type TIMESTAMP_NTZ, arrondi à la minute
- Noms : snake_case, unité en suffixe (`speed_kms`, `bz_nt`, `density_pcc`)
- Valeur manquante : NULL (jamais -999 ou 9999)
- Chaque table a une clé primaire et une colonne `ingested_at`
- Toute modification de ce fichier passe par une PR relue par l'équipe

## Topics Kafka
| Topic | Producteur | Fréquence | Clé | Contenu (JSON) |
|---|---|---|---|---|
| `solar_wind_plasma` | ingestion (Aldjia) | 1 min | `ts` | ts, speed_kms, density_pcc, temperature_k |
| `solar_wind_mag` | ingestion (Aldjia) | 1 min | `ts` | ts, bz_nt, by_nt, bt_nt |
| `kp_observed` | ingestion (Aldjia) | 3 h | `ts` | ts, kp |

## Schéma RAW (données brutes, aucune transformation)

### RAW.SOLAR_WIND_PLASMA
Fréquence : 1 min | Clé primaire : (ts, source)
Écrit par : Aldjia (noaa_live), Hanane (omni)
| Colonne | Type | Unité | Description |
|---|---|---|---|
| ts | TIMESTAMP_NTZ | UTC | instant de la mesure |
| speed_kms | FLOAT | km/s | vitesse du vent solaire |
| density_pcc | FLOAT | particules/cm³ | densité |
| temperature_k | FLOAT | K | température |
| source | VARCHAR(20) | - | noaa_live ou omni |
| ingested_at | TIMESTAMP_NTZ | UTC | date d'insertion |

### RAW.SOLAR_WIND_MAG
Fréquence : 1 min | Clé primaire : (ts, source)
Écrit par : Aldjia (noaa_live), Hanane (omni)
| Colonne | Type | Unité | Description |
|---|---|---|---|
| ts | TIMESTAMP_NTZ | UTC | instant de la mesure |
| bx_nt | FLOAT | nT | composante X (repère GSM) |
| by_nt | FLOAT | nT | composante Y (GSM) |
| bz_nt | FLOAT | nT | composante Z (GSM), la plus importante |
| bt_nt | FLOAT | nT | intensité totale |
| source | VARCHAR(20) | - | noaa_live ou omni |
| ingested_at | TIMESTAMP_NTZ | UTC | date d'insertion |

### RAW.KP_OBSERVED
Fréquence : 3 h | Clé primaire : (ts, source)
Écrit par : Aldjia (noaa_live), Hanane (gfz)
| Colonne | Type | Unité | Description |
|---|---|---|---|
| ts | TIMESTAMP_NTZ | UTC | début du créneau de 3 h (00h, 03h, 06h…) |
| kp | FLOAT | sans unité (0 à 9) | indice Kp (ex. 4.33 pour 4+) |
| source | VARCHAR(20) | - | noaa_live ou gfz |
| ingested_at | TIMESTAMP_NTZ | UTC | date d'insertion |


## Schéma STAGING (nettoyé, construit par dbt — Hanane)

### STAGING.STG_SOLAR_WIND_1MIN
Fréquence : 1 min | Clé primaire : ts
Construit à partir de : RAW.SOLAR_WIND_PLASMA + RAW.SOLAR_WIND_MAG (jointure sur ts)
Règle de doublon : si une minute existe en omni et en noaa_live, on garde omni (données validées)
| Colonne | Type | Unité | Règle de nettoyage |
|---|---|---|---|
| ts | TIMESTAMP_NTZ | UTC | arrondi à la minute, unique |
| speed_kms | FLOAT | km/s | NULL si hors [200, 3000] |
| density_pcc | FLOAT | particules/cm³ | NULL si hors [0, 200] |
| temperature_k | FLOAT | K | NULL si hors [1e3, 1e7] |
| bx_nt, by_nt, bz_nt | FLOAT | nT | NULL si hors [-200, 200] |
| bt_nt | FLOAT | nT | NULL si hors [0, 200] |
| source | VARCHAR(20) | - | source gardée |
| is_complete | BOOLEAN | - | TRUE si aucune valeur NULL |

### STAGING.STG_KP_3H
Fréquence : 3 h | Clé primaire : ts
Construit à partir de : RAW.KP_OBSERVED
Règle de doublon : on garde gfz s'il existe (valeur définitive), sinon noaa_live
| Colonne | Type | Unité | Règle de nettoyage |
|---|---|---|---|
| ts | TIMESTAMP_NTZ | UTC | multiple de 3 h (0, 3, 6… 21h) |
| kp | FLOAT | 0 à 9 | NULL si hors [0, 9] |
| source | VARCHAR(20) | - | source gardée |


## Schéma MARTS (prêt à l'emploi)

Features communes (calculées par libs/features.py, identiques en batch et en live) :
| Colonne | Type | Unité | Description |
|---|---|---|---|
| speed_mean_30m | FLOAT | km/s | vitesse moyenne sur 30 min |
| density_mean_30m | FLOAT | particules/cm³ | densité moyenne sur 30 min |
| bz_mean_30m | FLOAT | nT | Bz moyen sur 30 min |
| bz_min_30m | FLOAT | nT | Bz minimum sur 30 min |
| bt_mean_30m | FLOAT | nT | champ total moyen sur 30 min |
| pdyn_npa | FLOAT | nPa | pression dynamique |
| ey_mvm | FLOAT | mV/m | champ électrique (vitesse × Bz sud) |
| kp_last | FLOAT | 0-9 | dernier Kp connu |
| kp_trend_6h | FLOAT | - | Kp actuel moins Kp d'il y a 6 h |
| hour_utc, doy | INT | - | heure, jour de l'année |

### MARTS.TRAINING_SET
Fréquence : 1 ligne / 10 min d'historique | Clé : ts | Écrit par : Hanane (Spark batch + dbt) | Lu par : Leticia
Colonnes : ts + features communes + kp_target_1h (FLOAT) + kp_target_3h (FLOAT) + split (VARCHAR : train/valid/test)

### MARTS.FEATURES_LIVE
Fréquence : 1 min | Clé : ts | Écrit par : Aldjia (Spark Streaming) | Lu par : Leticia (prédiction), Evidently (dérive)
Colonnes : ts + features communes + computed_at (TIMESTAMP_NTZ)

### MARTS.PREDICTIONS
Fréquence : 10 min | Clé : (ts, horizon_h) | Écrit par : Leticia | Lu par : Esra
| ts | TIMESTAMP_NTZ | UTC | instant de la prédiction |
| horizon_h | INT | h | 1 ou 3 |
| kp_pred | FLOAT | 0-9 | Kp prédit |
| p_kp_ge_5 | FLOAT | 0-1 | probabilité de tempête (Kp ≥ 5) |
| model_version | VARCHAR | - | version MLflow |
| kp_observed | FLOAT | 0-9 | rempli plus tard par Airflow (pour mesurer l'erreur) |

### MARTS.USER_FEEDBACK
Fréquence : à la demande | Clé : feedback_id | Écrit par : Esra | Lu par : Leticia (monitoring)
| feedback_id | VARCHAR | - | identifiant unique |
| ts | TIMESTAMP_NTZ | UTC | moment de l'observation |
| user_id | VARCHAR | - | utilisateur anonymisé |
| lat, lon | FLOAT | degrés | position |
| seen | BOOLEAN | - | aurore vue ou non |