# AuroraCast : contrats de données
Version : v2.1 (25/12/2026) | Responsable : Hanane

## Conventions
- Horodatage : `ts` en UTC, arrondi à la minute
- Types Postgres : TIMESTAMP (toujours UTC), DOUBLE PRECISION (noté FLOAT ici), INT, VARCHAR, BOOLEAN
- Noms : snake_case, unité en suffixe (`speed_kms`, `bz_nt`, `density_pcc`)
- Valeur manquante : NULL (jamais -999 ou 9999)
- Chaque table RAW a une clé primaire et une colonne `ingested_at` (sauf LOCATIONS, qui est une liste fixe)
- Attention, `ts` n'a pas le même sens selon la source du vent solaire : `omni` = heure d'arrivée près de la Terre ; `noaa_live` = heure de mesure au satellite (30 à 60 min avant). RAW garde le `ts` d'origine
- Règle d'or : aucune feature ne doit utiliser une donnée indisponible au moment de la prédiction
- Toute modification de ce fichier passe par Hanane

## Topics Kafka
| Topic | Producteur | Fréquence | Clé | Contenu (JSON) |
|---|---|---|---|---|
| `solar_wind_plasma` | ingestion (Aldjia) | 1 min | `ts` | ts, speed_kms, density_pcc, temperature_k |
| `solar_wind_mag` | ingestion (Aldjia) | 1 min | `ts` | ts, bx_nt, by_nt, bz_nt, bt_nt |
| `kp_observed` | ingestion (Aldjia) | 3 h | `ts` | ts, kp |

## Schéma RAW (données brutes, aucune transformation)

### RAW.SOLAR_WIND_PLASMA
Fréquence : 1 min | Clé : (ts, source) | Écrit par : Aldjia (noaa_live), Hanane (omni)
| Colonne | Type | Unité | Description |
|---|---|---|---|
| ts | TIMESTAMP | UTC | instant de la mesure (voir Conventions) |
| speed_kms | FLOAT | km/s | vitesse du vent solaire |
| density_pcc | FLOAT | particules/cm³ | densité |
| temperature_k | FLOAT | K | température |
| source | VARCHAR(20) | - | noaa_live ou omni |
| ingested_at | TIMESTAMP | UTC | date d'insertion |

### RAW.SOLAR_WIND_MAG
Fréquence : 1 min | Clé : (ts, source) | Écrit par : Aldjia (noaa_live), Hanane (omni)
| Colonne | Type | Unité | Description |
|---|---|---|---|
| ts | TIMESTAMP | UTC | instant de la mesure (voir Conventions) |
| bx_nt | FLOAT | nT | composante X (repère GSM) |
| by_nt | FLOAT | nT | composante Y (GSM) |
| bz_nt | FLOAT | nT | composante Z (GSM), la plus importante |
| bt_nt | FLOAT | nT | intensité totale |
| source | VARCHAR(20) | - | noaa_live ou omni |
| ingested_at | TIMESTAMP | UTC | date d'insertion |

### RAW.KP_OBSERVED
Fréquence : 3 h | Clé : (ts, source) | Écrit par : Aldjia (noaa_live), Hanane (gfz)
| Colonne | Type | Unité | Description |
|---|---|---|---|
| ts | TIMESTAMP | UTC | début du créneau de 3 h (00h, 03h, 06h…) |
| kp | FLOAT | 0 à 9 | indice Kp (ex. 4.33 pour 4+) |
| source | VARCHAR(20) | - | noaa_live ou gfz |
| ingested_at | TIMESTAMP | UTC | date d'insertion |

### RAW.LOCATIONS
Fréquence : statique (30 villes) | Clé : location_id | Écrit par : Hanane (`batch/load_locations.py`)
| Colonne | Type | Unité | Description |
|---|---|---|---|
| location_id | VARCHAR(30) | - | ex. tromso |
| name | VARCHAR(100) | - | Tromsø |
| lat, lon | FLOAT | degrés | position |
| country | VARCHAR(50) | - | Norvège |

### RAW.WEATHER_FORECAST
Fréquence : 1 h | Clé : (ts, location_id) | Écrit par : Aldjia (agent Collecte, Open-Meteo)
| Colonne | Type | Unité | Description |
|---|---|---|---|
| ts | TIMESTAMP | UTC | heure prévue |
| location_id | VARCHAR(30) | - | lien vers LOCATIONS |
| cloud_cover_pct | FLOAT | % (0-100) | couverture nuageuse |
| forecast_made_at | TIMESTAMP | UTC | quand la prévision a été faite (règle d'or) |
| ingested_at | TIMESTAMP | UTC | date d'insertion |

### RAW.AURORA_OBSERVATIONS
Fréquence : irrégulière | Clé : obs_id | Écrit par : Hanane (Aurorasaurus), Esra (feedback appli)
| Colonne | Type | Unité | Description |
|---|---|---|---|
| obs_id | VARCHAR(64) | - | identifiant unique |
| ts | TIMESTAMP | UTC | moment de l'observation |
| lat, lon | FLOAT | degrés | position |
| seen | BOOLEAN | - | aurore vue (TRUE) ou non (FALSE) |
| source | VARCHAR(20) | - | aurorasaurus ou app |
| ingested_at | TIMESTAMP | UTC | date d'insertion |

## Schéma STAGING (nettoyé, construit par dbt — Hanane)
Recalculé chaque jour par Airflow (DAG `mise_a_jour`).

### STAGING.STG_SOLAR_WIND_1MIN
Fréquence : 1 min | Clé : ts
Construit à partir de : RAW.SOLAR_WIND_PLASMA + RAW.SOLAR_WIND_MAG (jointure sur ts)
Doublons : si une minute existe en omni et en noaa_live, on garde omni (données validées)
| Colonne | Type | Unité | Règle de nettoyage |
|---|---|---|---|
| ts | TIMESTAMP | UTC | arrondi à la minute, unique |
| speed_kms | FLOAT | km/s | NULL si hors [200, 3000] |
| density_pcc | FLOAT | particules/cm³ | NULL si hors [0, 200] |
| temperature_k | FLOAT | K | NULL si hors [1e3, 1e7] |
| bx_nt, by_nt, bz_nt | FLOAT | nT | NULL si hors [-200, 200] |
| bt_nt | FLOAT | nT | NULL si hors [0, 200] |
| source | VARCHAR(20) | - | source gardée |
| is_complete | BOOLEAN | - | TRUE si aucune valeur NULL |

### STAGING.STG_KP_3H
Fréquence : 3 h | Clé : ts
Construit à partir de : RAW.KP_OBSERVED
Doublons : on garde gfz s'il existe (valeur officielle), sinon noaa_live
| Colonne | Type | Unité | Règle de nettoyage |
|---|---|---|---|
| ts | TIMESTAMP | UTC | multiple de 3 h (0, 3, 6… 21h) |
| kp | FLOAT | 0 à 9 | NULL si hors [0, 9] |
| source | VARCHAR(20) | - | source gardée |

## Schéma MARTS (prêt à l'emploi)

### Features communes
Calculées uniquement par `libs/features.py` (`compute_features`, ordre = `FEATURE_COLUMNS`), identiques en batch et en live.
| Colonne | Type | Unité | Description |
|---|---|---|---|
| speed_mean_30m | FLOAT | km/s | vitesse moyenne sur 30 min |
| density_mean_30m | FLOAT | particules/cm³ | densité moyenne sur 30 min |
| bz_mean_30m | FLOAT | nT | Bz moyen sur 30 min |
| bz_min_30m | FLOAT | nT | Bz minimum sur 30 min |
| bt_mean_30m | FLOAT | nT | champ total moyen sur 30 min |
| pdyn_npa | FLOAT | nPa | pression dynamique |
| ey_mvm | FLOAT | mV/m | champ électrique (vitesse × Bz sud) |
| bz_mean_1h | FLOAT | nT | Bz moyen sur 1 h |
| bz_min_1h | FLOAT | nT | Bz minimum sur 1 h |
| speed_max_3h | FLOAT | km/s | vitesse max sur 3 h (arrivée de CME) |
| kp_last | FLOAT | 0-9 | dernier Kp connu |
| kp_trend_6h | FLOAT | - | Kp actuel moins Kp d'il y a 6 h |
| kp_lag_24h | FLOAT | 0-9 | Kp connu il y a 24 h |
| storms_7d | FLOAT | nb | créneaux avec Kp ≥ 5 sur les 7 derniers jours |
| kp_max_7d_last_year | FLOAT | 0-9 | Kp max de la même semaine l'an dernier |
| hour_utc, doy, month | INT | - | heure, jour de l'année, mois |

### MARTS.TRAINING_SET
Fréquence : 1 ligne / 10 min d'historique, recalculé chaque jour par Airflow | Clé : ts | Écrit par : Hanane (`batch/build_training_set.py`, à partir de STAGING) | Lu par : Leticia
Colonnes : ts + features communes +
| Colonne | Type | Unité | Description |
|---|---|---|---|
| kp_target_1h | FLOAT | 0-9 | à prédire : Kp du créneau de 3 h où l'on sera dans 1 h |
| kp_target_3h | FLOAT | 0-9 | à prédire : Kp du créneau de 3 h où l'on sera dans 3 h |
| split | VARCHAR(5) | - | train 2015-2022, valid 2023-2024, test à partir de 2025 (découpage temporel, jamais aléatoire) |

### MARTS.FEATURES_LIVE
Fréquence : 1 min | Clé : ts | Écrit par : Aldjia (Spark Streaming) | Lu par : Leticia (prédiction), Evidently (dérive)
Colonnes : ts + features communes + computed_at (TIMESTAMP)

Règles avant `compute_features` :
- appliquer les mêmes bornes que STAGING (valeur hors bornes = NULL), une seule ligne par minute
- décaler `ts` du temps de trajet du vent solaire : 1 500 000 km / speed_kms (ex. 400 km/s = environ 1 h), pour être aligné avec omni
- vent solaire : lire au moins les 3 dernières heures
- Kp : lire STAGING.STG_KP_3H sur 13 mois au moins + les derniers Kp du direct

### MARTS.PREDICTIONS
Fréquence : 10 min | Clé : (ts, horizon_h) | Écrit par : Leticia | Lu par : Esra
| Colonne | Type | Unité | Description |
|---|---|---|---|
| ts | TIMESTAMP | UTC | instant de la prédiction |
| horizon_h | INT | h | 1 ou 3 |
| kp_pred | FLOAT | 0-9 | Kp prédit |
| p_kp_ge_5 | FLOAT | 0-1 | probabilité de tempête (Kp ≥ 5) |
| model_version | VARCHAR(50) | - | version MLflow |
| kp_observed | FLOAT | 0-9 | rempli plus tard par Airflow (pour mesurer l'erreur) |

### MARTS.PREDICTION_EXPLANATIONS
Fréquence : 10 min | Clé : (ts, horizon_h, feature) | Écrit par : Leticia (SHAP) | Lu par : Esra (affichage du « pourquoi »)
| Colonne | Type | Unité | Description |
|---|---|---|---|
| ts | TIMESTAMP | UTC | instant de la prédiction |
| horizon_h | INT | h | 1 ou 3 |
| feature | VARCHAR(50) | - | nom de la feature (ex. bz_mean_1h) |
| feature_value | FLOAT | - | valeur de la feature |
| shap_value | FLOAT | unités de Kp | contribution (+ fait monter la prédiction, - la fait baisser) |

### MARTS.USER_FEEDBACK
Fréquence : à la demande | Clé : feedback_id | Écrit par : Esra | Lu par : Leticia (monitoring)
| Colonne | Type | Unité | Description |
|---|---|---|---|
| feedback_id | VARCHAR(64) | - | identifiant unique |
| ts | TIMESTAMP | UTC | moment de l'observation |
| user_id | VARCHAR(64) | - | utilisateur anonymisé |
| lat, lon | FLOAT | degrés | position |
| seen | BOOLEAN | - | aurore vue ou non |