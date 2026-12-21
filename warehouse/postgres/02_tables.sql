-- RAW
CREATE TABLE raw.solar_wind_plasma (
  ts TIMESTAMP NOT NULL, speed_kms DOUBLE PRECISION, density_pcc DOUBLE PRECISION,
  temperature_k DOUBLE PRECISION, source VARCHAR(20) NOT NULL,
  ingested_at TIMESTAMP DEFAULT now(), PRIMARY KEY (ts, source));

CREATE TABLE raw.solar_wind_mag (
  ts TIMESTAMP NOT NULL, bx_nt DOUBLE PRECISION, by_nt DOUBLE PRECISION,
  bz_nt DOUBLE PRECISION, bt_nt DOUBLE PRECISION, source VARCHAR(20) NOT NULL,
  ingested_at TIMESTAMP DEFAULT now(), PRIMARY KEY (ts, source));

CREATE TABLE raw.kp_observed (
  ts TIMESTAMP NOT NULL, kp DOUBLE PRECISION, source VARCHAR(20) NOT NULL,
  ingested_at TIMESTAMP DEFAULT now(), PRIMARY KEY (ts, source));

-- MARTS écrits par les autres (STAGING et TRAINING_SET seront créés par ton dbt)
CREATE TABLE marts.features_live (
  ts TIMESTAMP PRIMARY KEY, speed_mean_30m DOUBLE PRECISION, density_mean_30m DOUBLE PRECISION,
  bz_mean_30m DOUBLE PRECISION, bz_min_30m DOUBLE PRECISION, bt_mean_30m DOUBLE PRECISION,
  pdyn_npa DOUBLE PRECISION, ey_mvm DOUBLE PRECISION, kp_last DOUBLE PRECISION,
  kp_trend_6h DOUBLE PRECISION, hour_utc INT, doy INT, computed_at TIMESTAMP DEFAULT now());

CREATE TABLE marts.predictions (
  ts TIMESTAMP NOT NULL, horizon_h INT NOT NULL, kp_pred DOUBLE PRECISION,
  p_kp_ge_5 DOUBLE PRECISION, model_version VARCHAR(50), kp_observed DOUBLE PRECISION,
  PRIMARY KEY (ts, horizon_h));

CREATE TABLE marts.user_feedback (
  feedback_id VARCHAR(64) PRIMARY KEY, ts TIMESTAMP NOT NULL, user_id VARCHAR(64),
  lat DOUBLE PRECISION, lon DOUBLE PRECISION, seen BOOLEAN);

-- Droits : chacune écrit dans ses tables, tout le monde lit tout
GRANT SELECT ON ALL TABLES IN SCHEMA raw, staging, marts TO ingestion_rw, batch_rw, ml_rw, app_rw;
GRANT INSERT, UPDATE ON raw.solar_wind_plasma, raw.solar_wind_mag, raw.kp_observed TO ingestion_rw, batch_rw;
GRANT INSERT, UPDATE ON marts.features_live TO ingestion_rw;
GRANT INSERT, UPDATE ON marts.predictions TO ml_rw;
GRANT INSERT ON marts.user_feedback TO app_rw;