-- nouvelles features dans les tables de features
ALTER TABLE marts.features_live
  ADD COLUMN bz_mean_1h DOUBLE PRECISION, ADD COLUMN bz_min_1h DOUBLE PRECISION,
  ADD COLUMN speed_max_3h DOUBLE PRECISION, ADD COLUMN kp_lag_24h DOUBLE PRECISION,
  ADD COLUMN storms_7d DOUBLE PRECISION, ADD COLUMN kp_max_7d_last_year DOUBLE PRECISION,
  ADD COLUMN month INT;

-- explicabilité : contribution SHAP de chaque feature à chaque prédiction
CREATE TABLE marts.prediction_explanations (
  ts TIMESTAMP NOT NULL, horizon_h INT NOT NULL, feature VARCHAR(50) NOT NULL,
  feature_value DOUBLE PRECISION, shap_value DOUBLE PRECISION,
  PRIMARY KEY (ts, horizon_h, feature));

GRANT SELECT ON marts.prediction_explanations TO ingestion_rw, batch_rw, ml_rw, app_rw;
GRANT INSERT, UPDATE ON marts.prediction_explanations TO ml_rw;