CREATE TABLE raw.locations (
  location_id VARCHAR(30) PRIMARY KEY, name VARCHAR(100),
  lat DOUBLE PRECISION, lon DOUBLE PRECISION, country VARCHAR(50));

CREATE TABLE raw.weather_forecast (
  ts TIMESTAMP NOT NULL, location_id VARCHAR(30) NOT NULL REFERENCES raw.locations,
  cloud_cover_pct DOUBLE PRECISION, forecast_made_at TIMESTAMP,
  ingested_at TIMESTAMP DEFAULT now(), PRIMARY KEY (ts, location_id));

CREATE TABLE raw.aurora_observations (
  obs_id VARCHAR(64) PRIMARY KEY, ts TIMESTAMP NOT NULL,
  lat DOUBLE PRECISION, lon DOUBLE PRECISION, seen BOOLEAN,
  source VARCHAR(20), ingested_at TIMESTAMP DEFAULT now());

GRANT SELECT ON raw.locations, raw.weather_forecast, raw.aurora_observations
  TO ingestion_rw, batch_rw, ml_rw, app_rw;
GRANT INSERT, UPDATE ON raw.locations, raw.aurora_observations TO batch_rw;
GRANT INSERT, UPDATE ON raw.weather_forecast TO ingestion_rw;
GRANT INSERT ON raw.aurora_observations TO app_rw;