-- Schémas
CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS staging;
CREATE SCHEMA IF NOT EXISTS marts;

-- Un rôle par bloc (mot de passe local de dev)
CREATE ROLE ingestion_rw LOGIN PASSWORD 'ingestion';  -- Aldjia
CREATE ROLE batch_rw     LOGIN PASSWORD 'batch';      -- Hanane
CREATE ROLE ml_rw        LOGIN PASSWORD 'ml';         -- Leticia
CREATE ROLE app_rw       LOGIN PASSWORD 'app';        -- Esra

GRANT USAGE ON SCHEMA raw, staging, marts TO ingestion_rw, batch_rw, ml_rw, app_rw;
GRANT CREATE ON SCHEMA raw, staging, marts TO batch_rw;  -- dbt crée les tables