-- Vent solaire propre : une ligne par minute, historique OMNI seulement
-- (noaa_live est a l'heure du satellite, pas a l'heure d'arrivee sur Terre)
{{ config(indexes=[{'columns': ['ts'], 'unique': true}]) }}

with plasma as (
    select distinct on (date_trunc('minute', ts))
        date_trunc('minute', ts) as ts, speed_kms, density_pcc, temperature_k, source
    from {{ source('raw', 'solar_wind_plasma') }}
    where source = 'omni'
    order by date_trunc('minute', ts)
),

mag as (
    select distinct on (date_trunc('minute', ts))
        date_trunc('minute', ts) as ts, bx_nt, by_nt, bz_nt, bt_nt, source
    from {{ source('raw', 'solar_wind_mag') }}
    where source = 'omni'
    order by date_trunc('minute', ts)
),

propre as (
    select
        coalesce(m.ts, p.ts) as ts,
        case when p.speed_kms between 200 and 3000 then p.speed_kms end as speed_kms,
        case when p.density_pcc between 0 and 200 then p.density_pcc end as density_pcc,
        case when p.temperature_k between 1e3 and 1e7 then p.temperature_k end as temperature_k,
        case when m.bx_nt between -200 and 200 then m.bx_nt end as bx_nt,
        case when m.by_nt between -200 and 200 then m.by_nt end as by_nt,
        case when m.bz_nt between -200 and 200 then m.bz_nt end as bz_nt,
        case when m.bt_nt between 0 and 200 then m.bt_nt end as bt_nt,
        coalesce(m.source, p.source) as source
    from mag m
    full outer join plasma p on p.ts = m.ts
)

select
    *,
    num_nulls(speed_kms, density_pcc, temperature_k, bx_nt, by_nt, bz_nt, bt_nt) = 0 as is_complete
from propre