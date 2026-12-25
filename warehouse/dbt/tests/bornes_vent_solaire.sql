-- Ce test échoue s'il trouve une seule valeur impossible
select *
from {{ ref('stg_solar_wind_1min') }}
where speed_kms not between 200 and 3000
   or density_pcc not between 0 and 200
   or bz_nt not between -200 and 200
   or bt_nt not between 0 and 200