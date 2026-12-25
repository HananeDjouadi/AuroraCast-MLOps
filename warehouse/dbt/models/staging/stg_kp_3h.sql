-- Kp propre : une ligne par créneau de 3 h (gfz prioritaire sur noaa_live)
select distinct on (ts)
    ts,
    case when kp between 0 and 9 then kp end as kp,
    source
from {{ source('raw', 'kp_observed') }}
where extract(hour from ts)::int % 3 = 0
  and extract(minute from ts) = 0
order by ts, case source when 'gfz' then 1 else 2 end