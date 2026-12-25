"""Complète les prédictions passées avec le vrai Kp, une fois qu'il est connu."""
import psycopg

from ml.train import DB_URL

# Le vrai Kp est celui du créneau de 3 h visé par la prédiction
UPDATE_OBSERVED = """
    UPDATE marts.predictions AS p SET kp_observed = k.kp
    FROM raw.kp_observed AS k
    WHERE p.kp_observed IS NULL
      AND k.source = 'gfz'
      AND k.ts = date_bin('3 hours', p.ts + p.horizon_h * INTERVAL '1 hour', TIMESTAMP '2000-01-01')
"""

if __name__ == "__main__":
    with psycopg.connect(DB_URL) as connection:
        count = connection.execute(UPDATE_OBSERVED).rowcount
    print("Prédictions complétées avec le vrai Kp :", count)
