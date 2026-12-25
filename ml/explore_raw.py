"""Premier regard sur les vraies données brutes : trous, tempêtes et score à battre."""
import matplotlib
matplotlib.use("Agg")  # enregistre l'image sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import pandas as pd
import psycopg

from ml.predict import DB_URL
from ml.train import STORM_KP, TARGETS, compute_scores, compute_storm_scores

START = "2015-01-01"  # le vent solaire chargé par Hanane commence en 2015
IMAGE = "data/tempetes_par_an.png"

SELECT_KP = "SELECT ts, kp FROM raw.kp_observed WHERE source = 'gfz' AND ts >= %s ORDER BY ts"

# Une mesure absente = pas de ligne, ou une ligne avec une case vide (NULL)
SELECT_WIND = """
    SELECT extract(year FROM ts)::int AS year, max(ts) AS last_ts, count({column}) AS measured
    FROM raw.{table} WHERE source = 'omni' AND ts >= %s
    GROUP BY 1 ORDER BY 1
"""


def read(connection, query):
    """Lance une requête et renvoie une table."""
    cursor = connection.execute(query, [START])
    return pd.DataFrame(cursor.fetchall(), columns=[column.name for column in cursor.description])


def missing_share(wind):
    """Part des minutes sans mesure, pour chaque année (la dernière s'arrête à sa dernière ligne)."""
    starts = pd.to_datetime(wind["year"].astype(str))
    ends = pd.to_datetime((wind["year"] + 1).astype(str))
    ends.iloc[-1] = wind["last_ts"].iloc[-1] + pd.Timedelta(minutes=1)
    minutes = (ends - starts) / pd.Timedelta(minutes=1)
    return pd.Series((1 - wind["measured"] / minutes).to_numpy(), index=wind["year"])


def persistence_table(kp):
    """Toutes les 10 min : le dernier Kp connu et le Kp à prédire (créneau de ts + 1 h ou + 3 h)."""
    ts = pd.date_range(kp.index.min() + pd.Timedelta(hours=3), kp.index.max(), freq="10min")
    # Un Kp n'est connu qu'à la fin de son créneau, donc on prend le créneau d'avant
    df = pd.DataFrame({"kp_last": kp.reindex(ts.floor("3h") - pd.Timedelta(hours=3)).to_numpy()}, index=ts)
    for h, target in TARGETS.items():
        df[target] = kp.reindex((ts + pd.Timedelta(hours=h)).floor("3h")).to_numpy()
    return df.dropna()


if __name__ == "__main__":
    with psycopg.connect(DB_URL) as connection:
        kp = read(connection, SELECT_KP).set_index("ts")["kp"]
        speed = read(connection, SELECT_WIND.format(table="solar_wind_plasma", column="speed_kms"))
        bz = read(connection, SELECT_WIND.format(table="solar_wind_mag", column="bz_nt"))
    if kp.empty or speed.empty or bz.empty:
        raise SystemExit("Pas encore de données. Lance : docker compose run --rm loader")

    storm = kp >= STORM_KP
    by_year = pd.DataFrame({
        "tempêtes": storm.groupby(kp.index.year).sum(),
        "% du temps": 100 * storm.groupby(kp.index.year).mean(),
        "Kp max": kp.groupby(kp.index.year).max(),
        "% vitesse absente": 100 * missing_share(speed),
        "% Bz absent": 100 * missing_share(bz),
    })
    by_year.index.name = "année"
    print(f"Kp : du {kp.index.min()} au {kp.index.max()}")
    print("« tempêtes » = nombre de créneaux de 3 h avec Kp >= 5\n")
    print(by_year.round(1).to_string())

    print("\nScore à battre (persistance : « le Kp ne change pas »)")
    df = persistence_table(kp)
    for h, target in TARGETS.items():
        error = compute_scores("p", df[target], df["kp_last"])
        alert = compute_storm_scores("p", df[target] >= STORM_KP, df["kp_last"] >= STORM_KP)
        print(f"  à {h} h : erreur {error['p_mae']:.2f} (pendant les tempêtes {error['p_mae_storms']:.2f}), "
              f"{alert['p_detected']:.0%} des tempêtes vues, {alert['p_correct']:.0%} des alertes justes")

    by_year["tempêtes"].plot.bar(title="Créneaux de 3 h en tempête (Kp ≥ 5) par an", xlabel="", rot=0)
    plt.tight_layout()
    plt.savefig(IMAGE, dpi=150)
    print(f"\nImage : {IMAGE}")