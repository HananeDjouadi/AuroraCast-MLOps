"""Calcule les features en direct à partir de RAW et les écrit dans marts.features_live."""
import pandas as pd

from libs.features import FEATURE_COLUMNS, compute_features

DISTANCE_KM = 1_500_000  # du satellite à la Terre

# mêmes bornes que STAGING dans docs/contracts.md
BORNES = {
    "speed_kms": (200, 3000),
    "density_pcc": (0, 200),
    "temperature_k": (1e3, 1e7),
    "bx_nt": (-200, 200),
    "by_nt": (-200, 200),
    "bz_nt": (-200, 200),
    "bt_nt": (0, 200),
}


def lire(conn, sql, params=()):
    """Lit une table et renvoie un DataFrame, avec ts comme index."""
    with conn.cursor() as cur:
        cur.execute(sql, params)
        df = pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])
    df["ts"] = pd.to_datetime(df["ts"])
    return df.set_index("ts").astype(float)


def lire_vent(conn, heures):
    """Vent solaire + champ magnétique des dernières heures, une ligne par minute."""
    return lire(conn, """
        SELECT date_trunc('minute', ts) AS ts, speed_kms, density_pcc, temperature_k,
               bx_nt, by_nt, bz_nt, bt_nt
        FROM (SELECT * FROM raw.solar_wind_plasma WHERE source = 'noaa_live') p
        FULL JOIN (SELECT * FROM raw.solar_wind_mag WHERE source = 'noaa_live') m USING (ts)
        WHERE ts >= (SELECT max(ts) FROM raw.solar_wind_mag WHERE source = 'noaa_live')
                    - make_interval(hours => %s)
        ORDER BY ts
    """, (heures,))


def lire_kp(conn):
    """13 mois de Kp. Si un créneau existe en double, on garde gfz (valeur définitive)."""
    kp = lire(conn, """
        SELECT DISTINCT ON (ts) ts, kp FROM raw.kp_observed
        WHERE ts >= now() - interval '13 months' AND kp BETWEEN 0 AND 9
        ORDER BY ts, (source = 'gfz') DESC
    """)
    return kp["kp"]


def nettoyer(vent):
    """Les valeurs impossibles (capteur en panne) deviennent NULL."""
    for colonne, (mini, maxi) in BORNES.items():
        vent[colonne] = vent[colonne].where(vent[colonne].between(mini, maxi))
    return vent


def decaler(vent):
    """Passe de l'heure du satellite à l'heure d'arrivée près de la Terre (comme OMNI)."""
    vitesse = vent["speed_kms"].rolling("30min").median().ffill().bfill()
    trajet = pd.to_timedelta(DISTANCE_KM / vitesse, unit="s")
    vent = vent[trajet.notna()]
    vent.index = (vent.index + pd.TimedeltaIndex(trajet.dropna())).floor("min")
    # si deux mesures arrivent à la même minute, on garde la plus récente
    return vent[~vent.index.duplicated(keep="last")].sort_index()


def ecrire_features(conn, features):
    """Écrit les features dans la table, ou les met à jour. Renvoie le nombre de lignes."""
    noms = ", ".join(FEATURE_COLUMNS)
    valeurs = ", ".join(["%s"] * len(FEATURE_COLUMNS))
    maj = ", ".join(f"{c} = EXCLUDED.{c}" for c in FEATURE_COLUMNS)
    lignes = [
        (ts.to_pydatetime(), *(None if pd.isna(v) else float(v) for v in ligne))
        for ts, ligne in zip(features.index, features.to_numpy())
    ]
    with conn.cursor() as cur:
        cur.executemany(f"""
            INSERT INTO marts.features_live (ts, {noms}) VALUES (%s, {valeurs})
            ON CONFLICT (ts) DO UPDATE SET {maj}, computed_at = now()
        """, lignes)
    return len(lignes)


def mettre_a_jour(conn, heures=2):
    """Recalcule les features des dernières heures. Renvoie le nombre de lignes écrites."""
    # 4 h de plus : la feature la plus longue regarde 3 h en arrière
    vent = lire_vent(conn, heures + 4)
    if vent.empty:
        return 0
    vent = decaler(nettoyer(vent))
    if vent.empty:
        return 0
    features = compute_features(vent, lire_kp(conn))
    features = features[features.index > features.index.max() - pd.Timedelta(hours=heures)]
    return ecrire_features(conn, features)