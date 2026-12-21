"""Calcul des features AuroraCast, partagé entre batch (Hanane) et streaming (Aldjia)."""
import numpy as np
import pandas as pd

PROTON_MASS_FACTOR = 1.6726e-6  # pour obtenir des nPa avec n en /cm3 et v en km/s
WINDOW = "30min"
MIN_POINTS = 20  # on accepte jusqu'à 10 minutes manquantes sur 30
KP_SLOT = pd.Timedelta(hours=3)

FEATURE_COLUMNS = [
    "speed_mean_30m", "density_mean_30m", "bz_mean_30m", "bz_min_30m", "bt_mean_30m",
    "pdyn_npa", "ey_mvm", "bz_mean_1h", "bz_min_1h", "speed_max_3h",
    "kp_last", "kp_trend_6h", "kp_lag_24h", "storms_7d", "kp_max_7d_last_year",
    "hour_utc", "doy", "month",
]


def dynamic_pressure(density_pcc, speed_kms):
    """Pression dynamique du vent solaire (nPa)."""
    return PROTON_MASS_FACTOR * density_pcc * speed_kms ** 2


def electric_field(speed_kms, bz_nt):
    """Champ électrique Ey (mV/m) : ne compte que quand Bz est orienté sud (négatif)."""
    bz_south = np.maximum(-bz_nt, 0)
    return speed_kms * bz_south * 1e-3


def add_solar_wind_features(sw: pd.DataFrame) -> pd.DataFrame:
    """Entrée : une ligne par minute, index = ts (trié), colonnes de STG_SOLAR_WIND_1MIN."""
    roll = sw.rolling(WINDOW, min_periods=MIN_POINTS)
    out = pd.DataFrame(index=sw.index)
    out["speed_mean_30m"] = roll["speed_kms"].mean()
    out["density_mean_30m"] = roll["density_pcc"].mean()
    out["bz_mean_30m"] = roll["bz_nt"].mean()
    out["bz_min_30m"] = roll["bz_nt"].min()
    out["bt_mean_30m"] = roll["bt_nt"].mean()
    out["pdyn_npa"] = dynamic_pressure(out["density_mean_30m"], out["speed_mean_30m"])
    out["ey_mvm"] = electric_field(out["speed_mean_30m"], out["bz_mean_30m"])
    roll_1h = sw.rolling("1h", min_periods=40)
    roll_3h = sw.rolling("3h", min_periods=120)
    out["bz_mean_1h"] = roll_1h["bz_nt"].mean()
    out["bz_min_1h"] = roll_1h["bz_nt"].min()
    out["speed_max_3h"] = roll_3h["speed_kms"].max()
    return out


def add_kp_features(kp: pd.Series, index: pd.DatetimeIndex) -> pd.DataFrame:
    """kp : Kp 3 h (index = début du créneau). Chaque Kp n'est utilisé qu'une fois connu."""
    known = kp.sort_index().copy()
    known.index = known.index + KP_SLOT
    kp_max_7d = known.rolling("7D").max()
    feats = pd.concat({
        "kp_last": known,
        "kp_trend_6h": known - known.shift(2),
        "kp_lag_24h": known.shift(freq="24h"),
        "storms_7d": (known >= 5).astype(float).rolling("7D").sum(),
        "kp_max_7d_last_year": kp_max_7d.shift(freq="365D"),
    }, axis=1).sort_index().ffill()
    return feats.reindex(index, method="ffill")


def add_time_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(
        {"hour_utc": index.hour, "doy": index.day_of_year, "month": index.month}, index=index
    )


def compute_features(sw: pd.DataFrame, kp: pd.Series) -> pd.DataFrame:
    """Point d'entrée unique, utilisé par le batch ET le streaming."""
    sw = sw.sort_index()
    feats = pd.concat(
        [add_solar_wind_features(sw), add_kp_features(kp, sw.index), add_time_features(sw.index)],
        axis=1,
    )
    return feats[FEATURE_COLUMNS]