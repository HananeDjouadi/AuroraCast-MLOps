"""Calcul des features AuroraCast, partagé entre batch (Hanane) et streaming (Aldjia)."""
import numpy as np
import pandas as pd

PROTON_MASS_FACTOR = 1.6726e-6  # pour obtenir des nPa avec n en /cm3 et v en km/s


def dynamic_pressure(density_pcc, speed_kms):
    """Pression dynamique du vent solaire (nPa).
    Plus elle est forte, plus le vent solaire « pousse » sur le bouclier magnétique de la Terre.
    """
    return PROTON_MASS_FACTOR * density_pcc * speed_kms ** 2


def electric_field(speed_kms, bz_nt):
    """Champ électrique du vent solaire Ey (mV/m).
    Ne compte que quand Bz est négatif (orienté vers le sud) :
    c'est là que l'énergie entre dans la magnétosphère et que les aurores apparaissent.
    """
    bz_south = np.maximum(-bz_nt, 0)
    return speed_kms * bz_south * 1e-3

WINDOW = "30min"
MIN_POINTS = 20  # on accepte jusqu'à 10 minutes manquantes sur 30


def add_solar_wind_features(sw: pd.DataFrame) -> pd.DataFrame:
    """Entrée : une ligne par minute, index = ts (trié), colonnes de STAGING.STG_SOLAR_WIND_1MIN.
    Sortie : les features vent solaire du contrat.
    """
    roll = sw.rolling(WINDOW, min_periods=MIN_POINTS)
    out = pd.DataFrame(index=sw.index)
    out["speed_mean_30m"] = roll["speed_kms"].mean()
    out["density_mean_30m"] = roll["density_pcc"].mean()
    out["bz_mean_30m"] = roll["bz_nt"].mean()
    out["bz_min_30m"] = roll["bz_nt"].min()
    out["bt_mean_30m"] = roll["bt_nt"].mean()
    out["pdyn_npa"] = dynamic_pressure(out["density_mean_30m"], out["speed_mean_30m"])
    out["ey_mvm"] = electric_field(out["speed_mean_30m"], out["bz_mean_30m"])
    return out


KP_SLOT = pd.Timedelta(hours=3)


def add_kp_features(kp: pd.Series, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Entrée : kp = Série du Kp, index = début du créneau de 3 h (STAGING.STG_KP_3H).
    index = les minutes pour lesquelles on veut les features.
    """
    known = kp.sort_index().copy()
    known.index = known.index + KP_SLOT          # moment où ce Kp devient connu
    trend = known - known.shift(2)               # 2 créneaux = 6 h
    feats = pd.DataFrame({"kp_last": known, "kp_trend_6h": trend})
    # pour chaque minute : la dernière valeur déjà connue
    return feats.reindex(index, method="ffill")


def add_time_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({"hour_utc": index.hour, "doy": index.dayofyear}, index=index)


# Ordre officiel des colonnes = celui du contrat (marts.features_live / marts.training_set)
FEATURE_COLUMNS = [
    "speed_mean_30m", "density_mean_30m", "bz_mean_30m", "bz_min_30m", "bt_mean_30m",
    "pdyn_npa", "ey_mvm", "kp_last", "kp_trend_6h", "hour_utc", "doy",
]


def compute_features(sw: pd.DataFrame, kp: pd.Series) -> pd.DataFrame:
    """Point d'entrée unique, utilisé par le batch ET le streaming.
    sw : vent solaire 1 min (index ts), kp : Kp 3 h (index = début du créneau).
    """
    sw = sw.sort_index()
    feats = pd.concat(
        [add_solar_wind_features(sw), add_kp_features(kp, sw.index), add_time_features(sw.index)],
        axis=1,
    )
    return feats[FEATURE_COLUMNS]