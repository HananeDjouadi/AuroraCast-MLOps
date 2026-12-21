import pytest
from libs.features import dynamic_pressure, electric_field
import numpy as np
import pandas as pd
from libs.features import add_solar_wind_features
from libs.features import compute_features, FEATURE_COLUMNS
from libs.features import add_kp_features


def test_dynamic_pressure_valeur_typique():
    # 5 particules/cm3 à 400 km/s -> environ 1.34 nPa (vent solaire calme)
    assert dynamic_pressure(5, 400) == pytest.approx(1.338, rel=1e-3)


def test_electric_field_bz_sud():
    # 400 km/s, Bz = -10 nT -> 4 mV/m
    assert electric_field(400, -10) == pytest.approx(4.0)


def test_electric_field_bz_nord_vaut_zero():
    # Bz positif (nord) : pas d'énergie qui entre -> 0
    assert electric_field(400, 5) == 0


def make_sw(n_minutes=60, speed=400.0, bz=-5.0):
    """Fabrique un faux vent solaire : une ligne par minute."""
    idx = pd.date_range("2026-01-01 00:00", periods=n_minutes, freq="1min")
    return pd.DataFrame(
        {"speed_kms": speed, "density_pcc": 5.0, "bz_nt": bz, "bt_nt": 8.0}, index=idx
    )


def test_moyenne_valeur_constante():
    out = add_solar_wind_features(make_sw())
    assert out["speed_mean_30m"].iloc[-1] == pytest.approx(400.0)
    assert out["ey_mvm"].iloc[-1] == pytest.approx(2.0)  # 400 * 5 * 1e-3


def test_pas_assez_de_points_au_debut():
    out = add_solar_wind_features(make_sw())
    assert out["speed_mean_30m"].iloc[:19].isna().all()  # moins de 20 minutes -> NULL
    assert out["speed_mean_30m"].iloc[19:].notna().all()


def test_pas_de_fuite_du_futur():
    sw = make_sw()
    avant = add_solar_wind_features(sw)
    sw.iloc[-1, sw.columns.get_loc("speed_kms")] = 2000.0  # on change la dernière minute
    apres = add_solar_wind_features(sw)
    # les minutes d'avant ne doivent PAS bouger
    pd.testing.assert_frame_equal(avant.iloc[:-1], apres.iloc[:-1])


def make_kp():
    # créneaux 00h, 03h, 06h, 09h avec Kp = 1, 2, 3, 4
    idx = pd.date_range("2026-01-01 00:00", periods=4, freq="3h")
    return pd.Series([1.0, 2.0, 3.0, 4.0], index=idx)


def at(*heures):
    return pd.DatetimeIndex([f"2026-01-01 {h}" for h in heures])


def test_kp_pas_encore_connu():
    out = add_kp_features(make_kp(), at("02:00", "07:59", "09:00"))
    assert np.isnan(out["kp_last"].iloc[0])   # 02h : aucun créneau terminé
    assert out["kp_last"].iloc[1] == 2.0      # 07h59 : le créneau 06-09h n'est pas fini -> Kp de 03-06h
    assert out["kp_last"].iloc[2] == 3.0      # 09h : le créneau 06-09h vient de finir


def test_kp_tendance_6h():
    out = add_kp_features(make_kp(), at("09:00"))
    assert out["kp_trend_6h"].iloc[0] == 2.0  # Kp connu à 09h (3) - Kp connu à 03h (1)


def test_compute_features_respecte_le_contrat():
    sw = make_sw(n_minutes=600)  # 10 h de données
    out = compute_features(sw, make_kp())
    assert list(out.columns) == FEATURE_COLUMNS  # mêmes noms, même ordre que le contrat
    assert len(out) == len(sw)                   # une ligne par minute


def test_fenetres_1h_et_3h():
    sw = make_sw(n_minutes=240, speed=400.0, bz=-5.0)
    sw.iloc[100, sw.columns.get_loc("speed_kms")] = 900.0  # un pic de vitesse à la minute 100
    out = add_solar_wind_features(sw)
    assert out["bz_mean_1h"].iloc[-1] == pytest.approx(-5.0)
    assert out["speed_max_3h"].iloc[-1] == 900.0  # minute 239 : le pic a moins de 3 h

def test_lags_kp():
    idx = pd.date_range("2026-01-01 00:00", periods=24, freq="3h")  # 3 jours
    kp = pd.Series([float(i) for i in range(24)], index=idx)       # Kp = 0, 1, 2, ...
    out = add_kp_features(kp, pd.DatetimeIndex(["2026-01-02 03:00"]))
    assert out["kp_last"].iloc[0] == 8.0      # créneau 8 (00h-03h le 2 janv.) vient de finir
    assert out["kp_lag_24h"].iloc[0] == 0.0   # 24 h avant : seul le créneau 0 était fini
    assert out["storms_7d"].iloc[0] == 4.0    # créneaux 5, 6, 7, 8 ont Kp >= 5