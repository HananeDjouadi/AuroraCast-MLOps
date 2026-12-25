"""Vérifie le nettoyage et le décalage du direct, et la lecture des mesures NOAA."""
import numpy as np
import pandas as pd
import pytest

from streaming.features_live import DISTANCE_KM, decaler, nettoyer


def faux_vent(minutes=60, vitesse=500.0):
    """Fabrique un faux vent solaire : une ligne par minute."""
    index = pd.date_range("2026-01-01 00:00", periods=minutes, freq="1min", name="ts")
    return pd.DataFrame({
        "speed_kms": vitesse, "density_pcc": 5.0, "temperature_k": 1e5,
        "bx_nt": 1.0, "by_nt": 1.0, "bz_nt": -5.0, "bt_nt": 8.0,
    }, index=index)


def test_valeur_impossible_devient_vide():
    vent = faux_vent()
    vent.iloc[10, vent.columns.get_loc("speed_kms")] = 99999.0
    propre = nettoyer(vent)
    assert np.isnan(propre["speed_kms"].iloc[10])
    assert propre["speed_kms"].notna().sum() == 59  # les autres ne bougent pas


def test_vraie_tempete_est_gardee():
    vent = faux_vent(vitesse=900.0)
    vent["bz_nt"] = -47.9  # valeur de mai 2024
    assert nettoyer(vent).notna().all().all()


def test_decalage_vers_la_terre():
    # 1 500 000 km à 500 km/s = 3000 s = 50 minutes
    assert DISTANCE_KM / 500 == 3000
    resultat = decaler(faux_vent(vitesse=500.0))
    assert resultat.index[0] == pd.Timestamp("2026-01-01 00:50")
    assert len(resultat) == 60


def test_pas_de_minute_en_double():
    vent = faux_vent()
    vent.iloc[30:, vent.columns.get_loc("speed_kms")] = 800.0  # le vent rapide rattrape le lent
    resultat = decaler(vent)
    assert resultat.index.is_unique
    assert resultat.index.is_monotonic_increasing


def test_noaa_garde_le_satellite_actif(monkeypatch):
    pytest.importorskip("confluent_kafka")
    from ingestion import noaa_producer

    class FausseReponse:
        def raise_for_status(self):
            pass

        def json(self):
            return [
                {"time_tag": "2026-01-01T00:01:00", "active": True, "proton_speed": 450},
                {"time_tag": "2026-01-01T00:01:00", "active": False, "proton_speed": 999},
                {"time_tag": "2026-01-01T00:00:00", "active": True, "proton_speed": 440},
            ]

    monkeypatch.setattr(noaa_producer.requests, "get", lambda *a, **k: FausseReponse())
    messages = noaa_producer.lire("adresse", {"proton_speed": "speed_kms"})
    assert messages == [
        {"ts": "2026-01-01T00:00:00", "speed_kms": 440},
        {"ts": "2026-01-01T00:01:00", "speed_kms": 450},
    ]