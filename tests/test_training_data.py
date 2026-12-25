"""Vérifie la table d'entraînement : à relancer dès que les vraies données arrivent."""
import pandas as pd
import psycopg
import pytest

from ml.train import STORM_KP, TARGETS, load_data


@pytest.fixture(scope="module")
def df():
    """Lit la table une seule fois. Échoue tout de suite s'il manque une colonne."""
    try:
        return load_data()
    except (psycopg.OperationalError, psycopg.errors.UndefinedTable):
        pytest.skip("la base est éteinte, ou training_set n'existe pas encore")


def test_une_seule_ligne_par_date(df):
    assert df.index.is_unique
    assert df.index.is_monotonic_increasing


def test_decoupage_dans_l_ordre_du_temps(df):
    assert set(df["split"]) == {"train", "valid", "test"}
    dates = {name: part.index for name, part in df.groupby("split")}
    assert dates["train"].max() < dates["valid"].min()
    assert dates["valid"].max() < dates["test"].min()


def test_kp_entre_0_et_9(df):
    for column in ["kp_last", *TARGETS.values()]:
        assert df[column].between(0, 9).all(), column


def test_vitesse_en_km_par_seconde(df):
    # Le vent solaire va d'environ 200 à 1200 km/s
    assert df["speed_mean_30m"].dropna().between(150, 1500).all()


def test_des_tempetes_dans_chaque_periode(df):
    for target in TARGETS.values():
        assert (df[target] >= STORM_KP).groupby(df["split"]).any().all(), target


def test_cible_bon_creneau(df):
    # Le Kp d'un créneau devient « dernier Kp connu » 3 h après son début.
    # On le relit donc plus tard dans la table, et il doit être égal à la cible.
    for h, target in TARGETS.items():
        slot = (df.index + pd.Timedelta(hours=h)).floor("3h")
        known_later = df["kp_last"].reindex(slot + pd.Timedelta(hours=3)).to_numpy()
        gap = (df[target] - known_later).abs().dropna()
        assert len(gap) > 0
        assert (gap < 0.01).mean() > 0.99, target  # 1 % de marge pour les trous