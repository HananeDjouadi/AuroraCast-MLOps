"""Vérifie le code des modèles sur de petits exemples calculés à la main."""
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from libs.features import FEATURE_COLUMNS
from ml.compare_noaa import noaa_prediction, read_forecast
from ml.explain import compute_shap
from ml.make_fake_data import make_training_set
from ml.storm_threshold import choose_threshold
from ml.train import compute_scores, compute_storm_scores, recent_split
from ml.train_lstm import INPUTS, STEPS, make_sequences


def make_table(n=100):
    """Fabrique une petite table : une ligne toutes les 10 min, avec des valeurs au hasard."""
    ts = pd.date_range("2025-01-01", periods=n, freq="10min", name="ts")
    values = np.random.default_rng(0).normal(size=(n, len(FEATURE_COLUMNS)))
    return pd.DataFrame(values, index=ts, columns=FEATURE_COLUMNS).assign(split="train")


def test_cible_bon_creneau():
    # À 14h30, dans 1 h il sera 15h30 -> créneau 15h. Dans 3 h il sera 17h30 -> créneau 15h aussi
    # À 15h30, dans 3 h il sera 18h30 -> créneau 18h
    minutes = pd.date_range("2025-03-01", periods=2 * 1440, freq="1min")
    sw = pd.DataFrame({"speed_kms": 400.0, "density_pcc": 5.0, "bz_nt": -5.0, "bt_nt": 8.0}, index=minutes)
    slots = pd.date_range("2025-03-01", periods=16, freq="3h")
    kp = pd.Series(np.arange(16) / 2, index=slots, name="kp")

    df = make_training_set(sw, kp)
    assert df.loc["2025-03-01 14:30", "kp_target_1h"] == kp["2025-03-01 15:00"]
    assert df.loc["2025-03-01 14:30", "kp_target_3h"] == kp["2025-03-01 15:00"]
    assert df.loc["2025-03-01 15:30", "kp_target_3h"] == kp["2025-03-01 18:00"]


def test_erreur_moyenne():
    # Erreurs : 1, 0 et 2 -> moyenne 1. Une seule tempête (Kp 6), avec une erreur de 2
    scores = compute_scores("m", pd.Series([2.0, 3.0, 6.0]), pd.Series([3.0, 3.0, 4.0]))
    assert scores["m_mae"] == pytest.approx(1)
    assert scores["m_mae_storms"] == pytest.approx(2)


def test_score_des_alertes():
    # 2 tempêtes dont 1 annoncée -> 50 %. 3 alertes dont 1 juste -> 33 %
    is_storm = np.array([True, True, False, False])
    alert = np.array([True, False, True, True])
    scores = compute_storm_scores("m", is_storm, alert)
    assert scores["m_detected"] == pytest.approx(1 / 2)
    assert scores["m_correct"] == pytest.approx(1 / 3)


def test_seuil_separe_les_tempetes():
    # Les tempêtes ont au moins 30 % de risque, les autres au plus 20 %
    is_storm = np.array([False, False, False, True, True])
    proba = np.array([0.05, 0.10, 0.20, 0.30, 0.40])
    assert 0.20 < choose_threshold(is_storm, proba) <= 0.30


def test_lstm_ne_voit_pas_le_futur():
    # Changer la dernière ligne ne doit pas modifier les séries d'avant
    df = make_table()
    changed = df.copy()
    changed.iloc[-1, changed.columns.get_loc("kp_last")] = 9
    changed["split"] = df["split"] = ["train"] * 50 + ["test"] * 50
    before, _ = make_sequences(df)
    after, _ = make_sequences(changed)
    assert np.array_equal(before[:-1], after[:-1])
    assert not np.array_equal(before[-1], after[-1])


def test_lstm_remplit_les_trous():
    # Une ligne absente : elle reprend les 5 mesures d'avant, et la dernière colonne signale le trou
    df = make_table()
    hole = df.index[50]
    X, dates = make_sequences(df.drop(hole))
    assert X.shape == (100 - STEPS, STEPS, INPUTS)  # 65 séries sans trou, moins la date absente
    assert hole not in dates
    after = X[dates.get_loc(df.index[51])]  # avant-dernier point = le trou
    assert np.array_equal(after[-2, :-1], after[-3, :-1])
    assert after[-2, -1] == 1 and after[-3, -1] == 0


def test_shap_retombe_sur_la_prediction():
    # Départ + part de chaque variable = Kp prédit
    X = make_table(300)[FEATURE_COLUMNS]
    model = lgb.LGBMRegressor(n_estimators=20, verbose=-1).fit(X, X["ey_mvm"] * 2 + 3)
    assert compute_shap(model, X).sum(axis=1).to_numpy() == pytest.approx(model.predict(X))


def test_noaa_lit_la_bonne_prevision():
    # Deux prévisions : à 00h35 la NOAA annonce 4.67, à 12h30 elle corrige à 3.00
    def forecast(hour, kp):
        return (f":Issued: 2026 Dec 31 {hour} UTC\nNOAA Kp index breakdown Dec 31-Jan 02 2027\n\n"
                "             Dec 31       Jan 01       Jan 02\n"
                f"15-18UT       {kp}    2.67         2.33         \n")

    forecasts = pd.DataFrame(read_forecast(forecast("0035", "4.67 (G1)")) + read_forecast(forecast("1230", "3.00")))
    assert forecasts["slot"].max() == pd.Timestamp("2027-01-02 15:00")  # le changement d'année est bien géré

    # À 12h20, seule la prévision de 00h35 est connue. À 14h30, on connaît aussi celle de 12h30
    dates = pd.DatetimeIndex(["2026-12-31 00:10", "2026-12-31 12:20", "2026-12-31 14:30"])
    kp = noaa_prediction(forecasts, dates, 3)
    assert np.isnan(kp.iloc[0])  # avant la première prévision
    assert kp.iloc[1] == 4.67
    assert kp.iloc[2] == 3.0


def test_decoupage_recent():
    index = pd.date_range("2015-01-01", "2026-12-24 20:50", freq="1h", name="ts")
    dates = recent_split(pd.DataFrame({"split": "train"}, index=index)).groupby("split").apply(lambda part: part.index[0])
    assert dates["train"] == pd.Timestamp("2015-01-01")
    assert dates["valid"] == pd.Timestamp("2025-06-24")
    assert dates["test"] == pd.Timestamp("2026-06-24")
