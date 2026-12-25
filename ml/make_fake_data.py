"""Crée de FAUSSES données pour tester le modèle, en attendant les vraies."""
from pathlib import Path

import numpy as np
import pandas as pd

from libs.features import compute_features

rng = np.random.default_rng(42)  # 42 = même hasard à chaque lancement


def smooth_noise(n, minutes):
    """Hasard qui varie doucement (moyenne 0, écart-type 1)."""
    noise = pd.Series(rng.normal(size=n + 20000)).ewm(span=minutes).mean()
    noise = noise.iloc[20000:]  # on jette le début, trop instable
    return ((noise - noise.mean()) / noise.std()).to_numpy()


def make_solar_wind():
    """Faux vent solaire : une ligne par minute, pendant 3 ans."""
    ts = pd.date_range("2023-01-01", "2025-12-31 23:59", freq="1min", name="ts")
    n = len(ts)
    sw = pd.DataFrame(index=ts)
    sw["speed_kms"] = (420 + 90 * smooth_noise(n, 2880)).clip(250, 900)
    sw["density_pcc"] = (6 + 3 * smooth_noise(n, 720)).clip(0.5, 50)
    sw["bz_nt"] = 4 * smooth_noise(n, 360)
    sw["bt_nt"] = sw["bz_nt"].abs() + 3
    return sw


def make_kp(sw):
    """Faux Kp : une valeur par créneau de 3 h, calculée à partir du vent solaire."""
    bz_south = (-sw["bz_nt"]).clip(lower=0)  # on garde seulement le Bz négatif (sud)
    ey = (sw["speed_kms"] * bz_south / 1000).resample("3h").mean()
    speed = sw["speed_kms"].resample("3h").mean()
    noise = rng.normal(0, 0.4, size=len(ey))  # une part de hasard
    kp = 1 + 1.6 * ey + (speed - 400) / 200 + noise
    return kp.clip(0, 9).rename("kp")


def make_training_set(sw, kp):
    """Assemble la table finale : features + cibles + découpage temporel."""
    df = compute_features(sw, kp).iloc[::10].copy()  # une ligne toutes les 10 min

    # Cibles : le Kp du créneau de 3 h qui contient ts + 1 h (ou ts + 3 h)
    for h in (1, 3):
        slot = (df.index + pd.Timedelta(hours=h)).floor("3h")
        df[f"kp_target_{h}h"] = kp.reindex(slot).to_numpy()
    df = df.dropna(subset=["kp_target_1h", "kp_target_3h"])

    # Découpage dans l'ordre du temps, jamais au hasard
    df["split"] = "train"                     # 2023 et 2024
    df.loc["2025-01-01":, "split"] = "valid"  # janvier à juin 2025
    df.loc["2025-07-01":, "split"] = "test"   # juillet à décembre 2025
    return df


if __name__ == "__main__":
    sw = make_solar_wind()
    kp = make_kp(sw)
    df = make_training_set(sw, kp)
    Path("data").mkdir(exist_ok=True)
    df.round(4).to_csv("data/fake_training_set.csv")
    print(df.shape)
    print(df["split"].value_counts())