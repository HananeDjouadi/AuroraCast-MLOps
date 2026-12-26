"""Compare LightGBM à la prévision officielle de la NOAA, sur la période de test."""
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlflow
import pandas as pd
import requests

from libs.features import FEATURE_COLUMNS
from ml.predict import load_model
from ml.storm_threshold import model_periods, read_threshold
from ml.train import MLFLOW_URI, STORM_KP, TARGETS, compute_scores, compute_storm_scores, load_data

# Archive de la NOAA : une prévision du Kp sur 3 jours, publiée à 00h30 et à 12h30 UTC
URL = "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/3day_forecast"
FOLDER = Path("data/noaa")
NOAA_STORM_KP = 4.67  # la NOAA annonce une tempête (niveau G1) à partir de 4.67


def download(date):
    """Télécharge une prévision, sauf si elle est déjà sur le PC. Renvoie son texte, ou None."""
    name = f"{date:%Y%m%d%H%M}three_day_forecast.txt"
    file = FOLDER / name
    if not file.exists():
        response = requests.get(f"{URL}/{date:%Y/%m}/{name}", timeout=60)
        if response.status_code == 404:  # quelques prévisions manquent dans l'archive
            return None
        response.raise_for_status()
        file.write_bytes(response.content)
    return file.read_text(errors="replace")


def read_forecast(text):
    """Lit le tableau du Kp prévu : une ligne par créneau de 3 h, pour 3 jours."""
    issued = pd.to_datetime(re.search(r":Issued: (\d{4} \w{3} \d+ \d{4})", text)[1], format="%Y %b %d %H%M")
    table = text[text.index("NOAA Kp index breakdown"):]
    first_day = re.search(r"\n\s+(\w{3} \d+)\s+\w{3} \d+\s+\w{3} \d+", table)[1]
    day = pd.to_datetime(f"{issued.year} {first_day}", format="%Y %b %d")
    if day < issued - pd.Timedelta(days=180):  # prévision de fin décembre pour janvier
        day += pd.DateOffset(years=1)

    rows = []
    for hour, values in re.findall(r"^(\d\d)-\d\dUT(.*)$", table, flags=re.MULTILINE):
        values = re.sub(r"\(G\d\)", "", values).split()  # « 4.67 (G1) » devient « 4.67 »
        for i, kp in enumerate(values):
            rows.append({"issued": issued, "slot": day + pd.Timedelta(days=i, hours=int(hour)), "kp": float(kp)})
    return rows


def load_forecasts(start, end):
    """Renvoie toutes les prévisions de la période."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range(start.normalize() + pd.Timedelta(minutes=30), end, freq="12h")
    with ThreadPoolExecutor(4) as pool:
        texts = [text for text in pool.map(download, dates) if text]
    print(f"Prévisions de la NOAA : {len(texts)} sur {len(dates)}")
    return pd.DataFrame([row for text in texts for row in read_forecast(text)])


def noaa_prediction(forecasts, dates, h):
    """À chaque date, prend la dernière prévision déjà publiée, pour le créneau visé dans h heures."""
    issued = pd.DatetimeIndex(forecasts["issued"].unique()).sort_values()
    last = issued.searchsorted(dates, side="right") - 1
    known = last >= 0
    slots = (dates + pd.Timedelta(hours=h)).floor("3h")
    kp = forecasts.drop_duplicates(["issued", "slot"], keep="last").set_index(["issued", "slot"])["kp"]
    keys = pd.MultiIndex.from_arrays([issued[last[known]], slots[known]])
    return pd.Series(kp.reindex(keys).to_numpy(), index=dates[known]).reindex(dates)


if __name__ == "__main__":
    mlflow.set_tracking_uri(MLFLOW_URI)
    df = load_data()
    test = df[df["split"] == "test"]
    forecasts = load_forecasts(test.index.min(), test.index.max())

    for h, target in TARGETS.items():
        noaa = noaa_prediction(forecasts, test.index, h).dropna()
        kp_model, kp_version = load_model(f"kp_{h}h")
        storm_model, storm_version = load_model(f"storm_{h}h")
        client = mlflow.MlflowClient()
        start = max(model_periods(client, f"kp_{h}h", kp_version)[1],
                    model_periods(client, f"storm_{h}h", storm_version)[1])
        noaa = noaa[noaa.index >= start]  # jamais des dates vues à l'entraînement
        rows = test.loc[noaa.index]  # les trois sont notés sur les mêmes dates
        X, y = rows[FEATURE_COLUMNS], rows[target]
        proba = pd.Series(storm_model.predict_proba(X)[:, 1], index=X.index)

        scores = compute_scores("persistence", y, rows["kp_last"])
        scores.update(compute_scores("noaa", y, noaa))
        scores.update(compute_scores("lightgbm", y, pd.Series(kp_model.predict(X), index=X.index).clip(0, 9)))
        is_storm = y >= STORM_KP
        scores.update(compute_storm_scores("noaa", is_storm, noaa >= NOAA_STORM_KP))
        scores.update(compute_storm_scores(
            "lightgbm", is_storm, proba >= read_threshold(f"storm_{h}h", storm_version)))

        print(f"\nÀ {h} h ({len(rows)} lignes)")
        for name, value in scores.items():
            print(f"  {name:<24} {value:.2f}")
