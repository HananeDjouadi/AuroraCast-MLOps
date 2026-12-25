"""Remplit raw.locations : les lieux où l'on prédit la visibilité des aurores."""
import os

import psycopg

DB_URL = os.getenv("BATCH_DB_URL", "postgresql://batch_rw:batch@localhost:5433/auroracast")

# location_id, nom, latitude, longitude, pays
LIEUX = [
    # Europe du Nord : aurores fréquentes
    ("tromso", "Tromsø", 69.65, 18.96, "Norvège"),
    ("alta", "Alta", 69.97, 23.27, "Norvège"),
    ("bodo", "Bodø", 67.28, 14.40, "Norvège"),
    ("abisko", "Abisko", 68.35, 18.83, "Suède"),
    ("kiruna", "Kiruna", 67.86, 20.23, "Suède"),
    ("rovaniemi", "Rovaniemi", 66.50, 25.73, "Finlande"),
    ("reykjavik", "Reykjavik", 64.15, -21.94, "Islande"),
    ("akureyri", "Akureyri", 65.68, -18.09, "Islande"),
    ("nuuk", "Nuuk", 64.18, -51.72, "Groenland"),
    # Amérique du Nord
    ("fairbanks", "Fairbanks", 64.84, -147.72, "États-Unis"),
    ("anchorage", "Anchorage", 61.22, -149.90, "États-Unis"),
    ("yellowknife", "Yellowknife", 62.45, -114.37, "Canada"),
    ("whitehorse", "Whitehorse", 60.72, -135.06, "Canada"),
    ("churchill", "Churchill", 58.77, -94.17, "Canada"),
    ("edmonton", "Edmonton", 53.55, -113.49, "Canada"),
    # Latitudes moyennes : aurores pendant les tempêtes
    ("oslo", "Oslo", 59.91, 10.75, "Norvège"),
    ("stockholm", "Stockholm", 59.33, 18.07, "Suède"),
    ("helsinki", "Helsinki", 60.17, 24.94, "Finlande"),
    ("edimbourg", "Édimbourg", 55.95, -3.19, "Royaume-Uni"),
    ("copenhague", "Copenhague", 55.68, 12.57, "Danemark"),
    ("berlin", "Berlin", 52.52, 13.41, "Allemagne"),
    # France : rare
    ("lille", "Lille", 50.63, 3.06, "France"),
    ("paris", "Paris", 48.86, 2.35, "France"),
    ("strasbourg", "Strasbourg", 48.57, 7.75, "France"),
    ("brest", "Brest", 48.39, -4.49, "France"),
    ("lyon", "Lyon", 45.76, 4.84, "France"),
    # Hémisphère sud : aurores australes
    ("ushuaia", "Ushuaia", -54.80, -68.30, "Argentine"),
    ("hobart", "Hobart", -42.88, 147.33, "Australie"),
    ("queenstown", "Queenstown", -45.03, 168.66, "Nouvelle-Zélande"),
    ("invercargill", "Invercargill", -46.41, 168.35, "Nouvelle-Zélande"),
]

if __name__ == "__main__":
    with psycopg.connect(DB_URL) as conn, conn.cursor() as cur:
        cur.executemany("""
            INSERT INTO raw.locations (location_id, name, lat, lon, country)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (location_id) DO UPDATE
            SET name = EXCLUDED.name, lat = EXCLUDED.lat,
                lon = EXCLUDED.lon, country = EXCLUDED.country
        """, LIEUX)
    print(f"{len(LIEUX)} lieux chargés")