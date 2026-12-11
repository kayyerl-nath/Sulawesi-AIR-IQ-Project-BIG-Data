import os
import time
import requests
import pandas as pd

CITIES = {
    "Manado":    {"lat": 1.4748,  "lon": 124.8421},
    "Makassar":  {"lat": -5.1477, "lon": 119.4327},
    "Palu":      {"lat": -0.8917, "lon": 119.8707},
    "Kendari":   {"lat": -3.9985, "lon": 122.5130},
    "Gorontalo": {"lat": 0.5435,  "lon": 123.0568},
}

DATE_RANGES = [
    ("2024", "2024-01-01", "2024-12-31"),
    ("2025", "2025-01-01", "2025-12-31"),
    ("2026", "2026-01-01", "2026-11-30"),
]

AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
AQ_VARS = "pm2_5,pm10,us_aqi"

WX_URL = "https://archive-api.open-meteo.com/v1/archive"
WX_VARS = "temperature_2m,relative_humidity_2m,precipitation,surface_pressure,wind_speed_10m"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BRONZE_AQ_DIR = os.path.join(BASE_DIR, "data", "bronze", "air_quality")
BRONZE_WX_DIR = os.path.join(BASE_DIR, "data", "bronze", "weather")

os.makedirs(BRONZE_AQ_DIR, exist_ok=True)
os.makedirs(BRONZE_WX_DIR, exist_ok=True)


def fetch_with_retry(url: str, params: dict, max_retries: int = 3) -> dict:
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"   [Peringatan] Percobaan {attempt} gagal: {e}")
            if attempt < max_retries:
                time.sleep(3 * attempt)
            else:
                raise


def run_acquisition():
    print("=" * 60)
    print("MEMULAI PROSES AKUISISI DATA (BRONZE LAYER)")
    print("=" * 60)

    total_files = 0

    for city, coord in CITIES.items():
        for year, start_date, end_date in DATE_RANGES:
            city_slug = city.lower()

            aq_path = os.path.join(BRONZE_AQ_DIR, f"aq_{city_slug}_{year}.parquet")
            if os.path.exists(aq_path):
                print(f"[SKIP] Sudah ada: aq_{city_slug}_{year}.parquet")
            else:
                print(f"[FETCH] Kualitas Udara - {city} ({year})...")
                aq_params = {
                    "latitude": coord["lat"],
                    "longitude": coord["lon"],
                    "start_date": start_date,
                    "end_date": end_date,
                    "hourly": AQ_VARS,
                    "timezone": "Asia/Makassar",
                }
                aq_json = fetch_with_retry(AQ_URL, aq_params)
                df_aq = pd.DataFrame(aq_json["hourly"])
                df_aq["city"] = city
                df_aq["latitude"] = coord["lat"]
                df_aq["longitude"] = coord["lon"]
                df_aq.to_parquet(aq_path, index=False)
                total_files += 1
                print(f"   -> Tersimpan ({len(df_aq):,} baris): {aq_path}")
                time.sleep(1.5)

            wx_path = os.path.join(BRONZE_WX_DIR, f"wx_{city_slug}_{year}.parquet")
            if os.path.exists(wx_path):
                print(f"[SKIP] Sudah ada: wx_{city_slug}_{year}.parquet")
            else:
                print(f"[FETCH] Cuaca Historis - {city} ({year})...")
                wx_params = {
                    "latitude": coord["lat"],
                    "longitude": coord["lon"],
                    "start_date": start_date,
                    "end_date": end_date,
                    "hourly": WX_VARS,
                    "timezone": "Asia/Makassar",
                }
                wx_json = fetch_with_retry(WX_URL, wx_params)
                df_wx = pd.DataFrame(wx_json["hourly"])
                df_wx["city"] = city
                df_wx.to_parquet(wx_path, index=False)
                total_files += 1
                print(f"   -> Tersimpan ({len(df_wx):,} baris): {wx_path}")
                time.sleep(1.5)

    print("=" * 60)
    print(f"AKUISISI SELESAI! Total file baru yang dibuat: {total_files}")
    print("=" * 60)


if __name__ == "__main__":
    run_acquisition()
