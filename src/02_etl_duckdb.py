import os
import duckdb
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BRONZE_AQ_GLOB = os.path.join(BASE_DIR, "data", "bronze", "air_quality", "*.parquet").replace("\\", "/")
BRONZE_WX_GLOB = os.path.join(BASE_DIR, "data", "bronze", "weather", "*.parquet").replace("\\", "/")

SILVER_DIR = os.path.join(BASE_DIR, "data", "silver")
os.makedirs(SILVER_DIR, exist_ok=True)

DB_PATH = os.path.join(SILVER_DIR, "sulawesi_air_weather.duckdb")
SILVER_PARQUET = os.path.join(SILVER_DIR, "cleaned_air_weather.parquet")


def run_etl():
    print("=" * 65)
    print("MEMULAI PROSES PENYIMPANAN & ETL DUCKDB (SILVER LAYER)")
    print("=" * 65)

    con = duckdb.connect(DB_PATH)

    print("[1/4] Membaca seluruh file Parquet (Bronze) ke DuckDB...")
    con.execute(f"""
        CREATE OR REPLACE TABLE raw_air_quality AS
        SELECT
            city,
            latitude,
            longitude,
            CAST(time AS TIMESTAMP) AS timestamp,
            CAST(pm2_5 AS DOUBLE) AS pm2_5,
            CAST(pm10 AS DOUBLE) AS pm10,
            CAST(us_aqi AS DOUBLE) AS us_aqi
        FROM read_parquet('{BRONZE_AQ_GLOB}')
    """)

    con.execute(f"""
        CREATE OR REPLACE TABLE raw_weather AS
        SELECT
            city,
            CAST(time AS TIMESTAMP) AS timestamp,
            CAST(temperature_2m AS DOUBLE) AS temperature_2m,
            CAST(relative_humidity_2m AS DOUBLE) AS relative_humidity_2m,
            CAST(precipitation AS DOUBLE) AS precipitation,
            CAST(surface_pressure AS DOUBLE) AS surface_pressure,
            CAST(wind_speed_10m AS DOUBLE) AS wind_speed_10m
        FROM read_parquet('{BRONZE_WX_GLOB}')
    """)

    aq_count = con.execute("SELECT COUNT(*) FROM raw_air_quality").fetchone()[0]
    wx_count = con.execute("SELECT COUNT(*) FROM raw_weather").fetchone()[0]
    print(f"   -> Total baris Air Quality : {aq_count:,}")
    print(f"   -> Total baris Weather     : {wx_count:,}")

    print("[2/4] Menggabungkan (INNER JOIN) data polusi dan cuaca...")
    df_joined = con.execute("""
        SELECT
            a.city,
            a.latitude,
            a.longitude,
            a.timestamp,
            a.pm2_5,
            a.pm10,
            a.us_aqi,
            w.temperature_2m,
            w.relative_humidity_2m,
            w.precipitation,
            w.surface_pressure,
            w.wind_speed_10m
        FROM raw_air_quality a
        INNER JOIN raw_weather w
            ON a.city = w.city AND a.timestamp = w.timestamp
        ORDER BY a.city, a.timestamp
    """).df()

    before_dedup = len(df_joined)
    df_joined = df_joined.drop_duplicates(subset=["city", "timestamp"]).reset_index(drop=True)
    print(f"   -> Baris hasil JOIN        : {before_dedup:,} (Duplikat dihapus: {before_dedup - len(df_joined):,})")

    print("[3/4] Membersihkan missing values dengan interpolasi linear...")
    num_cols = [
        "pm2_5", "pm10", "us_aqi",
        "temperature_2m", "relative_humidity_2m",
        "precipitation", "surface_pressure", "wind_speed_10m"
    ]
    missing_before = int(df_joined[num_cols].isna().sum().sum())

    for col in num_cols:
        df_joined[col] = (
            df_joined.groupby("city")[col]
            .transform(lambda s: s.interpolate(method="linear").bfill().ffill())
        )

    missing_after = int(df_joined[num_cols].isna().sum().sum())
    print(f"   -> Missing values sebelum  : {missing_before:,}")
    print(f"   -> Missing values sesudah  : {missing_after:,}")

    print("[4/4] Membuat tabel Silver + kategori AQI, status hujan & ambang lonjakan (P90)...")
    con.register("df_cleaned_view", df_joined)

    con.execute("""
        CREATE OR REPLACE TABLE city_thresholds AS
        SELECT
            city,
            ROUND(AVG(us_aqi), 2) AS avg_aqi,
            ROUND(QUANTILE_CONT(us_aqi, 0.90), 2) AS p90_aqi,
            ROUND(MAX(us_aqi), 2) AS max_aqi
        FROM df_cleaned_view
        GROUP BY city
        ORDER BY avg_aqi DESC
    """)

    con.execute("""
        CREATE OR REPLACE TABLE silver_air_weather AS
        SELECT
            d.*,
            CAST(d.timestamp AS DATE) AS date,
            EXTRACT(YEAR FROM d.timestamp) AS year,
            EXTRACT(MONTH FROM d.timestamp) AS month,
            EXTRACT(DAY FROM d.timestamp) AS day,
            EXTRACT(HOUR FROM d.timestamp) AS hour,
            EXTRACT(DOW FROM d.timestamp) AS day_of_week,
            CASE WHEN EXTRACT(DOW FROM d.timestamp) IN (0, 6) THEN 1 ELSE 0 END AS is_weekend,
            CASE
                WHEN d.us_aqi <= 50  THEN 'Good'
                WHEN d.us_aqi <= 100 THEN 'Moderate'
                WHEN d.us_aqi <= 150 THEN 'Unhealthy for Sensitive Groups'
                WHEN d.us_aqi <= 200 THEN 'Unhealthy'
                WHEN d.us_aqi <= 300 THEN 'Very Unhealthy'
                ELSE 'Hazardous'
            END AS aqi_category,
            CASE
                WHEN d.precipitation > 0.1 THEN 'Hujan'
                ELSE 'Kering'
            END AS rain_status,
            t.p90_aqi AS city_p90_threshold,
            CASE
                WHEN d.us_aqi >= t.p90_aqi THEN 1
                ELSE 0
            END AS is_aqi_spike_p90,
            CASE
                WHEN d.us_aqi > 50 THEN 1
                ELSE 0
            END AS is_aqi_above_50
        FROM df_cleaned_view d
        INNER JOIN city_thresholds t ON d.city = t.city
        ORDER BY d.city, d.timestamp
    """)

    con.execute(f"""
        COPY silver_air_weather TO '{SILVER_PARQUET.replace("\\", "/")}' (FORMAT PARQUET)
    """)

    print("\n--- RINGKASAN KUALITAS UDARA & AMBANG LONJAKAN (P90) PER KOTA ---")
    summary_df = con.execute("SELECT * FROM city_thresholds").df()
    print(summary_df.to_string(index=False))

    print("\n--- CONTOH 5 BARIS PERTAMA TABEL SILVER ---")
    sample_df = con.execute("""
        SELECT city, timestamp, pm2_5, us_aqi, aqi_category, temperature_2m, precipitation, rain_status, is_aqi_spike_p90
        FROM silver_air_weather
        LIMIT 5
    """).df()
    print(sample_df.to_string(index=False))

    con.close()
    print("\n" + "=" * 65)
    print(f"ETL SELESAI!")
    print(f"Database DuckDB : {DB_PATH}")
    print(f"Parquet Silver  : {SILVER_PARQUET}")
    print("=" * 65)


if __name__ == "__main__":
    run_etl()
