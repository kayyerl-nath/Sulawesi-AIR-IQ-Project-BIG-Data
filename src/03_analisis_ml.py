import os
import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    precision_score,
    recall_score,
    f1_score,
)
from xgboost import XGBRegressor

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "silver", "sulawesi_air_weather.duckdb")
GOLD_DIR = os.path.join(BASE_DIR, "data", "gold")
os.makedirs(GOLD_DIR, exist_ok=True)


def run_analysis_and_ml():
    print("=" * 70)
    print("MEMULAI ANALISIS STATISTIK & MACHINE LEARNING (GOLD LAYER)")
    print("=" * 70)

    con = duckdb.connect(DB_PATH, read_only=True)
    df = con.execute("SELECT * FROM silver_air_weather ORDER BY city, timestamp").df()
    con.close()
    print(f"[1/5] Data Silver berhasil dimuat dari DuckDB: {len(df):,} baris")

    print("[2/5] Membuat tabel agregasi tren harian, bulanan, dan ringkasan kota...")

    city_summary = (
        df.groupby(["city", "latitude", "longitude"], as_index=False)
        .agg(
            total_records=("us_aqi", "count"),
            avg_aqi=("us_aqi", "mean"),
            max_aqi=("us_aqi", "max"),
            avg_pm2_5=("pm2_5", "mean"),
            max_pm2_5=("pm2_5", "max"),
            p90_threshold=("city_p90_threshold", "first"),
            total_spike_hours=("is_aqi_spike_p90", "sum"),
            pct_above_50=("is_aqi_above_50", lambda s: round(s.mean() * 100, 2)),
            avg_temp=("temperature_2m", "mean"),
            avg_humidity=("relative_humidity_2m", "mean"),
            total_rain_mm=("precipitation", "sum"),
        )
        .round(2)
    )
    city_summary.to_csv(os.path.join(GOLD_DIR, "gold_city_summary.csv"), index=False)

    daily_trend = (
        df.groupby(["city", "date", "year", "month"], as_index=False)
        .agg(
            avg_aqi=("us_aqi", "mean"),
            max_aqi=("us_aqi", "max"),
            avg_pm2_5=("pm2_5", "mean"),
            avg_pm10=("pm10", "mean"),
            avg_temp=("temperature_2m", "mean"),
            avg_humidity=("relative_humidity_2m", "mean"),
            total_precipitation=("precipitation", "sum"),
            avg_wind_speed=("wind_speed_10m", "mean"),
            spike_hours=("is_aqi_spike_p90", "sum"),
        )
        .round(2)
    )
    daily_trend.to_csv(os.path.join(GOLD_DIR, "gold_daily_trend.csv"), index=False)

    df["year_month"] = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m")
    monthly_trend = (
        df.groupby(["city", "year", "month", "year_month"], as_index=False)
        .agg(
            avg_aqi=("us_aqi", "mean"),
            max_aqi=("us_aqi", "max"),
            avg_pm2_5=("pm2_5", "mean"),
            avg_temp=("temperature_2m", "mean"),
            avg_humidity=("relative_humidity_2m", "mean"),
            total_precipitation=("precipitation", "sum"),
            spike_hours=("is_aqi_spike_p90", "sum"),
        )
        .round(2)
    )
    monthly_trend.to_csv(os.path.join(GOLD_DIR, "gold_monthly_trend.csv"), index=False)

    print("[3/5] Menghitung korelasi Spearman & efek pencucian hujan (Rain Washout)...")

    weather_vars = {
        "temperature_2m": "Suhu Udara (°C)",
        "relative_humidity_2m": "Kelembapan (%)",
        "precipitation": "Curah Hujan (mm)",
        "surface_pressure": "Tekanan Udara (hPa)",
        "wind_speed_10m": "Kecepatan Angin (km/jam)",
    }

    corr_rows = []
    for city, g in df.groupby("city"):
        for col, label in weather_vars.items():
            r_aqi, p_aqi = spearmanr(g[col], g["us_aqi"])
            r_pm, p_pm = spearmanr(g[col], g["pm2_5"])
            corr_rows.append(
                {
                    "city": city,
                    "weather_var": col,
                    "weather_label": label,
                    "spearman_vs_aqi": round(float(r_aqi), 4),
                    "pvalue_vs_aqi": round(float(p_aqi), 6),
                    "spearman_vs_pm25": round(float(r_pm), 4),
                    "pvalue_vs_pm25": round(float(p_pm), 6),
                }
            )
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(os.path.join(GOLD_DIR, "gold_correlation.csv"), index=False)

    rain_df = (
        df.groupby(["city", "rain_status"], as_index=False)
        .agg(
            hours_count=("us_aqi", "count"),
            avg_aqi=("us_aqi", "mean"),
            avg_pm2_5=("pm2_5", "mean"),
            spike_rate_pct=("is_aqi_spike_p90", lambda s: round(s.mean() * 100, 2)),
        )
        .round(2)
    )
    rain_df.to_csv(os.path.join(GOLD_DIR, "gold_rain_washout.csv"), index=False)

    print("[4/5] Melatih model Random Forest vs XGBoost (Train: 2024-2025, Test: 2026)...")

    df = df.sort_values(["city", "timestamp"]).reset_index(drop=True)

    grp = df.groupby("city")
    df["us_aqi_lag_1h"] = grp["us_aqi"].shift(1)
    df["us_aqi_lag_3h"] = grp["us_aqi"].shift(3)
    df["us_aqi_lag_6h"] = grp["us_aqi"].shift(6)
    df["us_aqi_lag_24h"] = grp["us_aqi"].shift(24)
    df["pm2_5_lag_1h"] = grp["pm2_5"].shift(1)
    df["us_aqi_roll_mean_6h"] = grp["us_aqi"].transform(
        lambda s: s.shift(1).rolling(6).mean()
    )
    df["us_aqi_roll_std_6h"] = grp["us_aqi"].transform(
        lambda s: s.shift(1).rolling(6).std()
    )

    feature_cols = [
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "surface_pressure",
        "wind_speed_10m",
        "hour",
        "day_of_week",
        "month",
        "is_weekend",
        "us_aqi_lag_1h",
        "us_aqi_lag_3h",
        "us_aqi_lag_6h",
        "us_aqi_lag_24h",
        "pm2_5_lag_1h",
        "us_aqi_roll_mean_6h",
        "us_aqi_roll_std_6h",
    ]

    feature_group_map = {
        "temperature_2m": ("Cuaca", "Suhu Udara"),
        "relative_humidity_2m": ("Cuaca", "Kelembapan"),
        "precipitation": ("Cuaca", "Curah Hujan"),
        "surface_pressure": ("Cuaca", "Tekanan Udara"),
        "wind_speed_10m": ("Cuaca", "Kecepatan Angin"),
        "hour": ("Waktu", "Jam"),
        "day_of_week": ("Waktu", "Hari dalam Minggu"),
        "month": ("Waktu", "Bulan"),
        "is_weekend": ("Waktu", "Akhir Pekan"),
        "us_aqi_lag_1h": ("Historis AQI", "AQI 1 Jam Lalu"),
        "us_aqi_lag_3h": ("Historis AQI", "AQI 3 Jam Lalu"),
        "us_aqi_lag_6h": ("Historis AQI", "AQI 6 Jam Lalu"),
        "us_aqi_lag_24h": ("Historis AQI", "AQI 24 Jam Lalu"),
        "pm2_5_lag_1h": ("Historis AQI", "PM2.5 1 Jam Lalu"),
        "us_aqi_roll_mean_6h": ("Historis AQI", "Rata-rata AQI 6 Jam"),
        "us_aqi_roll_std_6h": ("Historis AQI", "Fluktuasi AQI 6 Jam"),
    }

    df_ml = df.dropna(subset=feature_cols).copy()

    metrics_rows = []
    pred_dfs = []
    fi_rows = []

    for city, g in df_ml.groupby("city"):
        train = g[g["year"] < 2026]
        test = g[g["year"] == 2026].copy()

        X_train, y_train = train[feature_cols], train["us_aqi"]
        X_test, y_test = test[feature_cols], test["us_aqi"]
        p90_thresh = float(test["city_p90_threshold"].iloc[0])

        models = {
            "Random Forest": RandomForestRegressor(
                n_estimators=100, max_depth=15, random_state=42, n_jobs=-1
            ),
            "XGBoost": XGBRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
            ),
        }

        city_results = {}
        for model_name, model in models.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
            mae = float(mean_absolute_error(y_test, preds))
            r2 = float(r2_score(y_test, preds))

            y_true_spike = (y_test >= p90_thresh).astype(int)
            y_pred_spike = (preds >= p90_thresh).astype(int)

            prec = float(precision_score(y_true_spike, y_pred_spike, zero_division=0))
            rec = float(recall_score(y_true_spike, y_pred_spike, zero_division=0))
            f1 = float(f1_score(y_true_spike, y_pred_spike, zero_division=0))

            city_results[model_name] = {
                "model": model,
                "preds": preds,
                "rmse": rmse,
                "mae": mae,
                "r2": r2,
                "spike_precision": prec,
                "spike_recall": rec,
                "spike_f1": f1,
            }

        best_model_name = min(city_results, key=lambda m: city_results[m]["rmse"])
        print(
            f"   -> {city:10s} | Terbaik: {best_model_name:13s} "
            f"(RMSE: {city_results[best_model_name]['rmse']:.2f}, "
            f"R2: {city_results[best_model_name]['r2']:.4f}, "
            f"Spike F1: {city_results[best_model_name]['spike_f1']:.2f})"
        )

        for model_name, res in city_results.items():
            metrics_rows.append(
                {
                    "city": city,
                    "model": model_name,
                    "is_best_model": "Ya" if model_name == best_model_name else "Tidak",
                    "rmse": round(res["rmse"], 3),
                    "mae": round(res["mae"], 3),
                    "r2_score": round(res["r2"], 4),
                    "spike_precision": round(res["spike_precision"], 4),
                    "spike_recall": round(res["spike_recall"], 4),
                    "spike_f1": round(res["spike_f1"], 4),
                    "p90_threshold": p90_thresh,
                }
            )

        best_res = city_results[best_model_name]
        pred_city = pd.DataFrame(
            {
                "city": test["city"].values,
                "timestamp": test["timestamp"].values,
                "date": test["date"].values,
                "month": test["month"].values,
                "best_model": best_model_name,
                "actual_aqi": np.round(y_test.values, 2),
                "predicted_aqi": np.round(best_res["preds"], 2),
                "abs_error": np.round(np.abs(y_test.values - best_res["preds"]), 2),
                "p90_threshold": p90_thresh,
                "actual_spike": (y_test.values >= p90_thresh).astype(int),
                "predicted_spike": (best_res["preds"] >= p90_thresh).astype(int),
            }
        )
        pred_dfs.append(pred_city)

        importances = best_res["model"].feature_importances_
        for feat, imp in zip(feature_cols, importances):
            group, label = feature_group_map[feat]
            fi_rows.append(
                {
                    "city": city,
                    "best_model": best_model_name,
                    "feature": feat,
                    "feature_label": label,
                    "feature_group": group,
                    "importance": round(float(imp), 6),
                    "importance_pct": round(float(imp) * 100, 2),
                }
            )

    print("[5/5] Menyimpan seluruh tabel Gold Layer (.csv) untuk Power BI...")
    metrics_df = pd.DataFrame(metrics_rows)
    predictions_df = pd.concat(pred_dfs, ignore_index=True)
    fi_df = pd.DataFrame(fi_rows)

    metrics_df.to_csv(os.path.join(GOLD_DIR, "gold_ml_metrics.csv"), index=False)
    predictions_df.to_csv(os.path.join(GOLD_DIR, "gold_ml_predictions.csv"), index=False)
    fi_df.to_csv(os.path.join(GOLD_DIR, "gold_feature_importance.csv"), index=False)

    print("\n--- PERBANDINGAN PERFORMA MODEL (DATA UJI 2026) ---")
    print(
        metrics_df[
            ["city", "model", "is_best_model", "rmse", "mae", "r2_score", "spike_f1"]
        ].to_string(index=False)
    )

    print("\n--- TOP 1 FAKTOR CUACA PALING DOMINAN PER KOTA (DARI FEATURE IMPORTANCE) ---")
    weather_fi = (
        fi_df[fi_df["feature_group"] == "Cuaca"]
        .sort_values(["city", "importance"], ascending=[True, False])
        .groupby("city")
        .first()
        .reset_index()
    )
    print(
        weather_fi[["city", "best_model", "feature_label", "importance_pct"]].to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print(f"ANALISIS & ML SELESAI! 7 file CSV tersimpan di: {GOLD_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    run_analysis_and_ml()
