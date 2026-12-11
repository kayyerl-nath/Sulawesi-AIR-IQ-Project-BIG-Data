# 🌫️ Pengaruh Faktor Cuaca terhadap Polusi Udara & Prediksi Lonjakan AQI Multi-Kota Pulau Sulawesi (Januari 2024 – November 2026)

Proyek *end-to-end* Big Data yang mengintegrasikan akuisisi data otomatis dari API terbuka, penyimpanan berbasis *Medallion Architecture* (**Bronze – Silver – Gold**), pemrosesan SQL analitik menggunakan **DuckDB**, pemodelan *Machine Learning* (**Random Forest vs. XGBoost**), serta penyajian **Web Dashboard Interaktif** berbasis **Streamlit & Plotly**.

## 📌 Ringkasan Proyek

* **Cakupan Wilayah (5 Ibu Kota Provinsi Pulau Sulawesi):**

  * **Manado** (Sulawesi Utara): `1.4748, 124.8421`

  * **Makassar** (Sulawesi Selatan): `-5.1477, 119.4327`

  * **Palu** (Sulawesi Tengah): `-0.8917, 119.8707`

  * **Kendari** (Sulawesi Tenggara): `-3.9985, 122.5130`

  * **Gorontalo** (Gorontalo): `0.5435, 123.0568`

* **Periode Data:** 1 Januari 2024 – 30 November 2026 (resolusi per jam, total **127.800 baris** data bersih terintegrasi).

* **Sumber Data:**

  * [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api) (`pm2_5`, `pm10`, `us_aqi`)

  * [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (`temperature_2m`, `relative_humidity_2m`, `precipitation`, `surface_pressure`, `wind_speed_10m`)

## 🏗️ Arsitektur Sistem (*Medallion Architecture*)

```
[1. SUMBER DATA (API TERBUKA)]
 ├── Open-Meteo Air Quality API (JSON)
 └── Open-Meteo Historical Weather API (JSON)
                │
                ▼
[2. AKUISISI DATA — BRONZE LAYER (src/01_akuisisi.py)]
 - Batch ingestion per kota & per tahun + retry mechanism
 - Output: 30 file Raw Data Lake lokal (data/bronze/*.parquet)
                │
                ▼
[3. PENYIMPANAN & ETL — SILVER LAYER (src/02_etl_duckdb.py)]
 - INNER JOIN (city + timestamp), deduplikasi, interpolasi linear
 - Pelabelan kategori US AQI, status hujan, & ambang lonjakan (P90)
 - Output: sulawesi_air_weather.duckdb + cleaned_air_weather.parquet
                │
                ▼
[4. ANALISIS & MACHINE LEARNING — GOLD LAYER (src/03_analisis_ml.py)]
 - Agregasi tren harian/bulanan, Korelasi Spearman, analisis Rain Washout
 - Feature Engineering (Lag 1h, 3h, 6h, 24h & Rolling 6h)
 - Chronological Split (Latih: 2024–2025 | Uji: 2026)
 - Komparasi Random Forest vs XGBoost + Feature Importance
 - Output: 8 tabel analitik siap pakai (data/gold/*.csv)
                │
                ▼
[5. VISUALISASI INTERAKTIF (src/04_dashboard.py)]
 - Web Dashboard Streamlit + Plotly (Peta, Tren, Heatmap Korelasi, Evaluasi ML)

```

## 📁 Struktur Direktori

```
bigdata_sulawesi/
├── data/
│   ├── bronze/
│   │   ├── air_quality/          # 15 file .parquet mentah kualitas udara
│   │   └── weather/              # 15 file .parquet mentah cuaca historis
│   ├── silver/
│   │   ├── sulawesi_air_weather.duckdb
│   │   └── cleaned_air_weather.parquet
│   └── gold/                     # 8 file .csv agregasi, korelasi, & evaluasi ML
├── src/
│   ├── 01_akuisisi.py            # Script akuisisi API -> Bronze (.parquet)
│   ├── 02_etl_duckdb.py          # Script ETL DuckDB -> Silver (.duckdb & .parquet)
│   ├── 03_analisis_ml.py         # Script statistik & ML -> Gold (.csv)
│   └── 04_dashboard.py           # Aplikasi Web Dashboard (Streamlit + Plotly)
├── requirements.txt              # Daftar dependensi Python
└── README.md                     # Dokumentasi proyek

```

## 🚀 Cara Menjalankan Proyek

### 1. Prasyarat

* Python **3.9** atau lebih baru.

* Koneksi internet (hanya dibutuhkan jika menjalankan ulang tahap akuisisi API).

### 2. Instalasi Lingkungan

Buka terminal di folder utama proyek, lalu jalankan perintah berikut:

```
# Buat virtual environment
python -m venv venv

# Aktifkan virtual environment (Windows)
venv\Scripts\activate

# Install seluruh library yang dibutuhkan
pip install -r requirements.txt

```

*(Catatan: Jika menggunakan macOS/Linux, aktifkan virtual environment dengan `source venv/bin/activate`).*

### 3. Menjalankan Pipeline Secara Berurutan

```
# Tahap 1: Akuisisi data dari Open-Meteo API (Bronze Layer)
python src/akuisisi.py

# Tahap 2: Integrasi, pembersihan, & penyimpanan DuckDB (Silver Layer)
python src/etl_duckdb.py

# Tahap 3: Analisis korelasi Spearman & pemodelan ML (Gold Layer)
python src/analysis.py

# Tahap 4: Membuka Web Dashboard Interaktif di browser (http://localhost:8501)
streamlit run src/dashboard.py

```

> **Tips:** Jika folder `data/gold/` sudah tersedia di dalam repositori ini, kamu bisa langsung menjalankan langkah terakhir (`streamlit run src/04_dashboard.py`) tanpa perlu menarik ulang data dari API.

## 📊 Fitur Web Dashboard (`04_dashboard.py`)

1. **Tab 1 — Tren Multi-Kota (RM #1):** Kartu KPI ringkasan, peta sebaran geospasial Pulau Sulawesi, perbandingan rata-rata AQI vs ambang lonjakan P90, serta grafik tren bulanan US AQI & $\text{PM}_{2.5}$.

2. **Tab 2 — Korelasi Cuaca & Hujan (RM #2):** *Heatmap* korelasi Spearman (variabel cuaca vs US AQI), perbandingan efek *Rain Washout* (Hujan vs Kering), dan grafik *dual-axis* curah hujan bulanan vs AQI.

3. **Tab 3 — Evaluasi & Prediksi ML (RM #3):** Tabel perbandingan metrik (RMSE, MAE, $R^2$, Spike Precision/Recall/F1) antara **Random Forest** vs **XGBoost**, kurva AQI Aktual vs Prediksi tahun 2026 beserta garis ambang P90, serta grafik *Feature Importance* khusus faktor cuaca.

## 👥 Tim Penyusun

Tugas Project Mata Kuliah **Big Data** — Universitas Sam Ratulangi (2026)

1. `[Rainer Hamdani]` (`250211060010`)

2. `[Mikie Kaunang]` (`[250211060088]`)

3. `[Jonathan Londah]` (`[250211060040]`)