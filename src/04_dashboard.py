from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


FAVICON_SVG = (
    "data:image/svg+xml,"
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'>"
    "<rect width='32' height='32' rx='8' fill='%230F172A'/>"
    "<path d='M7 20c2.5-5 5-7 9-7s6.5 2 9 7' stroke='%2338BDF8' "
    "stroke-width='2.6' fill='none' stroke-linecap='round'/>"
    "<circle cx='16' cy='11' r='2.5' fill='%2310B981'/>"
    "</svg>"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLD_DIR = os.path.join(BASE_DIR, "data", "gold")

BERKAS_GOLD: Dict[str, str] = {
    "summary": "gold_city_summary.csv",
    "daily": "gold_daily_trend.csv",
    "monthly": "gold_monthly_trend.csv",
    "corr": "gold_correlation.csv",
    "rain": "gold_rain_washout.csv",
    "metrics": "gold_ml_metrics.csv",
    "preds": "gold_ml_predictions.csv",
    "fi": "gold_feature_importance.csv",
}

WARNA_KOTA: Dict[str, str] = {
    "Makassar": "#E11D48",
    "Palu": "#EA580C",
    "Kendari": "#D97706",
    "Manado": "#0284C7",
    "Gorontalo": "#059669",
}

WARNA_GRUP_FITUR: Dict[str, str] = {
    "Cuaca": "#0284C7",
    "Historis AQI": "#0F172A",
    "Waktu": "#7C3AED",
}

NAMA_BULAN_ID: Dict[int, str] = {
    1: "Januari",
    2: "Februari",
    3: "Maret",
    4: "April",
    5: "Mei",
    6: "Juni",
    7: "Juli",
    8: "Agustus",
    9: "September",
    10: "Oktober",
    11: "November",
    12: "Desember",
}

KONFIG_PLOTLY: Dict[str, Any] = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": [
        "lasso2d",
        "select2d",
        "autoScale2d",
        "hoverClosestCartesian",
        "hoverCompareCartesian",
        "toggleSpikelines",
    ],
}

KATALOG_DATASET: Dict[str, Tuple[str, str]] = {
    "Ringkasan Kota (gold_city_summary.csv)": (
        "summary",
        "Agregasi profil kualitas udara, ambang lonjakan P90, dan rata-rata iklim per kota.",
    ),
    "Tren Bulanan (gold_monthly_trend.csv)": (
        "monthly",
        "Rekapitulasi bulanan US AQI, PM2.5, curah hujan, dan jam lonjakan (2024–2026).",
    ),
    "Tren Harian (gold_daily_trend.csv)": (
        "daily",
        "Catatan harian partikulat, suhu, kelembapan, curah hujan, angin, dan lonjakan AQI.",
    ),
    "Korelasi Cuaca (gold_correlation.csv)": (
        "corr",
        "Koefisien korelasi Spearman dan nilai-p antara variabel cuaca terhadap AQI dan PM2.5.",
    ),
    "Dampak Hujan / Rain Washout (gold_rain_washout.csv)": (
        "rain",
        "Perbandingan tingkat polusi dan probabilitas lonjakan saat kondisi hujan vs kering.",
    ),
    "Evaluasi Model ML (gold_ml_metrics.csv)": (
        "metrics",
        "Komparasi performa Random Forest dan XGBoost pada metrik RMSE, MAE, R², dan Spike F1.",
    ),
    "Prediksi Per Jam 2026 (gold_ml_predictions.csv)": (
        "preds",
        "Hasil prediksi US AQI per jam pada data uji 2026 beserta status deteksi lonjakan P90.",
    ),
    "Kontribusi Fitur / Feature Importance (gold_feature_importance.csv)": (
        "fi",
        "Bobot kontribusi fitur prediksi yang dikelompokkan ke Cuaca, Historis AQI, dan Waktu.",
    ),
}

IKON_SVG: Dict[str, str] = {
    "logo": (
        "<svg width='26' height='26' viewBox='0 0 32 32' fill='none' xmlns='http://www.w3.org/2000/svg'>"
        "<rect width='32' height='32' rx='8' fill='#0F172A'/>"
        "<path d='M6.5 21.5C9.2 15.5 12.1 13 16 13C19.9 13 22.8 15.5 25.5 21.5' "
        "stroke='#38BDF8' stroke-width='2.4' stroke-linecap='round'/>"
        "<path d='M10 21.5C11.8 17.8 13.7 16.3 16 16.3C18.3 16.3 20.2 17.8 22 21.5' "
        "stroke='#818CF8' stroke-width='2.1' stroke-linecap='round'/>"
        "<circle cx='16' cy='9.5' r='2.2' fill='#10B981'/>"
        "</svg>"
    ),
    "aktivitas": (
        "<svg width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
        "stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
        "<polyline points='22 12 18 12 15 21 9 3 6 12 2 12'/></svg>"
    ),
    "peringatan": (
        "<svg width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
        "stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
        "<path d='M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z'/>"
        "<line x1='12' y1='9' x2='12' y2='13'/><line x1='12' y1='17' x2='12.01' y2='17'/></svg>"
    ),
    "angin": (
        "<svg width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
        "stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
        "<path d='M9.59 4.59A2 2 0 1 1 11 8H2m10.59 11.41A2 2 0 1 0 14 16H2m15.73-8.27A2.5 2.5 0 1 1 19.5 12H2'/></svg>"
    ),
    "perisai": (
        "<svg width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
        "stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
        "<path d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/></svg>"
    ),
    "mesin": (
        "<svg width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
        "stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
        "<rect x='4' y='4' width='16' height='16' rx='2' ry='2'/><rect x='9' y='9' width='6' height='6'/>"
        "<line x1='9' y1='1' x2='9' y2='4'/><line x1='15' y1='1' x2='15' y2='4'/>"
        "<line x1='9' y1='20' x2='9' y2='23'/><line x1='15' y1='20' x2='15' y2='23'/>"
        "<line x1='20' y1='9' x2='23' y2='9'/><line x1='20' y1='14' x2='23' y2='14'/>"
        "<line x1='1' y1='9' x2='4' y2='9'/><line x1='1' y1='14' x2='4' y2='14'/></svg>"
    ),
    "target": (
        "<svg width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
        "stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
        "<circle cx='12' cy='12' r='10'/><circle cx='12' cy='12' r='6'/><circle cx='12' cy='12' r='2'/></svg>"
    ),
    "hujan": (
        "<svg width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
        "stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
        "<line x1='16' y1='13' x2='16' y2='21'/><line x1='8' y1='13' x2='8' y2='21'/>"
        "<line x1='12' y1='15' x2='12' y2='23'/><path d='M20 16.58A5 5 0 0 0 18 7h-1.26A8 8 0 1 0 4 15.25'/></svg>"
    ),
    "lapisan": (
        "<svg width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
        "stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
        "<polygon points='12 2 2 7 12 12 22 7 12 2'/>"
        "<polyline points='2 17 12 22 22 17'/><polyline points='2 12 12 17 22 12'/></svg>"
    ),
}


def terapkan_gaya_css() -> None:
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

            :root {
                --ink: #0F172A;
                --slate: #334155;
                --muted: #64748B;
                --border: #E2E8F0;
                --canvas: #F8FAFC;
                --surface: #FFFFFF;
            }

            html, body, [class*="css"] {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
                color: var(--ink);
            }

            #MainMenu, footer, div[data-testid="stDecoration"] {
                visibility: hidden;
                height: 0;
            }
            header[data-testid="stHeader"] {
                background: rgba(248, 250, 252, 0.88);
                backdrop-filter: blur(10px);
                border-bottom: 1px solid #E2E8F0;
                height: 3rem;
            }

            .stApp {
                background-color: var(--canvas);
            }
            .block-container {
                padding-top: 1.45rem;
                padding-bottom: 3rem;
                max-width: 1460px;
            }

            section[data-testid="stSidebar"] {
                background-color: #FFFFFF;
                border-right: 1px solid #E2E8F0;
            }
            section[data-testid="stSidebar"] .block-container {
                padding-top: 1.1rem;
                padding-left: 1.1rem;
                padding-right: 1.1rem;
            }

            .brand-lockup {
                display: flex;
                align-items: center;
                gap: 11px;
                padding: 0.2rem 0 0.9rem 0;
                border-bottom: 1px solid #E2E8F0;
                margin-bottom: 1rem;
            }
            .brand-name {
                font-family: 'Plus Jakarta Sans', sans-serif;
                font-size: 1.02rem;
                font-weight: 800;
                letter-spacing: -0.02em;
                color: #0F172A;
                line-height: 1.1;
            }
            .brand-sub {
                font-size: 0.69rem;
                font-weight: 600;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                color: #64748B;
                margin-top: 2px;
            }
            .sidebar-section-title {
                font-size: 0.69rem;
                font-weight: 700;
                letter-spacing: 0.07em;
                text-transform: uppercase;
                color: #64748B;
                margin: 1.1rem 0 0.45rem 0;
            }
            .sidebar-meta-card {
                background: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-radius: 10px;
                padding: 0.75rem 0.9rem;
                font-size: 0.78rem;
                color: #334155;
            }
            .meta-row {
                display: flex;
                justify-content: space-between;
                align-items: center;
                padding: 4.5px 0;
                border-bottom: 1px solid #EEF2F6;
                gap: 8px;
            }
            .meta-row:last-child {
                border-bottom: none;
            }
            .meta-key {
                color: #64748B;
                font-weight: 500;
            }
            .meta-val {
                color: #0F172A;
                font-weight: 600;
                font-variant-numeric: tabular-nums;
                text-align: right;
            }

            .exec-header {
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 14px;
                padding: 1.25rem 1.6rem;
                margin-bottom: 1.15rem;
                display: flex;
                justify-content: space-between;
                align-items: center;
                flex-wrap: wrap;
                gap: 1rem;
                box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            }
            .exec-eyebrow {
                display: inline-flex;
                align-items: center;
                gap: 7px;
                font-size: 0.71rem;
                font-weight: 700;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                color: #0284C7;
                margin-bottom: 0.3rem;
            }
            .status-dot {
                width: 7px;
                height: 7px;
                border-radius: 50%;
                background-color: #10B981;
                box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.18);
                display: inline-block;
            }
            .exec-title {
                font-family: 'Plus Jakarta Sans', sans-serif;
                font-size: 1.44rem;
                font-weight: 800;
                color: #0F172A;
                letter-spacing: -0.025em;
                margin: 0;
                line-height: 1.2;
            }
            .exec-desc {
                font-size: 0.86rem;
                color: #64748B;
                margin: 0.25rem 0 0 0;
            }
            .exec-pills {
                display: flex;
                flex-wrap: wrap;
                gap: 8px;
                align-items: center;
            }
            .exec-pill {
                background: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                padding: 6px 11px;
                font-size: 0.77rem;
                font-weight: 600;
                color: #334155;
                font-variant-numeric: tabular-nums;
            }
            .exec-pill strong {
                color: #0F172A;
            }

            .kpi-card {
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 12px;
                padding: 1.05rem 1.15rem;
                box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
                transition: border-color 0.15s ease, box-shadow 0.15s ease;
                height: 100%;
            }
            .kpi-card:hover {
                border-color: #CBD5E1;
                box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06);
            }
            .kpi-top {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 0.55rem;
                gap: 6px;
            }
            .kpi-label {
                font-size: 0.72rem;
                font-weight: 600;
                letter-spacing: 0.04em;
                text-transform: uppercase;
                color: #64748B;
            }
            .kpi-icon {
                width: 30px;
                height: 30px;
                border-radius: 8px;
                display: flex;
                align-items: center;
                justify-content: center;
                flex-shrink: 0;
            }
            .kpi-value {
                font-family: 'Plus Jakarta Sans', sans-serif;
                font-size: 1.72rem;
                font-weight: 800;
                color: #0F172A;
                letter-spacing: -0.025em;
                line-height: 1.15;
                font-variant-numeric: tabular-nums;
            }
            .kpi-footer {
                margin-top: 0.55rem;
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 6px;
                font-size: 0.76rem;
                color: #64748B;
            }
            .badge {
                display: inline-flex;
                align-items: center;
                padding: 2px 8px;
                border-radius: 6px;
                font-size: 0.70rem;
                font-weight: 600;
                white-space: nowrap;
            }

            div[data-testid="stVerticalBlockBorderWrapper"] {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0 !important;
                border-radius: 12px !important;
                padding: 0.45rem 0.65rem;
                box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
            }
            .panel-head {
                display: flex;
                justify-content: space-between;
                align-items: flex-start;
                padding-bottom: 0.65rem;
                margin-bottom: 0.45rem;
                border-bottom: 1px solid #F1F5F9;
                gap: 10px;
            }
            .panel-title {
                font-family: 'Plus Jakarta Sans', sans-serif;
                font-size: 0.97rem;
                font-weight: 700;
                color: #0F172A;
                margin: 0;
                letter-spacing: -0.01em;
            }
            .panel-sub {
                font-size: 0.79rem;
                color: #64748B;
                margin: 0.18rem 0 0 0;
            }
            .panel-tag {
                font-size: 0.69rem;
                font-weight: 600;
                color: #475569;
                background: #F1F5F9;
                border: 1px solid #E2E8F0;
                padding: 3px 8px;
                border-radius: 6px;
                white-space: nowrap;
            }

            .brief-strip {
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-left: 3.5px solid #0284C7;
                border-radius: 10px;
                padding: 0.78rem 1.05rem;
                margin-bottom: 1rem;
                font-size: 0.84rem;
                color: #334155;
                line-height: 1.5;
            }
            .brief-strip strong {
                color: #0F172A;
            }

            .audit-grid {
                display: grid;
                grid-template-columns: repeat(2, 1fr);
                gap: 8px;
                margin-top: 0.5rem;
            }
            .audit-cell {
                background: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                padding: 0.62rem 0.78rem;
            }
            .audit-cell-lbl {
                font-size: 0.69rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                color: #64748B;
            }
            .audit-cell-val {
                font-family: 'Plus Jakarta Sans', sans-serif;
                font-size: 1.22rem;
                font-weight: 800;
                color: #0F172A;
                margin-top: 2px;
                font-variant-numeric: tabular-nums;
            }
            .audit-cell-desc {
                font-size: 0.71rem;
                color: #64748B;
                margin-top: 1px;
            }

            .stTabs [data-baseweb="tab-list"] {
                gap: 4px;
                background-color: transparent;
                border-bottom: 1px solid #E2E8F0;
                padding: 0;
                margin-bottom: 1.25rem;
            }
            .stTabs [data-baseweb="tab"] {
                border-radius: 8px 8px 0 0;
                padding: 10px 18px;
                font-weight: 600;
                font-size: 0.87rem;
                color: #64748B;
                background-color: transparent;
                border-bottom: 2px solid transparent;
                transition: color 0.15s ease, background-color 0.15s ease;
            }
            .stTabs [data-baseweb="tab"]:hover {
                color: #0F172A;
                background-color: #F1F5F9;
            }
            .stTabs [aria-selected="true"] {
                color: #0F172A !important;
                background-color: #FFFFFF !important;
                border-bottom: 2.5px solid #0284C7 !important;
            }
            .stTabs [data-baseweb="tab-highlight"] {
                display: none;
            }

            div[role="radiogroup"] {
                gap: 4px;
                background: #F1F5F9;
                padding: 3px;
                border-radius: 8px;
                display: inline-flex;
            }
            div[role="radiogroup"] label {
                background: transparent;
                border-radius: 6px;
                padding: 3px 10px !important;
                margin: 0 !important;
                font-size: 0.78rem !important;
                font-weight: 600 !important;
            }

            .app-footer {
                margin-top: 2.2rem;
                padding-top: 1rem;
                border-top: 1px solid #E2E8F0;
                display: flex;
                justify-content: space-between;
                flex-wrap: wrap;
                gap: 0.5rem;
                font-size: 0.76rem;
                color: #94A3B8;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def status_aqi(nilai: float) -> Tuple[str, str, str]:
    if pd.isna(nilai):
        return ("N/A", "#F1F5F9", "#475569")
    if nilai <= 50:
        return ("Baik", "#DCFCE7", "#166534")
    if nilai <= 100:
        return ("Sedang", "#FEF3C7", "#92400E")
    if nilai <= 150:
        return ("Sensitif", "#FFEDD5", "#9A3412")
    return ("Tidak Sehat", "#FFE4E6", "#9F1239")


def nilai_benar(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"true", "1", "yes", "ya", "terbaik", "best"}


def format_bulan_id(bulan: int, tahun: int = 2026) -> str:
    nama = NAMA_BULAN_ID.get(int(bulan), f"Bulan {bulan}")
    return f"{nama} {tahun}"


def batas_maks_aman(series: pd.Series, pengali: float = 1.18, minimum: float = 1.0) -> float:
    if series.empty:
        return minimum
    maks = series.dropna().max()
    if pd.isna(maks) or maks <= 0:
        return minimum
    return max(float(maks) * pengali, minimum)


def sudut_batang_aman(fig: go.Figure, radius: int = 4) -> go.Figure:
    try:
        fig.update_traces(marker_cornerradius=radius)
    except ValueError:
        pass
    return fig


def gaya_grafik(
    fig: go.Figure,
    tinggi: int = 370,
    legenda_atas: bool = True,
    hovermode: str = "closest",
    margin_t: Optional[int] = None,
) -> go.Figure:
    top_m = margin_t if margin_t is not None else (38 if legenda_atas else 16)
    opsi_layout: Dict[str, Any] = dict(
        height=tinggi,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#334155", size=11.5),
        hovermode=hovermode,
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#0F172A",
            font=dict(family="Inter, sans-serif", size=11.5, color="#F8FAFC"),
        ),
        margin=dict(l=8, r=8, t=top_m, b=10),
    )
    if legenda_atas:
        opsi_layout["legend"] = dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            title_text="",
            font=dict(size=11, color="#475569"),
        )
    fig.update_layout(**opsi_layout)
    fig.update_xaxes(
        showgrid=False,
        linecolor="#E2E8F0",
        linewidth=1,
        tickfont=dict(color="#64748B", size=11),
        title_font=dict(color="#475569", size=11.5),
    )
    fig.update_yaxes(
        gridcolor="#F1F5F9",
        gridwidth=1,
        zeroline=False,
        tickfont=dict(color="#64748B", size=11),
        title_font=dict(color="#475569", size=11.5),
    )
    return fig


def kartu_kpi(
    label: str,
    nilai: str,
    keterangan: str,
    teks_badge: str,
    bg_badge: str,
    fg_badge: str,
    kunci_ikon: str,
    bg_ikon: str,
    fg_ikon: str,
) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">{label}</span>
                <span class="kpi-icon" style="background:{bg_ikon};color:{fg_ikon};">{IKON_SVG[kunci_ikon]}</span>
            </div>
            <div class="kpi-value">{nilai}</div>
            <div class="kpi-footer">
                <span>{keterangan}</span>
                <span class="badge" style="background:{bg_badge};color:{fg_badge};">{teks_badge}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def header_panel(judul: str, subjudul: str = "", label_tag: Optional[str] = None) -> None:
    html_tag = f'<span class="panel-tag">{label_tag}</span>' if label_tag else ""
    html_sub = f'<p class="panel-sub">{subjudul}</p>' if subjudul else ""
    st.markdown(
        f"""
        <div class="panel-head">
            <div>
                <p class="panel-title">{judul}</p>
                {html_sub}
            </div>
            {html_tag}
        </div>
        """,
        unsafe_allow_html=True,
    )


def strip_ringkasan(isi_html: str) -> None:
    st.markdown(f'<div class="brief-strip">{isi_html}</div>', unsafe_allow_html=True)


@st.cache_data(show_spinner="Memuat tabel analitik Gold Layer...")
def muat_data_gold(direktori_gold: str) -> Tuple[Optional[Dict[str, pd.DataFrame]], List[str]]:
    berkas_hilang = [
        nama_file
        for nama_file in BERKAS_GOLD.values()
        if not os.path.exists(os.path.join(direktori_gold, nama_file))
    ]
    if berkas_hilang:
        return None, berkas_hilang

    dataset: Dict[str, pd.DataFrame] = {}
    for kunci, nama_file in BERKAS_GOLD.items():
        dataset[kunci] = pd.read_csv(os.path.join(direktori_gold, nama_file))

    dataset["daily"]["date"] = pd.to_datetime(dataset["daily"]["date"])
    dataset["preds"]["date"] = pd.to_datetime(dataset["preds"]["date"])
    dataset["preds"]["timestamp"] = pd.to_datetime(dataset["preds"]["timestamp"])
    return dataset, []


def hitung_ringkasan_dinamis(
    df_sum_penuh: pd.DataFrame,
    df_harian_terfilter: pd.DataFrame,
    periode_penuh: bool,
) -> pd.DataFrame:
    if periode_penuh:
        return df_sum_penuh.copy()

    df_temp = df_harian_terfilter.copy()
    df_temp["hari_diatas_50"] = (df_temp["avg_aqi"] > 50).astype(int)

    agregasi = (
        df_temp.groupby("city", as_index=False)
        .agg(
            avg_aqi=("avg_aqi", "mean"),
            max_aqi=("max_aqi", "max"),
            avg_pm2_5=("avg_pm2_5", "mean"),
            total_spike_hours=("spike_hours", "sum"),
            pct_above_50=("hari_diatas_50", lambda s: round(s.mean() * 100, 2)),
            avg_temp=("avg_temp", "mean"),
            avg_humidity=("avg_humidity", "mean"),
            total_rain_mm=("total_precipitation", "sum"),
        )
        .round(2)
    )
    kolom_tetap = df_sum_penuh[["city", "latitude", "longitude", "p90_threshold", "total_records"]]
    return kolom_tetap.merge(agregasi, on="city", how="inner")


def render_sidebar(
    daftar_kota: List[str],
    daftar_tahun: List[int],
    total_observasi: int,
) -> Tuple[List[str], List[int], bool, str]:
    with st.sidebar:
        st.markdown(
            f"""
            <div class="brand-lockup">
                {IKON_SVG['logo']}
                <div>
                    <div class="brand-name">SULAWESI AIR.IQ</div>
                    <div class="brand-sub">Intelijen Kualitas Udara</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-section-title">Cakupan &amp; Filter</div>', unsafe_allow_html=True)
        kota_terpilih = st.multiselect(
            "Wilayah Target",
            options=daftar_kota,
            default=daftar_kota,
            help="Pilih satu atau beberapa ibu kota provinsi untuk memfilter visualisasi.",
        )
        tahun_terpilih = st.multiselect(
            "Tahun Pengamatan",
            options=daftar_tahun,
            default=daftar_tahun,
            help="Filter rentang tahun pada Ringkasan Eksekutif dan grafik musiman.",
        )

        if not kota_terpilih or not tahun_terpilih:
            st.warning("Pilih minimal 1 kota dan 1 tahun pengamatan untuk menampilkan analitik.")
            st.stop()

        periode_penuh = set(tahun_terpilih) == set(daftar_tahun)
        label_periode = (
            "Jan 2024 – Nov 2026"
            if periode_penuh
            else ", ".join(str(t) for t in sorted(tahun_terpilih))
        )

        st.markdown('<div class="sidebar-section-title">Arsitektur Data</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="sidebar-meta-card">
                <div class="meta-row"><span class="meta-key">Sumber Data</span><span class="meta-val">Open-Meteo API</span></div>
                <div class="meta-row"><span class="meta-key">Penyimpanan</span><span class="meta-val">Parquet + DuckDB</span></div>
                <div class="meta-row"><span class="meta-key">Data Bersih</span><span class="meta-val">{total_observasi:,} jam</span></div>
                <div class="meta-row"><span class="meta-key">Validasi ML</span><span class="meta-val">2024–25 → 2026</span></div>
                <div class="meta-row"><span class="meta-key">Batas Lonjakan</span><span class="meta-val">Persentil 90 (P90)</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-section-title">Skala Referensi US AQI</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="sidebar-meta-card">
                <div class="meta-row"><span class="badge" style="background:#DCFCE7;color:#166534;">0 – 50</span><span class="meta-key">Baik</span></div>
                <div class="meta-row"><span class="badge" style="background:#FEF3C7;color:#92400E;">51 – 100</span><span class="meta-key">Sedang</span></div>
                <div class="meta-row"><span class="badge" style="background:#FFEDD5;color:#9A3412;">101 – 150</span><span class="meta-key">Kelompok Sensitif</span></div>
                <div class="meta-row"><span class="badge" style="background:#FFE4E6;color:#9F1239;">&gt; 150</span><span class="meta-key">Tidak Sehat</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return kota_terpilih, tahun_terpilih, periode_penuh, label_periode


def render_header_eksekutif(
    jumlah_kota_aktif: int,
    total_kota: int,
    label_periode: str,
) -> None:
    st.markdown(
        f"""
        <div class="exec-header">
            <div>
                <div class="exec-eyebrow"><span class="status-dot"></span>Lapisan Gold Tersinkronisasi • Intelijen Lingkungan Regional</div>
                <h1 class="exec-title">Analisis Kualitas Udara &amp; Prediksi AQI Pulau Sulawesi</h1>
                <p class="exec-desc">Pemantauan eksposur partikulat, dampak meteorologi &amp; pencucian hujan, serta prediksi lonjakan AQI 2026 di lima ibu kota provinsi.</p>
            </div>
            <div class="exec-pills">
                <span class="exec-pill">Wilayah: <strong>{jumlah_kota_aktif} / {total_kota}</strong></span>
                <span class="exec-pill">Periode: <strong>{label_periode}</strong></span>
                <span class="exec-pill">Model: <strong>RF vs. XGBoost</strong></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_tab_ringkasan(
    df_sum: pd.DataFrame,
    df_day: pd.DataFrame,
    df_mon: pd.DataFrame,
    kota_terpilih: List[str],
    periode_penuh: bool,
    label_periode: str,
) -> None:
    if df_sum.empty:
        st.info("Tidak ada data ringkasan untuk kombinasi filter yang dipilih.")
        return

    rata_aqi = float(df_sum["avg_aqi"].mean())
    maks_aqi = float(df_sum["max_aqi"].max())
    rata_pm25 = float(df_sum["avg_pm2_5"].mean())
    total_lonjakan = int(df_sum["total_spike_hours"].sum())
    rata_diatas_50 = float(df_sum["pct_above_50"].mean())

    kota_tertinggi = str(df_sum.loc[df_sum["avg_aqi"].idxmax(), "city"])
    kota_terbersih = str(df_sum.loc[df_sum["avg_aqi"].idxmin(), "city"])
    kota_puncak = str(df_sum.loc[df_sum["max_aqi"].idxmax(), "city"])
    kat_teks, kat_bg, kat_fg = status_aqi(rata_aqi)
    ket_eksposur = "Jam dengan AQI > 50" if periode_penuh else "Hari dengan rata-rata > 50"

    k1, k2, k3, k4, k5 = st.columns(5, gap="medium")
    with k1:
        kartu_kpi(
            "Rata-rata US AQI",
            f"{rata_aqi:.1f}",
            f"Tertinggi: {kota_tertinggi}",
            kat_teks, kat_bg, kat_fg,
            "aktivitas", "#E0F2FE", "#0284C7",
        )
    with k2:
        kartu_kpi(
            "Puncak AQI Ekstrem",
            f"{maks_aqi:.0f}",
            f"Tercatat di {kota_puncak}",
            "Tidak Sehat" if maks_aqi > 150 else "Tinggi",
            "#FFE4E6", "#9F1239",
            "peringatan", "#FFE4E6", "#E11D48",
        )
    with k3:
        kartu_kpi(
            "Rata-rata PM2.5",
            f"{rata_pm25:.1f} µg/m³",
            f"Terbersih: {kota_terbersih}",
            "Partikulat Halus", "#F1F5F9", "#334155",
            "angin", "#EEF2FF", "#4F46E5",
        )
    with k4:
        kartu_kpi(
            "Total Jam Lonjakan",
            f"{total_lonjakan:,}",
            f"Akumulasi {len(kota_terpilih)} kota",
            "AQI ≥ P90", "#FEF3C7", "#92400E",
            "lapisan", "#FEF3C7", "#D97706",
        )
    with k5:
        kartu_kpi(
            "Eksposur Non-Baik",
            f"{rata_diatas_50:.1f}%",
            ket_eksposur,
            "Pemantauan", "#F3E8FF", "#6B21A8",
            "perisai", "#F3E8FF", "#7C3AED",
        )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    kol_peta, kol_profil = st.columns([1.15, 1], gap="medium")

    with kol_peta:
        with st.container(border=True):
            header_panel(
                "Peta Sebaran Eksposur Polusi Udara",
                "Ukuran dan warna lingkaran menunjukkan rata-rata US AQI; arahkan kursor untuk detail iklim.",
                label_tag="Koridor Sulawesi",
            )
            opsi_peta = dict(
                data_frame=df_sum,
                lat="latitude",
                lon="longitude",
                size="avg_aqi",
                color="avg_aqi",
                hover_name="city",
                hover_data={
                    "avg_aqi": ":.2f",
                    "p90_threshold": ":.1f",
                    "max_aqi": ":.0f",
                    "avg_pm2_5": ":.2f",
                    "avg_temp": ":.1f",
                    "latitude": False,
                    "longitude": False,
                },
                color_continuous_scale=[
                    [0.0, "#10B981"],
                    [0.45, "#F59E0B"],
                    [0.75, "#EA580C"],
                    [1.0, "#E11D48"],
                ],
                size_max=30,
                zoom=4.85,
                center={"lat": -1.85, "lon": 121.85},
                labels={
                    "avg_aqi": "Rata-rata AQI",
                    "p90_threshold": "Ambang P90",
                    "max_aqi": "AQI Maksimum",
                    "avg_pm2_5": "PM2.5 (µg/m³)",
                    "avg_temp": "Suhu Rata-rata (°C)",
                },
            )
            try:
                fig_peta = px.scatter_map(**opsi_peta, map_style="carto-positron")
            except AttributeError:
                fig_peta = px.scatter_mapbox(**opsi_peta, mapbox_style="carto-positron")

            fig_peta.update_layout(
                height=385,
                margin=dict(l=0, r=0, t=0, b=0),
                paper_bgcolor="rgba(0,0,0,0)",
                coloraxis_colorbar=dict(
                    title=dict(text="AQI", font=dict(size=11)),
                    thickness=10,
                    len=0.72,
                    outlinewidth=0,
                ),
            )
            st.plotly_chart(fig_peta, use_container_width=True, config=KONFIG_PLOTLY)

    with kol_profil:
        with st.container(border=True):
            header_panel(
                "Profil Risiko Kota: Rata-rata vs Ambang P90",
                "Selisih antara kondisi harian normal dan batas kejadian lonjakan (10% jam terburuk).",
                label_tag="Audit Ambang",
            )
            df_urut = df_sum.sort_values("avg_aqi", ascending=True)
            fig_profil = go.Figure()
            fig_profil.add_trace(
                go.Bar(
                    y=df_urut["city"],
                    x=df_urut["avg_aqi"],
                    name="Rata-rata US AQI",
                    orientation="h",
                    marker=dict(color="#0F172A"),
                    text=df_urut["avg_aqi"].map(lambda v: f"{v:.1f}"),
                    textposition="outside",
                )
            )
            fig_profil.add_trace(
                go.Bar(
                    y=df_urut["city"],
                    x=df_urut["p90_threshold"],
                    name="Ambang Lonjakan (P90)",
                    orientation="h",
                    marker=dict(color="#E11D48", opacity=0.84),
                    text=df_urut["p90_threshold"].map(lambda v: f"{v:.0f}"),
                    textposition="outside",
                )
            )
            fig_profil.add_vline(
                x=50,
                line_dash="dot",
                line_color="#059669",
                line_width=1.4,
                annotation_text="Batas Baik (50)",
                annotation_position="top right",
                annotation_font=dict(size=10.5, color="#059669"),
            )
            fig_profil.update_layout(barmode="group", bargap=0.25, bargroupgap=0.1)
            sudut_batang_aman(fig_profil, radius=4)
            gaya_grafik(fig_profil, tinggi=385, legenda_atas=True)
            fig_profil.update_xaxes(
                title_text="Indeks US AQI",
                showgrid=True,
                gridcolor="#F1F5F9",
                range=[0, batas_maks_aman(df_urut["p90_threshold"], pengali=1.18, minimum=100.0)],
            )
            fig_profil.update_yaxes(title_text="", showgrid=False)
            st.plotly_chart(fig_profil, use_container_width=True, config=KONFIG_PLOTLY)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        h_kiri, h_tengah, h_kanan = st.columns([2.1, 1, 1])
        with h_kiri:
            header_panel(
                "Dinamika Tren Kualitas Udara Multi-Kota",
                f"Perbandingan longitudinal periode {label_periode} berdasarkan polutan dan resolusi waktu.",
            )
        with h_tengah:
            opsi_polutan = st.radio(
                "Polutan",
                options=["avg_aqi", "avg_pm2_5"],
                format_func=lambda x: "US AQI" if x == "avg_aqi" else "PM2.5 (µg/m³)",
                horizontal=True,
                label_visibility="collapsed",
                key="ringkasan_polutan",
            )
        with h_kanan:
            opsi_resolusi = st.radio(
                "Resolusi",
                options=["Bulanan", "Harian (MA 7H)"],
                horizontal=True,
                label_visibility="collapsed",
                key="ringkasan_resolusi",
            )

        label_y = "Rata-rata US AQI" if opsi_polutan == "avg_aqi" else "Rata-rata PM2.5 (µg/m³)"
        if opsi_resolusi == "Bulanan":
            fig_tren = px.line(
                df_mon.sort_values(["city", "year_month"]),
                x="year_month",
                y=opsi_polutan,
                color="city",
                markers=True,
                color_discrete_map=WARNA_KOTA,
                labels={"year_month": "Bulan", opsi_polutan: label_y, "city": "Kota"},
            )
            fig_tren.update_traces(line=dict(width=2.3), marker=dict(size=5.5))
        else:
            df_harian_halus = df_day.sort_values(["city", "date"]).copy()
            df_harian_halus["nilai_halus"] = (
                df_harian_halus.groupby("city")[opsi_polutan]
                .transform(lambda s: s.rolling(7, min_periods=1).mean())
                .round(2)
            )
            fig_tren = px.line(
                df_harian_halus,
                x="date",
                y="nilai_halus",
                color="city",
                color_discrete_map=WARNA_KOTA,
                labels={"date": "Tanggal", "nilai_halus": f"{label_y} (Rata-rata 7 Hari)", "city": "Kota"},
            )
            fig_tren.update_traces(line=dict(width=2.0))

        if opsi_polutan == "avg_aqi":
            fig_tren.add_hrect(
                y0=0,
                y1=50,
                fillcolor="#10B981",
                opacity=0.045,
                line_width=0,
                annotation_text="Zona Baik (≤ 50)",
                annotation_position="bottom right",
                annotation_font=dict(size=10, color="#059669"),
            )

        gaya_grafik(fig_tren, tinggi=375, legenda_atas=True, hovermode="x unified")
        st.plotly_chart(fig_tren, use_container_width=True, config=KONFIG_PLOTLY)

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        header_panel(
            "Kartu Skor Eksposur Kualitas Udara Regional",
            "Ringkasan metrik polusi udara dan profil iklim rata-rata pada tiap ibu kota provinsi.",
            label_tag=f"{len(df_sum)} Kota",
        )
        tabel_skor = df_sum[
            [
                "city",
                "avg_aqi",
                "p90_threshold",
                "max_aqi",
                "avg_pm2_5",
                "pct_above_50",
                "total_spike_hours",
                "avg_temp",
                "avg_humidity",
            ]
        ].sort_values("avg_aqi", ascending=False).copy()
        tabel_skor["kategori"] = tabel_skor["avg_aqi"].apply(lambda v: status_aqi(v)[0])

        label_kolom_50 = "Jam AQI > 50 (%)" if periode_penuh else "Hari AQI > 50 (%)"
        st.dataframe(
            tabel_skor[
                [
                    "city",
                    "kategori",
                    "avg_aqi",
                    "p90_threshold",
                    "max_aqi",
                    "avg_pm2_5",
                    "pct_above_50",
                    "total_spike_hours",
                    "avg_temp",
                    "avg_humidity",
                ]
            ],
            use_container_width=True,
            hide_index=True,
            column_config={
                "city": st.column_config.TextColumn("Kota"),
                "kategori": st.column_config.TextColumn("Kategori Rata-rata"),
                "avg_aqi": st.column_config.NumberColumn("Rata-rata AQI", format="%.2f"),
                "p90_threshold": st.column_config.NumberColumn("Ambang P90", format="%.1f"),
                "max_aqi": st.column_config.NumberColumn("AQI Maks", format="%.0f"),
                "avg_pm2_5": st.column_config.NumberColumn("PM2.5 (µg/m³)", format="%.2f"),
                "pct_above_50": st.column_config.ProgressColumn(
                    label_kolom_50, format="%.1f%%", min_value=0.0, max_value=100.0
                ),
                "total_spike_hours": st.column_config.NumberColumn("Jam Lonjakan", format="%d"),
                "avg_temp": st.column_config.NumberColumn("Suhu (°C)", format="%.1f"),
                "avg_humidity": st.column_config.NumberColumn("Kelembapan (%)", format="%.1f"),
            },
        )


def render_tab_meteorologi(
    df_corr: pd.DataFrame,
    df_rain: pd.DataFrame,
    df_mon: pd.DataFrame,
    kota_terpilih: List[str],
    periode_penuh: bool,
) -> None:
    if not periode_penuh:
        strip_ringkasan(
            "<strong>Catatan Cakupan:</strong> Matriks korelasi Spearman dan metrik "
            "<em>Rain Washout</em> dihitung dari keseluruhan data historis 2024–2026, "
            "sedangkan grafik curah hujan bulanan di bawah mengikuti filter tahun aktif."
        )

    irisan_kering = df_rain[df_rain["rain_status"] == "Kering"]
    irisan_hujan = df_rain[df_rain["rain_status"] == "Hujan"]
    rata_kering_aqi = irisan_kering["avg_aqi"].mean()
    rata_hujan_aqi = irisan_hujan["avg_aqi"].mean()
    rata_kering_lonjakan = irisan_kering["spike_rate_pct"].mean()
    rata_hujan_lonjakan = irisan_hujan["spike_rate_pct"].mean()

    penurunan_aqi_pct = (
        ((rata_kering_aqi - rata_hujan_aqi) / rata_kering_aqi) * 100
        if pd.notna(rata_kering_aqi) and pd.notna(rata_hujan_aqi) and rata_kering_aqi > 0
        else 0.0
    )
    penurunan_lonjakan_pct = (
        ((rata_kering_lonjakan - rata_hujan_lonjakan) / rata_kering_lonjakan) * 100
        if pd.notna(rata_kering_lonjakan) and pd.notna(rata_hujan_lonjakan) and rata_kering_lonjakan > 0
        else 0.0
    )

    korelasi_valid = df_corr.dropna(subset=["spearman_vs_aqi"])
    if not korelasi_valid.empty:
        baris_terkuat = korelasi_valid.loc[korelasi_valid["spearman_vs_aqi"].abs().idxmax()]
        nilai_r_terkuat = f"r = {baris_terkuat['spearman_vs_aqi']:+.3f}"
        ket_r_terkuat = f"{baris_terkuat['weather_label']} ({baris_terkuat['city']})"
    else:
        nilai_r_terkuat = "N/A"
        ket_r_terkuat = "Data korelasi kosong"

    jumlah_signifikan = int((df_corr["pvalue_vs_aqi"] < 0.05).sum())
    total_pasangan = len(df_corr)

    w1, w2, w3, w4 = st.columns(4, gap="medium")
    with w1:
        kartu_kpi(
            "Dampak Pencucian Hujan",
            f"{penurunan_aqi_pct:+.1f}%",
            f"Hujan {rata_hujan_aqi:.1f} vs Kering {rata_kering_aqi:.1f}"
            if pd.notna(rata_hujan_aqi) and pd.notna(rata_kering_aqi)
            else "Data tidak lengkap",
            "Penurunan AQI" if penurunan_aqi_pct >= 0 else "Kenaikan AQI",
            "#DCFCE7" if penurunan_aqi_pct >= 0 else "#FFE4E6",
            "#166534" if penurunan_aqi_pct >= 0 else "#9F1239",
            "hujan", "#E0F2FE", "#0284C7",
        )
    with w2:
        kartu_kpi(
            "Penurunan Risiko Lonjakan",
            f"{penurunan_lonjakan_pct:+.1f}%",
            f"Hujan {rata_hujan_lonjakan:.1f}% vs Kering {rata_kering_lonjakan:.1f}%"
            if pd.notna(rata_hujan_lonjakan) and pd.notna(rata_kering_lonjakan)
            else "Data tidak lengkap",
            "Probabilitas P90", "#E0F2FE", "#075985",
            "perisai", "#DCFCE7", "#059669",
        )
    with w3:
        kartu_kpi(
            "Sinyal Cuaca Terkuat",
            nilai_r_terkuat,
            ket_r_terkuat,
            "Korelasi Spearman", "#EEF2FF", "#4338CA",
            "aktivitas", "#EEF2FF", "#4F46E5",
        )
    with w4:
        kartu_kpi(
            "Signifikansi Statistik",
            f"{jumlah_signifikan} / {total_pasangan}",
            "Pasangan kota–cuaca (p < 0,05)",
            "Kepercayaan 95%", "#F1F5F9", "#334155",
            "target", "#F1F5F9", "#0F172A",
        )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    kol_heat, kol_hujan = st.columns([1.22, 1], gap="medium")

    with kol_heat:
        with st.container(border=True):
            hl, hr = st.columns([2, 1])
            with hl:
                header_panel(
                    "Matriks Korelasi Spearman (Cuaca vs Polusi)",
                    "Merah (+) searah dengan kenaikan polusi; Biru (−) berlawanan arah.",
                )
            with hr:
                target_korelasi = st.radio(
                    "Target Korelasi",
                    options=["spearman_vs_aqi", "spearman_vs_pm25"],
                    format_func=lambda x: "vs US AQI" if x == "spearman_vs_aqi" else "vs PM2.5",
                    horizontal=True,
                    label_visibility="collapsed",
                    key="toggle_target_korelasi",
                )

            pivot_korelasi = df_corr.pivot(
                index="city", columns="weather_label", values=target_korelasi
            )
            fig_heat = px.imshow(
                pivot_korelasi,
                text_auto=".3f",
                color_continuous_scale="RdBu_r",
                zmin=-0.55,
                zmax=0.55,
                aspect="auto",
                labels=dict(x="", y="", color="r"),
            )
            fig_heat.update_traces(textfont=dict(size=11.5, family="Inter, sans-serif"))
            gaya_grafik(fig_heat, tinggi=385, legenda_atas=False, margin_t=10)
            fig_heat.update_xaxes(tickangle=-18, side="bottom")
            fig_heat.update_yaxes(showgrid=False)
            fig_heat.update_layout(
                coloraxis_colorbar=dict(
                    title=dict(text="r", font=dict(size=11)),
                    thickness=10,
                    len=0.82,
                    outlinewidth=0,
                )
            )
            st.plotly_chart(fig_heat, use_container_width=True, config=KONFIG_PLOTLY)

    with kol_hujan:
        with st.container(border=True):
            rl, rr = st.columns([1.75, 1])
            with rl:
                header_panel(
                    "Analisis Efek Pencucian Hujan",
                    "Perbandingan saat presipitasi > 0,1 mm/jam vs kondisi kering.",
                )
            with rr:
                metrik_hujan = st.radio(
                    "Metrik Hujan",
                    options=["avg_aqi", "spike_rate_pct"],
                    format_func=lambda x: "Rata-rata AQI" if x == "avg_aqi" else "Lonjakan %",
                    horizontal=True,
                    label_visibility="collapsed",
                    key="toggle_metrik_hujan",
                )

            label_y_hujan = (
                "Rata-rata US AQI" if metrik_hujan == "avg_aqi" else "Probabilitas Lonjakan P90 (%)"
            )
            fig_hujan = px.bar(
                df_rain,
                x="city",
                y=metrik_hujan,
                color="rain_status",
                barmode="group",
                text_auto=".1f",
                color_discrete_map={"Hujan": "#0284C7", "Kering": "#94A3B8"},
                labels={"city": "", metrik_hujan: label_y_hujan, "rain_status": "Kondisi"},
            )
            fig_hujan.update_traces(textposition="outside", cliponaxis=False)
            sudut_batang_aman(fig_hujan, radius=4)
            gaya_grafik(fig_hujan, tinggi=385, legenda_atas=True)
            fig_hujan.update_yaxes(range=[0, batas_maks_aman(df_rain[metrik_hujan], pengali=1.18, minimum=10.0)])
            st.plotly_chart(fig_hujan, use_container_width=True, config=KONFIG_PLOTLY)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        dl, dr = st.columns([2.4, 1])
        with dl:
            header_panel(
                "Dinamika Musiman: Curah Hujan Bulanan vs Rata-rata US AQI",
                "Mengamati keterkaitan musim kemarau/hujan terhadap akumulasi polusi udara per bulan.",
            )
        with dr:
            kota_hujan = st.selectbox(
                "Pilih Kota",
                kota_terpilih,
                label_visibility="collapsed",
                key="pilih_kota_dual_axis",
            )

        df_bulanan_kota = df_mon[df_mon["city"] == kota_hujan].sort_values("year_month")
        if df_bulanan_kota.empty:
            st.info(f"Tidak ada data bulanan untuk kota {kota_hujan} pada tahun terpilih.")
            return

        fig_dual = make_subplots(specs=[[{"secondary_y": True}]])
        fig_dual.add_trace(
            go.Bar(
                x=df_bulanan_kota["year_month"],
                y=df_bulanan_kota["total_precipitation"],
                name="Total Curah Hujan (mm)",
                marker=dict(color="rgba(2, 132, 199, 0.24)", line=dict(color="#0284C7", width=1)),
            ),
            secondary_y=False,
        )
        fig_dual.add_trace(
            go.Scatter(
                x=df_bulanan_kota["year_month"],
                y=df_bulanan_kota["avg_aqi"],
                name=f"Rata-rata US AQI ({kota_hujan})",
                mode="lines+markers",
                line=dict(color="#E11D48", width=2.6),
                marker=dict(size=6.5, color="#E11D48", line=dict(width=1.5, color="#FFFFFF")),
            ),
            secondary_y=True,
        )
        sudut_batang_aman(fig_dual, radius=3)
        gaya_grafik(fig_dual, tinggi=370, legenda_atas=True, hovermode="x unified")
        fig_dual.update_yaxes(title_text="Curah Hujan Bulanan (mm)", secondary_y=False, gridcolor="#F1F5F9")
        fig_dual.update_yaxes(title_text="Rata-rata US AQI", secondary_y=True, showgrid=False)
        st.plotly_chart(fig_dual, use_container_width=True, config=KONFIG_PLOTLY)


def render_tab_prediksi(
    df_metrics: pd.DataFrame,
    df_preds: pd.DataFrame,
    df_fi: pd.DataFrame,
    daftar_kota: List[str],
) -> None:
    mask_terbaik = df_metrics["is_best_model"].apply(nilai_benar)
    df_terbaik = df_metrics[mask_terbaik] if mask_terbaik.any() else df_metrics
    ada_pembanding = (~mask_terbaik).any()
    df_pembanding = df_metrics[~mask_terbaik] if ada_pembanding else df_terbaik

    rata_r2 = float(df_terbaik["r2_score"].mean())
    rata_rmse = float(df_terbaik["rmse"].mean())
    rata_mae = float(df_terbaik["mae"].mean())
    rata_f1 = float(df_terbaik["spike_f1"].mean())
    selisih_rmse = float(df_pembanding["rmse"].mean() - rata_rmse) if ada_pembanding else 0.0

    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        kartu_kpi(
            "Rata-rata R² (Terbaik)",
            f"{rata_r2:.4f}",
            "Evaluasi data uji tahun 2026",
            "Akurasi Varians", "#DCFCE7", "#166534",
            "target", "#DCFCE7", "#059669",
        )
    with m2:
        kartu_kpi(
            "Rata-rata RMSE",
            f"{rata_rmse:.2f}",
            f"Lebih hemat {selisih_rmse:.2f} poin vs pembanding" if selisih_rmse >= 0 else f"Selisih {selisih_rmse:.2f} poin",
            "Skala AQI", "#E0F2FE", "#075985",
            "mesin", "#E0F2FE", "#0284C7",
        )
    with m3:
        kartu_kpi(
            "Rata-rata MAE",
            f"{rata_mae:.2f}",
            "Kesalahan absolut rata-rata",
            "Uji Per Jam", "#EEF2FF", "#4338CA",
            "aktivitas", "#EEF2FF", "#4F46E5",
        )
    with m4:
        kartu_kpi(
            "F1-Score Deteksi Lonjakan",
            f"{rata_f1:.3f}",
            "Klasifikasi ambang AQI ≥ P90",
            "Peringatan Dini", "#FEF3C7", "#92400E",
            "peringatan", "#FEF3C7", "#D97706",
        )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    kol_grafik_bm, kol_tabel_bm = st.columns([1, 1.35], gap="medium")

    with kol_grafik_bm:
        with st.container(border=True):
            header_panel(
                "Perbandingan Error Model (RMSE)",
                "Nilai RMSE lebih rendah menunjukkan presisi prediksi per jam yang lebih baik.",
                label_tag="RF vs. XGBoost",
            )
            fig_bm = px.bar(
                df_metrics,
                x="city",
                y="rmse",
                color="model",
                barmode="group",
                text_auto=".2f",
                color_discrete_map={"Random Forest": "#64748B", "XGBoost": "#0284C7"},
                labels={"city": "", "rmse": "RMSE (Semakin Rendah Semakin Baik)", "model": "Model"},
            )
            fig_bm.update_traces(textposition="outside", cliponaxis=False)
            sudut_batang_aman(fig_bm, radius=4)
            gaya_grafik(fig_bm, tinggi=340, legenda_atas=True)
            fig_bm.update_yaxes(range=[0, batas_maks_aman(df_metrics["rmse"], pengali=1.22, minimum=1.0)])
            st.plotly_chart(fig_bm, use_container_width=True, config=KONFIG_PLOTLY)

    with kol_tabel_bm:
        with st.container(border=True):
            header_panel(
                "Tabel Validasi Data Uji 2026",
                "Skema Chronological Split (Latih: 2024–2025, Uji: 2026) bebas data leakage.",
                label_tag=f"{len(df_metrics)} Model Terlatih",
            )
            df_tampil = df_metrics[
                [
                    "city",
                    "model",
                    "is_best_model",
                    "rmse",
                    "mae",
                    "r2_score",
                    "spike_precision",
                    "spike_recall",
                    "spike_f1",
                ]
            ].copy()
            df_tampil["is_best_model"] = df_tampil["is_best_model"].apply(
                lambda x: "Terpilih" if nilai_benar(x) else "Pembanding"
            )
            st.dataframe(
                df_tampil,
                use_container_width=True,
                hide_index=True,
                height=340,
                column_config={
                    "city": st.column_config.TextColumn("Kota"),
                    "model": st.column_config.TextColumn("Algoritma"),
                    "is_best_model": st.column_config.TextColumn("Status"),
                    "rmse": st.column_config.NumberColumn("RMSE", format="%.3f"),
                    "mae": st.column_config.NumberColumn("MAE", format="%.3f"),
                    "r2_score": st.column_config.ProgressColumn(
                        "Skor R²", format="%.4f", min_value=0.0, max_value=1.0
                    ),
                    "spike_precision": st.column_config.NumberColumn("Presisi", format="%.3f"),
                    "spike_recall": st.column_config.NumberColumn("Recall", format="%.3f"),
                    "spike_f1": st.column_config.ProgressColumn(
                        "Spike F1", format="%.3f", min_value=0.0, max_value=1.0
                    ),
                },
            )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    ctl1, ctl2, ctl3 = st.columns([1.45, 1, 1])
    with ctl1:
        st.markdown(
            "<div style='font-family:Plus Jakarta Sans,sans-serif;font-size:1.08rem;"
            "font-weight:800;color:#0F172A;padding-top:6px;'>Audit Detail Prediksi &amp; Faktor Dominan per Kota</div>",
            unsafe_allow_html=True,
        )
    with ctl2:
        kota_ml = st.selectbox(
            "Fokus Kota",
            daftar_kota,
            label_visibility="collapsed",
            key="pilih_kota_ml",
        )
    with ctl3:
        mode_prediksi = st.radio(
            "Tampilan Prediksi",
            options=["Harian 2026", "Detail Per Jam"],
            horizontal=True,
            label_visibility="collapsed",
            key="mode_tampilan_ml",
        )

    df_pred_kota = df_preds[df_preds["city"] == kota_ml].sort_values("timestamp").copy()
    if df_pred_kota.empty:
        st.info(f"Data prediksi 2026 tidak tersedia untuk kota {kota_ml}.")
        return

    algo_terbaik = str(df_pred_kota["best_model"].iloc[0])
    ambang_p90 = float(df_pred_kota["p90_threshold"].iloc[0])

    kol_kurva, kol_fitur = st.columns([1.38, 1], gap="medium")

    with kol_kurva:
        with st.container(border=True):
            if mode_prediksi == "Harian 2026":
                header_panel(
                    f"AQI Aktual vs Prediksi 2026 — {kota_ml}",
                    f"Model terpilih: {algo_terbaik} | Rata-rata harian dengan ambang peringatan P90 ({ambang_p90:.1f}).",
                    label_tag="Sepanjang 2026",
                )
                df_plot_fc = (
                    df_pred_kota.groupby("date", as_index=False)
                    .agg(actual_aqi=("actual_aqi", "mean"), predicted_aqi=("predicted_aqi", "mean"))
                    .round(2)
                )
                kolom_x = "date"
                judul_x = "Tanggal (2026)"
            else:
                bulan_tersedia = sorted(df_pred_kota["month"].unique().tolist())
                mh_kiri, mh_kanan = st.columns([2.2, 1])
                with mh_kiri:
                    header_panel(
                        f"Pelacakan Prediksi Per Jam — {kota_ml}",
                        f"Validasi granular jam-per-jam ({algo_terbaik}) terhadap ambang P90 ({ambang_p90:.1f}).",
                    )
                with mh_kanan:
                    bulan_pilihan = st.selectbox(
                        "Bulan (2026)",
                        bulan_tersedia,
                        index=len(bulan_tersedia) - 1,
                        format_func=lambda m: format_bulan_id(int(m), 2026),
                        label_visibility="collapsed",
                        key="pilih_bulan_perjam",
                    )
                df_plot_fc = df_pred_kota[df_pred_kota["month"] == bulan_pilihan].copy()
                kolom_x = "timestamp"
                judul_x = "Waktu (Per Jam)"

            fig_fc = go.Figure()
            fig_fc.add_trace(
                go.Scatter(
                    x=df_plot_fc[kolom_x],
                    y=df_plot_fc["actual_aqi"],
                    name="US AQI Aktual",
                    line=dict(color="#0F172A", width=2.1),
                    fill="tozeroy",
                    fillcolor="rgba(15, 23, 42, 0.045)",
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=df_plot_fc[kolom_x],
                    y=df_plot_fc["predicted_aqi"],
                    name=f"Prediksi ({algo_terbaik})",
                    line=dict(color="#0284C7", width=1.9, dash="dot"),
                )
            )
            fig_fc.add_hline(
                y=ambang_p90,
                line_dash="dash",
                line_color="#E11D48",
                line_width=1.5,
                annotation_text=f"Ambang Peringatan P90 ({ambang_p90:.1f})",
                annotation_position="top right",
                annotation_font=dict(color="#9F1239", size=10.5),
                annotation_bgcolor="rgba(255, 228, 230, 0.85)",
            )
            gaya_grafik(fig_fc, tinggi=400, legenda_atas=True, hovermode="x unified")
            fig_fc.update_xaxes(title_text=judul_x)
            fig_fc.update_yaxes(title_text="US AQI")
            st.plotly_chart(fig_fc, use_container_width=True, config=KONFIG_PLOTLY)

    with kol_fitur:
        with st.container(border=True):
            fl, fr = st.columns([1.55, 1])
            with fl:
                header_panel(
                    f"Kontribusi Fitur — {kota_ml}",
                    "Bobot pengaruh relatif setiap sinyal terhadap prediksi AQI.",
                )
            with fr:
                mode_fitur = st.radio(
                    "Cakupan Fitur",
                    options=["Khusus Cuaca", "10 Teratas"],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="mode_cakupan_fitur",
                )

            df_fi_kota = df_fi[df_fi["city"] == kota_ml].copy()
            if mode_fitur == "Khusus Cuaca":
                df_fi_plot = df_fi_kota[df_fi_kota["feature_group"] == "Cuaca"].sort_values(
                    "importance_pct", ascending=True
                )
            else:
                df_fi_plot = (
                    df_fi_kota.sort_values("importance_pct", ascending=False)
                    .head(10)
                    .sort_values("importance_pct", ascending=True)
                )

            if not df_fi_plot.empty:
                fig_fi = px.bar(
                    df_fi_plot,
                    x="importance_pct",
                    y="feature_label",
                    color="feature_group",
                    orientation="h",
                    text_auto=".2f",
                    color_discrete_map=WARNA_GRUP_FITUR,
                    labels={
                        "importance_pct": "Kontribusi (%)",
                        "feature_label": "",
                        "feature_group": "Kelompok",
                    },
                )
                fig_fi.update_traces(textposition="outside", cliponaxis=False)
                sudut_batang_aman(fig_fi, radius=4)
                gaya_grafik(fig_fi, tinggi=235, legenda_atas=True)
                fig_fi.update_yaxes(title_text="", showgrid=False)
                fig_fi.update_xaxes(
                    showgrid=True,
                    gridcolor="#F1F5F9",
                    range=[0, batas_maks_aman(df_fi_plot["importance_pct"], pengali=1.24, minimum=1.0)],
                )
                st.plotly_chart(fig_fi, use_container_width=True, config=KONFIG_PLOTLY)
            else:
                st.info("Data kontribusi fitur tidak tersedia untuk kategori ini.")

            tp = int(((df_pred_kota["actual_spike"] == 1) & (df_pred_kota["predicted_spike"] == 1)).sum())
            fp = int(((df_pred_kota["actual_spike"] == 0) & (df_pred_kota["predicted_spike"] == 1)).sum())
            fn = int(((df_pred_kota["actual_spike"] == 1) & (df_pred_kota["predicted_spike"] == 0)).sum())
            tn = int(((df_pred_kota["actual_spike"] == 0) & (df_pred_kota["predicted_spike"] == 0)).sum())
            mae_kota = float(df_pred_kota["abs_error"].mean())

            st.markdown(
                f"""
                <div style="border-top:1px solid #F1F5F9;padding-top:0.65rem;margin-top:0.25rem;">
                    <div style="font-size:0.78rem;font-weight:700;color:#0F172A;">Audit Deteksi Lonjakan Per Jam 2026 (Ambang ≥ {ambang_p90:.0f})</div>
                    <div class="audit-grid">
                        <div class="audit-cell">
                            <div class="audit-cell-lbl">Lonjakan Tertangkap</div>
                            <div class="audit-cell-val" style="color:#059669;">{tp:,}</div>
                            <div class="audit-cell-desc">Peringatan dini tepat sasaran</div>
                        </div>
                        <div class="audit-cell">
                            <div class="audit-cell-lbl">Alarm Palsu</div>
                            <div class="audit-cell-val" style="color:#D97706;">{fp:,}</div>
                            <div class="audit-cell-desc">Diprediksi lonjakan, aktual normal</div>
                        </div>
                        <div class="audit-cell">
                            <div class="audit-cell-lbl">Lonjakan Terlewat</div>
                            <div class="audit-cell-val" style="color:#E11D48;">{fn:,}</div>
                            <div class="audit-cell-desc">Pelanggaran P90 tak terdeteksi</div>
                        </div>
                        <div class="audit-cell">
                            <div class="audit-cell-lbl">Normal Terverifikasi</div>
                            <div class="audit-cell-val">{tn:,}</div>
                            <div class="audit-cell-desc">MAE per jam: {mae_kota:.2f} AQI</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_tab_eksplorasi(
    dataset: Dict[str, pd.DataFrame],
    kota_terpilih: List[str],
    tahun_terpilih: List[int],
) -> None:
    with st.container(border=True):
        ex_kiri, ex_kanan = st.columns([2, 1])
        with ex_kiri:
            header_panel(
                "Penjelajah Dataset Lapisan Gold",
                "Tinjau tabel analitik tervalidasi dan unduh data berformat CSV untuk pelaporan lanjutan.",
            )
        with ex_kanan:
            label_terpilih = st.selectbox(
                "Pilih Tabel",
                options=list(KATALOG_DATASET.keys()),
                label_visibility="collapsed",
                key="pilih_tabel_ekspor",
            )

        kunci_ds, deskripsi_ds = KATALOG_DATASET[label_terpilih]
        df_ekspor = dataset[kunci_ds].copy()
        if "city" in df_ekspor.columns:
            df_ekspor = df_ekspor[df_ekspor["city"].isin(kota_terpilih)]
        if "year" in df_ekspor.columns:
            df_ekspor = df_ekspor[df_ekspor["year"].isin(tahun_terpilih)]

        strip_ringkasan(
            f"<strong>Deskripsi Tabel:</strong> {deskripsi_ds}<br>"
            f"<strong>Irisan Aktif:</strong> {len(df_ekspor):,} baris × {len(df_ekspor.columns)} kolom "
            "(menyesuaikan filter wilayah dan tahun di sidebar)."
        )

        st.dataframe(df_ekspor.head(500), use_container_width=True, hide_index=True, height=400)

        kol_unduh, kol_info = st.columns([1, 3])
        with kol_unduh:
            csv_bytes = df_ekspor.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Unduh Irisan Aktif (.CSV)",
                data=csv_bytes,
                file_name=f"sulawesi_{kunci_ds}.csv",
                mime="text/csv",
                use_container_width=True,
                type="primary",
            )
        with kol_info:
            if len(df_ekspor) > 500:
                st.caption(
                    f"Pratinjau dibatasi 500 baris pertama demi kelancaran browser. "
                    f"File unduhan CSV mencakup seluruh {len(df_ekspor):,} baris terfilter."
                )


def main() -> None:
    st.set_page_config(
        page_title="SULAWESI AIR.IQ — Analitik Kualitas Udara & Prediksi AQI",
        page_icon=FAVICON_SVG,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    terapkan_gaya_css()

    dataset, berkas_hilang = muat_data_gold(GOLD_DIR)
    if dataset is None:
        st.error(
            "Berkas Gold Layer tidak ditemukan di folder `data/gold/`.\n\n"
            f"Berkas yang belum tersedia: `{', '.join(berkas_hilang)}`\n\n"
            "Jalankan pipeline secara berurutan terlebih dahulu: "
            "`01_akuisisi.py` → `02_etl_duckdb.py` → `03_analisis_ml.py`."
        )
        st.stop()

    daftar_kota = sorted(dataset["summary"]["city"].tolist())
    daftar_tahun = sorted(dataset["monthly"]["year"].unique().tolist())
    total_observasi = int(dataset["summary"]["total_records"].sum())

    kota_terpilih, tahun_terpilih, periode_penuh, label_periode = render_sidebar(
        daftar_kota=daftar_kota,
        daftar_tahun=daftar_tahun,
        total_observasi=total_observasi,
    )

    df_sum_penuh = dataset["summary"][dataset["summary"]["city"].isin(kota_terpilih)]
    df_day = dataset["daily"][
        dataset["daily"]["city"].isin(kota_terpilih) & dataset["daily"]["year"].isin(tahun_terpilih)
    ]
    df_mon = dataset["monthly"][
        dataset["monthly"]["city"].isin(kota_terpilih) & dataset["monthly"]["year"].isin(tahun_terpilih)
    ]
    df_corr = dataset["corr"][dataset["corr"]["city"].isin(kota_terpilih)]
    df_rain = dataset["rain"][dataset["rain"]["city"].isin(kota_terpilih)]
    df_sum = hitung_ringkasan_dinamis(df_sum_penuh, df_day, periode_penuh)

    render_header_eksekutif(
        jumlah_kota_aktif=len(kota_terpilih),
        total_kota=len(daftar_kota),
        label_periode=label_periode,
    )

    tab_ringkasan, tab_cuaca, tab_ml, tab_data = st.tabs(
        [
            "Ringkasan Eksekutif",
            "Faktor Meteorologi",
            "Prediksi & Evaluasi ML",
            "Eksplorasi & Unduh Data",
        ]
    )

    with tab_ringkasan:
        render_tab_ringkasan(df_sum, df_day, df_mon, kota_terpilih, periode_penuh, label_periode)

    with tab_cuaca:
        render_tab_meteorologi(df_corr, df_rain, df_mon, kota_terpilih, periode_penuh)

    with tab_ml:
        render_tab_prediksi(dataset["metrics"], dataset["preds"], dataset["fi"], daftar_kota)

    with tab_data:
        render_tab_eksplorasi(dataset, kota_terpilih, tahun_terpilih)

    st.markdown(
        """
        <div class="app-footer">
            <span><strong>SULAWESI AIR.IQ</strong> • Platform Analitik Kualitas Udara &amp; Prediksi AQI Regional</span>
            <span>Pipeline: Open-Meteo API → Parquet → DuckDB → Scikit-Learn &amp; XGBoost → Streamlit</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
