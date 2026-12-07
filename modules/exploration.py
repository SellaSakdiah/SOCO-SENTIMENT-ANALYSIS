"""Komputasi dan visualisasi Exploratory Data Analysis (EDA) bernuansa pink SOCO."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from modules.data_loader import compute_dataset_quality

PINK_LIGHT = "#FCE7F3"
PINK_PASTEL = "#F9A8D4"
PINK_MEDIUM = "#F472B6"
PINK_PRIMARY = "#EC4899"
PINK_DARK = "#BE185D"
TEXT_MAIN = "#1F2937"
GRID_GRAY = "#E5E7EB"

PINK_GRADIENT = [
    "#FBCFE8",
    "#F9A8D4",
    "#F472B6",
    "#EC4899",
    "#BE185D",
]


@st.cache_data(show_spinner=False)
def prepare_eda_dataframe(
    df: pd.DataFrame,
    text_col: str,
    date_col: str | None = None,
    rating_col: str | None = None,
) -> pd.DataFrame:
    """
    Membuat salinan kerja untuk analisis EDA tanpa mengubah dataset asli.
    """
    work = df.copy()

    raw_series = work[text_col]
    is_missing_text = raw_series.isna()
    text_str = raw_series.where(~is_missing_text, "").astype(str)
    is_empty_text = is_missing_text | text_str.str.strip().eq("")

    work["_eda_is_empty_text"] = is_empty_text
    work["_eda_char_count"] = np.where(is_empty_text, 0, text_str.str.len())
    work["_eda_word_count"] = np.where(
        is_empty_text,
        0,
        text_str.str.split().str.len(),
    )

    if date_col and date_col in work.columns:
        date_series = work[date_col]
        if pd.api.types.is_datetime64_any_dtype(date_series):
            work["_eda_parsed_date"] = date_series
        elif pd.api.types.is_numeric_dtype(date_series):
            # Hindari angka murni (mis. skor 1-5) terbaca sebagai nanosecond epoch 1970
            work["_eda_parsed_date"] = pd.NaT
        else:
            work["_eda_parsed_date"] = pd.to_datetime(
                date_series.astype(str),
                errors="coerce",
                format="mixed",
            )
    else:
        work["_eda_parsed_date"] = pd.NaT

    return work


# ---------------------------------------------------------------------------
# A. Analisis Struktur Data
# ---------------------------------------------------------------------------

def analyze_data_structure(df: pd.DataFrame, text_col: str) -> dict[str, Any]:
    """Menghitung metrik struktur data aktual dan tabel tipe data per kolom."""
    return compute_dataset_quality(df, text_col=text_col)


# ---------------------------------------------------------------------------
# B. Analisis Data Rating
# ---------------------------------------------------------------------------

def analyze_ratings(work_df: pd.DataFrame, rating_col: str) -> dict[str, Any]:
    """Menganalisis distribusi jumlah, persentase, dan ringkasan statistik rating."""
    series = work_df[rating_col]
    valid_series = series.dropna()

    if valid_series.empty:
        return {
            "has_valid": False,
            "valid_count": 0,
            "dist_df": pd.DataFrame(),
            "is_numeric": False,
        }

    numeric_vals = pd.to_numeric(valid_series, errors="coerce")
    is_numeric = bool(numeric_vals.notna().mean() >= 0.8 and numeric_vals.notna().sum() > 0)

    if is_numeric:
        clean_num = numeric_vals.dropna()
        counts = clean_num.value_counts().sort_index()
        labels = [
            str(int(v)) if float(v).is_integer() else f"{v:g}"
            for v in counts.index
        ]
        valid_count = int(clean_num.shape[0])
        avg_rating = float(clean_num.mean())
    else:
        str_vals = valid_series.astype(str).str.strip()
        str_vals = str_vals[str_vals.ne("")]
        counts = str_vals.value_counts()
        labels = list(counts.index)
        valid_count = int(str_vals.shape[0])
        avg_rating = None

    if valid_count == 0:
        return {
            "has_valid": False,
            "valid_count": 0,
            "dist_df": pd.DataFrame(),
            "is_numeric": False,
        }

    dist_df = pd.DataFrame(
        {
            "Rating": labels,
            "Jumlah Ulasan": counts.values.astype(int),
            "Persentase (%)": np.round(counts.values / valid_count * 100.0, 2),
        }
    )

    highest_row = dist_df.sort_values("Jumlah Ulasan", ascending=False).iloc[0]
    lowest_row = dist_df.sort_values("Jumlah Ulasan", ascending=True).iloc[0]

    return {
        "has_valid": True,
        "valid_count": valid_count,
        "dist_df": dist_df,
        "is_numeric": is_numeric,
        "avg_rating": avg_rating,
        "most_frequent_rating": str(highest_row["Rating"]),
        "most_frequent_count": int(highest_row["Jumlah Ulasan"]),
        "most_frequent_pct": float(highest_row["Persentase (%)"]),
        "least_frequent_rating": str(lowest_row["Rating"]),
        "least_frequent_count": int(lowest_row["Jumlah Ulasan"]),
        "least_frequent_pct": float(lowest_row["Persentase (%)"]),
    }


def build_rating_bar_chart(dist_df: pd.DataFrame) -> px.bar:
    """Membuat grafik batang distribusi rating dengan gradasi pink lembut."""
    fig = px.bar(
        dist_df,
        x="Rating",
        y="Jumlah Ulasan",
        text=dist_df.apply(
            lambda r: f"{int(r['Jumlah Ulasan']):,} ({r['Persentase (%)']:.1f}%)",
            axis=1,
        ),
        color="Jumlah Ulasan",
        color_continuous_scale=[PINK_LIGHT, PINK_PASTEL, PINK_PRIMARY, PINK_DARK],
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(
        title="Distribusi Jumlah Ulasan Berdasarkan Rating",
        xaxis_title="Rating",
        yaxis_title="Jumlah Ulasan",
        coloraxis_showscale=False,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color=TEXT_MAIN),
        margin=dict(t=55, b=40, l=40, r=20),
    )
    fig.update_xaxes(type="category", showgrid=False)
    fig.update_yaxes(gridcolor=GRID_GRAY)
    return fig


# ---------------------------------------------------------------------------
# C. Analisis Data Waktu per Tahun
# ---------------------------------------------------------------------------

def analyze_time_by_year(work_df: pd.DataFrame) -> dict[str, Any]:
    """Mengonversi tanggal, mengelompokkan ulasan per tahun, dan menyusun tren waktu."""
    parsed = work_df["_eda_parsed_date"]
    valid_dates = parsed.dropna()
    valid_count = int(valid_dates.shape[0])

    if valid_count == 0:
        return {"has_valid": False, "valid_count": 0}

    years = valid_dates.dt.year
    year_counts = years.value_counts().sort_index()
    yearly_df = pd.DataFrame(
        {
            "Tahun": [str(int(y)) for y in year_counts.index],
            "Jumlah Ulasan": year_counts.values.astype(int),
            "Persentase (%)": np.round(year_counts.values / valid_count * 100.0, 2),
        }
    )

    # Tren bulanan dari waktu ke waktu (atau harian bila hanya satu bulan)
    months = valid_dates.dt.to_period("M").astype(str)
    month_counts = months.value_counts().sort_index()
    if len(month_counts) > 1:
        trend_df = pd.DataFrame(
            {
                "Periode": month_counts.index,
                "Jumlah Ulasan": month_counts.values.astype(int),
            }
        )
        trend_x_label = "Bulan"
    else:
        days = valid_dates.dt.strftime("%Y-%m-%d")
        day_counts = days.value_counts().sort_index()
        trend_df = pd.DataFrame(
            {
                "Periode": day_counts.index,
                "Jumlah Ulasan": day_counts.values.astype(int),
            }
        )
        trend_x_label = "Tanggal"

    return {
        "has_valid": True,
        "valid_count": valid_count,
        "yearly_df": yearly_df,
        "trend_df": trend_df,
        "trend_x_label": trend_x_label,
        "num_years": int(len(yearly_df)),
        "min_date": valid_dates.min(),
        "max_date": valid_dates.max(),
    }


def build_yearly_bar_chart(yearly_df: pd.DataFrame) -> px.bar:
    """Membuat grafik batang jumlah ulasan setiap tahun."""
    fig = px.bar(
        yearly_df,
        x="Tahun",
        y="Jumlah Ulasan",
        text=yearly_df.apply(
            lambda r: f"{int(r['Jumlah Ulasan']):,} ({r['Persentase (%)']:.1f}%)",
            axis=1,
        ),
        color="Jumlah Ulasan",
        color_continuous_scale=[PINK_PASTEL, PINK_PRIMARY, PINK_DARK],
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(
        title="Jumlah Ulasan per Tahun",
        xaxis_title="Tahun",
        yaxis_title="Jumlah Ulasan",
        coloraxis_showscale=False,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color=TEXT_MAIN),
        margin=dict(t=55, b=40, l=40, r=20),
    )
    fig.update_xaxes(type="category", showgrid=False)
    fig.update_yaxes(gridcolor=GRID_GRAY)
    return fig


def build_time_trend_chart(trend_df: pd.DataFrame, x_label: str) -> px.line:
    """Membuat grafik garis tren jumlah ulasan dari waktu ke waktu."""
    fig = px.line(
        trend_df,
        x="Periode",
        y="Jumlah Ulasan",
        markers=True,
    )
    fig.update_traces(
        line=dict(width=2.5, color=PINK_PRIMARY),
        marker=dict(size=6, color=PINK_DARK),
    )
    fig.update_layout(
        title="Tren Jumlah Ulasan dari Waktu ke Waktu",
        xaxis_title=x_label,
        yaxis_title="Jumlah Ulasan",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color=TEXT_MAIN),
        margin=dict(t=55, b=40, l=40, r=20),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=GRID_GRAY)
    return fig


# ---------------------------------------------------------------------------
# D. Analisis Panjang Teks Ulasan (Tanpa Boxplot)
# ---------------------------------------------------------------------------

def analyze_text_length(work_df: pd.DataFrame) -> dict[str, Any]:
    """Menghitung jumlah karakter, jumlah kata, serta statistik ringkas panjang ulasan."""
    if work_df.empty:
        return {"has_data": False}

    non_empty = work_df.loc[~work_df["_eda_is_empty_text"]]
    if non_empty.empty:
        return {"has_data": False}
    target_df = non_empty

    chars = target_df["_eda_char_count"]
    words = target_df["_eda_word_count"]

    summary_df = pd.DataFrame(
        {
            "Statistik": [
                "Rata-rata",
                "Median",
                "Terpendek (Minimum)",
                "Terpanjang (Maksimum)",
            ],
            "Jumlah Kata": [
                round(float(words.mean()), 2),
                round(float(words.median()), 2),
                int(words.min()),
                int(words.max()),
            ],
            "Jumlah Karakter": [
                round(float(chars.mean()), 2),
                round(float(chars.median()), 2),
                int(chars.min()),
                int(chars.max()),
            ],
        }
    )

    plot_df = target_df[["_eda_word_count", "_eda_char_count"]].rename(
        columns={
            "_eda_word_count": "Jumlah Kata",
            "_eda_char_count": "Jumlah Karakter",
        }
    )

    return {
        "has_data": True,
        "counted_rows": int(len(target_df)),
        "empty_text_rows": int(work_df["_eda_is_empty_text"].sum()),
        "avg_words": float(words.mean()),
        "avg_chars": float(chars.mean()),
        "min_words": int(words.min()),
        "max_words": int(words.max()),
        "min_chars": int(chars.min()),
        "max_chars": int(chars.max()),
        "summary_df": summary_df,
        "plot_df": plot_df,
    }


def build_word_count_histogram(plot_df: pd.DataFrame) -> px.histogram:
    """Membuat histogram distribusi jumlah kata ulasan."""
    fig = px.histogram(
        plot_df,
        x="Jumlah Kata",
        nbins=30,
        color_discrete_sequence=[PINK_PRIMARY],
    )
    fig.update_traces(marker_line_color=PINK_DARK, marker_line_width=0.6)
    fig.update_layout(
        title="Histogram Distribusi Jumlah Kata",
        xaxis_title="Jumlah Kata per Ulasan",
        yaxis_title="Jumlah Ulasan",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color=TEXT_MAIN),
        margin=dict(t=55, b=40, l=40, r=20),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=GRID_GRAY)
    return fig


def build_char_length_histogram(plot_df: pd.DataFrame) -> px.histogram:
    """Membuat grafik distribusi panjang teks berdasarkan jumlah karakter."""
    fig = px.histogram(
        plot_df,
        x="Jumlah Karakter",
        nbins=30,
        color_discrete_sequence=[PINK_PASTEL],
    )
    fig.update_traces(marker_line_color=PINK_DARK, marker_line_width=0.6)
    fig.update_layout(
        title="Distribusi Panjang Teks (Jumlah Karakter)",
        xaxis_title="Jumlah Karakter per Ulasan",
        yaxis_title="Jumlah Ulasan",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color=TEXT_MAIN),
        margin=dict(t=55, b=40, l=40, r=20),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=GRID_GRAY)
    return fig
