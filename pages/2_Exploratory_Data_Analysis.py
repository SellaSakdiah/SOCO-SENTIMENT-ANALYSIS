"""Halaman EDA (Exploratory Data Analysis) Ulasan SOCO."""

from __future__ import annotations

import streamlit as st

from modules.data_loader import (
    get_active_dataset,
    get_column_mapping,
    has_active_dataset,
    init_session_state,
    render_metric_card,
    validate_column_mapping,
)
from modules.exploration import (
    analyze_data_structure,
    analyze_ratings,
    analyze_text_length,
    analyze_time_by_year,
    build_char_length_histogram,
    build_rating_bar_chart,
    build_time_trend_chart,
    build_word_count_histogram,
    build_yearly_bar_chart,
    prepare_eda_dataframe,
)

init_session_state()

st.markdown('<h1 class="page-title-center">EDA ULASAN SOCO</h1>', unsafe_allow_html=True)

if not has_active_dataset():
    st.markdown(
        '<div class="soco-notice">Dataset belum diunggah. Silakan unggah dataset terlebih dahulu pada halaman <strong>Dashboard</strong>.</div>',
        unsafe_allow_html=True,
    )
    _, col_go, _ = st.columns([1.5, 1, 1.5])
    with col_go:
        if st.button("Kembali ke Dashboard", type="primary", width="stretch"):
            st.switch_page("app.py")
    st.stop()

raw_df = get_active_dataset()
meta = st.session_state.get("dataset_meta") or {}
mapping = get_column_mapping()
text_col: str | None = mapping.get("text_col")
rating_col: str | None = mapping.get("rating_col")
date_col: str | None = mapping.get("date_col")

st.caption(
    f"Dataset aktif: **{meta.get('filename', '-')}** "
    f"({raw_df.shape[0]:,} baris × {raw_df.shape[1]:,} kolom)"
    + (f" • Sheet: **{meta.get('sheet_name')}**" if meta.get("sheet_name") else "")
)

is_valid_map, map_msg = validate_column_mapping(raw_df, text_col)
if not is_valid_map:
    st.markdown(
        f'<div class="soco-notice">{map_msg} Silakan pilih kolom teks ulasan pada halaman <strong>Dashboard</strong>.</div>',
        unsafe_allow_html=True,
    )
    _, col_go, _ = st.columns([1.5, 1, 1.5])
    with col_go:
        if st.button("Kembali ke Dashboard", type="primary", width="stretch"):
            st.switch_page("app.py")
    st.stop()

work_df = prepare_eda_dataframe(
    raw_df,
    text_col=text_col,
    date_col=date_col,
    rating_col=rating_col,
)

# ---------------------------------------------------------------------------
# A. Analisis Struktur Data
# ---------------------------------------------------------------------------
st.markdown('<div class="section-heading">Analisis Struktur Data</div>', unsafe_allow_html=True)

struct_res = analyze_data_structure(raw_df, text_col=text_col)

s1, s2, s3, s4, s5 = st.columns(5)
with s1:
    render_metric_card("Jumlah Baris", f"{struct_res['n_rows']:,}")
with s2:
    render_metric_card("Jumlah Kolom", f"{struct_res['n_cols']:,}")
with s3:
    render_metric_card("Missing Value", f"{struct_res['total_missing_cells']:,}")
with s4:
    render_metric_card("Data Duplikat", f"{struct_res['duplicate_rows_count']:,}")
with s5:
    render_metric_card("Baris Kosong", f"{struct_res['completely_empty_rows']:,}")

st.markdown("")
st.dataframe(struct_res["schema_df"], width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# B. Analisis Data Rating
# ---------------------------------------------------------------------------
st.markdown('<div class="section-heading">Analisis Data Rating</div>', unsafe_allow_html=True)

if rating_col and rating_col in work_df.columns:
    rating_res = analyze_ratings(work_df, rating_col=rating_col)
    if rating_res["has_valid"]:
        r1, r2, r3 = st.columns(3)
        with r1:
            avg_txt = f"{rating_res['avg_rating']:.2f}" if rating_res["avg_rating"] is not None else "-"
            render_metric_card("Rata-rata Rating", avg_txt)
        with r2:
            render_metric_card(
                "Rating Terbanyak",
                f"{rating_res['most_frequent_rating']} ({rating_res['most_frequent_pct']:.1f}%)",
            )
        with r3:
            render_metric_card(
                "Rating Tersedikit",
                f"{rating_res['least_frequent_rating']} ({rating_res['least_frequent_pct']:.1f}%)",
            )

        st.markdown("")
        col_r_chart, col_r_table = st.columns([1.4, 1.0])
        with col_r_chart:
            st.plotly_chart(build_rating_bar_chart(rating_res["dist_df"]), width="stretch")
        with col_r_table:
            st.dataframe(rating_res["dist_df"], width="stretch", hide_index=True)
    else:
        st.markdown(
            '<div class="soco-notice">Analisis rating belum dapat dilakukan karena kolom rating tidak memiliki nilai yang valid.</div>',
            unsafe_allow_html=True,
        )
else:
    st.markdown(
        '<div class="soco-notice">Analisis rating belum dapat dilakukan karena kolom rating tidak tersedia pada dataset.</div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# C. Analisis Data Waktu per Tahun (Hanya tampil jika kolom tanggal tersedia)
# ---------------------------------------------------------------------------
if date_col and date_col in work_df.columns:
    time_res = analyze_time_by_year(work_df)
    if time_res["has_valid"]:
        st.markdown('<div class="section-heading">Analisis Data Waktu per Tahun</div>', unsafe_allow_html=True)

        if time_res["num_years"] > 1:
            yearly_sorted = time_res["yearly_df"].sort_values("Jumlah Ulasan", ascending=False)
            top_year = yearly_sorted.iloc[0]
            low_year = yearly_sorted.iloc[-1]
            t1, t2, t3 = st.columns(3)
            with t1:
                render_metric_card("Jumlah Tahun Tercatat", f"{time_res['num_years']:,}")
            with t2:
                render_metric_card(
                    "Tahun Tertinggi",
                    f"{top_year['Tahun']} ({int(top_year['Jumlah Ulasan']):,})",
                )
            with t3:
                render_metric_card(
                    "Tahun Terendah",
                    f"{low_year['Tahun']} ({int(low_year['Jumlah Ulasan']):,})",
                )
            st.markdown("")

        col_y_chart, col_y_table = st.columns([1.4, 1.0])
        with col_y_chart:
            st.plotly_chart(build_yearly_bar_chart(time_res["yearly_df"]), width="stretch")
        with col_y_table:
            st.dataframe(time_res["yearly_df"], width="stretch", hide_index=True)

        st.plotly_chart(
            build_time_trend_chart(time_res["trend_df"], time_res["trend_x_label"]),
            width="stretch",
        )
    else:
        st.markdown('<div class="section-heading">Analisis Data Waktu per Tahun</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="soco-notice">Analisis waktu belum dapat dilakukan karena kolom tanggal <strong>{date_col}</strong> tidak memiliki format tanggal yang valid.</div>',
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# D. Analisis Panjang Teks Ulasan (Tanpa Boxplot)
# ---------------------------------------------------------------------------
st.markdown('<div class="section-heading">Analisis Panjang Teks Ulasan</div>', unsafe_allow_html=True)

len_res = analyze_text_length(work_df)
if len_res.get("has_data"):
    l1, l2, l3, l4 = st.columns(4)
    with l1:
        render_metric_card("Rata-rata Jumlah Kata", f"{len_res['avg_words']:.2f}")
    with l2:
        render_metric_card("Rata-rata Jumlah Karakter", f"{len_res['avg_chars']:.2f}")
    with l3:
        render_metric_card("Ulasan Terpendek", f"{len_res['min_words']:,} kata / {len_res['min_chars']:,} kar")
    with l4:
        render_metric_card("Ulasan Terpanjang", f"{len_res['max_words']:,} kata / {len_res['max_chars']:,} kar")

    st.markdown("")
    col_hist_w, col_hist_c = st.columns(2)
    with col_hist_w:
        st.plotly_chart(build_word_count_histogram(len_res["plot_df"]), width="stretch")
    with col_hist_c:
        st.plotly_chart(build_char_length_histogram(len_res["plot_df"]), width="stretch")

    st.dataframe(len_res["summary_df"], width="stretch", hide_index=True)
else:
    st.markdown(
        '<div class="soco-notice">Tidak terdapat teks ulasan untuk dianalisis panjangnya.</div>',
        unsafe_allow_html=True,
    )
