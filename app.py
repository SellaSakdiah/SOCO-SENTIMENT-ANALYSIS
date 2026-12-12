
"""Entrypoint utama dan halaman Dashboard untuk SOCO Sentiment Analytics."""

from __future__ import annotations

import hashlib
from pathlib import Path

import streamlit as st

from modules.data_loader import (
    compute_dataset_quality,
    get_active_dataset,
    get_column_mapping,
    get_excel_sheet_names,
    has_active_dataset,
    init_session_state,
    inject_soco_styles,
    render_metric_card,
    render_sidebar_branding,
    reset_dataset_state,
    save_uploaded_dataset_to_session,
    validate_column_mapping,
)


def render_dashboard_page() -> None:
    """Menampilkan halaman utama Dashboard (Header, Unggah Dataset, Ringkasan, Preview, Lanjut ke EDA)."""

    # A. Header Utama
    st.markdown(
        """
        <div class="hero-header">
            <h1 class="hero-title">SOCO SENTIMENT ANALYTICS</h1>
            <p class="hero-subtitle">
                Analisis Sentimen Berbasis Aspek pada Ulasan Pengguna Aplikasi SOCO Menggunakan Latent Dirichlet Allocation dan Support Vector Machine (SVM)
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # B. Upload Dataset
    st.markdown(
        '<div class="section-heading">Unggah Dataset Ulasan SOCO</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-desc">Unggah file hasil scraping dalam format CSV atau Excel.</div>',
        unsafe_allow_html=True,
    )

    col_up, col_reset = st.columns([4, 1], vertical_alignment="bottom")

    with col_up:
        uploaded_file = st.file_uploader(
            "Pilih berkas dataset (CSV, XLSX, XLS)",
            type=["csv", "xlsx", "xls"],
            key=f"dataset_uploader_{st.session_state.get('uploader_key', 0)}",
            label_visibility="collapsed",
        )

    with col_reset:
        if has_active_dataset():
            if st.button(
                "Ganti Dataset",
                width="stretch",
                type="secondary",
            ):
                reset_dataset_state()
                st.rerun()

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        filename = uploaded_file.name
        ext = Path(filename).suffix.lower().lstrip(".")
        current_meta = st.session_state.get("dataset_meta") or {}

        selected_sheet: str | None = None
        available_sheets: list[str] = []

        try:
            if ext in ("xlsx", "xls"):
                available_sheets = get_excel_sheet_names(file_bytes, ext)

                if len(available_sheets) > 1:
                    default_sheet = (
                        current_meta.get("sheet_name")
                        if current_meta.get("filename") == filename
                        and current_meta.get("sheet_name") in available_sheets
                        else available_sheets[0]
                    )

                    selected_sheet = st.selectbox(
                        "Pilih Sheet Excel",
                        options=available_sheets,
                        index=available_sheets.index(default_sheet),
                    )

                elif available_sheets:
                    selected_sheet = available_sheets[0]

            file_hash = hashlib.sha256(file_bytes).hexdigest()

            is_new_upload = (
                not has_active_dataset()
                or current_meta.get("file_hash") != file_hash
                or current_meta.get("filename") != filename
                or current_meta.get("sheet_name") != selected_sheet
            )

            if is_new_upload:
                with st.spinner("Membaca dataset..."):
                    save_uploaded_dataset_to_session(
                        file_bytes=file_bytes,
                        filename=filename,
                        sheet_name=selected_sheet,
                        available_sheets=available_sheets,
                    )

        except ValueError as err:
            st.error(f"Gagal membaca dataset: {err}")

        except Exception as err:
            st.error(f"Terjadi kesalahan saat membaca berkas: {err}")

    if not has_active_dataset():
        return

    df = get_active_dataset()
    meta = st.session_state.get("dataset_meta") or {}
    mapping = get_column_mapping()

    st.caption(
        f"Berkas aktif: **{meta.get('filename', '-')}** "
        f"({meta.get('file_type', '-')}, {meta.get('file_size_label', '-')})"
        + (
            f" • Sheet: **{meta.get('sheet_name')}**"
            if meta.get("sheet_name")
            else ""
        )
    )

    # C. Ringkasan Struktur Dataset
    quality = compute_dataset_quality(
        df,
        text_col=mapping.get("text_col"),
    )

    st.markdown(
        '<div class="section-heading">Ringkasan Struktur Dataset</div>',
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4, m5 = st.columns(5)

    with m1:
        render_metric_card("Jumlah Baris", f"{quality['n_rows']:,}")

    with m2:
        render_metric_card("Jumlah Kolom", f"{quality['n_cols']:,}")

    with m3:
        render_metric_card("Missing Value", f"{quality['total_missing_cells']:,}")

    with m4:
        render_metric_card("Data Duplikat", f"{quality['duplicate_rows_count']:,}")

    with m5:
        render_metric_card("Baris Kosong", f"{quality['completely_empty_rows']:,}")

    # Pemilihan / konfirmasi kolom untuk analisis EDA
    all_cols = list(df.columns)

    text_placeholder = "-- Pilih Kolom Teks Ulasan --"
    opt_placeholder = "-- Tidak Tersedia --"

    ds_ver = meta.get("dataset_version", 0)

    col_sel1, col_sel2, col_sel3 = st.columns(3)

    with col_sel1:
        saved_text = mapping.get("text_col")

        text_idx = (
            all_cols.index(saved_text) + 1
            if saved_text in all_cols
            else 0
        )

        chosen_text_raw = st.selectbox(
            "Kolom Teks Ulasan",
            options=[text_placeholder] + all_cols,
            index=text_idx,
            key=f"dash_text_col_{ds_ver}",
        )

        chosen_text = (
            None
            if chosen_text_raw == text_placeholder
            else chosen_text_raw
        )

    with col_sel2:
        rating_candidates = [
            c for c in all_cols if c != chosen_text
        ]

        saved_rating = mapping.get("rating_col")

        rating_opts = [opt_placeholder] + rating_candidates

        rating_idx = (
            rating_opts.index(saved_rating)
            if saved_rating in rating_opts
            else 0
        )

        chosen_rating_raw = st.selectbox(
            "Kolom Rating (Opsional)",
            options=rating_opts,
            index=rating_idx,
            key=f"dash_rating_col_{ds_ver}",
        )

        chosen_rating = (
            None
            if chosen_rating_raw == opt_placeholder
            else chosen_rating_raw
        )

    with col_sel3:
        date_candidates = [
            c for c in all_cols
            if c not in {chosen_text, chosen_rating}
        ]

        saved_date = mapping.get("date_col")

        date_opts = [opt_placeholder] + date_candidates

        date_idx = (
            date_opts.index(saved_date)
            if saved_date in date_opts
            else 0
        )

        chosen_date_raw = st.selectbox(
            "Kolom Tanggal Ulasan (Opsional)",
            options=date_opts,
            index=date_idx,
            key=f"dash_date_col_{ds_ver}",
        )

        chosen_date = (
            None
            if chosen_date_raw == opt_placeholder
            else chosen_date_raw
        )

    st.session_state["column_mapping"] = {
        "text_col": chosen_text,
        "rating_col": chosen_rating,
        "date_col": chosen_date,
        "extra_cols": [],
    }

    is_valid_map, map_msg = validate_column_mapping(
        df,
        chosen_text,
    )

    st.session_state["mapping_confirmed"] = is_valid_map

    # D. Preview Dataset
    st.markdown(
        '<div class="section-heading">Preview Dataset</div>',
        unsafe_allow_html=True,
    )

    st.dataframe(
        df,
        width="stretch",
        height=460,
    )

    # E. Tombol Lanjut ke EDA
    st.markdown("")

    if not is_valid_map:
        st.warning(
            f"{map_msg} Pilih kolom teks ulasan yang valid "
            "untuk mengaktifkan tombol Lanjut ke EDA."
        )

    _, col_btn, _ = st.columns([1.4, 1.2, 1.4])

    with col_btn:
        if st.button(
            "Lanjut ke EDA →",
            type="primary",
            width="stretch",
            disabled=not is_valid_map,
        ):
            st.switch_page(
                "pages/2_Exploratory_Data_Analysis.py"
            )


def main() -> None:
    """Konfigurasi aplikasi Streamlit dan navigasi tiga menu utama."""

    # Konfigurasi halaman
    st.set_page_config(
        page_title="SOCO Sentiment Analytics",
        page_icon="🌸",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Inisialisasi aplikasi dan CSS
    init_session_state()
    inject_soco_styles()

    # Daftar halaman aplikasi
    pages = [
        st.Page(
            render_dashboard_page,
            title="Dashboard",
            icon=":material/home:",
            default=True,
        ),
        st.Page(
            "pages/2_Exploratory_Data_Analysis.py",
            title="EDA",
            icon=":material/bar_chart:",
        ),
        st.Page(
            "pages/3_Modelling.py",
            title="Modelling",
            icon=":material/model_training:",
        ),
    ]

    # Sembunyikan navigasi bawaan Streamlit
    pg = st.navigation(
        pages,
        position="hidden",
    )

    # Branding SOCO ditampilkan paling atas sidebar
    render_sidebar_branding()

    # Navigasi menu ditampilkan setelah branding
    with st.sidebar:
        st.page_link(
            pages[0],
            label="Dashboard",
            icon=":material/home:",
        )

        st.page_link(
            pages[1],
            label="EDA",
            icon=":material/bar_chart:",
        )

        st.page_link(
            pages[2],
            label="Modelling",
            icon=":material/model_training:",
        )

    # Jalankan halaman aktif
    pg.run()


if __name__ == "__main__":
    main()
