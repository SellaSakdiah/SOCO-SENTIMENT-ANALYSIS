
from __future__ import annotations

import csv
import hashlib
import io
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

SUPPORTED_EXTENSIONS = ("csv", "xlsx", "xls")

DEFAULT_COLUMN_MAPPING: dict[str, Any] = {
    "text_col": None,
    "date_col": None,
    "rating_col": None,
    "extra_cols": [],
}


def init_session_state() -> None:
    """Inisialisasi seluruh kunci session state Streamlit yang dibutuhkan."""
    defaults: dict[str, Any] = {
        "raw_df": None,
        "dataset_meta": None,
        "column_mapping": DEFAULT_COLUMN_MAPPING.copy(),
        "mapping_confirmed": False,
        "uploader_key": 0,
        "dataset_version": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_dataset_state() -> None:
    """Mengatur ulang dataset aktif dan pemetaan kolom untuk mengganti dataset."""
    st.session_state["raw_df"] = None
    st.session_state["dataset_meta"] = None
    st.session_state["column_mapping"] = DEFAULT_COLUMN_MAPPING.copy()
    st.session_state["mapping_confirmed"] = False
    st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1


def has_active_dataset() -> bool:
    """Mengembalikan True apabila DataFrame sudah tersedia di session state."""
    df = st.session_state.get("raw_df")
    return isinstance(df, pd.DataFrame)


def get_active_dataset() -> pd.DataFrame | None:
    """Mengembalikan referensi DataFrame aktif dari session state tanpa memodifikasinya."""
    df = st.session_state.get("raw_df")
    if isinstance(df, pd.DataFrame):
        return df
    return None


def get_column_mapping() -> dict[str, Any]:
    """Mengembalikan pemetaan kolom aktif dari session state."""
    mapping = st.session_state.get("column_mapping")
    if not isinstance(mapping, dict):
        return DEFAULT_COLUMN_MAPPING.copy()
    return mapping


def format_file_size(size_bytes: int) -> str:
    """Mengubah ukuran byte menjadi string KB atau MB yang mudah dibaca."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.2f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def _detect_csv_delimiter(sample_text: str) -> str:
    """Mendeteksi pemisah (delimiter) CSV secara otomatis."""
    try:
        dialect = csv.Sniffer().sniff(sample_text, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        return ","


@st.cache_data(show_spinner=False)
def get_excel_sheet_names(file_bytes: bytes, file_ext: str) -> list[str]:
    """Mengembalikan daftar nama sheet dari berkas Excel yang diunggah."""
    engine = "openpyxl" if file_ext == "xlsx" else "xlrd"
    buffer = io.BytesIO(file_bytes)
    with pd.ExcelFile(buffer, engine=engine) as excel_file:
        return list(excel_file.sheet_names)


@st.cache_data(show_spinner=False)
def load_dataset_from_bytes(
    file_bytes: bytes,
    filename: str,
    sheet_name: str | None = None,
) -> pd.DataFrame:
    """Membaca berkas CSV, XLSX, atau XLS ke Pandas DataFrame tanpa mengubah file asli."""
    if not file_bytes:
        raise ValueError("File yang diunggah kosong (0 byte).")

    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Format file '.{ext}' tidak didukung. Gunakan format CSV, XLSX, atau XLS."
        )

    if ext == "csv":
        encodings = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
        last_error: Exception | None = None

        for encoding in encodings:
            try:
                decoded_text = file_bytes.decode(encoding, errors="strict")
                delimiter = _detect_csv_delimiter(decoded_text[:8192])
                buffer = io.StringIO(decoded_text)

                df = pd.read_csv(
                    buffer,
                    sep=delimiter,
                    low_memory=False,
                )

                if len(df.columns) == 0 or df.empty:
                    raise ValueError("File CSV tidak memiliki baris data atau header kolom.")

                return _sanitize_column_names(df)

            except UnicodeDecodeError as exc:
                last_error = exc
                continue

            except pd.errors.EmptyDataError as exc:
                raise ValueError("File CSV tidak memiliki data atau header kolom.") from exc

            except ValueError:
                raise

            except Exception as exc:
                last_error = exc

                try:
                    decoded_text = file_bytes.decode(encoding, errors="strict")
                    buffer = io.StringIO(decoded_text)
                    df = pd.read_csv(buffer, low_memory=False)

                    if len(df.columns) == 0 or df.empty:
                        raise ValueError("File CSV tidak memiliki baris data atau header kolom.")

                    return _sanitize_column_names(df)

                except ValueError:
                    raise

                except Exception as fallback_exc:
                    last_error = fallback_exc
                    continue

        raise ValueError(f"Gagal membaca file CSV: {last_error}")

    engine = "openpyxl" if ext == "xlsx" else "xlrd"

    try:
        buffer = io.BytesIO(file_bytes)
        target_sheet = sheet_name if sheet_name is not None else 0

        df = pd.read_excel(
            buffer,
            sheet_name=target_sheet,
            engine=engine,
        )

        if df.empty or len(df.columns) == 0:
            raise ValueError("Sheet Excel yang dipilih tidak memiliki baris data atau kolom.")

        return _sanitize_column_names(df)

    except ValueError:
        raise

    except Exception as exc:
        raise ValueError(f"Gagal membaca file Excel (.{ext}): {exc}") from exc


def _sanitize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Memastikan seluruh nama kolom bertipe string tanpa mengubah isi data."""
    cleaned = df.copy()
    cleaned.columns = [str(col) for col in cleaned.columns]
    return cleaned


def auto_detect_columns(df: pd.DataFrame) -> dict[str, Any]:
    """
    Mengidentifikasi kandidat kolom teks ulasan, rating, dan tanggal secara otomatis
    berdasarkan nama kolom dan karakteristik data tanpa mengubah dataset asli.
    """
    cols = list(df.columns)
    lower_map = {c.lower().strip(): c for c in cols}

    text_keywords = (
        "content",
        "review",
        "ulasan",
        "text",
        "teks",
        "komentar",
        "comment",
        "review_text",
        "ulasan_teks",
        "isi_ulasan",
        "body",
        "feedback",
        "opini",
        "pesan",
        "kalimat",
        "deskripsi",
        "isi",
    )

    rating_keywords = (
        "score",
        "rating",
        "bintang",
        "star",
        "stars",
        "nilai",
        "skor",
        "rate",
    )

    date_keywords = (
        "at",
        "date",
        "tanggal",
        "tgl",
        "created_at",
        "review_date",
        "waktu",
        "timestamp",
        "time",
    )

    text_col: str | None = None

    for kw in text_keywords:
        for low_name, orig_name in lower_map.items():
            if low_name == kw or kw in low_name:
                if (
                    pd.api.types.is_string_dtype(df[orig_name])
                    or df[orig_name].dtype == object
                ):
                    text_col = orig_name
                    break

        if text_col:
            break

    # Fallback: jika belum ditemukan lewat nama, cari kolom string
    # dengan rata-rata panjang teks terpanjang.
    if text_col is None and not df.empty:
        best_avg_len = 0.0

        for col in cols:
            series = df[col]

            if (
                pd.api.types.is_string_dtype(series)
                or series.dtype == object
            ):
                sample = series.dropna().astype(str).head(100)

                if not sample.empty:
                    # Hindari kolom yang dominan tanggal.
                    parsed_dates = pd.to_datetime(
                        sample,
                        errors="coerce",
                        format="mixed",
                    )

                    if parsed_dates.notna().mean() >= 0.8:
                        continue

                    avg_len = float(sample.str.len().mean())

                    if avg_len >= 3.0 and avg_len > best_avg_len:
                        best_avg_len = avg_len
                        text_col = col

    rating_col: str | None = None

    for kw in rating_keywords:
        for low_name, orig_name in lower_map.items():
            if orig_name == text_col:
                continue

            if low_name == kw or kw in low_name:
                rating_col = orig_name
                break

        if rating_col:
            break

    date_col: str | None = None

    for kw in date_keywords:
        for low_name, orig_name in lower_map.items():
            if orig_name in {text_col, rating_col}:
                continue

            if low_name == kw or kw in low_name:
                if pd.api.types.is_datetime64_any_dtype(df[orig_name]):
                    date_col = orig_name
                    break

                if pd.api.types.is_numeric_dtype(df[orig_name]):
                    continue

                sample = df[orig_name].dropna().astype(str).head(50)

                if not sample.empty:
                    parsed = pd.to_datetime(
                        sample,
                        errors="coerce",
                        format="mixed",
                    )

                    if parsed.notna().mean() >= 0.6:
                        date_col = orig_name
                        break

        if date_col:
            break

    # Fallback cek tipe datetime langsung.
    if date_col is None:
        for col in cols:
            if col in {text_col, rating_col}:
                continue

            if pd.api.types.is_datetime64_any_dtype(df[col]):
                date_col = col
                break

    return {
        "text_col": text_col,
        "date_col": date_col,
        "rating_col": rating_col,
        "extra_cols": [],
    }


def save_uploaded_dataset_to_session(
    file_bytes: bytes,
    filename: str,
    sheet_name: str | None = None,
    available_sheets: list[str] | None = None,
) -> pd.DataFrame:
    """Memuat dataset ke session state dan melakukan identifikasi kolom awal."""
    df = load_dataset_from_bytes(file_bytes, filename, sheet_name=sheet_name)
    ext = Path(filename).suffix.lower().lstrip(".")

    detected = auto_detect_columns(df)
    next_version = int(st.session_state.get("dataset_version", 0)) + 1
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    st.session_state["raw_df"] = df
    st.session_state["dataset_version"] = next_version

    st.session_state["dataset_meta"] = {
        "filename": filename,
        "file_hash": file_hash,
        "dataset_version": next_version,
        "file_size_bytes": len(file_bytes),
        "file_size_label": format_file_size(len(file_bytes)),
        "file_type": ext.upper(),
        "sheet_name": sheet_name,
        "available_sheets": available_sheets or [],
        "loaded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
    }

    st.session_state["column_mapping"] = detected
    st.session_state["mapping_confirmed"] = bool(detected.get("text_col"))

    return df


def format_dtype_label(series: pd.Series) -> str:
    """Mengubah tipe data Pandas menjadi label tipe data yang rapi dalam Bahasa Indonesia."""
    if pd.api.types.is_bool_dtype(series):
        return "Boolean"

    if pd.api.types.is_integer_dtype(series):
        return "Numerik (Bilangan Bulat)"

    if pd.api.types.is_float_dtype(series):
        return "Numerik (Desimal)"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "Tanggal / Waktu"

    return f"Teks / Objek ({series.dtype})"


def count_completely_empty_rows(df: pd.DataFrame) -> int:
    """Menghitung jumlah baris yang seluruh kolomnya kosong atau berisi spasi."""
    if df.empty:
        return 0

    is_empty_cell = df.isna() | df.apply(
        lambda col: col.astype(str).str.strip().eq("")
        if col.dtype == object or pd.api.types.is_string_dtype(col)
        else pd.Series(False, index=df.index)
    )

    return int(is_empty_cell.all(axis=1).sum())


def count_empty_text_rows(df: pd.DataFrame, text_col: str | None) -> int | None:
    """Menghitung baris dengan teks ulasan kosong pada kolom yang dipilih."""
    if not text_col or text_col not in df.columns:
        return None

    series = df[text_col]
    empty_mask = series.isna() | series.astype(str).str.strip().eq("")

    return int(empty_mask.sum())


def compute_dataset_quality(
    df: pd.DataFrame,
    text_col: str | None = None,
) -> dict[str, Any]:
    """Menghitung ringkasan struktur dan detail kolom dataset secara aktual."""
    n_rows, n_cols = df.shape
    total_cells = n_rows * n_cols

    missing_per_col = df.isna().sum()
    total_missing_cells = int(missing_per_col.sum())

    total_missing_pct = (
        total_missing_cells / total_cells * 100.0
        if total_cells > 0
        else 0.0
    )

    duplicate_rows_count = int(df.duplicated().sum()) if n_rows > 0 else 0
    duplicate_rows_pct = (
        duplicate_rows_count / n_rows * 100.0
        if n_rows > 0
        else 0.0
    )

    completely_empty_rows = count_completely_empty_rows(df)
    empty_text_rows = count_empty_text_rows(df, text_col)

    col_records: list[dict[str, Any]] = []

    for col in df.columns:
        series = df[col]
        non_null_count = int(series.notna().sum())
        miss_count = int(series.isna().sum())

        col_records.append(
            {
                "Nama Kolom": col,
                "Tipe Data": format_dtype_label(series),
                "Jumlah Data Terisi": non_null_count,
                "Jumlah Data Kosong": miss_count,
            }
        )

    schema_df = pd.DataFrame(col_records)

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "column_names": list(df.columns),
        "total_cells": total_cells,
        "total_missing_cells": total_missing_cells,
        "total_missing_pct": total_missing_pct,
        "duplicate_rows_count": duplicate_rows_count,
        "duplicate_rows_pct": duplicate_rows_pct,
        "completely_empty_rows": completely_empty_rows,
        "empty_text_rows": empty_text_rows,
        "schema_df": schema_df,
    }


def validate_column_mapping(
    df: pd.DataFrame,
    text_col: str | None,
) -> tuple[bool, str]:
    """Memvalidasi bahwa dataset memiliki data dan kolom teks ulasan yang valid."""
    if df.empty or len(df.columns) == 0:
        return False, "Dataset aktif kosong atau tidak memiliki kolom yang dapat dianalisis."

    if not text_col:
        return False, "Kolom teks ulasan belum dipilih atau belum teridentifikasi."

    if text_col not in df.columns:
        return False, f"Kolom '{text_col}' tidak ditemukan dalam dataset aktif."

    series = df[text_col]
    non_empty_mask = series.notna() & series.astype(str).str.strip().ne("")

    if int(non_empty_mask.sum()) == 0:
        return False, (
            f"Kolom '{text_col}' tidak memiliki teks ulasan yang terisi "
            "(seluruh baris kosong)."
        )

    return True, "Pemetaan kolom valid."


def inject_soco_styles() -> None:
    """Memuat CSS khusus bernuansa pink SOCO by Sociolla dari assets/style.css."""
    css_path = Path(__file__).resolve().parent.parent / "assets" / "style.css"

    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.markdown(
            f"<style>{css_text}</style>",
            unsafe_allow_html=True,
        )


def render_sidebar_branding() -> None:
    """Menampilkan identitas brand SOCO by Sociolla di bagian atas sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-soco-brand">
                <div class="brand-logo-wrapper">
                    <span class="brand-flower">✿</span>
                </div>
                <div class="brand-name">SOCO</div>
                <div class="brand-sub">by Sociolla</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_metric_card(label: str, value: str) -> None:
    """Menampilkan metric card sederhana berlatar putih dengan border tipis dan aksen pink."""
    st.markdown(
        f"""
        <div class="soco-metric-card">
            <div class="soco-metric-label">{label}</div>
            <div class="soco-metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
