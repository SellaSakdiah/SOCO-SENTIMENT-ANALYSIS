"""Preprocessing ulasan SOCO, mengikuti Data Preparation di Google Colab.

Letakkan file ini di modules/preprocessing.py dan kamus normalisasi asli
di data/colloquial-indonesian-lexicon.csv.
"""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
    StopWordRemoverFactory,
)


BASE_DIR = Path(__file__).resolve().parent.parent
LEXICON_PATH = BASE_DIR / "data" / "colloquial-indonesian-lexicon.csv"

# Kata penting yang dipertahankan, sama seperti Google Colab.
IMPORTANT_WORDS = {
    "bisa", "sudah", "tapi", "lagi", "tidak",
    "sampai", "belum", "masih", "dapat", "harus",
    "agak", "apalagi", "pasti", "hanya", "ingin",
    "kembali", "tanpa", "seharusnya", "telah",
    "namun", "akan", "tetapi", "boleh", "walau",
    "amat", "tentu", "setidaknya", "sementara",
}


# ============================================================
# LOAD RESOURCE
# ============================================================

@st.cache_data(show_spinner=False)
def load_normalization_dict() -> dict[str, str]:
    """Memuat kamus slang/formal yang sama dengan Colab."""
    if not LEXICON_PATH.is_file():
        raise FileNotFoundError(
            f"Kamus normalisasi tidak ditemukan: {LEXICON_PATH}. "
            "Gunakan file CSV yang sama dengan Google Colab."
        )

    lexicon = pd.read_csv(LEXICON_PATH)

    if not {"slang", "formal"}.issubset(lexicon.columns):
        raise ValueError(
            "CSV kamus normalisasi harus memiliki kolom 'slang' dan 'formal'."
        )

    return dict(zip(lexicon["slang"], lexicon["formal"]))


@st.cache_resource(show_spinner=False)
def get_custom_stopwords() -> set[str]:
    factory = StopWordRemoverFactory()
    stopwords = set(factory.get_stop_words())
    return stopwords - IMPORTANT_WORDS


@st.cache_resource(show_spinner=False)
def get_stemmer():
    factory = StemmerFactory()
    return factory.create_stemmer()

# ============================================================
# 1. CLEANING
# ============================================================

def cleaning_text(text: str) -> str:
    """Membersihkan teks sesuai regex dan urutan pada Colab."""
    text = html.unescape(text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ============================================================
# 2. CASE FOLDING
# ============================================================

def case_folding(text: str) -> str:
    """Mengubah huruf kapital menjadi huruf kecil."""
    return text.lower()


# ============================================================
# 3. NORMALISASI
# ============================================================

def normalisasi_teks(text: str) -> str:
    """Normalisasi kata slang, lalu pengulangan huruf berlebihan."""
    normalization_dict = load_normalization_dict()
    kata_list = str(text).split()

    kata_normal = [
        normalization_dict.get(kata, kata)
        for kata in kata_list
    ]

    text = " ".join(kata_normal)
    text = re.sub(r"([a-z])\1{2,}", r"\1", text)
    return text

# ============================================================
# 4. TOKENIZATION
# ============================================================

def tokenisasi(text: str) -> list[str]:
    """Memecah teks hasil normalisasi menjadi token."""
    return str(text).split()


# ============================================================
# 5. STOPWORD REMOVAL
# ============================================================

def stopword_removal(tokens: list[str]) -> list[str]:
    """Menghapus stopword Sastrawi kecuali kata penting."""
    custom_stopwords = get_custom_stopwords()

    return [
        kata for kata in tokens
        if kata not in custom_stopwords
    ]


# ============================================================
# 6. STEMMING
# ============================================================

def stemming_text(tokens: list[str]) -> list[str]:
    """Mengubah token menjadi kata dasar menggunakan Sastrawi."""
    stemmer = get_stemmer()
    return [stemmer.stem(kata) for kata in tokens]

# ============================================================
# PREPROCESSING SATU ULASAN (UNTUK MODELLING)
# ============================================================

def preprocess_review(
    raw_text: str,
    known_vocab: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Menjalankan preprocessing satu ulasan dan menyimpan tiap hasil.

    known_vocab dipertahankan agar pemanggilan lama tetap kompatibel.
    Tidak digunakan karena stemming Colab hanya menggunakan Sastrawi.
    """
    text = "" if pd.isna(raw_text) else str(raw_text).strip()

    cleaned = cleaning_text(text)
    case_folded = case_folding(cleaned)
    normalized = normalisasi_teks(case_folded)
    tokens = tokenisasi(normalized)
    filtered = stopword_removal(tokens)
    stemmed = stemming_text(filtered)

    return {
        "raw_text": text,
        "cleaned_text": cleaned,
        "case_folding": case_folded,
        "normalisasi": normalized,
        "tokenization": tokens,
        # Key lama dipertahankan untuk kompatibilitas halaman modelling.
        "raw_tokens": case_folded.split(),
        "normalized_tokens": tokens,
        "filtered_tokens": filtered,
        "stemmed_tokens": stemmed,
        "preprocessed_text": " ".join(stemmed),
    }


# ============================================================
# PREPROCESSING SELURUH DATASET (UNTUK DASHBOARD / EDA)
# ============================================================

def preprocess_dataset(
    df: pd.DataFrame,
    text_column: str = "content",
) -> pd.DataFrame:
    """Mengolah seluruh dataset sesuai Data Preparation di Colab.

    Semua kolom asli dipertahankan. Setiap tahapan ditambahkan sebagai
    kolom baru. Data kosong dan duplikat dibuang pada tahap yang sama
    dengan Colab. DataFrame asli tidak dimodifikasi.
    """
    if text_column not in df.columns:
        raise ValueError(f"Kolom teks '{text_column}' tidak ditemukan.")

    df = df.copy()

    # Menghapus missing value pada ulasan.
    df = df.dropna(subset=[text_column]).copy()

    # Merapikan spasi dan menghapus teks kosong.
    df[text_column] = df[text_column].astype(str).str.strip()
    df = df[df[text_column] != ""].copy()

    # Menghapus duplikasi berdasarkan ulasan asli yang sudah di-strip.
    df = df.drop_duplicates(subset=[text_column], keep="first").copy()

    # 1. Cleaning dan membuang hasil cleaning kosong.
    df["cleaning_text"] = df[text_column].apply(cleaning_text)
    df = df[df["cleaning_text"].str.strip() != ""].copy()

    # 2. Case Folding.
    df["case_folding"] = df["cleaning_text"].apply(case_folding)

    # 3. Normalisasi.
    df["normalisasi"] = df["case_folding"].apply(normalisasi_teks)

    # 4. Tokenization.
    df["tokenization"] = df["normalisasi"].apply(tokenisasi)

    # 5. Stopword Removal.
    df["filtering"] = df["tokenization"].apply(stopword_removal)

    # 6. Stemming.
    df["stemming"] = df["filtering"].apply(stemming_text)

    # Dataset final untuk modelling: buang ulasan tanpa token stemming.
    df = df[df["stemming"].apply(len) > 0].copy()

    return df