"""Pipeline preprocessing teks, deteksi aspek LDA (K=4), dan klasifikasi sentimen SVM + TF-IDF."""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from gensim.corpora import Dictionary
from gensim.models import LdaModel

try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory  # type: ignore
except ImportError:  # pragma: no cover - fallback rule-based stemmer tersedia
    StemmerFactory = None

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
LDA_MODEL_PATH = MODELS_DIR / "lda_model.model"
DICTIONARY_PATH = MODELS_DIR / "dictionary.dict"
ASPECT_MAPPING_PATH = MODELS_DIR / "mapping_aspek.json"

PINK_PRIMARY = "#EC4899"
PINK_DARK = "#BE185D"
PINK_LIGHT = "#FCE7F3"
TEXT_MAIN = "#1F2937"
GRID_GRAY = "#E5E7EB"

# Kamus normalisasi kata tidak baku / slang ulasan Indonesia ke bentuk baku
SLANG_NORMALIZATION_MAP: dict[str, str] = {
    "gak": "enggak",
    "ga": "enggak",
    "nggak": "enggak",
    "ngga": "enggak",
    "gk": "enggak",
    "kagak": "enggak",
    "g": "enggak",
    "tdk": "tidak",
    "tak": "tidak",
    "udah": "sudah",
    "udh": "sudah",
    "sdh": "sudah",
    "blm": "belum",
    "blom": "belum",
    "bgt": "banget",
    "bngt": "banget",
    "bgtt": "banget",
    "tp": "tapi",
    "tpi": "tapi",
    "bs": "bisa",
    "bsa": "bisa",
    "pake": "pakai",
    "pke": "pakai",
    "cepet": "cepat",
    "cpt": "cepat",
    "lemot": "lambat",
    "lelet": "lambat",
    "bgs": "bagus",
    "sm": "sama",
    "klo": "kalo",
    "kl": "kalo",
    "klw": "kalo",
    "krn": "karena",
    "karna": "karena",
    "jd": "jadi",
    "jdi": "jadi",
    "utk": "untuk",
    "dgn": "dengan",
    "yg": "yang",
    "sy": "saya",
    "gw": "gue",
    "gua": "gue",
    "ak": "aku",
    "skrg": "sekarang",
    "lg": "lagi",
    "lgi": "lagi",
    "org": "orang",
    "brg": "barang",
    "dpt": "dapat",
    "bnyk": "banyak",
    "byk": "banyak",
    "sdkt": "sedikit",
    "eror": "error",
    "err": "error",
    "ok": "oke",
    "okeh": "oke",
    "okay": "oke",
    "co": "checkout",
    "makasih": "terima kasih",
    "mks": "terima kasih",
    "thx": "terima kasih",
    "thanks": "terima kasih",
    "tq": "terima kasih",
    "dtg": "datang",
    "kmrn": "kemarin",
    "bbrp": "beberapa",
    "pdhl": "padahal",
    "emg": "memang",
    "emang": "memang",
    "bgmn": "bagaimana",
    "gmn": "bagaimana",
    "gimana": "bagaimana",
    "knp": "kenapa",
    "trs": "terus",
    "trus": "terus",
    "smp": "sampai",
    "smpe": "sampai",
    "nyampe": "sampai",
    "krm": "kirim",
    "byr": "bayar",
    "blnj": "belanja",
    "hrg": "harga",
    "sgt": "sangat",
    "mhn": "mohon",
    "tlg": "tolong",
    "tlng": "tolong",
    "cb": "coba",
    "gt": "gitu",
    "gtu": "gitu",
    "ori": "original",
    "apk": "aplikasi",
    "app": "aplikasi",
}

# Stopword fungsional Bahasa Indonesia (mempertahankan kata negasi & penguat sentimen)
INDONESIAN_STOPWORDS: frozenset[str] = frozenset(
    {
        "yang",
        "dan",
        "di",
        "ke",
        "ini",
        "dengan",
        "atau",
        "adalah",
        "pada",
        "dalam",
        "oleh",
        "sebagai",
        "bahwa",
        "yaitu",
        "yakni",
        "agar",
        "supaya",
        "sehingga",
        "namun",
        "tetapi",
        "sedangkan",
        "melainkan",
        "serta",
        "ialah",
        "merupakan",
        "tersebut",
        "hal",
        "para",
        "setiap",
        "tiap",
        "suatu",
        "sebuah",
        "seorang",
        "bila",
        "apabila",
        "ketika",
        "saat",
        "sementara",
        "selama",
        "sebelum",
        "sesudah",
        "setelah",
        "sejak",
        "hingga",
        "demi",
        "tanpa",
        "antara",
        "tentang",
        "mengenai",
        "terhadap",
        "menurut",
        "dll",
        "dsb",
        "dst",
    }
)


@st.cache_resource(show_spinner=False)
def _get_sastrawi_stemmer() -> Any | None:
    """Menginisialisasi stemmer Sastrawi apabila pustaka tersedia."""
    if StemmerFactory is None:
        return None
    return StemmerFactory().create_stemmer()


def _strip_indonesian_affixes(word: str, known_vocab: frozenset[str] | None = None) -> str:
    """
    Stemmer fallback Bahasa Indonesia berbasis aturan morfologi (infleksi & derivasi)
    yang memvalidasi kandidat akar kata terhadap kosakata dictionary bila tersedia.
    """
    if len(word) <= 3:
        return word

    if known_vocab and word in known_vocab:
        return word

    def _is_known(candidate: str) -> bool:
        return bool(known_vocab and candidate in known_vocab)

    def _strip_suffixes(token: str) -> list[str]:
        candidates = [token]
        base = token
        for particle in ("lah", "kah", "tah", "pun"):
            if base.endswith(particle) and len(base) - len(particle) >= 3:
                base = base[: -len(particle)]
                candidates.append(base)
                break
        for poss in ("ku", "mu", "nya"):
            if base.endswith(poss) and len(base) - len(poss) >= 3:
                base = base[: -len(poss)]
                candidates.append(base)
                break
        for deriv in ("kan", "an", "i"):
            if base.endswith(deriv) and len(base) - len(deriv) >= 3:
                stripped = base[: -len(deriv)]
                candidates.append(stripped)
                # Cek kemungkinan variasi ganda huruf akhir atau dasar tanpa partikel
                break
        return candidates

    def _prefix_variants(token: str) -> list[str]:
        variants: list[str] = [token]
        if len(token) <= 4:
            return variants

        # Pola nasal me- / pe-
        if token.startswith(("meng", "peng")) and len(token) > 6:
            rest = token[4:]
            variants.extend([rest, "k" + rest])
            if rest.startswith(("e", "a", "i", "u", "o")):
                variants.append("g" + rest)
        elif token.startswith(("meny", "peny")) and len(token) > 6:
            rest = token[4:]
            variants.extend(["s" + rest, rest])
        elif token.startswith(("mem", "pem")) and len(token) > 5:
            rest = token[3:]
            variants.extend([rest, "p" + rest, "f" + rest, "b" + rest])
        elif token.startswith(("men", "pen")) and len(token) > 5:
            rest = token[3:]
            variants.extend([rest, "t" + rest, "d" + rest, "c" + rest, "j" + rest])
        elif token.startswith(("me", "pe")) and len(token) > 4:
            rest = token[2:]
            variants.append(rest)
        elif token.startswith(("ber", "ter", "per")) and len(token) > 5:
            rest = token[3:]
            variants.append(rest)
        elif token.startswith(("be", "te")) and len(token) > 4:
            rest = token[2:]
            variants.append(rest)
        elif token.startswith(("di", "ke", "se")) and len(token) > 4:
            rest = token[2:]
            variants.append(rest)
        return variants

    # 1. Coba lepas sufiks lalu cek apakah sudah cocok kosakata
    suffix_cands = _strip_suffixes(word)
    for cand in suffix_cands:
        if _is_known(cand):
            return cand

    # 2. Coba kombinasi lepas prefiks & sufiks
    all_cands: list[str] = []
    for s_cand in suffix_cands:
        for p_cand in _prefix_variants(s_cand):
            if p_cand not in all_cands:
                all_cands.append(p_cand)
            # Coba satu putaran sufiks tambahan setelah prefiks terlepas
            for extra in _strip_suffixes(p_cand):
                if extra not in all_cands:
                    all_cands.append(extra)
                # Tangani kombinasi ber- / per- setelah me- / di- (misal: diperbaiki -> baik, memberitahu)
                for p2 in _prefix_variants(extra):
                    if p2 not in all_cands:
                        all_cands.append(p2)

    if known_vocab:
        for cand in all_cands:
            if len(cand) >= 3 and _is_known(cand):
                return cand

    # Jika tidak ada dalam dictionary, kembalikan bentuk ter-stem yang paling masuk akal (>= 3 huruf)
    for cand in reversed(all_cands):
        if len(cand) >= 3:
            return cand
    return word


def stem_tokens(tokens: list[str], known_vocab: frozenset[str] | None = None) -> list[str]:
    """Melakukan stemming pada daftar token Bahasa Indonesia."""
    sastrawi = _get_sastrawi_stemmer()
    stemmed: list[str] = []
    for token in tokens:
        if not token:
            continue
        if "-" in token:
            if known_vocab and token in known_vocab:
                stemmed.append(token)
                continue
        if sastrawi is not None:
            res = sastrawi.stem(token)
            stemmed.append(res if res else token)
        else:
            stemmed.append(_strip_indonesian_affixes(token, known_vocab=known_vocab))
    return stemmed


def preprocess_review(
    raw_text: str,
    known_vocab: frozenset[str] | None = None,
) -> dict[str, Any]:
    """
    Menjalankan tahapan preprocessing teks ulasan:
    1. Case folding
    2. Cleaning (URL, mention, hashtag, angka, tanda baca, pengulangan huruf berlebih)
    3. Tokenization
    4. Normalisasi slang/kata tidak baku
    5. Stopword removal
    6. Stemming
    """
    text = str(raw_text or "")

    # 1. Case folding
    case_folded = text.lower()

    # 2. Cleaning
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", case_folded)
    cleaned = re.sub(r"[@#]\w+", " ", cleaned)
    # Pertahankan huruf a-z dan tanda hubung internal kata ulang (mis. gara-gara)
    cleaned = re.sub(r"[^a-z\s-]", " ", cleaned)
    cleaned = re.sub(r"(?<!\w)-+|-(?!\w)", " ", cleaned)
    cleaned = re.sub(r"(.)\1{2,}", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # 3. Tokenization
    raw_tokens = [tok for tok in cleaned.split(" ") if tok]

    # 4. Normalisasi kata tidak baku
    normalized_tokens: list[str] = []
    for tok in raw_tokens:
        mapped = SLANG_NORMALIZATION_MAP.get(tok, tok)
        normalized_tokens.extend(mapped.split())

    # 5. Stopword removal
    filtered_tokens = [
        tok for tok in normalized_tokens
        if tok not in INDONESIAN_STOPWORDS and len(tok) > 1
    ]

    # 6. Stemming
    stemmed_tokens = stem_tokens(filtered_tokens, known_vocab=known_vocab)

    return {
        "raw_text": text,
        "cleaned_text": cleaned,
        "raw_tokens": raw_tokens,
        "normalized_tokens": normalized_tokens,
        "filtered_tokens": filtered_tokens,
        "stemmed_tokens": stemmed_tokens,
        "preprocessed_text": " ".join(stemmed_tokens),
    }


@st.cache_resource(show_spinner=False)
def load_lda_resources() -> dict[str, Any]:
    """Memuat model LDA (K=4), dictionary Gensim, dan mapping aspek JSON."""
    status: dict[str, Any] = {
        "lda_available": False,
        "dictionary_available": False,
        "mapping_available": False,
        "lda_model": None,
        "dictionary": None,
        "aspect_mapping": {},
        "known_vocab": frozenset(),
        "errors": [],
    }

    if DICTIONARY_PATH.exists():
        try:
            dictionary = Dictionary.load(str(DICTIONARY_PATH))
            status["dictionary"] = dictionary
            status["dictionary_available"] = True
            status["known_vocab"] = frozenset(dictionary.token2id.keys())
        except Exception as exc:
            status["errors"].append(f"Gagal memuat dictionary LDA: {exc}")
    else:
        status["errors"].append("File `models/dictionary.dict` tidak ditemukan.")

    if LDA_MODEL_PATH.exists():
        try:
            lda_model = LdaModel.load(str(LDA_MODEL_PATH))
            status["lda_model"] = lda_model
            status["lda_available"] = True
        except Exception as exc:
            status["errors"].append(f"Gagal memuat model LDA: {exc}")
    else:
        status["errors"].append("File `models/lda_model.model` tidak ditemukan.")

    if ASPECT_MAPPING_PATH.exists():
        try:
            with ASPECT_MAPPING_PATH.open("r", encoding="utf-8") as fh:
                raw_map = json.load(fh)
            status["aspect_mapping"] = {str(k): str(v) for k, v in raw_map.items()}
            status["mapping_available"] = True
        except Exception as exc:
            status["errors"].append(f"Gagal memuat mapping aspek: {exc}")
    else:
        status["errors"].append("File `models/mapping_aspek.json` tidak ditemukan.")

    status["ready"] = (
        status["lda_available"]
        and status["dictionary_available"]
        and status["mapping_available"]
    )
    return status


def _load_serialized_artifact(path: Path) -> Any:
    """Memuat objek model/vectorizer menggunakan joblib dengan fallback pickle."""
    try:
        return joblib.load(path)
    except Exception:
        with path.open("rb") as fh:
            return pickle.load(fh)


def discover_sentiment_files(models_dir: Path = MODELS_DIR) -> dict[str, Path | None]:
    """Mencari file model SVM dan TF-IDF vectorizer yang tersedia di folder models."""
    if not models_dir.exists():
        return {"svm_path": None, "vectorizer_path": None, "pipeline_path": None}

    candidates = sorted(
        [
            p
            for p in models_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".joblib", ".pkl"}
        ],
        key=lambda p: p.name.lower(),
    )

    svm_path: Path | None = None
    vectorizer_path: Path | None = None
    pipeline_path: Path | None = None

    svm_priority = [
        "svm_model.joblib",
        "svm_model.pkl",
        "model_svm.joblib",
        "model_svm.pkl",
        "best_svm.joblib",
        "best_svm.pkl",
        "svm.joblib",
        "svm.pkl",
    ]
    vec_priority = [
        "tfidf_vectorizer.joblib",
        "tfidf_vectorizer.pkl",
        "vectorizer.joblib",
        "vectorizer.pkl",
        "tfidf.joblib",
        "tfidf.pkl",
    ]
    pipe_priority = [
        "sentiment_pipeline.joblib",
        "sentiment_pipeline.pkl",
        "svm_pipeline.joblib",
        "svm_pipeline.pkl",
    ]

    by_lower = {p.name.lower(): p for p in candidates}
    for name in pipe_priority:
        if name in by_lower:
            pipeline_path = by_lower[name]
            break

    for name in svm_priority:
        if name in by_lower:
            svm_path = by_lower[name]
            break

    for name in vec_priority:
        if name in by_lower:
            vectorizer_path = by_lower[name]
            break

    for p in candidates:
        low = p.name.lower()
        if pipeline_path is None and "pipeline" in low:
            pipeline_path = p
        elif svm_path is None and "svm" in low:
            svm_path = p
        elif vectorizer_path is None and ("tfidf" in low or "vectorizer" in low):
            vectorizer_path = p

    return {
        "svm_path": svm_path,
        "vectorizer_path": vectorizer_path,
        "pipeline_path": pipeline_path,
    }


@st.cache_resource(show_spinner=False)
def load_sentiment_resources() -> dict[str, Any]:
    """Memuat model SVM terpilih dan TF-IDF vectorizer apabila file tersedia di models/."""
    discovered = discover_sentiment_files(MODELS_DIR)
    svm_path = discovered["svm_path"]
    vectorizer_path = discovered["vectorizer_path"]
    pipeline_path = discovered["pipeline_path"]

    result: dict[str, Any] = {
        "ready": False,
        "svm_available": False,
        "vectorizer_available": False,
        "pipeline_available": False,
        "svm_model": None,
        "vectorizer": None,
        "pipeline": None,
        "svm_filename": svm_path.name if svm_path else None,
        "vectorizer_filename": vectorizer_path.name if vectorizer_path else None,
        "pipeline_filename": pipeline_path.name if pipeline_path else None,
        "errors": [],
    }

    if pipeline_path is not None:
        try:
            pipe = _load_serialized_artifact(pipeline_path)
            if hasattr(pipe, "predict"):
                result["pipeline"] = pipe
                result["pipeline_available"] = True
                result["svm_available"] = True
                result["vectorizer_available"] = True
                result["ready"] = True
                return result
            result["errors"].append(
                f"File `{pipeline_path.name}` tidak memiliki metode `.predict()`."
            )
        except Exception as exc:
            result["errors"].append(f"Gagal memuat pipeline `{pipeline_path.name}`: {exc}")

    if svm_path is not None:
        try:
            svm_obj = _load_serialized_artifact(svm_path)
            if hasattr(svm_obj, "predict"):
                result["svm_model"] = svm_obj
                result["svm_available"] = True
            else:
                result["errors"].append(
                    f"File `{svm_path.name}` tidak memiliki metode `.predict()`."
                )
        except Exception as exc:
            result["errors"].append(f"Gagal memuat model SVM `{svm_path.name}`: {exc}")

    if vectorizer_path is not None:
        try:
            vec_obj = _load_serialized_artifact(vectorizer_path)
            if hasattr(vec_obj, "transform"):
                result["vectorizer"] = vec_obj
                result["vectorizer_available"] = True
            else:
                result["errors"].append(
                    f"File `{vectorizer_path.name}` tidak memiliki metode `.transform()`."
                )
        except Exception as exc:
            result["errors"].append(
                f"Gagal memuat TF-IDF vectorizer `{vectorizer_path.name}`: {exc}"
            )

    result["ready"] = bool(result["svm_available"] and result["vectorizer_available"])
    return result


def predict_lda_aspect(
    tokens: list[str],
    lda_resources: dict[str, Any],
) -> dict[str, Any]:
    """Menentukan topik/aspek dominan ulasan menggunakan model LDA K=4 dan mapping_aspek.json."""
    if not lda_resources.get("ready"):
        return {
            "success": False,
            "has_bow_match": False,
            "reason": "Model LDA, dictionary, atau mapping aspek belum lengkap.",
            "topics_df": pd.DataFrame(),
            "matched_tokens": [],
        }

    dictionary: Dictionary = lda_resources["dictionary"]
    lda_model: LdaModel = lda_resources["lda_model"]
    aspect_mapping: dict[str, str] = lda_resources["aspect_mapping"]

    bow = dictionary.doc2bow(tokens)
    matched_tokens = [dictionary[token_id] for token_id, _ in bow]

    if not bow:
        return {
            "success": False,
            "has_bow_match": False,
            "reason": (
                "Tidak ada kata dari ulasan yang cocok dengan kosakata dictionary LDA "
                "setelah preprocessing, sehingga topik/aspek dominan tidak dapat ditentukan."
            ),
            "topics_df": pd.DataFrame(),
            "matched_tokens": [],
        }

    topic_probs = lda_model.get_document_topics(bow, minimum_probability=0.0)
    prob_by_id = {int(tid): float(prob) for tid, prob in topic_probs}

    records: list[dict[str, Any]] = []
    for tid in range(lda_model.num_topics):
        topic_number = tid + 1
        aspect_name = aspect_mapping.get(str(topic_number), f"Topik {topic_number}")
        prob = prob_by_id.get(tid, 0.0)
        keywords = [word for word, _ in lda_model.show_topic(tid, topn=8)]
        records.append(
            {
                "topic_id": tid,
                "Topik": f"Topik {topic_number}",
                "Aspek": aspect_name,
                "Probabilitas": prob,
                "Persentase (%)": round(prob * 100.0, 2),
                "Kata Kunci Utama": ", ".join(keywords),
                "keywords": keywords,
            }
        )

    topics_df = pd.DataFrame(records).sort_values("Probabilitas", ascending=False).reset_index(drop=True)
    dominant_row = topics_df.iloc[0]

    return {
        "success": True,
        "has_bow_match": True,
        "dominant_topic_id": int(dominant_row["topic_id"]),
        "dominant_topic_label": str(dominant_row["Topik"]),
        "dominant_aspect": str(dominant_row["Aspek"]),
        "dominant_probability": float(dominant_row["Probabilitas"]),
        "dominant_keywords": list(dominant_row["keywords"]),
        "matched_tokens": matched_tokens,
        "prob_vector": [prob_by_id.get(tid, 0.0) for tid in range(lda_model.num_topics)],
        "topics_df": topics_df,
    }


def _format_sentiment_label(raw_pred: Any) -> str:
    """Mengubah output kelas model SVM menjadi label yang rapi tanpa mengubah maknanya."""
    text = str(raw_pred).strip()
    low = text.lower()
    if low in {"1", "pos", "positive", "positif"}:
        return "Positif"
    if low in {"0", "-1", "neg", "negative", "negatif"}:
        return "Negatif"
    if low in {"2", "neu", "neutral", "netral"}:
        return "Netral"
    return text


def predict_svm_sentiment(
    preprocessed_text: str,
    sentiment_resources: dict[str, Any],
    lda_prob_vector: list[float] | None = None,
) -> dict[str, Any]:
    """
    Melakukan klasifikasi sentimen menggunakan model SVM terpilih dan TF-IDF vectorizer.
    Apabila model SVM atau vectorizer belum tersedia, mengembalikan status tidak tersedia
    tanpa membuat prediksi palsu.
    """
    if not sentiment_resources.get("ready"):
        missing: list[str] = []
        if not sentiment_resources.get("svm_available"):
            missing.append("Model SVM")
        if not sentiment_resources.get("vectorizer_available"):
            missing.append("TF-IDF Vectorizer")
        return {
            "available": False,
            "success": False,
            "missing_components": missing,
            "message": (
                "Fitur prediksi sentimen belum dapat digunakan karena "
                + " dan ".join(missing)
                + " belum tersedia di folder `models/`."
            ),
        }

    if not preprocessed_text.strip():
        return {
            "available": True,
            "success": False,
            "message": "Teks hasil preprocessing kosong sehingga sentimen tidak dapat diklasifikasikan.",
        }

    try:
        if sentiment_resources.get("pipeline_available") and sentiment_resources.get("pipeline") is not None:
            model = sentiment_resources["pipeline"]
            features = [preprocessed_text]
            used_source = str(sentiment_resources.get("pipeline_filename"))
        else:
            vectorizer = sentiment_resources["vectorizer"]
            model = sentiment_resources["svm_model"]
            x_tfidf = vectorizer.transform([preprocessed_text])
            if getattr(x_tfidf, "nnz", 1) == 0:
                return {
                    "available": True,
                    "success": False,
                    "message": (
                        "Tidak ada kata pada ulasan yang cocok dengan kosakata TF-IDF vectorizer, "
                        "sehingga klasifikasi sentimen tidak dapat ditentukan."
                    ),
                }
            n_expected = getattr(model, "n_features_in_", None)
            if (
                n_expected is not None
                and lda_prob_vector is not None
                and x_tfidf.shape[1] + len(lda_prob_vector) == n_expected
            ):
                from scipy.sparse import csr_matrix, hstack

                x_lda = csr_matrix(np.array([lda_prob_vector], dtype=float))
                features = hstack([x_tfidf, x_lda])
            else:
                features = x_tfidf
            used_source = (
                f"{sentiment_resources.get('svm_filename')} + "
                f"{sentiment_resources.get('vectorizer_filename')}"
            )

        raw_pred = model.predict(features)[0]
        sentiment_label = _format_sentiment_label(raw_pred)

        confidence: float | None = None
        if hasattr(model, "predict_proba"):
            try:
                probs = model.predict_proba(features)[0]
                confidence = float(np.max(probs))
            except Exception:
                confidence = None

        decision_score: float | None = None
        if confidence is None and hasattr(model, "decision_function"):
            try:
                dec = model.decision_function(features)
                val = np.asarray(dec).ravel()
                if val.size > 0:
                    decision_score = float(np.max(np.abs(val)))
            except Exception:
                decision_score = None

        return {
            "available": True,
            "success": True,
            "raw_prediction": raw_pred,
            "sentiment": sentiment_label,
            "confidence": confidence,
            "decision_score": decision_score,
            "model_source": used_source,
        }
    except Exception as exc:
        return {
            "available": True,
            "success": False,
            "message": f"Gagal menjalankan prediksi model SVM: {exc}",
        }


def build_aspect_probability_chart(topics_df: pd.DataFrame) -> Any:
    """Membuat diagram batang horizontal probabilitas aspek LDA bernuansa pink SOCO."""
    plot_df = topics_df.sort_values("Persentase (%)", ascending=True).copy()
    plot_df["Label"] = plot_df["Topik"] + " — " + plot_df["Aspek"]

    fig = px.bar(
        plot_df,
        x="Persentase (%)",
        y="Label",
        orientation="h",
        text="Persentase (%)",
        color="Persentase (%)",
        color_continuous_scale=["#FBCFE8", "#F472B6", PINK_PRIMARY, PINK_DARK],
    )
    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Probabilitas: %{x:.2f}%<extra></extra>",
    )
    fig.update_layout(
        title="Distribusi Probabilitas Topik / Aspek (LDA K=4)",
        xaxis_title="Probabilitas (%)",
        yaxis_title="",
        xaxis=dict(range=[0, 112], gridcolor=GRID_GRAY),
        yaxis=dict(gridcolor=GRID_GRAY),
        coloraxis_showscale=False,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color=TEXT_MAIN),
        height=310,
        margin=dict(l=16, r=28, t=48, b=28),
    )
    return fig
