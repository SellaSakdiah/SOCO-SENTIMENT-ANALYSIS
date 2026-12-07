"""Halaman Modelling: Analisis Satu Ulasan (Preprocessing, LDA K=4, dan Klasifikasi Sentimen SVM)."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from modules.data_loader import init_session_state
from modules.modelling import (
    build_aspect_probability_chart,
    load_lda_resources,
    load_sentiment_resources,
    predict_lda_aspect,
    predict_svm_sentiment,
    preprocess_review,
)

init_session_state()

st.markdown('<h1 class="page-title-center">MODELLING</h1>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-desc" style="text-align:center; max-width:760px; margin:-0.6rem auto 1.25rem auto;">'
    "Analisis satu ulasan pengguna aplikasi SOCO secara manual menggunakan pipeline "
    "<strong>Text Preprocessing</strong>, deteksi topik/aspek dominan <strong>LDA (K=4)</strong>, "
    "dan klasifikasi sentimen <strong>SVM + TF-IDF</strong>."
    "</div>",
    unsafe_allow_html=True,
)

lda_res = load_lda_resources()
sent_res = load_sentiment_resources()

# ---------------------------------------------------------------------------
# Status Kesiapan Komponen Model
# ---------------------------------------------------------------------------
lda_pill_cls = "ready" if lda_res.get("ready") else "missing"
lda_pill_txt = "LDA K=4, Dictionary & Mapping Aspek: Tersedia" if lda_res.get("ready") else "Komponen LDA: Belum Lengkap"

svm_pill_cls = "ready" if sent_res.get("ready") else "missing"
if sent_res.get("ready"):
    svm_pill_txt = "Model SVM & TF-IDF Vectorizer: Tersedia"
else:
    svm_pill_txt = "Model SVM & TF-IDF Vectorizer: Belum Tersedia"

st.markdown(
    f"""
    <div class="soco-status-row">
        <span class="soco-status-pill {lda_pill_cls}">{html.escape(lda_pill_txt)}</span>
        <span class="soco-status-pill {svm_pill_cls}">{html.escape(svm_pill_txt)}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

for err_msg in lda_res.get("errors", []):
    st.error(err_msg)
for err_msg in sent_res.get("errors", []):
    st.error(err_msg)

if not sent_res.get("ready"):
    st.markdown(
        '<div class="soco-notice">'
        "<strong>Informasi Model Sentimen:</strong> Model SVM dan/atau TF-IDF vectorizer belum tersedia "
        "pada folder <code>models/</code>, sehingga fitur prediksi sentimen belum dapat digunakan. "
        "Deteksi aspek dominan berbasis <strong>LDA (K=4)</strong> tetap dapat dijalankan."
        "</div>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# A. Input Ulasan Manual
# ---------------------------------------------------------------------------
st.markdown('<div class="section-heading">Input Teks Ulasan</div>', unsafe_allow_html=True)

review_input = st.text_area(
    "Masukkan satu ulasan pengguna aplikasi SOCO",
    key="modelling_review_input",
    height=140,
    placeholder=(
        "Contoh: Aplikasi sering error saat checkout setelah update, "
        "tapi pengiriman barang cepat dan produk original."
    ),
)

_, col_btn, _ = st.columns([1.6, 1.0, 1.6])
with col_btn:
    analyze_clicked = st.button("Analisis", type="primary", width="stretch")

if analyze_clicked:
    if not review_input or not review_input.strip():
        st.warning("Silakan masukkan teks ulasan terlebih dahulu sebelum menekan tombol Analisis.")
        st.stop()

    with st.spinner("Menjalankan preprocessing dan analisis model..."):
        prep = preprocess_review(
            review_input,
            known_vocab=lda_res.get("known_vocab") or None,
        )

    if not prep["cleaned_text"] or not prep["stemmed_tokens"]:
        st.warning(
            "Teks ulasan tidak mengandung kata yang valid untuk dianalisis setelah preprocessing "
            "(misalnya hanya berisi angka, simbol, tanda baca, atau kata sambung umum). "
            "Silakan masukkan ulasan teks yang lebih deskriptif."
        )
        st.stop()

    with st.spinner("Menjalankan inferensi aspek LDA dan klasifikasi sentimen..."):
        aspect_result = predict_lda_aspect(prep["stemmed_tokens"], lda_res)
        sentiment_result = predict_svm_sentiment(
            prep["preprocessed_text"],
            sent_res,
            lda_prob_vector=aspect_result.get("prob_vector"),
        )

    # -----------------------------------------------------------------------
    # B. Hasil Analisis Terstruktur
    # -----------------------------------------------------------------------
    st.markdown('<div class="section-heading">Hasil Analisis Ulasan</div>', unsafe_allow_html=True)

    col_aspek, col_sentimen = st.columns(2, gap="medium")

    with col_aspek:
        if aspect_result.get("success"):
            dom_aspect = html.escape(aspect_result["dominant_aspect"])
            dom_topic = html.escape(aspect_result["dominant_topic_label"])
            dom_prob_pct = aspect_result["dominant_probability"] * 100.0
            kw_chips = "".join(
                f'<span class="soco-token-chip">{html.escape(k)}</span>'
                for k in aspect_result.get("dominant_keywords", [])[:6]
            )
            matched_txt = ", ".join(aspect_result.get("matched_tokens", [])) or "-"
            st.markdown(
                f"""
                <div class="soco-result-card">
                    <div class="soco-result-card-title">Aspek Dominan (LDA K=4)</div>
                    <div class="soco-result-card-main">{dom_aspect}</div>
                    <div class="soco-result-card-meta">
                        <strong>Topik:</strong> {dom_topic} &nbsp;|&nbsp;
                        <strong>Probabilitas:</strong> {dom_prob_pct:.2f}%<br/>
                        <strong>Token cocok di dictionary:</strong> {html.escape(matched_txt)}
                    </div>
                    <div class="soco-token-list">{kw_chips}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            reason_txt = html.escape(
                aspect_result.get("reason", "Aspek dominan tidak dapat ditentukan.")
            )
            st.markdown(
                f"""
                <div class="soco-result-card">
                    <div class="soco-result-card-title">Aspek Dominan (LDA K=4)</div>
                    <div class="soco-sentiment-badge unavailable">Tidak Teridentifikasi</div>
                    <div class="soco-result-card-meta">{reason_txt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_sentimen:
        if not sentiment_result.get("available"):
            msg_txt = html.escape(
                sentiment_result.get(
                    "message",
                    "Fitur prediksi sentimen belum dapat digunakan karena model SVM atau TF-IDF vectorizer belum tersedia.",
                )
            )
            st.markdown(
                f"""
                <div class="soco-result-card">
                    <div class="soco-result-card-title">Sentimen Terdeteksi (SVM + TF-IDF)</div>
                    <div class="soco-sentiment-badge unavailable">Belum Tersedia</div>
                    <div class="soco-result-card-meta">{msg_txt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif sentiment_result.get("success"):
            sent_label = sentiment_result["sentiment"]
            sent_low = sent_label.lower()
            if "positif" in sent_low:
                badge_cls = "positif"
            elif "negatif" in sent_low:
                badge_cls = "negatif"
            else:
                badge_cls = "netral"

            extra_meta_parts: list[str] = []
            if sentiment_result.get("confidence") is not None:
                extra_meta_parts.append(
                    f"<strong>Probabilitas Kelas:</strong> {sentiment_result['confidence'] * 100:.2f}%"
                )
            elif sentiment_result.get("decision_score") is not None:
                extra_meta_parts.append(
                    f"<strong>Skor Margin SVM:</strong> {sentiment_result['decision_score']:.4f}"
                )
            if sentiment_result.get("model_source"):
                extra_meta_parts.append(
                    f"<strong>Sumber Model:</strong> {html.escape(str(sentiment_result['model_source']))}"
                )
            extra_meta_html = "<br/>".join(extra_meta_parts) if extra_meta_parts else ""

            st.markdown(
                f"""
                <div class="soco-result-card">
                    <div class="soco-result-card-title">Sentimen Terdeteksi (SVM + TF-IDF)</div>
                    <div class="soco-sentiment-badge {badge_cls}">{html.escape(sent_label)}</div>
                    <div class="soco-result-card-meta">{extra_meta_html}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            err_txt = html.escape(
                sentiment_result.get("message", "Klasifikasi sentimen tidak dapat dilakukan.")
            )
            st.markdown(
                f"""
                <div class="soco-result-card">
                    <div class="soco-result-card-title">Sentimen Terdeteksi (SVM + TF-IDF)</div>
                    <div class="soco-sentiment-badge unavailable">Tidak Dapat Diproses</div>
                    <div class="soco-result-card-meta">{err_txt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # -----------------------------------------------------------------------
    # C. Distribusi Probabilitas Aspek LDA
    # -----------------------------------------------------------------------
    if aspect_result.get("success") and not aspect_result["topics_df"].empty:
        st.markdown('<div class="section-heading">Distribusi Probabilitas Aspek (LDA K=4)</div>', unsafe_allow_html=True)
        topics_df = aspect_result["topics_df"]

        col_chart, col_tbl = st.columns([1.25, 1.0])
        with col_chart:
            st.plotly_chart(build_aspect_probability_chart(topics_df), width="stretch")
        with col_tbl:
            display_df = topics_df[["Topik", "Aspek", "Persentase (%)", "Kata Kunci Utama"]].copy()
            st.dataframe(display_df, width="stretch", hide_index=True)

    # -----------------------------------------------------------------------
    # D. Ringkasan Tahapan Preprocessing
    # -----------------------------------------------------------------------
    st.markdown('<div class="section-heading">Detail Preprocessing Teks</div>', unsafe_allow_html=True)
    prep_table = pd.DataFrame(
        [
            {"Tahapan": "1. Teks Ulasan Asli", "Hasil": prep["raw_text"]},
            {"Tahapan": "2. Case Folding & Cleaning", "Hasil": prep["cleaned_text"] or "-"},
            {
                "Tahapan": "3. Normalisasi & Stopword Removal",
                "Hasil": " ".join(prep["filtered_tokens"]) or "-",
            },
            {
                "Tahapan": "4. Stemming (Token Akhir)",
                "Hasil": prep["preprocessed_text"] or "-",
            },
            {
                "Tahapan": "5. Token Dikenali Dictionary LDA",
                "Hasil": ", ".join(aspect_result.get("matched_tokens", [])) or "-",
            },
        ]
    )
    st.dataframe(prep_table, width="stretch", hide_index=True)
