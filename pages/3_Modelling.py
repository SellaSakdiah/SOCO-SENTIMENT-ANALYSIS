"""Halaman Modelling: Analisis Satu Ulasan (Preprocessing, LDA K=4, dan Klasifikasi Sentimen SVM 80:20)."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from modules.data_loader import init_session_state
from modules.preprocessing import preprocess_review
from modules.modelling import (
    ASPECT_DEFINITIONS,
    build_aspect_probability_chart,
    load_lda_resources,
    load_sentiment_resources,
    predict_lda_aspect,
    predict_svm_aspect_sentiments,
    preprocess_review,
)

init_session_state()

# ---------------------------------------------------------------------------
# 1. Header & 2. Deskripsi Halaman
# ---------------------------------------------------------------------------
st.markdown('<h1 class="page-title-center">MODELLING</h1>', unsafe_allow_html=True)
st.markdown(
    '<div class="soco-modelling-desc">'
    "Analisis satu ulasan pengguna aplikasi SOCO secara manual menggunakan pipeline "
    "<strong>Text Preprocessing</strong>, deteksi topik/aspek dominan <strong>LDA (K=4)</strong>, "
    "dan klasifikasi sentimen <strong>SVM + TF-IDF</strong>."
    "</div>",
    unsafe_allow_html=True,
)

lda_res = load_lda_resources()
sent_res = load_sentiment_resources()

# ---------------------------------------------------------------------------
# 3. Indikator Status Model LDA & SVM
# ---------------------------------------------------------------------------
lda_pill_cls = "ready" if lda_res.get("ready") else "missing"
lda_pill_txt = (
    "LDA K=4, Dictionary & Mapping Aspek: Tersedia"
    if lda_res.get("ready")
    else "Komponen LDA: Belum Lengkap"
)

svm_pill_cls = "ready" if sent_res.get("ready") else "missing"
svm_pill_txt = (
    "Model SVM 80:20 & TF-IDF: Tersedia"
    if sent_res.get("ready")
    else "Model SVM 80:20 & TF-IDF: Belum Tersedia"
)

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

if not sent_res.get("ready"):
    missing_items = sent_res.get("missing_components") or []
    missing_detail = (
        "<br/><strong>Komponen bermasalah/tidak ditemukan:</strong> "
        + ", ".join(html.escape(item) for item in missing_items)
        if missing_items
        else ""
    )
    err_detail = (
        "<br/>" + "<br/>".join(html.escape(msg) for msg in sent_res.get("errors", []))
        if sent_res.get("errors")
        else ""
    )
    st.markdown(
        f"""
        <div class="soco-notice">
            <strong>Informasi Model Sentimen (SVM 80:20):</strong> Sebagian atau seluruh komponen model SVM / TF-IDF
            belum siap digunakan. Deteksi aspek dominan berbasis <strong>LDA (K=4)</strong> tetap dapat dijalankan.
            {missing_detail}
            {err_detail}
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# 4. Input Teks Ulasan & 5. Tombol Analisis
# ---------------------------------------------------------------------------
st.markdown('<div class="section-heading">Input Teks Ulasan</div>', unsafe_allow_html=True)

review_input = st.text_area(
    "Masukkan satu ulasan pengguna aplikasi SOCO",
    key="modelling_review_input",
    height=130,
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

    with st.spinner("Menjalankan preprocessing teks..."):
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

    with st.spinner("Menjalankan inferensi aspek LDA dan klasifikasi sentimen SVM..."):
        aspect_result = predict_lda_aspect(prep["stemmed_tokens"], lda_res)
        sentiment_result = predict_svm_aspect_sentiments(review_input, sent_res)

    # -----------------------------------------------------------------------
    # 6. Bagian Hasil Analisis
    # -----------------------------------------------------------------------
    st.markdown('<div class="section-heading">Hasil Analisis Ulasan</div>', unsafe_allow_html=True)

    # A. Hasil Deteksi Aspek (LDA K=4)
    st.markdown('<div class="soco-subsection-title">A. Hasil Deteksi Aspek (LDA K=4)</div>', unsafe_allow_html=True)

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

    # B. Hasil Klasifikasi Sentimen (SVM 80:20)
    st.markdown('<div class="soco-subsection-title">B. Hasil Klasifikasi Sentimen (SVM 80:20)</div>', unsafe_allow_html=True)

    aspect_results = sentiment_result.get("aspect_results") or {}
    if not sentiment_result.get("available") or sentiment_result.get("no_vocab_match") or not aspect_results:
        err_msg = html.escape(
            sentiment_result.get(
                "message",
                "Klasifikasi sentimen SVM belum dapat dijalankan.",
            )
        )
        st.markdown(
            f'<div class="soco-notice">{err_msg}</div>',
            unsafe_allow_html=True,
        )
    else:
        badge_class_map = {
            "positif": "positif",
            "negatif": "negatif",
            "netral": "netral",
            "none": "none",
        }
        cards_html: list[str] = []
        for base in ASPECT_DEFINITIONS:
            code = base["code"]
            item = aspect_results.get(code, {})
            aspect_name = html.escape(str(item.get("name") or base["name"]))
            if item.get("success") and item.get("sentiment"):
                sent_label = str(item["sentiment"])
                badge_cls = badge_class_map.get(sent_label.lower(), "none")
                badge_text = html.escape(sent_label)
                desc_text = html.escape(str(item.get("description") or ""))
            else:
                badge_cls = "unavailable"
                badge_text = "Tidak Tersedia" if not item.get("available") else "Gagal Prediksi"
                desc_text = html.escape(
                    str(item.get("description") or f"Model SVM {code} gagal menghasilkan prediksi.")
                )

            cards_html.append(
                f'<div class="soco-svm-card">'
                f'<div class="soco-svm-card-top">'
                f'<span class="soco-aspect-code">{html.escape(code)}</span>'
                f'<span class="soco-sentiment-badge {badge_cls}">{badge_text}</span>'
                f'</div>'
                f'<div class="soco-svm-aspect-name">{aspect_name}</div>'
                f'<div class="soco-svm-desc">{desc_text}</div>'
                f'</div>'
            )

        st.markdown(
            f'<div class="soco-svm-grid">{"".join(cards_html)}</div>',
            unsafe_allow_html=True,
        )

        # C. Ringkasan Hasil Sentimen (4 Aspek)
        st.markdown('<div class="soco-subsection-title">Ringkasan Hasil Sentimen</div>', unsafe_allow_html=True)
        summary = sentiment_result.get("summary_counts") or {}
        summary_items = [
            ("Positif", "positif", int(summary.get("Positif", 0))),
            ("Negatif", "negatif", int(summary.get("Negatif", 0))),
            ("Netral", "netral", int(summary.get("Netral", 0))),
            ("None", "none", int(summary.get("None", 0))),
        ]
        summary_html = "".join(
            f'<div class="soco-summary-card {cls}">'
            f'<div class="soco-summary-label">{lbl}</div>'
            f'<div class="soco-summary-count">{cnt}</div>'
            f'</div>'
            for lbl, cls, cnt in summary_items
        )
        st.markdown(
            f'<div class="soco-summary-grid">{summary_html}</div>',
            unsafe_allow_html=True,
        )

    # -----------------------------------------------------------------------
    # 7. Bagian Distribusi Probabilitas Aspek LDA
    # -----------------------------------------------------------------------
    if aspect_result.get("success") and not aspect_result["topics_df"].empty:
        st.markdown('<div class="section-heading">Distribusi Probabilitas Aspek (LDA K=4)</div>', unsafe_allow_html=True)
        topics_df = aspect_result["topics_df"]

        col_chart, col_tbl = st.columns([1.25, 1.0], gap="medium")
        with col_chart:
            st.plotly_chart(build_aspect_probability_chart(topics_df), width="stretch")
        with col_tbl:
            display_df = topics_df[["Topik", "Aspek", "Persentase (%)", "Kata Kunci Utama"]].copy()
            st.dataframe(display_df, width="stretch", hide_index=True)

    # -----------------------------------------------------------------------
    # 8. Bagian Detail Preprocessing Teks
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
