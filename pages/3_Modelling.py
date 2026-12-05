"""Halaman Modelling (Persiapan Fase Pengembangan Berikutnya)."""

from __future__ import annotations

import streamlit as st

from modules.data_loader import init_session_state

init_session_state()

st.markdown('<h1 class="page-title-center">MODELLING</h1>', unsafe_allow_html=True)

st.markdown(
    """
    <div class="modelling-box">
        <p>
            Tahapan pemodelan akan dikembangkan pada fase berikutnya, meliputi
            <strong>Text Preprocessing</strong>, <strong>Latent Dirichlet Allocation (LDA)</strong>,
            <strong>Support Vector Machine (SVM)</strong>, dan <strong>Aspect-Based Sentiment Analysis</strong>.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
