"""Halaman pengalihan: fitur unggah dataset kini tersedia langsung di halaman Dashboard."""

from __future__ import annotations

import streamlit as st

from modules.data_loader import init_session_state

init_session_state()

st.markdown('<h1 class="page-title-center">UNGGAH DATASET</h1>', unsafe_allow_html=True)
st.markdown(
    '<div class="soco-notice">Fitur unggah dataset telah dipindahkan langsung ke halaman <strong>Dashboard</strong>.</div>',
    unsafe_allow_html=True,
)
if st.button("Buka Halaman Dashboard", type="primary"):
    st.switch_page("app.py")
