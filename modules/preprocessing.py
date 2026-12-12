"""Pipeline preprocessing teks ulasan pengguna."""

from __future__ import annotations

import re
from typing import Any

import streamlit as st

try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
except ImportError:
    StemmerFactory = None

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