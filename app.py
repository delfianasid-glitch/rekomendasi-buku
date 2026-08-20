"""
Aplikasi Web Sistem Rekomendasi Buku - Content-Based Filtering
Tema visual: Ruang Baca (bookshelf-inspired, warm paper palette)
Dijalankan dengan: streamlit run app.py
"""

import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

STOPWORDS_ID = [
    "yang", "dan", "di", "ke", "dari", "untuk", "dengan", "pada", "dalam",
    "adalah", "ini", "itu", "atau", "juga", "akan", "telah", "sudah",
    "seorang", "seekor", "sebuah", "para", "oleh", "karena", "namun",
    "serta", "agar", "saat", "ketika", "hingga", "sambil", "antara",
    "atas", "sebagai", "tanpa", "masih", "dapat", "bisa", "harus",
]

# Warna "punggung buku" per genre, seperti rak buku sungguhan.
# Genre yang tidak terdaftar akan mendapat warna dari fallback hash di bawah.
GENRE_SPINE = {
    "Novel Inspiratif": "#B8863B",
    "Sejarah": "#8B5E3C",
    "Novel Roman": "#A8586A",
    "Fiksi Sejarah": "#77546A",
    "Fiksi Ilmiah": "#3E6B63",
    "Fiksi Fantasi": "#43648A",
    "Novel Keluarga": "#6E7F45",
    "Pengembangan Diri": "#BC7038",
    "Sains Populer": "#3E7686",
    "Keuangan": "#8A8140",
    "Misteri": "#494A75",
    "Novel Aksi": "#9A4038",
    "Fiksi Politik": "#5C5C5C",
    "Komedi": "#BA9330",
    "Memoar": "#6B5B4C",
}
FALLBACK_PALETTE = ["#B8863B", "#3E6B63", "#A8586A", "#43648A", "#8B5E3C"]


def warna_genre(genre: str) -> str:
    if genre in GENRE_SPINE:
        return GENRE_SPINE[genre]
    return FALLBACK_PALETTE[hash(genre) % len(FALLBACK_PALETTE)]


@st.cache_data
def muat_data(path_csv: str) -> pd.DataFrame:
    df = pd.read_csv(path_csv)
    df["fitur_gabungan"] = (
        df["genre"].fillna("") + " " +
        df["penulis"].fillna("") + " " +
        df["sinopsis"].fillna("")
    ).str.lower()
    return df


@st.cache_resource
def hitung_similarity(df: pd.DataFrame):
    vectorizer = TfidfVectorizer(stop_words=STOPWORDS_ID)
    matriks_tfidf = vectorizer.fit_transform(df["fitur_gabungan"])
    return cosine_similarity(matriks_tfidf, matriks_tfidf)


def rekomendasikan(df: pd.DataFrame, matriks_similarity, judul_buku: str, top_n: int = 5) -> pd.DataFrame:
    idx = df[df["judul"] == judul_buku].index[0]
    skor_similarity = list(enumerate(matriks_similarity[idx]))
    skor_similarity = sorted(skor_similarity, key=lambda x: x[1], reverse=True)

    hasil_idx = [i for i, skor in skor_similarity[1:top_n + 1]]
    hasil_skor = [round(skor, 3) for i, skor in skor_similarity[1:top_n + 1]]

    hasil = df.iloc[hasil_idx][["judul", "penulis", "genre", "sinopsis"]].copy()
    hasil["skor_kemiripan"] = hasil_skor
    return hasil.reset_index(drop=True)


# ---------- KONFIGURASI HALAMAN ----------

st.set_page_config(page_title="Ruang Baca — Rekomendasi Buku", page_icon="📖", layout="centered")

# ---------- GAYA VISUAL ----------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,500;0,9..144,700;1,9..144,500&family=Inter:wght@400;500;600&display=swap');

:root {
    --paper: #F5EFE1;
    --paper-card: #FFFFFF;
    --paper-line: #E3DAC4;
    --ink: #2B2416;
    --ink-soft: #756B57;
    --accent: #3E6B63;
    --accent-hover: #4C7D73;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--paper);
    color: var(--ink);
}

#MainMenu, footer, header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2.5rem;
    max-width: 760px;
}

/* ---------- HEADER ---------- */
.rb-header {
    text-align: center;
    padding-bottom: 1.6rem;
    margin-bottom: 1.8rem;
    border-bottom: 1px solid var(--paper-line);
}
.rb-title {
    font-family: 'Fraunces', serif;
    font-weight: 700;
    font-size: 2.6rem;
    color: var(--ink);
    margin: 0;
    line-height: 1.1;
}
.rb-subtitle {
    font-family: 'Inter', sans-serif;
    font-size: 0.98rem;
    color: var(--ink-soft);
    margin-top: 0.6rem;
}

/* ---------- PANEL PENCARIAN ---------- */
.rb-panel-label {
    font-size: 0.78rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-soft);
    font-weight: 600;
    margin-bottom: 0.3rem;
}

div[data-baseweb="select"] > div {
    background-color: var(--paper-card) !important;
    border: 1px solid var(--paper-line) !important;
    border-radius: 8px !important;
    color: var(--ink) !important;
}
div[data-baseweb="select"] span {
    color: var(--ink) !important;
}
ul[data-testid="stVirtualDropdown"] {
    background-color: var(--paper-card) !important;
}

.stSlider [data-baseweb="slider"] > div > div {
    background: var(--accent) !important;
}

div.stButton > button {
    background: var(--accent);
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 0.55rem 1.4rem;
    letter-spacing: 0.02em;
    transition: transform 0.12s ease, background 0.12s ease;
}
div.stButton > button:hover {
    background: var(--accent-hover);
    transform: translateY(-1px);
    color: #FFFFFF;
}

/* ---------- KARTU BUKU (rak buku) ---------- */
.rb-book-card {
    display: flex;
    background: var(--paper-card);
    border: 1px solid var(--paper-line);
    border-radius: 6px;
    margin-bottom: 0.9rem;
    overflow: hidden;
    box-shadow: 0 2px 8px rgba(43,36,22,0.06);
}
.rb-spine {
    width: 10px;
    flex-shrink: 0;
}
.rb-book-content {
    padding: 1.1rem 1.3rem;
    flex-grow: 1;
    color: var(--ink);
}
.rb-book-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.6rem;
    flex-wrap: wrap;
}
.rb-book-title {
    font-family: 'Fraunces', serif;
    font-weight: 700;
    font-size: 1.15rem;
    color: var(--ink);
}
.rb-book-author {
    font-size: 0.85rem;
    color: var(--ink-soft);
    font-style: italic;
}
.rb-genre-pill {
    display: inline-block;
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    color: #FFFFFF;
    margin-top: 0.4rem;
}
.rb-synopsis {
    font-size: 0.88rem;
    line-height: 1.5;
    color: var(--ink-soft);
    margin-top: 0.55rem;
}
.rb-score-row {
    margin-top: 0.7rem;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}
.rb-score-label {
    font-size: 0.7rem;
    color: var(--ink-soft);
    letter-spacing: 0.05em;
    text-transform: uppercase;
    white-space: nowrap;
}
.rb-score-track {
    flex-grow: 1;
    height: 5px;
    background: var(--paper-line);
    border-radius: 999px;
    overflow: hidden;
}
.rb-score-fill {
    height: 100%;
    border-radius: 999px;
}
.rb-score-value {
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--ink-soft);
    white-space: nowrap;
}

.rb-section-heading {
    font-family: 'Fraunces', serif;
    font-weight: 600;
    font-size: 1.3rem;
    color: var(--ink);
    margin: 1.6rem 0 0.9rem 0;
}

/* ---------- KOLEKSI LENGKAP (grid chip) ---------- */
div[data-testid="stExpander"] {
    background: var(--paper-card);
    border: 1px solid var(--paper-line);
    border-radius: 8px;
}
.rb-chip-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
    gap: 0.6rem;
    margin-top: 0.4rem;
}
.rb-chip {
    display: flex;
    align-items: flex-start;
    gap: 0.55rem;
    padding: 0.6rem 0.7rem;
    background: var(--paper);
    border: 1px solid var(--paper-line);
    border-radius: 6px;
}
.rb-chip-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    margin-top: 0.3rem;
    flex-shrink: 0;
}
.rb-chip-title {
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--ink);
    line-height: 1.25;
}
.rb-chip-author {
    font-size: 0.72rem;
    color: var(--ink-soft);
    margin-top: 0.1rem;
}
</style>
""", unsafe_allow_html=True)

# ---------- HEADER ----------

st.markdown("""
<div class="rb-header">
    <div class="rb-title">Ruang Baca</div>
    <div class="rb-subtitle">Satu buku yang kamu suka, jadi petunjuk ke bacaan berikutnya.</div>
</div>
""", unsafe_allow_html=True)

df = muat_data("dataset_buku.csv")
matriks_similarity = hitung_similarity(df)

st.markdown('<div class="rb-panel-label">Pilih buku yang kamu suka</div>', unsafe_allow_html=True)
judul_pilihan = st.selectbox(
    "Pilih buku",
    options=sorted(df["judul"].tolist()),
    label_visibility="collapsed",
)

col1, col2 = st.columns([3, 1])
with col1:
    st.markdown('<div class="rb-panel-label">Jumlah rekomendasi</div>', unsafe_allow_html=True)
    top_n = st.slider("Jumlah rekomendasi", min_value=3, max_value=10, value=5, label_visibility="collapsed")
with col2:
    st.write("")
    cari = st.button("Cari Rekomendasi", type="primary", use_container_width=True)

if cari:
    hasil = rekomendasikan(df, matriks_similarity, judul_pilihan, top_n=top_n)

    st.markdown(f'<div class="rb-section-heading">Untuk pembaca "{judul_pilihan}"</div>', unsafe_allow_html=True)

    skor_maks = float(hasil["skor_kemiripan"].max()) if len(hasil) else 1.0
    skor_maks = skor_maks if skor_maks > 0 else 1.0

    for _, baris in hasil.iterrows():
        warna = warna_genre(baris["genre"])
        lebar_persen = max(6, round((baris["skor_kemiripan"] / skor_maks) * 100))
        st.markdown(f"""
        <div class="rb-book-card">
            <div class="rb-spine" style="background:{warna};"></div>
            <div class="rb-book-content">
                <div class="rb-book-top">
                    <span class="rb-book-title">{baris['judul']}</span>
                    <span class="rb-book-author">{baris['penulis']}</span>
                </div>
                <span class="rb-genre-pill" style="background:{warna};">{baris['genre']}</span>
                <div class="rb-synopsis">{baris['sinopsis']}</div>
                <div class="rb-score-row">
                    <span class="rb-score-label">Kemiripan</span>
                    <div class="rb-score-track">
                        <div class="rb-score-fill" style="width:{lebar_persen}%; background:{warna};"></div>
                    </div>
                    <span class="rb-score-value">{baris['skor_kemiripan']:.3f}</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

st.markdown('<div class="rb-section-heading" style="font-size:1.05rem;">Koleksi lengkap</div>', unsafe_allow_html=True)
with st.expander(f"Lihat semua {len(df)} buku dalam koleksi"):
    chips = "".join(
        f"""<div class="rb-chip">
                <span class="rb-chip-dot" style="background:{warna_genre(row['genre'])};"></span>
                <div>
                    <div class="rb-chip-title">{row['judul']}</div>
                    <div class="rb-chip-author">{row['penulis']}</div>
                </div>
            </div>"""
        for _, row in df.sort_values("judul").iterrows()
    )
    st.markdown(f'<div class="rb-chip-grid">{chips}</div>', unsafe_allow_html=True)
