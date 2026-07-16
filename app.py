"""
Aplikasi Web Sistem Rekomendasi Buku - Content-Based Filtering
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


# ---------- TAMPILAN WEB ----------

st.set_page_config(page_title="Rekomendasi Buku", page_icon="📚", layout="centered")

st.title("📚 Sistem Rekomendasi Buku")
st.caption("Content-Based Filtering menggunakan TF-IDF dan Cosine Similarity")

df = muat_data("dataset_buku.csv")
matriks_similarity = hitung_similarity(df)

judul_pilihan = st.selectbox(
    "Pilih buku yang kamu suka:",
    options=sorted(df["judul"].tolist()),
)

top_n = st.slider("Jumlah rekomendasi:", min_value=3, max_value=10, value=5)

if st.button("Cari Rekomendasi", type="primary"):
    hasil = rekomendasikan(df, matriks_similarity, judul_pilihan, top_n=top_n)

    st.subheader(f"Rekomendasi untuk pembaca '{judul_pilihan}'")
    for _, baris in hasil.iterrows():
        with st.container(border=True):
            st.markdown(f"**{baris['judul']}** — {baris['penulis']}")
            st.markdown(f"*Genre: {baris['genre']}* &nbsp;•&nbsp; Skor kemiripan: `{baris['skor_kemiripan']}`")
            st.write(baris["sinopsis"])

st.divider()
with st.expander("Lihat seluruh dataset buku"):
    st.dataframe(df[["judul", "penulis", "genre"]], use_container_width=True)
