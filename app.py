import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_option_menu import option_menu

st.set_page_config(page_title="Klaster Game Steam", page_icon="🎮", layout="wide")
DIR = Path(__file__).parent


@st.cache_data
def muat_data():
    df = pd.read_parquet(DIR / "steam_clustered.parquet")
    banding = pd.read_csv(DIR / "perbandingan_model.csv")
    info = json.loads((DIR / "info_model.json").read_text())
    return df, banding, info


@st.cache_resource
def muat_model():
    return joblib.load(DIR / "model_klaster.joblib")


try:
    df, banding, info = muat_data()
    m = muat_model()
except FileNotFoundError as e:
    st.error(f"File hasil notebook belum ada: {e.filename}")
    st.stop()

with st.sidebar:
    menu = option_menu(
        "Menu",
        ["Beranda", "Eksplorasi Data", "Hasil Klaster", "Perbandingan Model", "Cari Game", "Cek Klaster"],
        icons=["house", "bar-chart", "diagram-3", "trophy", "search", "sliders"],
        menu_icon="controller",
    )

if menu == "Beranda":
    st.title("🎮 Klasterisasi Game Steam")
    st.write("Pengelompokan game Steam berdasarkan harga, popularitas, ulasan, dan fitur dengan metode KDD.")
    a, b, c, d = st.columns(4)
    a.metric("Jumlah game", f"{len(df):,}")
    b.metric("Model terbaik", info["metode"])
    c.metric("Jumlah klaster", info["k"])
    d.metric("Silhouette", f"{info['silhouette']:.3f}")
    st.caption(f"Model dibuat pada {info['tanggal']}. Hanya game dengan minimal 10 ulasan.")

elif menu == "Eksplorasi Data":
    st.title("Eksplorasi Data")
    kolom = st.selectbox("Pilih fitur", m["fitur"])
    log = st.checkbox("Skala log pada sumbu Y", value=True)
    st.plotly_chart(px.histogram(df, x=kolom, nbins=50, log_y=log))
    if "release_year" in df:
        tahun = df["release_year"].dropna().astype(int).value_counts().sort_index()
        st.subheader("Jumlah game per tahun rilis")
        st.plotly_chart(px.bar(x=tahun.index, y=tahun.values, labels={"x": "Tahun", "y": "Jumlah"}))
    st.subheader("Korelasi (Spearman)")
    st.plotly_chart(px.imshow(df[m["fitur"]].corr("spearman"), text_auto=".2f", color_continuous_scale="RdBu_r"))

elif menu == "Hasil Klaster":
    st.title("Hasil Klaster")
    pilihan = sorted(df["cluster_name"].unique())
    terpilih = st.multiselect("Tampilkan klaster", pilihan, default=pilihan)
    data = df[df["cluster_name"].isin(terpilih)]
    if data.empty:
        st.info("Pilih minimal satu klaster.")
        st.stop()
    sampel = data.sample(min(5000, len(data)), random_state=42)
    st.plotly_chart(px.scatter(sampel, x="pc1", y="pc2", color="cluster_name", hover_name="name"))
    jumlah = data["cluster_name"].value_counts().reset_index()
    st.plotly_chart(px.bar(jumlah, x="cluster_name", y="count"))
    st.subheader("Profil klaster (median)")
    st.dataframe(data.groupby("cluster_name")[m["fitur"]].median().round(2))

elif menu == "Perbandingan Model":
    st.title("Perbandingan Model")
    st.dataframe(banding, hide_index=True)
    metrik = st.selectbox("Metrik", ["silhouette", "davies_bouldin", "calinski_harabasz", "stabilitas"])
    st.plotly_chart(px.bar(banding, x="metode", y=metrik, color="metode"))
    st.caption("Davies-Bouldin: makin kecil makin baik. Metrik lain: makin besar makin baik.")

elif menu == "Cari Game":
    st.title("Cari Game")
    cari = st.text_input("Nama game")
    klaster = st.selectbox("Klaster", ["Semua"] + sorted(df["cluster_name"].unique()))
    data = df
    if cari:
        data = data[data["name"].str.contains(cari, case=False, na=False, regex=False)]
    if klaster != "Semua":
        data = data[data["cluster_name"] == klaster]
    st.write(f"{len(data):,} game ditemukan (ditampilkan maksimal 500)")
    st.dataframe(data.drop(columns=["pc1", "pc2"]).head(500), hide_index=True)
    st.download_button("Unduh hasil (CSV)", data.to_csv(index=False), "hasil_game.csv", "text/csv")

else:
    st.title("Cek Klaster Game")
    st.write("Masukkan karakteristik game untuk melihat klaster yang paling sesuai.")
    nilai = {}
    kolom = st.columns(2)
    for i, f in enumerate(m["fitur"]):
        awal = float(m["median"][f])
        maks = 1.0 if f == "positive_ratio" else None
        nilai[f] = kolom[i % 2].number_input(f, min_value=0.0, max_value=maks, value=awal)
    if st.button("Cek klaster"):
        x = pd.DataFrame([nilai])[m["fitur"]].clip(upper=m["batas_atas"], axis=1)
        x[m["kolom_log"]] = np.log1p(x[m["kolom_log"]])
        c = int(m["model"].predict(m["pca"].transform(m["scaler"].transform(x)))[0])
        st.success(m["nama_klaster"][c])
