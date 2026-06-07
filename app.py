import streamlit as st
import pandas as pd
import numpy as np
import pickle
import tensorflow as tf

# 1. Konfigurasi Tampilan Halaman Web
st.set_page_config(page_title="Dota 2 Draft Predictor", page_icon="🎮", layout="centered")

st.title("🎮 Dota 2 Win Probability Predictor")
st.write("Aplikasi AI untuk memprediksi probabilitas kemenangan berdasarkan komposisi draft hero pertandingan.")
st.markdown("---")

# 2. Fungsi untuk Memuat Otak AI dan Kamus Data (Di-cache agar website cepat loading)
@st.cache_resource
def load_resources():
    # Memuat model Deep Learning (.h5)
    model = tf.keras.models.load_model('dota_draft_model.h5')
    # Memuat urutan kolom fitur (.pkl)
    with open('kolom_fitur.pkl', 'rb') as f:
        kolom_fitur = pickle.load(f)
    # Memuat daftar nama hero (.csv)
    df_heroes = pd.read_csv('hero_names.csv')
    
    # Membuat kamus mapping dari Nama Hero ke ID Hero
    hero_dict = dict(zip(df_heroes['localized_name'], df_heroes['hero_id']))
    hero_list = sorted(list(df_heroes['localized_name']))
    
    return model, kolom_fitur, hero_dict, hero_list

# Eksekusi pemuatan resource
try:
    model, kolom_fitur, hero_dict, hero_list = load_resources()
except Exception as e:
    st.error(f"Gagal memuat file model. Pastikan file dota_draft_model.h5, kolom_fitur.pkl, dan hero_names.csv berada di folder yang sama dengan script ini!")
    st.stop()

# 3. Membuat Layout Antarmuka Dropdown (Dibagi Jadi 2 Kolom)
col1, col2 = st.columns(2)

with col1:
    st.subheader("🔥 Tim Radiant")
    r1 = st.selectbox("Hero 1 (Radiant)", hero_list, index=0)
    r2 = st.selectbox("Hero 2 (Radiant)", hero_list, index=1)
    r3 = st.selectbox("Hero 3 (Radiant)", hero_list, index=2)
    r4 = st.selectbox("Hero 4 (Radiant)", hero_list, index=3)
    r5 = st.selectbox("Hero 5 (Radiant)", hero_list, index=4)

with col2:
    st.subheader("❄️ Tim Dire")
    d1 = st.selectbox("Hero 1 (Dire)", hero_list, index=5)
    d2 = st.selectbox("Hero 2 (Dire)", hero_list, index=6)
    d3 = st.selectbox("Hero 3 (Dire)", hero_list, index=7)
    d4 = st.selectbox("Hero 4 (Dire)", hero_list, index=8)
    d5 = st.selectbox("Hero 5 (Dire)", hero_list, index=9)

st.markdown("---")

# 4. Logika Tombol Prediksi saat Diklik
if st.button("Hitung Peluang Menang Pertandingan 🚀", use_container_width=True):
    radiant_picks = [r1, r2, r3, r4, r5]
    dire_picks = [d1, d2, d3, d4, d5]
    
    # Proteksi: Validasi jika ada hero ganda (satu hero tidak boleh di-pick 2 kali)
    all_picks = radiant_picks + dire_picks
    if len(set(all_picks)) < 10:
        st.warning("⚠️ Peringatan: Ada hero yang dipilih lebih dari sekali! Silakan ganti dengan hero lain agar hasil akurat.")
    else:
        # Membuat baris data kosong (semua bernilai 0) mengikuti struktur latih model
        input_data = pd.DataFrame(0, index=[0], columns=kolom_fitur)
        
        # Mengubah nilai menjadi 1 pada kolom hero milik Radiant yang terpilih
        for h_name in radiant_picks:
            h_id = hero_dict[h_name]
            col_name = f'R_{h_id}'
            if col_name in input_data.columns:
                input_data.at[0, col_name] = 1
                
        # Mengubah nilai menjadi 1 pada kolom hero milik Dire yang terpilih
        for h_name in dire_picks:
            h_id = hero_dict[h_name]
            col_name = f'D_{h_id}'
            if col_name in input_data.columns:
                input_data.at[0, col_name] = 1
                
        # Menyuruh model Deep Learning menghitung probabilitas
        probabilitas = model.predict(input_data, verbose=0)[0][0]
        prob_radiant = probabilitas * 100
        prob_dire = (1 - probabilitas) * 100
        
        # Tampilan Hasil Analisis Keunggulan Draft
        st.subheader("📊 Hasil Prediksi AI:")
        
        col_res1, col_res2 = st.columns(2)
        col_res1.metric(label="Peluang Kemenangan Radiant", value=f"{prob_radiant:.2f}%")
        col_res2.metric(label="Peluang Kemenangan Dire", value=f"{prob_dire:.2f}%")
        
        # Visualisasi Progress Bar Keunggulan
        st.progress(int(prob_radiant))
        
        if probabilitas > 0.5:
            st.success(f"🏆 **Rekomendasi Coach AI:** Tim **RADIANT** lebih diunggulkan menang karena sinergi draft yang kokoh!")
        else:
            st.info(f"🏆 **Rekomendasi Coach AI:** Tim **DIRE** lebih diunggulkan menang karena komposisi counter-pick yang tepat!")
st.write("")
st.write("")
st.write("")

st.markdown("---")
st.header("📈 Meta Dota 2 Saat Ini")
st.write("Data di bawah ini diambil dari hasil analisis 50.000 pertandingan publik.")
try:
    # Membaca file statistik
    df_stats = pd.read_csv('hero_stats.csv')
    
    # Memilih 10 Tertinggi dan 10 Terendah
    top_10 = df_stats.sort_values(by='Win Rate (%)', ascending=False).head(10)
    bot_10 = df_stats.sort_values(by='Win Rate (%)', ascending=True).head(10)
    
    # ==========================================
    # STYLING TABEL AGAR "SLICK" & PROFESIONAL
    # ==========================================
    # Kita ubah kolom angka menjadi Visual Progress Bar
    
    tampilan_kolom = {
        "Nama Hero": st.column_config.TextColumn("Nama Hero", width="medium"),
        "Win Rate (%)": st.column_config.ProgressColumn(
            "Win Rate (%)",
            help="Persentase kemenangan hero",
            format="%.2f%%",
            min_value=0,
            max_value=100, # Maksimal bar 100%
        ),
        "Pick Rate (%)": st.column_config.ProgressColumn(
            "Pick Rate (%)",
            help="Tingkat popularitas (seberapa sering di-pick)",
            format="%.2f%%",
            min_value=0,
            max_value=30, # Di-set 30 karena pick rate jarang menembus 30%
        )
    }
    
    col_top, col_bot = st.columns(2)
    
    with col_top:
        st.success("🏆 Top 10 Hero (Win Rate Tertinggi)")
        st.dataframe(
            top_10, 
            hide_index=True, # Menyembunyikan angka 0-9 di kiri
            use_container_width=True,
            column_config=tampilan_kolom
        )
        
    with col_bot:
        st.error("📉 Bottom 10 Hero (Win Rate Terendah)")
        st.dataframe(
            bot_10, 
            hide_index=True, # Menyembunyikan angka 0-9 di kiri
            use_container_width=True,
            column_config=tampilan_kolom
        )

except Exception as e:
    st.warning("Menunggu file hero_stats.csv ditambahkan ke dalam folder untuk menampilkan statistik...")