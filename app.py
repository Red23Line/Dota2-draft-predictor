import streamlit as st
import pandas as pd
import numpy as np
import pickle
import tensorflow as tf

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(page_title="Dota 2 Draft Predictor", page_icon="🎮", layout="centered")

st.title("🎮 Dota 2 Win Probability Predictor")
st.write("Aplikasi AI untuk memprediksi probabilitas kemenangan berdasarkan komposisi draft hero pertandingan.")
st.markdown("---")

# ==========================================
# 2. MEMUAT OTAK AI DAN DATA
# ==========================================
@st.cache_resource
def load_resources():
    model = tf.keras.models.load_model('dota_draft_model.h5')
    with open('kolom_fitur.pkl', 'rb') as f:
        kolom_fitur = pickle.load(f)
    df_heroes = pd.read_csv('hero_names.csv')
    hero_dict = dict(zip(df_heroes['localized_name'], df_heroes['hero_id']))
    hero_list = sorted(list(df_heroes['localized_name']))
    return model, kolom_fitur, hero_dict, hero_list

try:
    model, kolom_fitur, hero_dict, hero_list = load_resources()
except Exception as e:
    st.error("Gagal memuat file model. Pastikan file h5, pkl, dan csv berada di folder yang sama!")
    st.stop()

# ==========================================
# 3. LAYOUT DROPDOWN HERO & VISUAL DRAFTING
# ==========================================
# Fungsi untuk mengambil gambar hero langsung dari server Valve Dota 2
def get_hero_img(hero_name):
    legacy_names = {
        "Anti-Mage": "antimage", "Nature's Prophet": "furion", "Lifestealer": "life_stealer",
        "Doom": "doom_bringer", "Outworld Destroyer": "obsidian_destroyer", "Shadow Fiend": "nevermore",
        "Windranger": "windrunner", "Zeus": "zuus", "Necrophos": "necrolyte",
        "Wraith King": "skeleton_king", "Clockwerk": "rattletrap", "Timbersaw": "shredder",
        "Treant Protector": "treant", "Centaur Warrunner": "centaur", "Magnus": "magnataur",
        "Underlord": "abyssal_underlord", "Vengeful Spirit": "vengefulspirit"
    }
    
    if hero_name in legacy_names:
        name_url = legacy_names[hero_name]
    else:
        name_url = hero_name.lower().replace(" ", "_").replace("-", "").replace("'", "")
        
    return f"https://cdn.cloudflare.steamstatic.com/apps/dota2/images/dota_react/heroes/{name_url}.png"

col1, col2 = st.columns(2)

with col1:
    st.subheader("Radiant Side")
    
    # Hero 1 Radiant (Gambar Kiri, Dropdown Kanan)
    rc1_img, rc1_drop = st.columns([1, 3])
    r1 = rc1_drop.selectbox("Hero 1 (Radiant)", hero_list, index=0)
    rc1_img.image(get_hero_img(r1), use_container_width=True)
    
    # Hero 2 Radiant
    rc2_img, rc2_drop = st.columns([1, 3])
    r2 = rc2_drop.selectbox("Hero 2 (Radiant)", hero_list, index=1)
    rc2_img.image(get_hero_img(r2), use_container_width=True)
    
    # Hero 3 Radiant
    rc3_img, rc3_drop = st.columns([1, 3])
    r3 = rc3_drop.selectbox("Hero 3 (Radiant)", hero_list, index=2)
    rc3_img.image(get_hero_img(r3), use_container_width=True)
    
    # Hero 4 Radiant
    rc4_img, rc4_drop = st.columns([1, 3])
    r4 = rc4_drop.selectbox("Hero 4 (Radiant)", hero_list, index=3)
    rc4_img.image(get_hero_img(r4), use_container_width=True)
    
    # Hero 5 Radiant
    rc5_img, rc5_drop = st.columns([1, 3])
    r5 = rc5_drop.selectbox("Hero 5 (Radiant)", hero_list, index=4)
    rc5_img.image(get_hero_img(r5), use_container_width=True)

with col2:
    st.subheader("Dire Side")
    
    # Hero 1 Dire (Dibalik Posisinya: Dropdown Kiri, Gambar Kanan)
    dc1_drop, dc1_img = st.columns([3, 1])
    d1 = dc1_drop.selectbox("Hero 1 (Dire)", hero_list, index=5)
    dc1_img.image(get_hero_img(d1), use_container_width=True)
    
    # Hero 2 Dire
    dc2_drop, dc2_img = st.columns([3, 1])
    d2 = dc2_drop.selectbox("Hero 2 (Dire)", hero_list, index=6)
    dc2_img.image(get_hero_img(d2), use_container_width=True)
    
    # Hero 3 Dire
    dc3_drop, dc3_img = st.columns([3, 1])
    d3 = dc3_drop.selectbox("Hero 3 (Dire)", hero_list, index=7)
    dc3_img.image(get_hero_img(d3), use_container_width=True)
    
    # Hero 4 Dire
    dc4_drop, dc4_img = st.columns([3, 1])
    d4 = dc4_drop.selectbox("Hero 4 (Dire)", hero_list, index=8)
    dc4_img.image(get_hero_img(d4), use_container_width=True)
    
    # Hero 5 Dire
    dc5_drop, dc5_img = st.columns([3, 1])
    d5 = dc5_drop.selectbox("Hero 5 (Dire)", hero_list, index=9)
    dc5_img.image(get_hero_img(d5), use_container_width=True)

st.markdown("---")

# ==========================================
# 4. LOGIKA TOMBOL PREDIKSI & COACH AI
# ==========================================
if st.button("Hitung Peluang Menang Pertandingan 🚀", use_container_width=True):
    radiant_picks = [r1, r2, r3, r4, r5]
    dire_picks = [d1, d2, d3, d4, d5]
    
    all_picks = radiant_picks + dire_picks
    if len(set(all_picks)) < 10:
        st.warning("⚠️ Peringatan: Ada hero yang dipilih lebih dari sekali! Silakan ganti dengan hero lain agar hasil akurat.")
    else:
        input_data = pd.DataFrame(0, index=[0], columns=kolom_fitur)
        
        for h_name in radiant_picks:
            h_id = hero_dict[h_name]
            col_name = f'R_{h_id}'
            if col_name in input_data.columns:
                input_data.at[0, col_name] = 1
                
        for h_name in dire_picks:
            h_id = hero_dict[h_name]
            col_name = f'D_{h_id}'
            if col_name in input_data.columns:
                input_data.at[0, col_name] = 1
                
        probabilitas = model.predict(input_data, verbose=0)[0][0]
        prob_radiant = probabilitas * 100
        prob_dire = (1 - probabilitas) * 100
        
        st.subheader("📊 Hasil Prediksi AI:")
        
        col_res1, col_res2 = st.columns(2)
        col_res1.metric(label="Peluang Kemenangan Radiant", value=f"{prob_radiant:.2f}%")
        col_res2.metric(label="Peluang Kemenangan Dire", value=f"{prob_dire:.2f}%")
        
        st.progress(int(prob_radiant))
        
        if probabilitas > 0.5:
            st.success(f"🏆 **Rekomendasi Coach AI:** Tim **RADIANT** lebih diunggulkan menang karena sinergi draft yang kokoh!")
        else:
            st.info(f"🏆 **Rekomendasi Coach AI:** Tim **DIRE** lebih diunggulkan menang karena komposisi counter-pick yang tepat!")
            
        # --- FITUR COACH AI ADVISOR ---
        st.write("")
        st.markdown("---")
        st.markdown("### 🤖 Coach AI Advisor: Smart Counter-Pick Optimizer")
        st.write("Jika Anda mencari alternatif untuk slot **Hero 5 (Radiant)** guna meng-counter komposisi Dire atau memperkuat sinergi tim, berikut adalah 3 hero alternatif terbaik hasil simulasi real-time AI:")
        
        hero_kandidat = [h for h in hero_list if h not in [r1, r2, r3, r4] and h not in dire_picks]
        
        simulasi_list = []
        for kandidat in hero_kandidat:
            temp_radiant = [r1, r2, r3, r4, kandidat]
            row_sim = pd.Series(0, index=kolom_fitur)
            
            for h_r in temp_radiant:
                h_id = hero_dict[h_r]
                c_name = f'R_{h_id}'
                if c_name in row_sim.index:
                    row_sim[c_name] = 1
            for h_d in dire_picks:
                h_id = hero_dict[h_d]
                c_name = f'D_{h_id}'
                if c_name in row_sim.index:
                    row_sim[c_name] = 1
            simulasi_list.append(row_sim)
            
        df_simulasi = pd.DataFrame(simulasi_list)
        preds_simulasi = model.predict(df_simulasi, verbose=0)
        
        hasil_analisis = []
        for idx, kandidat in enumerate(hero_kandidat):
            win_baru = preds_simulasi[idx][0] * 100
            hasil_analisis.append({"Hero": kandidat, "WinRateBaru": win_baru})
            
        df_hasil = pd.DataFrame(hasil_analisis)
        top_3_counters = df_hasil.sort_values(by="WinRateBaru", ascending=False).head(3)
        
        col_c1, col_c2, col_c3 = st.columns(3)
        cols_list = [col_c1, col_c2, col_c3]
        
        for idx, row in enumerate(top_3_counters.itertuples()):
            peningkatan = row.WinRateBaru - prob_radiant
            with cols_list[idx]:
                st.metric(
                    label=f"🔥 Pilihan Alternatif {idx+1}",
                    value=row.Hero,
                    delta=f"+{peningkatan:.2f}% Peluang Win" if peningkatan > 0 else f"{peningkatan:.2f}% Peluang Win"
                )

# ==========================================
# 5. DASHBOARD STATISTIK META
# ==========================================
st.write("")
st.write("")
st.write("")
st.markdown("---")
st.header("📈 Meta Dota 2 Saat Ini")
st.write("Data di bawah ini diambil dari hasil analisis 50.000 pertandingan publik.")

try:
    df_stats = pd.read_csv('hero_stats.csv')
    
    top_10 = df_stats.sort_values(by='Win Rate (%)', ascending=False).head(10)
    bot_10 = df_stats.sort_values(by='Win Rate (%)', ascending=True).head(10)
    
    tampilan_kolom = {
        "Nama Hero": st.column_config.TextColumn("Nama Hero", width="medium"),
        "Win Rate (%)": st.column_config.ProgressColumn(
            "Win Rate (%)",
            help="Persentase kemenangan hero",
            format="%.2f%%",
            min_value=0,
            max_value=100,
        ),
        "Pick Rate (%)": st.column_config.ProgressColumn(
            "Pick Rate (%)",
            help="Tingkat popularitas (seberapa sering di-pick)",
            format="%.2f%%",
            min_value=0,
            max_value=30,
        )
    }
    
    col_top, col_bot = st.columns(2)
    
    with col_top:
        st.success("🏆 Top 10 Hero (Win Rate Tertinggi)")
        st.dataframe(top_10, hide_index=True, use_container_width=True, column_config=tampilan_kolom)
        
    with col_bot:
        st.error("📉 Bottom 10 Hero (Win Rate Terendah)")
        st.dataframe(bot_10, hide_index=True, use_container_width=True, column_config=tampilan_kolom)

except Exception as e:
    st.warning("Menunggu file hero_stats.csv ditambahkan ke dalam folder untuk menampilkan statistik...")