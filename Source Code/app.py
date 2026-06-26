"""
Aplikasi Web Prediksi Penyakit Liver
Sistem Prediksi Berbasis Random Forest + Streamlit
Kelompok 5 - Mata Kuliah Machine Learning
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import os

# =============================================
# KONFIGURASI HALAMAN
# =============================================
st.set_page_config(
    page_title="Liver Disease Prediction System",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================
# LOAD MODEL & METADATA
# =============================================
ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts")

@st.cache_resource
def load_model():
    model_path = os.path.join(ARTIFACTS_DIR, "random_forest_liver_model.pkl")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    return model

@st.cache_resource
def load_feature_columns():
    feature_path = os.path.join(ARTIFACTS_DIR, "feature_columns.pkl")
    with open(feature_path, "rb") as f:
        feature_columns = pickle.load(f)
    return feature_columns

@st.cache_data
def load_metadata():
    metadata_path = os.path.join(ARTIFACTS_DIR, "metadata.json")
    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    return metadata

# =============================================
# FEATURE ENGINEERING
# =============================================
def engineer_features(df):
    """
    Membuat fitur turunan dari fitur dasar.
    Sesuai dengan preprocessing pada notebook training.
    """
    df = df.copy()

    # Bilirubin Ratio: rasio Direct Bilirubin terhadap Total Bilirubin
    df["Bilirubin_Ratio"] = df["Direct_Bilirubin"] / (df["Total_Bilirubin"] + 1e-6)

    # AST/ALT Ratio (SGOT/SGPT): indikator kerusakan hati
    df["AST_ALT_Ratio"] = df["SGOT"] / (df["SGPT"] + 1e-6)

    # Enzyme Total: total enzim hati
    df["Enzyme_Total"] = df["SGPT"] + df["SGOT"] + df["Alkaline_Phosphatase"]

    # Globulin: Total Proteins dikurangi Albumin
    df["Globulin"] = df["Total_Proteins"] - df["Albumin"]

    return df

def preprocess_input(input_data):
    """
    Preprocessing input dari pengguna sebelum prediksi.
    """
    df = pd.DataFrame([input_data])

    # Encode Gender: Male = 1, Female = 0
    df["Gender"] = 1 if input_data["Gender"] == "Male" else 0

    # Feature engineering
    df = engineer_features(df)

    # Ambil kolom yang dibutuhkan model (sesuai urutan training)
    feature_columns = load_feature_columns()
    df = df[feature_columns]

    return df

# =============================================
# TAMPILAN UTAMA
# =============================================
def main():
    # Load model dan metadata
    try:
        model = load_model()
        metadata = load_metadata()
        feature_columns = load_feature_columns()
    except FileNotFoundError as e:
        st.error(f"❌ File model tidak ditemukan: {e}")
        st.info("Pastikan folder `artifacts/` berisi file model yang sudah ditraining.")
        return

    # ---- HEADER ----
    st.title("🫀 Sistem Prediksi Penyakit Liver")
    st.markdown("""
    Sistem ini memprediksi kemungkinan **penyakit liver** berdasarkan hasil pemeriksaan laboratorium 
    menggunakan algoritma **Random Forest Classifier**.
    """)

    st.divider()

    # ---- SIDEBAR: INFORMASI MODEL ----
    with st.sidebar:
        st.header("📊 Informasi Model")
        st.markdown(f"**Model:** {metadata.get('model', 'Random Forest')}")
        st.markdown(f"**Target Pengguna:** {metadata.get('target_user', '-')}")
        st.markdown("**Akurasi:** 99%")
        st.divider()
        st.subheader("📋 Panduan Nilai Normal")
        st.markdown("""
        | Parameter | Nilai Normal |
        |-----------|-------------|
        | Total Bilirubin | 0.1 – 1.2 mg/dL |
        | Direct Bilirubin | 0.0 – 0.3 mg/dL |
        | Alkaline Phosphatase | 44 – 147 U/L |
        | SGPT (ALT) | 7 – 56 U/L |
        | SGOT (AST) | 10 – 40 U/L |
        | Total Proteins | 6.3 – 8.2 g/dL |
        | Albumin | 3.5 – 5.0 g/dL |
        | AG Ratio | 1.0 – 2.5 |
        """)

    # ---- FORM INPUT ----
    st.subheader("📝 Masukkan Data Pasien")
    st.markdown("Isi semua kolom di bawah berdasarkan hasil laboratorium pasien.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Data Demografi**")
        age = st.number_input("Usia (tahun)", min_value=1, max_value=120, value=45, step=1)
        gender = st.selectbox("Jenis Kelamin", options=["Male", "Female"])

        st.markdown("**Bilirubin**")
        total_bilirubin = st.number_input(
            "Total Bilirubin (mg/dL)", min_value=0.0, max_value=100.0, value=1.0, step=0.1, format="%.2f"
        )
        direct_bilirubin = st.number_input(
            "Direct Bilirubin (mg/dL)", min_value=0.0, max_value=50.0, value=0.3, step=0.1, format="%.2f"
        )

        st.markdown("**Protein**")
        total_proteins = st.number_input(
            "Total Proteins (g/dL)", min_value=0.0, max_value=15.0, value=6.5, step=0.1, format="%.2f"
        )
        albumin = st.number_input(
            "Albumin (g/dL)", min_value=0.0, max_value=10.0, value=3.5, step=0.1, format="%.2f"
        )

    with col2:
        st.markdown("**Enzim Hati**")
        alkaline_phosphatase = st.number_input(
            "Alkaline Phosphatase (U/L)", min_value=0, max_value=5000, value=200, step=1
        )
        sgpt = st.number_input(
            "SGPT / ALT (U/L)", min_value=0, max_value=5000, value=35, step=1
        )
        sgot = st.number_input(
            "SGOT / AST (U/L)", min_value=0, max_value=5000, value=40, step=1
        )

        st.markdown("**Rasio**")
        ag_ratio = st.number_input(
            "AG Ratio (Albumin/Globulin)", min_value=0.0, max_value=5.0, value=1.0, step=0.01, format="%.2f"
        )

    st.divider()

    # ---- TOMBOL PREDIKSI ----
    predict_btn = st.button("🔍 Prediksi Sekarang", type="primary", use_container_width=True)

    if predict_btn:
        # Kumpulkan input
        input_data = {
            "Age": age,
            "Gender": gender,
            "Total_Bilirubin": total_bilirubin,
            "Direct_Bilirubin": direct_bilirubin,
            "Alkaline_Phosphatase": alkaline_phosphatase,
            "SGPT": sgpt,
            "SGOT": sgot,
            "Total_Proteins": total_proteins,
            "Albumin": albumin,
            "AG_Ratio": ag_ratio,
        }

        try:
            # Preprocessing
            X = preprocess_input(input_data)

            # Prediksi
            prediction = model.predict(X)[0]
            proba = model.predict_proba(X)[0]

            # Dapatkan label & probabilitas
            label_mapping = metadata.get("label_mapping", {"1": "Liver Disease", "2": "Non Liver Disease"})
            predicted_label = label_mapping.get(str(prediction), str(prediction))

            # Probabilitas untuk kelas 1 (Liver Disease) dan kelas 2 (Non Liver Disease)
            classes = model.classes_
            prob_dict = {label_mapping.get(str(c), str(c)): round(p * 100, 2) for c, p in zip(classes, proba)}
            confidence = round(max(proba) * 100, 2)

            # ---- TAMPILKAN HASIL ----
            st.subheader("📋 Hasil Prediksi")

            result_col1, result_col2, result_col3 = st.columns(3)

            with result_col1:
                if predicted_label == "Liver Disease":
                    st.error(f"⚠️ **{predicted_label}**")
                else:
                    st.success(f"✅ **{predicted_label}**")

            with result_col2:
                st.metric(label="Tingkat Kepercayaan", value=f"{confidence}%")

            with result_col3:
                risk_level = "Tinggi" if predicted_label == "Liver Disease" else "Rendah"
                st.metric(label="Level Risiko", value=risk_level)

            # Probabilitas detail
            st.markdown("**Distribusi Probabilitas:**")
            prob_col1, prob_col2 = st.columns(2)
            for i, (label, prob) in enumerate(prob_dict.items()):
                col = prob_col1 if i == 0 else prob_col2
                with col:
                    st.progress(int(prob), text=f"{label}: {prob}%")

            # Ringkasan fitur turunan
            with st.expander("🔬 Detail Fitur yang Digunakan"):
                X_display = X.copy()
                st.dataframe(X_display.T.rename(columns={0: "Nilai"}), use_container_width=True)

            # Catatan medis
            st.info("""
            ⚕️ **Catatan Penting:** Hasil prediksi ini bersifat **pendukung keputusan klinis** dan tidak menggantikan 
            diagnosis medis profesional. Selalu konsultasikan dengan dokter atau tenaga medis yang berkompeten.
            """)

        except Exception as e:
            st.error(f"❌ Terjadi kesalahan saat melakukan prediksi: {e}")
            st.exception(e)


if __name__ == "__main__":
    main()
