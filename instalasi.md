# Panduan Instalasi & Menjalankan Project

**Sistem Prediksi Penyakit Liver — Kelompok 5, Mata Kuliah Machine Learning**

---

## Persyaratan Sistem

| Komponen | Ketentuan |
|---|---|
| Python | Versi 3.8 – 3.12 (termasuk Anaconda) |
| RAM | Minimal 4 GB |
| Storage | Minimal 2 GB |
| OS | Windows 10 / macOS / Linux |

---

## Struktur Project

```
liver prediction/
├── Source Code/
│   ├── app.py                ← Aplikasi web Streamlit (jalankan ini)
│   └── notebook.ipynb        ← Notebook training model ML
├── dataset/
│   ├── liver.csv
│   └── liver_cleaned.csv
├── artifacts/
│   ├── random_forest_liver_model.pkl
│   ├── feature_columns.pkl
│   └── metadata.json
└── Outputs/                  ← Grafik & hasil evaluasi model
```

---

## Langkah Instalasi

### 1. Buka Terminal di Folder Root Project

Buka Command Prompt, PowerShell, atau Anaconda Prompt, lalu arahkan ke folder project:

```bash
cd "C:\path\ke\folder\liver prediction"
```

> Pastikan kamu berada di folder `liver prediction\`, **bukan** di dalam `Source Code\`.

### 2. Install Dependencies

**Jika menggunakan Anaconda (disarankan):**
```bash
pip install streamlit scikit-learn
```
> `pandas` dan `numpy` biasanya sudah terinstall di Anaconda.

**Jika menggunakan Python biasa (tanpa Anaconda):**
```bash
pip install streamlit pandas numpy scikit-learn jupyter
```

---

## Menjalankan Aplikasi Web (Streamlit)

Dari folder `liver prediction\`, jalankan:

```bash
streamlit run "Source Code/app.py"
```

Aplikasi akan otomatis terbuka di browser pada:

```
http://localhost:8501
```

---

## Menjalankan Notebook atau Script Training Model

Jika ingin melihat proses eksperimen, visualisasi data, atau melatih ulang model, kamu bisa menggunakan notebook atau script training:

### Pilihan A: Menggunakan Script Python (Lebih Cepat & Praktis)
Jalankan perintah ini di terminal:
```bash
python "Source Code/train_model.py"
```

### Pilihan B: Menggunakan Jupyter Notebook (Untuk Analisis Detail)
1. Jalankan perintah berikut:
   ```bash
   jupyter notebook
   ```
2. Buka file `Source Code/notebook.ipynb` di browser.
3. Jalankan seluruh cell: **Kernel → Restart & Run All**.

---

## Informasi Dataset & Model

- **Dataset:** Data tersimpan di folder `dataset/` dalam format CSV (semicolon separator).
- **Sumber data:** UCI Machine Learning Repository — Indian Liver Patient Dataset (ILPD)
- **Model:** Random Forest Classifier, disimpan di folder `artifacts/`.
- **Akurasi model:** ~99%

---

## Troubleshooting

**Error: `ModuleNotFoundError`**
```bash
pip install <nama-library>
```

**Error: `FileNotFoundError` — model tidak ditemukan**

File model tidak ada di folder `artifacts/`. Silakan jalankan script training berikut untuk melatih dan menyimpannya kembali:
```bash
python "Source Code/train_model.py"
```

**Port sudah digunakan (Streamlit)**
```bash
streamlit run "Source Code/app.py" --server.port 8502
```
