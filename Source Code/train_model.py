"""
Script untuk melatih ulang model Random Forest dan menyimpan artifacts.
Jalankan script ini dari folder root project:
    python "Source Code/train_model.py"
"""

import pandas as pd
import numpy as np
import pickle
import json
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# =============================================
# PATH
# =============================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "liver_cleaned.csv")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

print("=" * 60)
print("TRAINING RANDOM FOREST MODEL")
print("=" * 60)

# =============================================
# LOAD DATA
# =============================================
print("\n[1/5] Memuat dataset...")
df = pd.read_csv(DATASET_PATH, sep=';')
print(f"  Dataset shape: {df.shape}")
print(f"  Kolom: {list(df.columns)}")

# =============================================
# RENAME KOLOM (sesuaikan dengan nama kolom di CSV)
# =============================================
# Rename kolom agar konsisten
rename_map = {}
for col in df.columns:
    col_lower = col.lower().replace(" ", "_").replace("/", "_")
    if "age" in col_lower:
        rename_map[col] = "Age"
    elif "gender" in col_lower:
        rename_map[col] = "Gender"
    elif "total_bilirubin" in col_lower or ("total" in col_lower and "bilirubin" in col_lower and "direct" not in col_lower):
        rename_map[col] = "Total_Bilirubin"
    elif "direct_bilirubin" in col_lower or ("direct" in col_lower and "bilirubin" in col_lower):
        rename_map[col] = "Direct_Bilirubin"
    elif "alkaline" in col_lower or "alkphos" in col_lower:
        rename_map[col] = "Alkaline_Phosphatase"
    elif "sgpt" in col_lower or "alamine" in col_lower or ("alt" in col_lower and "ratio" not in col_lower):
        rename_map[col] = "SGPT"
    elif "sgot" in col_lower or "aspartate" in col_lower:
        rename_map[col] = "SGOT"
    elif "total_protiens" in col_lower or "total_proteins" in col_lower or ("total" in col_lower and "protein" in col_lower):
        rename_map[col] = "Total_Proteins"
    elif "albumin" in col_lower and "ratio" not in col_lower:
        rename_map[col] = "Albumin"
    elif "a_g_ratio" in col_lower or "ag_ratio" in col_lower or ("ratio" in col_lower and "albumin" in col_lower):
        rename_map[col] = "AG_Ratio"
    elif "result" in col_lower or "dataset" in col_lower:
        rename_map[col] = "Result"

df = df.rename(columns=rename_map)
print(f"  Kolom setelah rename: {list(df.columns)}")

# =============================================
# PREPROCESSING
# =============================================
print("\n[2/5] Preprocessing data...")

# Encode Gender
le = LabelEncoder()
df["Gender"] = le.fit_transform(df["Gender"].astype(str))

# Drop baris dengan missing values
df = df.dropna()
print(f"  Shape setelah drop NA: {df.shape}")

# Pisahkan fitur dan target
target_col = "Result"
feature_cols = [c for c in df.columns if c != target_col]

X = df[feature_cols].copy()
y = df[target_col].copy()

# =============================================
# FEATURE ENGINEERING
# =============================================
print("\n[3/5] Feature engineering...")

X["Bilirubin_Ratio"] = X["Direct_Bilirubin"] / (X["Total_Bilirubin"] + 1e-6)
X["AST_ALT_Ratio"] = X["SGOT"] / (X["SGPT"] + 1e-6)
X["Enzyme_Total"] = X["SGPT"] + X["SGOT"] + X["Alkaline_Phosphatase"]
X["Globulin"] = X["Total_Proteins"] - X["Albumin"]

feature_columns = list(X.columns)
print(f"  Fitur yang digunakan ({len(feature_columns)}): {feature_columns}")

# =============================================
# TRAIN-TEST SPLIT
# =============================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n  Train: {X_train.shape}, Test: {X_test.shape}")

# =============================================
# TRAINING MODEL
# =============================================
print("\n[4/5] Training Random Forest...")
model = RandomForestClassifier(
    n_estimators=200,
    min_samples_split=5,
    min_samples_leaf=1,
    max_features="sqrt",
    max_depth=30,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# Evaluasi
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"  Akurasi pada test set: {accuracy * 100:.2f}%")
print("\n  Classification Report:")
print(classification_report(y_test, y_pred))

# =============================================
# SIMPAN ARTIFACTS
# =============================================
print("\n[5/5] Menyimpan artifacts...")

# Simpan model
model_path = os.path.join(ARTIFACTS_DIR, "random_forest_liver_model.pkl")
with open(model_path, "wb") as f:
    pickle.dump(model, f)
print(f"  [OK] Model disimpan: {model_path}")

# Simpan feature columns
feature_path = os.path.join(ARTIFACTS_DIR, "feature_columns.pkl")
with open(feature_path, "wb") as f:
    pickle.dump(feature_columns, f)
print(f"  [OK] Feature columns disimpan: {feature_path}")

# Simpan metadata
metadata = {
    "project_title": "Web-Based Liver Disease Prediction System Based on Laboratory Results Using Random Forest and Streamlit",
    "model": "Random Forest Classifier",
    "target_user": "Medical users, laboratory staff, healthcare students, researchers",
    "label_mapping": {
        str(cls): ("Liver Disease" if cls == 1 else "Non Liver Disease")
        for cls in sorted(model.classes_)
    },
    "base_features": [
        "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
        "Alkaline_Phosphatase", "SGPT", "SGOT", "Total_Proteins", "Albumin", "AG_Ratio"
    ],
    "engineered_features": ["Bilirubin_Ratio", "AST_ALT_Ratio", "Enzyme_Total", "Globulin"],
    "best_params": {
        "model__n_estimators": 200,
        "model__min_samples_split": 5,
        "model__min_samples_leaf": 1,
        "model__max_features": "sqrt",
        "model__max_depth": 30,
        "model__class_weight": "balanced"
    },
    "accuracy": round(accuracy, 4),
    "classes": list(model.classes_.tolist())
}
metadata_path = os.path.join(ARTIFACTS_DIR, "metadata.json")
with open(metadata_path, "w") as f:
    json.dump(metadata, f, indent=4)
print(f"  [OK] Metadata disimpan: {metadata_path}")

print("\n" + "=" * 60)
print("TRAINING SELESAI!")
print(f"   Akurasi: {accuracy * 100:.2f}%")
print(f"   Artifacts tersimpan di: {ARTIFACTS_DIR}")
print("=" * 60)
print("\nSekarang jalankan: streamlit run \"Source Code/app.py\"")
