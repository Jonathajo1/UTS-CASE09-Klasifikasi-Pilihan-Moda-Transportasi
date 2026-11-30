"""latih.py - Pelatihan, evaluasi, dan penyimpanan model Kasus 9.

Jalankan:  python latih.py [path_csv]
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import (RepeatedStratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fitur import (KOLOM_KATEGORIK, KOLOM_MENTAH, LABEL_MODA, FiturTurunan,
                   audit_data, long_to_wide)

SEED = 42
BASE = Path(__file__).resolve().parent
DATA_DEFAULT = BASE / "dataset" / "kasus09_mode_choice.csv"
MODEL_DIR = BASE / "models"


def buat_preprocess():
    return Pipeline([
        ("fitur", FiturTurunan()),
        ("encode_scale", ColumnTransformer(
            [("kat", OneHotEncoder(handle_unknown="ignore"), KOLOM_KATEGORIK)],
            remainder=StandardScaler(),   # semua kolom numerik di-scale
        )),
    ])


def buat_kandidat():
    return {
        "Logistic Regression": Pipeline([
            ("prep", buat_preprocess()),
            ("clf", LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced")),
        ]),
        "Random Forest": Pipeline([
            ("prep", buat_preprocess()),
            ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                           class_weight="balanced", random_state=SEED)),
        ]),
    }


def main(path_csv=DATA_DEFAULT):
    df_long = pd.read_csv(path_csv)
    audit = audit_data(df_long)
    print("AUDIT:", json.dumps(audit, indent=1, default=str))

    X, y, _ = long_to_wide(df_long)
    dist = y.value_counts().sort_index()
    print("\nDistribusi kelas (kode moda):\n", dist, "\n", (dist / len(y)).round(3).to_dict())

    # 1) SPLIT dulu, baru preprocessing (semua statistik dari train saja)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    # 2) Pemilihan model: cross-validation di data TRAIN saja
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    hasil_cv = {}
    for nama, pipe in buat_kandidat().items():
        sk = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="f1_macro", n_jobs=-1)
        hasil_cv[nama] = {"f1_macro_mean": float(sk.mean()), "f1_macro_std": float(sk.std())}
        print(f"CV {nama}: F1-macro = {sk.mean():.3f} ± {sk.std():.3f}")
    terbaik = max(hasil_cv, key=lambda k: hasil_cv[k]["f1_macro_mean"])
    print("Model terpilih:", terbaik)

    # 3) Fit final di train, evaluasi di test SATU kali
    model = buat_kandidat()[terbaik].fit(X_tr, y_tr)
    pred = model.predict(X_te)
    kelas = [int(c) for c in model.classes_]
    metrik = {
        "accuracy": float(accuracy_score(y_te, pred)),
        "f1_macro": float(f1_score(y_te, pred, average="macro")),
        "f1_weighted": float(f1_score(y_te, pred, average="weighted")),
        "confusion_matrix": confusion_matrix(y_te, pred, labels=kelas).tolist(),
        "report": classification_report(y_te, pred, labels=kelas, output_dict=True, zero_division=0),
        "n_test": int(len(y_te)),
    }
    print("\nTEST:", {k: round(v, 3) for k, v in metrik.items() if isinstance(v, float)})
    print(classification_report(y_te, pred, labels=kelas, zero_division=0))

    # 4) Simpan pipeline + metadata (path relatif, tanpa kredensial)
    MODEL_DIR.mkdir(exist_ok=True)
    meta = {
        "pipeline": model,
        "model_name": terbaik,
        "kolom_mentah": KOLOM_MENTAH,
        "kelas": kelas,
        "label_moda": LABEL_MODA,
        "metrik_test": metrik,
        "hasil_cv": hasil_cv,
        "distribusi_kelas": {int(k): int(v) for k, v in dist.items()},
        "ringkasan_input": X_tr.describe().loc[["min", "50%", "max"]].to_dict(),
        "seed": SEED,
    }
    joblib.dump(meta, MODEL_DIR / "model_moda.joblib")
    (MODEL_DIR / "metrik.json").write_text(json.dumps(
        {k: meta[k] for k in ["model_name", "hasil_cv", "metrik_test", "distribusi_kelas"]}, indent=1))
    print("Tersimpan di models/model_moda.joblib")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DATA_DEFAULT)
