"""fitur.py - Feature engineering Kasus 9 (pilihan moda transportasi).

Alur:
  data panjang (4 baris/individu) --long_to_wide()--> 1 baris/individu
  --> FiturTurunan (transformer, ikut di dalam pipeline) --> preprocessing --> model
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

MODES = [1, 2, 3, 4]                      # kode moda pada dataset
ATTR_MODA = ["ttme", "invc", "invt", "gc"]  # atribut yang berbeda per moda
ATTR_INDIVIDU = ["hinc", "psize"]          # atribut yang sama untuk semua moda
# Dokumentasi sumber tidak menjelaskan arti kode 1-4, jadi kita TIDAK menebak.
LABEL_MODA = {m: f"Moda {m}" for m in MODES}

KOLOM_MENTAH = [f"{a}_m{m}" for a in ATTR_MODA for m in MODES] + ATTR_INDIVIDU


def _bersihkan_nama(df):
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df.loc[:, ~df.columns.str.startswith("unnamed")]


def _ke_biner(s):
    if s.dtype == object or str(s.dtype).startswith("string"):
        return s.astype(str).str.strip().str.lower().isin(["1", "yes", "true"]).astype(int)
    return s.astype(int)


def long_to_wide(df_long):
    """Ubah format panjang -> lebar (satu baris per individu).

    Return: X (kolom ttme_m1..gc_m4, hinc, psize), y (kode moda terpilih), id individu.
    """
    df = _bersihkan_nama(df_long)
    df["choice"] = _ke_biner(df["choice"])
    df["mode"] = df["mode"].astype(int)

    # --- validasi struktur ---
    n_baris = df.groupby("individual").size()
    assert (n_baris == len(MODES)).all(), "Ada individu yang tidak punya 4 baris moda"
    assert df.groupby("individual")["mode"].nunique().eq(len(MODES)).all(), "Moda duplikat dalam satu individu"
    n_pilih = df.groupby("individual")["choice"].sum()
    assert (n_pilih == 1).all(), "Setiap individu harus punya tepat satu choice=1"
    assert df.duplicated(["individual", "mode"]).sum() == 0, "Duplikat (individual, mode)"

    # --- target: mode pada baris choice == 1 ---
    y = df[df["choice"] == 1].set_index("individual")["mode"].sort_index()

    # --- atribut per moda -> kolom terpisah ---
    wide = df.pivot(index="individual", columns="mode", values=ATTR_MODA)
    wide.columns = [f"{a}_m{m}" for a, m in wide.columns]

    # --- atribut individu: konstan di keempat baris, ambil sekali ---
    assert (df.groupby("individual")[ATTR_INDIVIDU].nunique() == 1).all().all(), \
        "hinc/psize harus konstan per individu"
    indiv = df.groupby("individual")[ATTR_INDIVIDU].first()

    X = wide.join(indiv).sort_index()[KOLOM_MENTAH]
    return X, y.loc[X.index], X.index


class FiturTurunan(BaseEstimator, TransformerMixin):
    """Membuat fitur baru dari kolom mentah. Tidak 'belajar' apa pun dari data
    (stateless), sehingga aman dari kebocoran train->test."""

    def fit(self, X, y=None):
        self.kolom_masuk_ = list(KOLOM_MENTAH)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        X = X[KOLOM_MENTAH]
        out = X.copy()
        for m in MODES:
            # waktu total perjalanan = waktu terminal + waktu di kendaraan
            out[f"waktu_total_m{m}"] = X[f"ttme_m{m}"] + X[f"invt_m{m}"]
        tot = out[[f"waktu_total_m{m}" for m in MODES]].to_numpy(dtype=float)
        biaya = X[[f"invc_m{m}" for m in MODES]].to_numpy(dtype=float)
        gc = X[[f"gc_m{m}" for m in MODES]].to_numpy(dtype=float)
        for i, m in enumerate(MODES):
            # keunggulan relatif moda m terhadap rata-rata alternatif lain
            out[f"sel_waktu_m{m}"] = tot[:, i] - np.delete(tot, i, axis=1).mean(axis=1)
            out[f"sel_biaya_m{m}"] = biaya[:, i] - np.delete(biaya, i, axis=1).mean(axis=1)
            out[f"sel_gc_m{m}"] = gc[:, i] - np.delete(gc, i, axis=1).mean(axis=1)
        # moda tercepat / termurah / gc terendah (kode 1-4)
        out["moda_tercepat"] = tot.argmin(axis=1) + 1
        out["moda_termurah"] = biaya.argmin(axis=1) + 1
        out["moda_gc_terendah"] = gc.argmin(axis=1) + 1
        # pendapatan per anggota rombongan; log untuk menjinakkan skewness
        out["hinc_per_orang"] = X["hinc"] / X["psize"].clip(lower=1)
        out["log_hinc"] = np.log1p(X["hinc"].clip(lower=0))
        out["rombongan_besar"] = (X["psize"] >= 3).astype(int)
        self.kolom_keluar_ = list(out.columns)
        return out


KOLOM_KATEGORIK = ["moda_tercepat", "moda_termurah", "moda_gc_terendah"]


def audit_data(df_long):
    """Ringkasan audit: duplikat, missing, nilai tidak wajar, tipe data."""
    df = _bersihkan_nama(df_long)
    num = ATTR_MODA + ATTR_INDIVIDU
    return {
        "bentuk": df.shape,
        "duplikat_baris": int(df.duplicated().sum()),
        "missing": df.isna().sum().to_dict(),
        "tipe_data": df.dtypes.astype(str).to_dict(),
        "negatif": {c: int((df[c] < 0).sum()) for c in num if c in df},
        "nol": {c: int((df[c] == 0).sum()) for c in num if c in df},
        "n_individu": int(df["individual"].nunique()),
    }
