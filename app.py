"""app.py - Aplikasi Streamlit prediksi pilihan moda (Kasus 9)."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from fitur import ATTR_MODA, MODES  # noqa: F401  (FiturTurunan perlu ter-import untuk joblib)

MODEL_PATH = Path(__file__).resolve().parent / "models" / "model_moda.joblib"

st.set_page_config(page_title="Prediksi Moda Transportasi", layout="wide")
st.title("Prediksi Pilihan Moda Transportasi")
st.caption("Survei perjalanan non-bisnis Sydney–Canberra–Melbourne (1987)")


@st.cache_resource
def muat():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error("Model belum ada. Jalankan `python latih.py` terlebih dahulu.")
    st.stop()

meta = muat()
model, kelas = meta["pipeline"], meta["kelas"]
ringkas = meta["ringkasan_input"]

tab1, tab2 = st.tabs(["Prediksi", "Evaluasi model"])

with tab1:
    st.markdown(
        "Isi atribut untuk **setiap** alternatif moda (data dikirim sebagai satu baris "
        "per individu, bukan empat baris). Kode moda 1–4 mengikuti dataset; arti kodenya "
        "tidak dijelaskan oleh dokumentasi sumber.")
    nilai = {}
    cols = st.columns(len(MODES))
    for col, m in zip(cols, MODES):
        with col:
            st.subheader(f"Moda {m}")
            for a, label in [("ttme", "Waktu terminal (ttme)"), ("invc", "Biaya kendaraan (invc)"),
                             ("invt", "Waktu di kendaraan (invt)"), ("gc", "Biaya gabungan (gc)")]:
                key = f"{a}_m{m}"
                nilai[key] = st.number_input(label, min_value=0.0, key=key,
                                             value=float(ringkas[key]["50%"]))
    c1, c2 = st.columns(2)
    nilai["hinc"] = c1.number_input("Pendapatan rumah tangga (hinc)", min_value=0.0,
                                    value=float(ringkas["hinc"]["50%"]))
    nilai["psize"] = c2.number_input("Ukuran rombongan (psize)", min_value=1.0, step=1.0,
                                     value=float(max(1, ringkas["psize"]["50%"])))

    if st.button("Prediksi", type="primary"):
        x = pd.DataFrame([nilai])[meta["kolom_mentah"]]
        proba = model.predict_proba(x)[0]
        pred = kelas[int(proba.argmax())]
        st.success(f"Prediksi moda: **{meta['label_moda'][pred]}** (probabilitas {proba.max():.1%})")
        st.bar_chart(pd.Series(proba, index=[meta["label_moda"][k] for k in kelas], name="Probabilitas"))
        st.dataframe(pd.DataFrame({"Moda": [meta["label_moda"][k] for k in kelas],
                                   "Probabilitas": proba.round(4)}), hide_index=True)

with tab2:
    mt = meta["metrik_test"]
    st.write(f"Model terpilih (cross-validation di data train): **{meta['model_name']}**")
    a, b, c = st.columns(3)
    a.metric("Akurasi (test)", f"{mt['accuracy']:.3f}")
    b.metric("F1 macro (test)", f"{mt['f1_macro']:.3f}")
    c.metric("Jumlah data test", mt["n_test"])
    st.subheader("Confusion matrix (baris = aktual, kolom = prediksi)")
    lab = [meta["label_moda"][k] for k in kelas]
    st.dataframe(pd.DataFrame(mt["confusion_matrix"], index=lab, columns=lab))
    st.subheader("Precision / recall / F1 per kelas")
    rep = pd.DataFrame({meta["label_moda"][k]: mt["report"][str(k)] for k in kelas}).T
    st.dataframe(rep.round(3))
    st.subheader("Hasil cross-validation (F1 macro, data train)")
    st.dataframe(pd.DataFrame(meta["hasil_cv"]).T.round(3))
    st.subheader("Distribusi kelas")
    st.bar_chart(pd.Series({lab[i]: meta["distribusi_kelas"][k] for i, k in enumerate(kelas)}))
