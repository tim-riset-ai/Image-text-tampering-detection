import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .konfigurasi import BENIH_ACAK


def model_fusi():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))


def model_hutan():
    return RandomForestClassifier(300, random_state=BENIH_ACAK, class_weight="balanced")


def hitung_metrik(label, prediksi):
    tn, fp, fn, tp = confusion_matrix(label, prediksi, labels=[0, 1]).ravel()
    return {
        "Akurasi": accuracy_score(label, prediksi),
        "Presisi": precision_score(label, prediksi, zero_division=0),
        "Recall": recall_score(label, prediksi, zero_division=0),
        "F1": f1_score(label, prediksi, zero_division=0),
        "Dimanipulasi terdeteksi": int(tp),
        "Asli salah dicurigai": int(fp),
        "Dimanipulasi terlewat": int(fn),
        "Asli terkonfirmasi": int(tn),
    }


def susun_tabel(label, kumpulan_prediksi):
    baris = []
    for nama, prediksi in kumpulan_prediksi.items():
        baris.append({"Metode": nama, **hitung_metrik(label, prediksi)})
    return pd.DataFrame(baris)


def cetak_tabel(tabel):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(tabel.round(3).to_string(index=False))
