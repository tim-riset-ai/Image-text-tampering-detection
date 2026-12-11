"""Langkah 4: bandingkan 4 skenario sesuai proposal, fold CV yang sama (per-pasangan).
(1) Heuristik awal InkTrace (rumus buatan tangan)  (2) CNN saja  (3) OCR saja  (4) Gabungan (fusi)"""
import os
import joblib
import numpy as np, pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OCR_COLS = ["n_boxes", "conf_mean", "conf_min", "conf_std", "height_cv", "baseline_jitter", "conf_disparity"]
ELA_COLS = ["ela_mean", "ela_std", "ela_box_cv", "n_suspicious"]

def main():
    f = pd.read_csv(os.path.join(ROOT, "outputs", "features.csv"))
    c = pd.read_csv(os.path.join(ROOT, "outputs", "oof_cnn.csv"))
    d = f.merge(c[["name", "label", "group", "cnn_prob"]], on=["name", "label"])
    lab = pd.read_csv(os.path.join(ROOT, "data", "labels.csv"))[["name", "label", "image"]]
    d = d.merge(lab, on=["name", "label"])
    # Kontrol anti-shortcut: hanya ukuran/bentuk gambar, TANPA melihat isi teks/timpaan
    def geo(p):
        pa = os.path.join(ROOT, p); w, h = Image.open(pa).size
        return pd.Series({"w": w, "h": h, "aspect": w / h, "bpp": os.path.getsize(pa) / (w * h)})
    d = pd.concat([d, d["image"].apply(geo)], axis=1)
    y, g = d["label"].values, d["group"].values
    cv = GroupKFold(5)
    cvp = lambda model, X: cross_val_predict(model, X, y, cv=cv, groups=g)
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    rf = lambda: RandomForestClassifier(300, random_state=42, class_weight="balanced")

    preds = {
        "1. Heuristik InkTrace awal (ELA 55% + OCR 45%)":
            ((0.55 * d["stream1_ela_score"] + 0.45 * d["stream2_ocr_score"]) >= 0.40).astype(int).values,
        "2. CNN saja (peta ELA)": (d["cnn_prob"] >= 0.5).astype(int).values,
        "3. OCR saja (fitur OCR + RF)": cvp(rf(), d[OCR_COLS].values),
        "4. Gabungan CNN + OCR (fusi LogReg)": cvp(lr(), d[["cnn_prob"] + OCR_COLS + ELA_COLS].values),
        "K. KONTROL: hanya ukuran gambar (harusnya ~50%)": cvp(rf(), d[["w", "h", "aspect", "bpp"]].values),
    }
    rows = []
    for name, p in preds.items():
        tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
        rows.append({"Metode": name, "Accuracy": accuracy_score(y, p), "Precision": precision_score(y, p, zero_division=0),
                     "Recall": recall_score(y, p), "F1": f1_score(y, p), "TP": tp, "FP": fp, "FN": fn, "TN": tn})
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 60)
    print(res.round(3).to_string(index=False))
    res.to_csv(os.path.join(ROOT, "outputs", "hasil_evaluasi.csv"), index=False)
    kontrol = res.iloc[-1]["Accuracy"]
    if kontrol > 0.65:
        print(f"\n[PERINGATAN] Model kontrol (hanya ukuran gambar) akurasi {kontrol:.2f}: dataset kemungkinan bocor "
              "lewat perbedaan ukuran/kompresi. Hasil 2-4 belum bisa dipercaya sebagai deteksi timpaan.")
    # Simpan model fusi final (dilatih pada semua data) untuk dipakai 05_predict.py
    cols = ["cnn_prob"] + OCR_COLS + ELA_COLS
    final = lr().fit(d[cols].values, y)
    joblib.dump({"model": final, "cols": cols}, os.path.join(ROOT, "outputs", "fusion_final.joblib"))
    print("Model fusi final tersimpan: outputs/fusion_final.joblib")

if __name__ == "__main__":
    main()