"""Uji model (cnn_final.pt) pada dataset eksternal TANPA melatih di sana (default: Tampered-IC13).
Pakai:  python scripts/06_eval_external.py            (butuh data_public/ic13_manifest.csv dari 00_import_ic13.py)
Metrik utama: ROC-AUC dan balanced accuracy (kelas tidak seimbang, akurasi biasa menyesatkan).
Dibandingkan dengan MODEL KONTROL yang hanya melihat ukuran/kompresi gambar."""
import argparse, importlib.util, os
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from torchvision import models, transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("prep", os.path.join(ROOT, "scripts", "01_preprocess.py"))
prep = importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)
tf = transforms.Compose([transforms.Resize((320, 320)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(ROOT, "data_public", "ic13_manifest.csv"))
    ap.add_argument("--tag", default="ic13")
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    d = pd.read_csv(a.manifest)
    m = models.mobilenet_v2(weights=None)
    m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 1))
    m.load_state_dict(torch.load(os.path.join(ROOT, "outputs", "cnn_final.pt"), map_location="cpu")); m.eval()
    pd_img, pd_ela = (os.path.join(ROOT, "data_public", x, a.tag) for x in ("processed", "ela"))
    os.makedirs(pd_img, exist_ok=True); os.makedirs(pd_ela, exist_ok=True)
    probs = []
    for i, r in d.iterrows():
        ip, ep = os.path.join(pd_img, r["name"] + ".jpg"), os.path.join(pd_ela, r["name"] + ".png")
        if not os.path.exists(ep):
            prep.process(os.path.join(ROOT, r["image"]), ip, ep)       # perlakuan identik dgn data latih
        with torch.no_grad():
            probs.append(torch.sigmoid(m(tf(Image.open(ep).convert("RGB")).unsqueeze(0)).squeeze()).item())
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(d)}")
    d["cnn_prob"] = probs
    y, p = d["label"].values, d["cnn_prob"].values
    pred = (p >= a.threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    X = d[["w", "h", "bpp", "qt00"]].fillna(-1).values if "qt00" in d else d[["w", "h"]].values
    k = max(2, min(5, int(np.bincount(y).min())))
    cp = cross_val_predict(RandomForestClassifier(300, random_state=0, class_weight="balanced"), X, y,
                           cv=StratifiedKFold(k, shuffle=True, random_state=0), method="predict_proba")[:, 1]

    res = pd.DataFrame([
        {"Model": "CNN (dilatih di data sendiri)", "AUC": roc_auc_score(y, p),
         "BalAcc": balanced_accuracy_score(y, pred), "Acc": accuracy_score(y, pred),
         "Precision": precision_score(y, pred, zero_division=0), "Recall": recall_score(y, pred),
         "F1": f1_score(y, pred)},
        {"Model": "KONTROL (hanya ukuran/kompresi)", "AUC": roc_auc_score(y, cp),
         "BalAcc": balanced_accuracy_score(y, (cp >= 0.5).astype(int)), "Acc": accuracy_score(y, (cp >= 0.5).astype(int)),
         "Precision": precision_score(y, (cp >= 0.5).astype(int), zero_division=0),
         "Recall": recall_score(y, (cp >= 0.5).astype(int)), "F1": f1_score(y, (cp >= 0.5).astype(int))},
    ])
    pd.set_option("display.width", 200)
    print(f"\nData: {len(d)} gambar | asli={int((y==0).sum())} palsu={int((y==1).sum())} "
          f"| tebak-semua-palsu: Acc={max(np.mean(y), 1-np.mean(y)):.2f}, BalAcc=0.50")
    print(res.round(3).to_string(index=False))
    print(f"CNN confusion @thr={a.threshold}: TP={tp} FP={fp} FN={fn} TN={tn}  (spesifisitas asli = {tn/max(1,tn+fp):.2f})")
    if res.loc[0, "AUC"] < res.loc[1, "AUC"] + 0.05:
        print("\n[CATATAN] AUC CNN tidak jelas lebih baik daripada kontrol ukuran/kompresi -> "
              "belum bisa diklaim bahwa model mendeteksi timpaan pada domain ini.")
    os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
    d.to_csv(os.path.join(ROOT, "outputs", f"ext_{a.tag}_predictions.csv"), index=False)
    res.to_csv(os.path.join(ROOT, "outputs", f"ext_{a.tag}_hasil.csv"), index=False)


if __name__ == "__main__":
    main()