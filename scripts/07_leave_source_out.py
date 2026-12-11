"""Uji generalisasi antar-SUMBER: latih di semua sumber kecuali satu, uji di sumber yang disisihkan.
Menjawab: "apakah model belajar timpaan, atau hanya 'tanda tangan' aplikasi/orang/sumber tertentu?"
Contoh sumber: meme_canva, meme_affinity, sosmed, nota_hp, ... (satu pasangan = satu sumber).

Langkah:
  1) python scripts/07_leave_source_out.py --make-template   -> membuat data/sources.csv (kolom name,source kosong)
  2) isi kolom `source` di data/sources.csv (name = nama file tanpa ekstensi, sama dgn di data/ori)
  3) python scripts/07_leave_source_out.py
"""
import argparse, importlib.util, os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "sources.csv")


def geo(p):
    from PIL import Image
    pa = os.path.join(ROOT, p); w, h = Image.open(pa).size
    return pd.Series({"w": w, "h": h, "aspect": w / h, "bpp": os.path.getsize(pa) / (w * h)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-template", action="store_true")
    ap.add_argument("--oof-only", action="store_true", help="hanya tampilkan akurasi per-sumber dari outputs/oof_cnn.csv (cepat, tanpa training)")
    a = ap.parse_args()
    lab = pd.read_csv(os.path.join(ROOT, "data", "labels.csv"), dtype={"name": str, "group": str})
    if a.make_template:
        t = pd.DataFrame({"name": sorted(lab["group"].unique()), "source": ""})
        t.to_csv(SRC, index=False)
        print(f"Template dibuat: {SRC} ({len(t)} pasangan). Isi kolom 'source', lalu jalankan ulang tanpa --make-template.")
        return
    if not os.path.exists(SRC):
        sys.exit("data/sources.csv belum ada. Jalankan dulu dengan --make-template.")
    s = pd.read_csv(SRC, dtype=str).fillna("")
    d = lab.merge(s.rename(columns={"name": "group"}), on="group", how="left")
    miss = d[d["source"].fillna("") == ""]["group"].unique()
    if len(miss):
        sys.exit(f"{len(miss)} pasangan belum punya sumber, contoh: {list(miss[:5])}")
    print("Jumlah pasangan per sumber:\n", d.drop_duplicates("group")["source"].value_counts().to_string(), "\n")
    if d["source"].nunique() < 2:
        sys.exit("Butuh minimal 2 sumber berbeda.")

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

    # (a) rincian per-sumber dari prediksi out-of-fold langkah 03 (tanpa training ulang)
    oof_p = os.path.join(ROOT, "outputs", "oof_cnn.csv")
    if os.path.exists(oof_p):
        norm = lambda x: str(x).lstrip("0") or "0"
        o = pd.read_csv(oof_p, dtype={"name": str, "group": str}); o["k"] = o["group"].map(norm)
        s2 = s.assign(k=s["name"].map(norm))[["k", "source"]].drop_duplicates("k")
        o = o.merge(s2, on="k", how="left")
        r = []
        for src, g in o.groupby("source"):
            y, p = g["label"].values, g["cnn_prob"].values
            r.append({"Sumber": src, "n": len(g), "Acc": accuracy_score(y, p >= .5),
                      "BalAcc": balanced_accuracy_score(y, p >= .5),
                      "AUC": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan})
        print("CNN out-of-fold (campuran semua sumber) PER SUMBER:\n", pd.DataFrame(r).round(3).to_string(index=False), "\n")
    if a.oof_only:
        return
    # impor berat (torch) baru di sini, supaya --make-template tidak memerlukannya
    spec = importlib.util.spec_from_file_location("cnn03", os.path.join(ROOT, "scripts", "03_train_cnn_cv.py"))
    cnn = importlib.util.module_from_spec(spec); spec.loader.exec_module(cnn)

    d = pd.concat([d, d["image"].apply(geo)], axis=1)
    rows = []
    for src in sorted(d["source"].unique()):
        tr, te = d[d["source"] != src].reset_index(drop=True), d[d["source"] == src].reset_index(drop=True)
        if te["label"].nunique() < 2 or len(tr) < 20:
            print(f"[lewati] {src}: kelas tidak lengkap atau data latih terlalu sedikit"); continue
        print(f"== Uji di sumber '{src}' (n={len(te)}), latih di {len(tr)} gambar sumber lain ==")
        m = cnn.train(tr)
        p = cnn.predict(m, te)
        ctl = RandomForestClassifier(300, random_state=0, class_weight="balanced").fit(
            tr[["w", "h", "aspect", "bpp"]].values, tr["label"].values)
        cp = ctl.predict_proba(te[["w", "h", "aspect", "bpp"]].values)[:, 1]
        y = te["label"].values
        rows.append({"Sumber diuji": src, "n": len(te),
                     "CNN AUC": roc_auc_score(y, p), "CNN BalAcc": balanced_accuracy_score(y, (p >= .5).astype(int)),
                     "Kontrol AUC": roc_auc_score(y, cp), "Kontrol BalAcc": balanced_accuracy_score(y, (cp >= .5).astype(int))})
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n", res.round(3).to_string(index=False))
    os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
    res.to_csv(os.path.join(ROOT, "outputs", "hasil_leave_source_out.csv"), index=False)
    print("\nBaca: AUC CNN ~0,5 di sumber yang disisihkan = model belum belajar timpaan yang berlaku umum "
          "(hanya mengenali sumber yang dilatih). Bandingkan dengan Kontrol.")


if __name__ == "__main__":
    main()