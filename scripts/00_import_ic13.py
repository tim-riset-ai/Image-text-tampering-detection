"""Impor Tampered-IC13 -> data_public/ic13_manifest.csv (label tingkat-gambar) + cek kebocoran (shortcut).

Taruh folder hasil ekstrak (yang isinya train_img, train_gt, test_img, test_gt) di data_public/ic13
(folder __MACOSX boleh dihapus, tidak dipakai).
Pakai:  python scripts/00_import_ic13.py            (default: data_public/ic13)
        python scripts/00_import_ic13.py --src "C:\\path\\Tampered-IC13\\Tampered-IC13"
Label gambar: 1 (dimanipulasi) bila ada kotak berkelas 2 di anotasi, 0 (asli) bila tidak ada.
"""
import argparse, os, re
import numpy as np, pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTS = {".jpg", ".jpeg", ".png"}


def num(stem):
    m = re.findall(r"\d+", stem)
    return m[-1] if m else None


def read_gt(path):
    n_fake = n_real = 0
    with open(path, "r", encoding="utf-8-sig", errors="ignore") as f:
        for line in f:
            parts = [p.strip() for p in line.strip().split(",") if p.strip() != ""]
            if len(parts) < 5:
                continue
            cls = parts[4] if len(parts) == 5 else parts[-1]
            if cls == "2": n_fake += 1
            elif cls == "1": n_real += 1
    return n_fake, n_real


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "data_public", "ic13"))
    a = ap.parse_args()
    rows, missing = [], []
    for split in ("train", "test"):
        imgd, gtd = os.path.join(a.src, f"{split}_img"), os.path.join(a.src, f"{split}_gt")
        if not (os.path.isdir(imgd) and os.path.isdir(gtd)):
            print(f"[PERINGATAN] folder {split}_img / {split}_gt tidak ditemukan di {a.src}"); continue
        gts = {num(os.path.splitext(f)[0]): os.path.join(gtd, f) for f in os.listdir(gtd)
               if f.lower().endswith(".txt") and not f.startswith("._")}
        for f in sorted(os.listdir(imgd)):
            stem, ext = os.path.splitext(f)
            if ext.lower() not in EXTS or f.startswith("._"):
                continue
            g = gts.get(num(stem))
            if g is None:
                missing.append(f"{split}/{f}"); continue
            nf, nr = read_gt(g)
            p = os.path.join(imgd, f)
            im = Image.open(p); w, h = im.size
            qt = getattr(im, "quantization", None) or {}
            qt00 = qt.get(0, [np.nan])[0] if qt else np.nan
            size = os.path.getsize(p)
            rows.append({"name": f"ic13_{split}_{stem}", "group": f"ic13_{split}_{stem}", "label": int(nf > 0),
                         "image": os.path.relpath(p, ROOT), "source": "ic13", "split": split,
                         "n_fake": nf, "n_real": nr, "w": w, "h": h, "bytes": size,
                         "bpp": size / (w * h), "qt00": qt00})
    if not rows:
        raise SystemExit("Tidak ada gambar terimpor. Cek path --src.")
    d = pd.DataFrame(rows)
    out = os.path.join(ROOT, "data_public", "ic13_manifest.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    d.to_csv(out, index=False)
    print(f"\nGambar terimpor: {len(d)}  | tanpa anotasi: {len(missing)} {missing[:3]}")
    print(d.groupby(["split", "label"]).size().unstack(fill_value=0).rename(columns={0: "asli(0)", 1: "palsu(1)"}))
    print("\nRingkasan per kelas (median):")
    print(d.groupby("label")[["w", "h", "bytes", "bpp", "qt00"]].median().round(3))
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import cross_val_score, StratifiedKFold
        X = d[["w", "h", "bpp", "qt00"]].fillna(-1).values
        y = d["label"].values
        k = min(5, int(np.bincount(y).min()))
        if k >= 2:
            acc = cross_val_score(RandomForestClassifier(300, random_state=0), X, y,
                                  cv=StratifiedKFold(k, shuffle=True, random_state=0)).mean()
            maj = max(np.mean(y), 1 - np.mean(y))
            print(f"\nKONTROL shortcut (hanya ukuran/kompresi): akurasi {acc:.2f} vs tebak-kelas-terbanyak {maj:.2f}")
            if acc > maj + 0.10:
                print("[PERINGATAN] ukuran/kompresi bisa membedakan kelas -> jangan percaya akurasi model pada dataset ini apa adanya.")
    except ImportError:
        print("(scikit-learn belum terpasang, kontrol shortcut dilewati)")
    print(f"\nManifest tersimpan: {out}")


if __name__ == "__main__":
    main()