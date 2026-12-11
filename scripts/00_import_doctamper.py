"""Impor SUBSET DocTamper (format LMDB .mdb) -> gambar + manifest.csv. Butuh: pip install lmdb

Struktur kunci LMDB (dari vizlmdb.py/cvtlmdb.py resmi): 'num-samples', 'image-%09d', 'label-%09d' (mask piksel).
CATATAN: cvtlmdb.py resmi punya bug (len(nSamples) padahal int) sehingga crash; skrip ini sudah memperbaikinya
dan hanya mengekspor sampel acak (tidak seluruh 170 ribu).

Pakai:  python scripts/00_import_doctamper.py --input C:\\path\\DocTamperV1-FCD --n 500
        (--input = folder yang berisi data.mdb dan lock.mdb)
Label: 1 bila mask punya piksel timpaan, 0 bila mask kosong. DocTamper umumnya TIDAK berisi gambar asli
(lihat peringatan di akhir). Gambar disimpan apa adanya (byte asli), tidak dikodekan ulang.
"""
import argparse, io, os
import cv2, lmdb, numpy as np, pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--n", type=int, default=500, help="jumlah sampel acak yang diekspor")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-masks", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tag = os.path.basename(os.path.normpath(a.input))
    out = a.out or os.path.join(ROOT, "data_public", "doctamper", tag)
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    if a.save_masks:
        os.makedirs(os.path.join(out, "masks"), exist_ok=True)

    env = lmdb.open(a.input, readonly=True, lock=False, readahead=False, meminit=False)
    rows = []
    with env.begin(write=False) as txn:
        total = int(txn.get(b"num-samples"))
        idxs = np.random.default_rng(a.seed).choice(total, size=min(a.n, total), replace=False)
        for k, i in enumerate(sorted(idxs)):
            ib = txn.get(("image-%09d" % i).encode())
            lb = txn.get(("label-%09d" % i).encode())
            if ib is None or lb is None:
                continue
            im = Image.open(io.BytesIO(ib)); fmt = (im.format or "PNG").lower()
            ext = "jpg" if fmt in ("jpeg", "jpg") else fmt
            path = os.path.join(out, "images", f"{i}.{ext}")
            with open(path, "wb") as f:
                f.write(ib)                                  # byte asli, tanpa re-encode
            mask = cv2.imdecode(np.frombuffer(lb, dtype=np.uint8), 0)
            m = (mask != 0) if mask is not None else np.zeros((im.height, im.width), bool)
            if a.save_masks and mask is not None:
                cv2.imwrite(os.path.join(out, "masks", f"{i}.png"), (m * 255).astype(np.uint8))
            rows.append({"name": f"dt_{tag}_{i}", "group": f"dt_{tag}_{i}", "label": int(m.any()),
                         "image": os.path.relpath(path, ROOT), "source": f"doctamper_{tag}",
                         "tamper_ratio": float(m.mean()), "w": im.width, "h": im.height, "fmt": fmt})
            if (k + 1) % 100 == 0:
                print(f"  {k+1} sampel diekspor...")
    d = pd.DataFrame(rows)
    mp = os.path.join(ROOT, "data_public", f"doctamper_{tag}_manifest.csv")
    d.to_csv(mp, index=False)
    print(f"\nDiekspor: {len(d)} dari {total} sampel | format asli: {d['fmt'].value_counts().to_dict()}")
    print(d["label"].value_counts().rename({0: "asli(0)", 1: "dimanipulasi(1)"}).to_string())
    print(f"Median luas area timpaan: {d['tamper_ratio'].median():.4f} dari luas gambar")
    if d["label"].nunique() == 1:
        print("\n[PERINGATAN] Semua sampel berlabel 1 (tidak ada gambar asli). Jangan dicampur dengan gambar asli "
              "dari sumber lain tanpa kontrol shortcut: model bisa belajar 'sumber', bukan 'timpaan'.")
    print(f"Manifest: {mp}")


if __name__ == "__main__":
    main()