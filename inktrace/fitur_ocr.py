import numpy as np

from .konfigurasi import KOLOM_OCR


class PembacaTeks:
    def __init__(self, bahasa=None):
        try:
            import easyocr
            import torch
        except ImportError:
            raise RuntimeError(
                "Pustaka pembaca teks (EasyOCR) tidak ditemukan."
            )
        self.pembaca = easyocr.Reader(bahasa or ["en", "id"], gpu=torch.cuda.is_available(), verbose=False)

    def baca(self, gambar):
        larik = np.array(gambar.convert("RGB"))[:, :, ::-1].copy()
        kotak = []
        for sudut, teks, keyakinan in self.pembaca.readtext(larik):
            titik = np.array(sudut, dtype=np.int32)
            x = int(titik[:, 0].min())
            y = int(titik[:, 1].min())
            lebar = int(titik[:, 0].max()) - x
            tinggi = int(titik[:, 1].max()) - y
            kotak.append({"kotak": (x, y, lebar, tinggi), "teks": teks, "keyakinan": float(keyakinan)})
        return kotak


def hitung_fitur_ocr(kotak):
    if not kotak:
        return {nama: 0.0 for nama in KOLOM_OCR}

    tinggi = np.array([item["kotak"][3] for item in kotak], dtype=np.float32)
    keyakinan = np.array([item["keyakinan"] for item in kotak], dtype=np.float32)
    rata_tinggi = float(tinggi.mean())

    posisi_y = np.array([item["kotak"][1] for item in kotak])
    selisih_y = np.abs(np.diff(posisi_y))
    wajar = selisih_y[selisih_y < rata_tinggi * 0.7]
    simpangan = float(wajar.mean()) if wajar.size else 0.0

    return {
        "jumlah_kotak": float(len(kotak)),
        "keyakinan_rata": float(keyakinan.mean()),
        "keyakinan_min": float(keyakinan.min()),
        "keyakinan_sebaran": float(keyakinan.std()),
        "cv_tinggi_teks": float(tinggi.std() / max(1.0, rata_tinggi)),
        "simpangan_garis_dasar": simpangan,
        "selisih_keyakinan": float(keyakinan.max() - keyakinan.min()),
    }
