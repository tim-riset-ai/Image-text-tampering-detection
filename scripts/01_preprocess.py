import io, os, sys
import pandas as pd
from PIL import Image, ImageChops

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
MAX_SIDE = 1024
SAVE_Q = 95
ELA_Q = 90
ELA_SCALE = 20
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def stems(folder):
    return {os.path.splitext(f)[0]: f for f in os.listdir(folder)
            if os.path.splitext(f)[1].lower() in EXTS}


def process(src, dst_img, dst_ela):
    im = Image.open(src).convert("RGB")
    s = MAX_SIDE / max(im.size)
    if s < 1:
        im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    im.save(dst_img, "JPEG", quality=SAVE_Q)           # pipeline identik utk kedua kelas
    ref = Image.open(dst_img).convert("RGB")
    buf = io.BytesIO(); ref.save(buf, "JPEG", quality=ELA_Q); buf.seek(0)
    diff = ImageChops.difference(ref, Image.open(buf).convert("RGB"))
    diff = diff.point(lambda v: min(255, v * ELA_SCALE))
    diff.save(dst_ela, "PNG")


def main():
    ori, edi = stems(os.path.join(DATA, "ori")), stems(os.path.join(DATA, "edited"))
    pairs = sorted(set(ori) & set(edi))
    only = (set(ori) ^ set(edi))
    if only:
        print(f"[PERINGATAN] {len(only)} file tidak punya pasangan, dilewati: {sorted(only)[:5]}...")
    if not pairs:
        sys.exit("Tidak ada pasangan. Pastikan nama file di data/ori dan data/edited sama.")
    rows = []
    for cls, label, table in (("ori", 0, ori), ("edited", 1, edi)):
        for d in ("processed", "ela"):
            os.makedirs(os.path.join(DATA, d, cls), exist_ok=True)
        for name in pairs:
            src = os.path.join(DATA, cls, table[name])
            img = os.path.join(DATA, "processed", cls, name + ".jpg")
            ela = os.path.join(DATA, "ela", cls, name + ".png")
            process(src, img, ela)
            rows.append({"name": name, "group": name, "label": label,
                         "image": os.path.relpath(img, ROOT), "ela": os.path.relpath(ela, ROOT)})
    pd.DataFrame(rows).to_csv(os.path.join(DATA, "labels.csv"), index=False)
    print(f"Selesai: {len(pairs)} pasangan -> {len(rows)} gambar. labels.csv dibuat.")


if __name__ == "__main__":
    main()