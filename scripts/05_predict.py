"""Langkah 5: uji gambar dengan model yang sudah dilatih.
Pakai:  python scripts/05_predict.py data/edited/001.jpg
        python scripts/05_predict.py data/ori          (satu folder)
Butuh: outputs/cnn_final.pt (langkah 3) dan outputs/fusion_final.joblib (langkah 4).
CATATAN: gambar dari dataset training TIDAK mewakili akurasi sebenarnya (model pernah melihatnya).
Untuk angka akurasi yang jujur lihat hasil_evaluasi.csv (cross-validation)."""
import importlib.util, os, sys
import joblib, numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from torchvision import models, transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import ELAProcessor, OCRFeatureExtractor

# pakai ulang fungsi process() dari langkah 1 supaya perlakuan gambar IDENTIK dengan saat training
spec = importlib.util.spec_from_file_location("prep", os.path.join(ROOT, "scripts", "01_preprocess.py"))
prep = importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
tf = transforms.Compose([transforms.Resize((320, 320)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def load_cnn():
    m = models.mobilenet_v2(weights=None)
    m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 1))
    m.load_state_dict(torch.load(os.path.join(ROOT, "outputs", "cnn_final.pt"), map_location="cpu"))
    return m.eval()


def list_images(args):
    out = []
    for a in args:
        if os.path.isdir(a):
            out += [os.path.join(a, f) for f in sorted(os.listdir(a)) if os.path.splitext(f)[1].lower() in EXTS]
        else:
            out.append(a)
    return out


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    cnn = load_cnn()
    fus = joblib.load(os.path.join(ROOT, "outputs", "fusion_final.joblib"))
    ocr, ela = OCRFeatureExtractor(), ELAProcessor(quality=90, scale=20)
    tmp = os.path.join(ROOT, "outputs", "_tmp"); os.makedirs(tmp, exist_ok=True)
    os.makedirs(os.path.join(ROOT, "outputs", "predict_ela"), exist_ok=True)
    rows = []
    for path in list_images(args):
        name = os.path.splitext(os.path.basename(path))[0]
        img_p, ela_p = os.path.join(tmp, name + ".jpg"), os.path.join(ROOT, "outputs", "predict_ela", name + ".png")
        prep.process(path, img_p, ela_p)                                   # sama seperti langkah 1
        with torch.no_grad():
            cnn_prob = torch.sigmoid(cnn(tf(Image.open(ela_p).convert("RGB")).unsqueeze(0)).squeeze()).item()
        boxes = ocr.detect_text_boxes(img_p)                               # sama seperti langkah 2
        om = ocr.compute_ocr_metrics(boxes)
        _, em = ela.compute_ela(img_p, text_boxes=boxes)
        confs = np.array([b.get("confidence", 0) for b in boxes]) if boxes else np.array([0.0])
        feat = {"cnn_prob": cnn_prob, "n_boxes": len(boxes), "conf_mean": confs.mean(), "conf_min": confs.min(),
                "conf_std": confs.std(), "height_cv": om["font_height_cv"], "baseline_jitter": om["baseline_jitter"],
                "conf_disparity": om["confidence_disparity"], "ela_mean": em["mean_error"], "ela_std": em["std_error"],
                "ela_box_cv": em["text_boxes_ela_cv"], "n_suspicious": em["suspicious_boxes_detected"]}
        X = pd.DataFrame([feat])[fus["cols"]].values
        p_fus = float(fus["model"].predict_proba(X)[0, 1])
        true = "ori" if f"{os.sep}ori{os.sep}" in os.path.abspath(path) else "edited" if f"{os.sep}edited{os.sep}" in os.path.abspath(path) else "-"
        rows.append({"file": os.path.basename(path), "label_folder": true, "CNN": round(cnn_prob, 3),
                     "Fusi": round(p_fus, 3), "Vonis": "DIMANIPULASI" if p_fus >= 0.5 else "ASLI"})
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nPeta ELA tersimpan di outputs/predict_ela/")


if __name__ == "__main__":
    main()