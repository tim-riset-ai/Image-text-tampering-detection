import os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import ELAProcessor, OCRFeatureExtractor

def main():
    df = pd.read_csv(os.path.join(ROOT, "data", "labels.csv"))
    ocr, ela = OCRFeatureExtractor(), ELAProcessor(quality=90, scale=20)
    rows = []
    for i, r in df.iterrows():
        path = os.path.join(ROOT, r["image"])
        boxes = ocr.detect_text_boxes(path)
        om = ocr.compute_ocr_metrics(boxes)
        _, em = ela.compute_ela(path, text_boxes=boxes)
        confs = np.array([b.get("confidence", 0) for b in boxes]) if boxes else np.array([0.0])
        rows.append({
            "name": r["name"], "label": r["label"],
            "n_boxes": len(boxes), "conf_mean": confs.mean(), "conf_min": confs.min(),
            "conf_std": confs.std(), "height_cv": om["font_height_cv"],
            "baseline_jitter": om["baseline_jitter"], "conf_disparity": om["confidence_disparity"],
            "stream2_ocr_score": om["stream2_ocr_score"],
            "ela_mean": em["mean_error"], "ela_std": em["std_error"],
            "ela_box_cv": em["text_boxes_ela_cv"], "n_suspicious": em["suspicious_boxes_detected"],
            "stream1_ela_score": em["stream1_ela_score"],
        })
        print(f"[{i+1}/{len(df)}] {r['name']} ({r['label']}) boxes={len(boxes)}")
    os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "outputs", "features.csv"), index=False)
    print("features.csv tersimpan di outputs/")

if __name__ == "__main__":
    main()