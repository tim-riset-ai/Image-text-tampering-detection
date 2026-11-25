# src/ela_processor.py
import io
import numpy as np
from PIL import Image, ImageChops, ImageEnhance


class ELAProcessor:
    """
    Error Level Analysis (ELA) Processor
    Mendeteksi anomali level kompresi JPEG pada gambar dokumen.
    Ketika suatu teks ditimpa atau diganti, area teks baru tersebut menyisakan
    tingkat error kompresi yang berbeda dibanding teks-teks lain pada dokumen.
    """

    def __init__(self, quality: int = 90, scale: int = 15):
        self.quality = quality
        self.scale = scale

    def compute_ela(self, image_input, text_boxes=None):
        """
        Menghitung peta ELA dan menganalisis konsistensi error kompresi antar teks.
        """
        if isinstance(image_input, str):
            original = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, Image.Image):
            original = image_input.convert("RGB")
        else:
            raise ValueError("Input harus berupa file path atau PIL.Image.")

        # Re-save ke buffer dengan kualitas JPEG
        buffer = io.BytesIO()
        original.save(buffer, format="JPEG", quality=self.quality)
        buffer.seek(0)
        resaved = Image.open(buffer)

        # Selisih absolut
        diff = ImageChops.difference(original, resaved)

        extrema = diff.getextrema()
        max_diff = max([ex[1] for ex in extrema]) if extrema else 1
        scale_factor = self.scale if max_diff == 0 else min(self.scale, 255.0 / max(1, max_diff))
        enhanced_diff = ImageEnhance.Brightness(diff).enhance(scale_factor)

        diff_arr = np.array(diff, dtype=np.float32)
        mean_error = float(np.mean(diff_arr))
        max_error = float(np.max(diff_arr))
        std_error = float(np.std(diff_arr))

        # Analisis ELA spesifik pada setiap kotak teks (RoI Text Level)
        suspicious_boxes = []
        box_ela_scores = []

        if text_boxes and len(text_boxes) > 0:
            for b in text_boxes:
                x, y, w, h = b["bbox"]
                # Ambil crop error pada koordinat box teks
                box_patch = diff_arr[y : y + h, x : x + w]
                if box_patch.size > 0:
                    box_ela = float(np.mean(box_patch))
                else:
                    box_ela = 0.0
                box_ela_scores.append(box_ela)

            box_ela_scores = np.array(box_ela_scores, dtype=np.float32)
            mean_box_ela = float(np.mean(box_ela_scores))
            std_box_ela = float(np.std(box_ela_scores))
            cv_box_ela = float(std_box_ela / max(0.1, mean_box_ela))

            # Deteksi teks yang error-nya menyimpang signifikan dari rata-rata dokumen
            for idx, (b, b_score) in enumerate(zip(text_boxes, box_ela_scores)):
                ratio_to_mean = float(b_score / max(0.1, mean_box_ela))
                if (ratio_to_mean > 1.35 or ratio_to_mean < 0.65) and abs(b_score - mean_box_ela) > 0.25:
                    suspicious_boxes.append({
                        "box_index": idx,
                        "bbox": b["bbox"],
                        "text": b.get("text", ""),
                        "ela_error": round(float(b_score), 2),
                        "deviation_factor": round(ratio_to_mean, 2)
                    })

            # Skor ELA Alur 1 ditentukan dari inkonsistensi ELA antar teks
            norm_cv_score = min(1.0, cv_box_ela / 0.25)
            ela_score = min(1.0, max(0.05, (norm_cv_score * 0.6) + (len(suspicious_boxes) * 0.25)))
        else:
            # Fallback jika tidak ada data text box: gunakan global variance
            ela_score = min(1.0, (std_error / 15.0))
            cv_box_ela = 0.0

        metrics = {
            "mean_error": round(mean_error, 2),
            "max_error": round(max_error, 2),
            "std_error": round(std_error, 2),
            "text_boxes_ela_cv": round(cv_box_ela, 4),
            "stream1_ela_score": round(ela_score, 4),
            "suspicious_boxes_detected": len(suspicious_boxes),
            "suspicious_boxes": suspicious_boxes
        }

        return enhanced_diff, metrics
