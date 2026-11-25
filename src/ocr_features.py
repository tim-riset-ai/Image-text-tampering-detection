# src/ocr_features.py
import cv2
import numpy as np


class OCRFeatureExtractor:
    """
    Ekstraktor Fitur OCR (Alur 2)
    Menganalisis konsistensi geometri, tipografi, dan layout teks:
    - Variasi tinggi bounding box (indikasi ukuran font tidak seragam)
    - Inkonsistensi baseline/kemiringan teks
    - Anomali jarak antar kata/karakter (overlap atau gap janggal)
    """

    def __init__(self, languages=None):
        self.languages = languages or ["en", "id"]
        self._reader = None

    def _get_reader(self):
        if self._reader is None:
            try:
                import easyocr
                self._reader = easyocr.Reader(self.languages, gpu=False)
            except ImportError:
                self._reader = False
        return self._reader

    def detect_text_boxes(self, image_input):
        """
        Mendeteksi teks menggunakan EasyOCR (jika tersedia),
        atau fallback ke OpenCV MSER / Text Region Contour Detection.
        """
        reader = self._get_reader()

        # Baca image ke format numpy uint8 BGR
        if isinstance(image_input, str):
            img_bgr = cv2.imread(image_input)
        elif hasattr(image_input, "convert"):
            img_bgr = cv2.cvtColor(np.array(image_input), cv2.COLOR_RGB2BGR)
        else:
            img_bgr = image_input

        if img_bgr is None:
            return []

        # Jalur EasyOCR jika modul terpasang
        if reader:
            results = reader.readtext(img_bgr)
            boxes = []
            for bbox, text, conf in results:
                pts = np.array(bbox, dtype=np.int32)
                x = int(np.min(pts[:, 0]))
                y = int(np.min(pts[:, 1]))
                w = int(np.max(pts[:, 0]) - x)
                h = int(np.max(pts[:, 1]) - y)
                boxes.append({
                    "bbox": (x, y, w, h),
                    "text": text,
                    "confidence": float(conf)
                })
            return boxes

        # Fallback: Deteksi region teks berbasis morphological contour
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
        dilated = cv2.dilate(thresh, kernel, iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            # Filter elemen noise kecil atau elemen sebesar seluruh gambar
            if 8 < h < img_bgr.shape[0] * 0.8 and 15 < w < img_bgr.shape[1] * 0.95:
                boxes.append({
                    "bbox": (x, y, w, h),
                    "text": "[Detected Text Block]",
                    "confidence": 0.85
                })

        # Urutkan box dari atas ke bawah, kiri ke kanan
        boxes.sort(key=lambda b: (b["bbox"][1] // 20, b["bbox"][0]))
        return boxes

    def compute_ocr_metrics(self, boxes):
        """
        Menghitung konsistensi tipografi dan geometri dari kumpulan kotak teks.
        """
        if len(boxes) < 2:
            return {
                "detected_boxes_count": len(boxes),
                "font_height_cv": 0.0,
                "baseline_jitter": 0.0,
                "confidence_disparity": 0.0,
                "stream2_ocr_score": 0.1,
                "flags": ["Jumlah teks terlalu sedikit untuk analisis konsistensi."]
            }

        heights = np.array([b["bbox"][3] for b in boxes], dtype=np.float32)
        confs = np.array([b.get("confidence", 0.8) for b in boxes], dtype=np.float32)

        # 1. Coefficient of Variation (CV) untuk tinggi font
        mean_h = np.mean(heights)
        std_h = np.std(heights)
        height_cv = float(std_h / max(1.0, mean_h))

        # 2. Baseline Jitter (anomali koordinat Y pada teks yang sejajar)
        y_coords = [b["bbox"][1] for b in boxes]
        y_diffs = np.abs(np.diff(y_coords))
        baseline_jitter = float(np.mean(y_diffs[y_diffs < mean_h * 0.7])) if np.any(y_diffs < mean_h * 0.7) else 0.0

        # 3. Disparitas confidence EasyOCR
        conf_disp = float(np.max(confs) - np.min(confs))

        # Kalkulasi skor inkonsistensi Alur 2 (0.0 - 1.0)
        # Pada dokumen formal/statis, CV tinggi font > 0.18 adalah anomali nyata
        norm_h_score = min(1.0, height_cv / 0.22)
        norm_conf_score = min(1.0, conf_disp / 0.30)
        ocr_anomaly_score = min(1.0, (norm_h_score * 0.6) + (norm_conf_score * 0.3) + min(0.1, baseline_jitter / 30.0))

        flags = []
        if height_cv > 0.15:
            flags.append(f"Inkonsistensi tinggi font terdeteksi (CV: {round(height_cv, 2)}). Ada teks berukuran ganjil.")
        if conf_disp > 0.25:
            flags.append("Disparitas skor kepercayaan OCR tinggi antar area teks.")

        return {
            "detected_boxes_count": len(boxes),
            "font_height_cv": round(height_cv, 4),
            "baseline_jitter": round(baseline_jitter, 2),
            "confidence_disparity": round(conf_disp, 4),
            "stream2_ocr_score": round(ocr_anomaly_score, 4),
            "flags": flags if flags else ["Format teks tampak konsisten."]
        }
