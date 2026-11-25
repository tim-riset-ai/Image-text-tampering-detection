# src/pipeline.py
try:
    from .ela_processor import ELAProcessor
    from .ocr_features import OCRFeatureExtractor
    from .fusion_classifier import FusionClassifier
except ImportError:
    from ela_processor import ELAProcessor
    from ocr_features import OCRFeatureExtractor
    from fusion_classifier import FusionClassifier


class InkTracePipeline:
    """
    Pipeline Utama InkTrace
    Menjalankan alur 1 (ELA) dan alur 2 (OCR Geometri),
    lalu menggabungkan keputusannya melalui klasifikator fusi.
    """

    def __init__(self, ela_quality: int = 90, ela_scale: int = 15):
        self.ela_processor = ELAProcessor(quality=ela_quality, scale=ela_scale)
        self.ocr_extractor = OCRFeatureExtractor()
        self.fusion_classifier = FusionClassifier(weight_ela=0.55, weight_ocr=0.45)

    def analyze(self, image_path: str, save_ela_path: str = None) -> dict:
        # Alur 2: Deteksi & Ekstraksi Fitur Geometri OCR terlebih dahulu
        text_boxes = self.ocr_extractor.detect_text_boxes(image_path)
        ocr_metrics = self.ocr_extractor.compute_ocr_metrics(text_boxes)

        # Alur 1: ELA (Error Level Analysis) dengan integrasi RoI kotak teks
        ela_img, ela_metrics = self.ela_processor.compute_ela(image_path, text_boxes=text_boxes)
        if save_ela_path:
            ela_img.save(save_ela_path)

        # Fusi: Penggabungan Hasil Kedua Alur
        fusion_result = self.fusion_classifier.predict(ela_metrics, ocr_metrics)

        return {
            "image_path": image_path,
            "fusion": fusion_result,
            "stream1_ela": ela_metrics,
            "stream2_ocr": ocr_metrics,
            "detected_boxes_sample": text_boxes[:5]
        }
