# src/fusion_classifier.py
class FusionClassifier:
    """
    Klasifikator Fusi (Late Fusion)
    Menggabungkan skor dari Alur 1 (ELA / CNN) dan Alur 2 (OCR Geometri)
    untuk menghasilkan persentase kepastian manipulasi dokumen.
    """

    def __init__(self, weight_ela: float = 0.55, weight_ocr: float = 0.45):
        # Total bobot dinormalisasi menjadi 1.0
        total = weight_ela + weight_ocr
        self.w_ela = weight_ela / total
        self.w_ocr = weight_ocr / total

    def predict(self, ela_metrics: dict, ocr_metrics: dict) -> dict:
        score_ela = ela_metrics.get("stream1_ela_score", 0.0)
        score_ocr = ocr_metrics.get("stream2_ocr_score", 0.0)

        # Hitung probabilitas tertimbang (0.0 - 1.0)
        fused_score = (score_ela * self.w_ela) + (score_ocr * self.w_ocr)
        percentage = round(fused_score * 100, 2)

        # Penentuan status vonis
        if percentage >= 70.0:
            verdict = "Manipulasi Terdeteksi (Teks Sangat Mungkin Ditimpa)"
            level = "TINGGI"
        elif percentage >= 40.0:
            verdict = "Mencurigakan (Perlu Tinjauan Forensik Manual)"
            level = "SEDANG"
        else:
            verdict = "Otentik (Tidak Ditemukan Indikasi Timpaan Teks)"
            level = "RENDAH"

        # Buat penjelasan ringkas berbasis temuan forensik
        reasons = []
        if score_ela > 0.30:
            reasons.append(f"Inkonsistensi error kompresi ELA antar area teks (Skor: {score_ela})")
        if ela_metrics.get("suspicious_boxes_detected", 0) > 0:
            reasons.append(f"{ela_metrics['suspicious_boxes_detected']} kotak teks memiliki deviasi error ELA signifikan")
        
        ocr_flags = [f for f in ocr_metrics.get("flags", []) if "konsisten" not in f.lower() and "sedikit" not in f.lower()]
        if ocr_flags:
            reasons.extend(ocr_flags)

        if not reasons:
            reasons.append("Pola kompresi dan tipografi dokumen tampak seragam.")

        return {
            "manipulation_probability_percent": percentage,
            "risk_level": level,
            "verdict": verdict,
            "stream1_ela_contribution": round(score_ela * self.w_ela * 100, 2),
            "stream2_ocr_contribution": round(score_ocr * self.w_ocr * 100, 2),
            "explanation": " | ".join(reasons)
        }
