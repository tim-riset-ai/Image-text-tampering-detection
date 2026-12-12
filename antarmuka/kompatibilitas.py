def selaraskan_versi_sklearn(pemeriksa):
    """
    Model fusi disimpan (joblib) dengan scikit-learn yang lebih baru (atribut multi_class sudah dihapus),
    sedangkan scikit-learn 1.5-1.7 masih membacanya saat predict_proba. Untuk kasus biner, nilai "auto"
    memberi hasil identik (sigmoid), sehingga model lama dan baru tetap kompatibel.
    """
    for _, tahap in getattr(pemeriksa.fusi, "steps", []):
        if hasattr(tahap, "coef_") and not hasattr(tahap, "multi_class"):
            tahap.multi_class = "auto"
