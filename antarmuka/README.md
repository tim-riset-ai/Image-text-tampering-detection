# Antarmuka desktop (Pemeriksa Dokumen)

Aplikasi desktop (Tkinter) di atas sistem repo ini: memakai `PemeriksaDokumen`, folder `data/periksa` (gambar yang akan diperiksa) dan `output/hasil_pemeriksaan` (hasil tersimpan), serta ambang keputusan/risiko dari `inktrace/konfigurasi.py`. Tidak ada dependensi tambahan (Tkinter bawaan Python).

```bash
python -m antarmuka        # atau klik dua kali jalankan.bat
```

Alur kerja: masukkan banyak gambar ke antrean (tombol, folder, tempel Ctrl+V, atau seret-jatuh; gambar di `data/periksa` masuk otomatis), tekan **Periksa semua** atau **Periksa terpilih** (F5), tinjau tiap gambar (vonis, peluang pada skala risiko, skor CNN, temuan, area teks janggal yang ditandai pada gambar dengan zoom/geser, peta ELA), lalu **Simpan hasil** untuk menulis `ringkasan_pemeriksaan.csv`, gambar penanda, dan peta ELA ke `output/hasil_pemeriksaan/<waktu>/`.

Syarat: model sudah dilatih dan ada di `output/model/` (`cnn_final.pt`, `fusi_final.joblib`). Model dan EasyOCR dimuat di latar belakang; pemuatan pertama bisa beberapa menit karena EasyOCR mengunduh model deteksi/pengenalan teks.

Catatan: ELA bergantung pada jejak kompresi JPEG. Pada citra PNG/tangkapan layar/tempelan clipboard aplikasi tidak memberi vonis tegas: tampil "Tidak dapat ditentukan" beserta keluaran model sebagai angka indikatif. Di `ringkasan_pemeriksaan.csv`, kolom `vonis` memuat tampilan itu, `vonis_model` memuat keluaran mentah model, dan `keandalan` menandai asal berkas. `kompatibilitas.py` menyelaraskan model fusi yang disimpan dengan scikit-learn versi lebih baru agar tetap terbaca di scikit-learn 1.5-1.7.
