# AGENTS.md

Panduan untuk agent yang mengubah repo ini.

## Project

Aplikasi desktop Python satu file, `webcam_blur.py`. Judul window: **Foto Kita Blur**.

Webcam lokal atau stream IP dibuka real-time. MediaPipe Hand Landmarker mendeteksi gesture V (peace sign): telunjuk dan jari tengah lurus, ibu jari, manis, dan kelingking tertutup, dengan celah antar ujung telunjuk dan tengah. Saat gesture itu terlihat, seluruh frame langsung di-blur (Gaussian). Tombol `B` mengaktifkan blur manual.

Tidak ada teks, HUD, atau tombol di dalam frame video.

## Perilaku yang harus dijaga

- Blur gesture langsung. Default `--hold-seconds` dan `--lost-grace` adalah `0`.
- Jangan menggambar overlay di frame. Pesan error kamera cukup di terminal.
- Tutup lewat tombol close bawaan OS (titik merah di title bar macOS, `X` di Windows) atau `ESC`.
- Backend kamera: `CAP_AVFOUNDATION` di macOS, `CAP_DSHOW` lalu `CAP_MSMF` di Windows.
- Kalau `hand_landmarker.task` belum ada, `ensure_hand_model()` mengunduhnya. Jangan hardcode path di luar folder proyek.
- Resolusi capture (`--width`, `--height`) terpisah dari ukuran window (`--window-width`, `--window-height`).

## Perintah

Pasang dependensi di virtualenv, lalu:

```bash
python webcam_blur.py
python -m unittest tests.test_gesture -v
```

Jangan menjalankan `webcam_blur.py` sebagai command global. Detail install Windows dan macOS ada di `README.md`.

## Tes

Logika gesture (`is_peace_sign`, `finger_extended`, `thumb_extended`) harus tetap bisa ditest tanpa kamera. CI menjalankan `python -m unittest tests.test_gesture -v` di Ubuntu setelah memasang `requirements.txt`.

## Jangan di-commit

`.idea/`, virtualenv, `__pycache__`, dan file workspace IDE. Model `hand_landmarker.task` boleh ikut repo.
