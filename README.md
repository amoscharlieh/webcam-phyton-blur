# Foto Kita Blur

Aplikasi Python yang membuka webcam secara real-time dan mengaburkan seluruh gambar saat gesture V (peace sign) terdeteksi. Deteksi tangan memakai MediaPipe Hand Landmarker. Blur aktif segera saat gesture terlihat, tanpa jeda.

Window aplikasi bernama **Foto Kita Blur**. Di dalam video tidak ada tulisan. Tutup aplikasi dengan tombol close di title bar (titik merah di macOS, tanda `X` di Windows) atau tombol `ESC`.

## Kebutuhan

- Python 3.10 atau lebih baru (disarankan 3.12)
- Webcam, atau URL stream kamera IP
- Izin kamera untuk aplikasi Terminal / Python

## Instalasi di macOS

Buka Terminal, masuk ke folder proyek, lalu buat virtual environment:

```bash
cd /path/ke/phytonblur
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Kalau `python3` meminta Xcode Command Line Tools dan kamu tidak ingin memasangnya, pakai [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.12
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

Izinkan kamera untuk Terminal di **System Settings → Privacy & Security → Camera**.

## Instalasi di Windows

Buka PowerShell, masuk ke folder proyek, lalu:

```powershell
cd C:\path\ke\phytonblur
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Kalau aktivasi diblokir oleh execution policy:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Izinkan kamera untuk aplikasi desktop di **Settings → Privacy & security → Camera**.

## Menjalankan

macOS dan Linux:

```bash
source .venv/bin/activate
python webcam_blur.py
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
python webcam_blur.py
```

Script bukan command global. `webcam_blur.py` saja akan menghasilkan `command not found`. Selalu awali dengan `python`.

Saat pertama kali dijalankan, kalau file `hand_landmarker.task` belum ada, aplikasi mengunduh model itu ke folder proyek. Repo ini sudah menyertakan modelnya. Kalau unduhan gagal, simpan manual dari:

https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

### Kontrol

- Peace sign (✌️): blur seluruh frame selama gesture terlihat.
- `B`: nyalakan atau matikan blur manual.
- `ESC` atau tombol close di title bar: keluar.

### Resolusi

Ukuran capture kamera dan ukuran window diatur terpisah. Contoh 1280×720:

```bash
python webcam_blur.py --width 1280 --height 720 --window-width 1280 --window-height 720
```

Default capture dan window adalah 960×540. Driver kamera boleh menolak ukuran yang diminta; aplikasi tetap jalan dengan ukuran yang didukung perangkat.

Kalau webcam default tidak terbuka:

```bash
python webcam_blur.py --camera 1
```

Stream kamera IP:

```bash
python webcam_blur.py --source "rtsp://user:pass@192.168.1.20:554/stream"
```

Kalau FPS rendah, turunkan beban deteksi atau blur:

```bash
python webcam_blur.py --process-width 640 --blur-width 960
```

Gambar landmark tangan (mati secara default):

```bash
python webcam_blur.py --draw-landmarks
```

## Development

```bash
python -m unittest tests.test_gesture -v
```

GitHub Actions di `.github/workflows/ci.yml` menjalankan tes yang sama di Ubuntu pada push dan pull request ke `main`.
