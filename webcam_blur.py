import argparse
import math
import os
import time
import urllib.request

import cv2
import mediapipe as mp


HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
WINDOW_NAME = "Foto Kita Blur"

# Indeks landmark tangan dari MediaPipe Hands.
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

HAND_CONNECTIONS = (
    (WRIST, THUMB_CMC),
    (THUMB_CMC, THUMB_MCP),
    (THUMB_MCP, THUMB_IP),
    (THUMB_IP, THUMB_TIP),
    (WRIST, INDEX_MCP),
    (INDEX_MCP, INDEX_PIP),
    (INDEX_PIP, INDEX_DIP),
    (INDEX_DIP, INDEX_TIP),
    (WRIST, MIDDLE_MCP),
    (MIDDLE_MCP, MIDDLE_PIP),
    (MIDDLE_PIP, MIDDLE_DIP),
    (MIDDLE_DIP, MIDDLE_TIP),
    (WRIST, RING_MCP),
    (RING_MCP, RING_PIP),
    (RING_PIP, RING_DIP),
    (RING_DIP, RING_TIP),
    (WRIST, PINKY_MCP),
    (PINKY_MCP, PINKY_PIP),
    (PINKY_PIP, PINKY_DIP),
    (PINKY_DIP, PINKY_TIP),
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Blur webcam otomatis saat gesture V/peace sign terdeteksi."
    )
    parser.add_argument("--camera", type=int, default=0, help="Index webcam.")
    parser.add_argument(
        "--source",
        default="",
        help="URL/stream kamera IP (contoh: rtsp://... atau http://...). Kosong = pakai webcam lokal.",
    )
    parser.add_argument("--width", type=int, default=960, help="Lebar capture webcam.")
    parser.add_argument("--height", type=int, default=540, help="Tinggi capture webcam.")
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Target FPS kamera (tergantung dukungan device/driver).",
    )
    parser.add_argument(
        "--process-width",
        type=int,
        default=640,
        help="Lebar maksimum frame untuk deteksi MediaPipe agar CPU lebih ringan.",
    )
    parser.add_argument(
        "--blur-width",
        type=int,
        default=960,
        help="Lebar maksimum proses Gaussian blur; lebih kecil berarti lebih cepat.",
    )
    parser.add_argument(
        "--hold-seconds",
        type=float,
        default=0.0,
        help="Durasi minimal gesture V sebelum blur aktif.",
    )
    parser.add_argument(
        "--lost-grace",
        type=float,
        default=0.0,
        help="Toleransi singkat saat deteksi hilang agar blur tidak berkedip.",
    )
    parser.add_argument(
        "--draw-landmarks",
        action="store_true",
        help="Gambar landmark tangan. Matikan untuk FPS lebih tinggi.",
    )
    parser.add_argument(
        "--model",
        default="hand_landmarker.task",
        help="Path model MediaPipe Hand Landmarker .task.",
    )
    parser.add_argument(
        "--window-width",
        type=int,
        default=960,
        help="Lebar awal window aplikasi.",
    )
    parser.add_argument(
        "--window-height",
        type=int,
        default=540,
        help="Tinggi awal window aplikasi.",
    )
    parser.add_argument(
        "--auto-close-seconds",
        type=float,
        default=8.0,
        help="Durasi countdown sebelum aplikasi menutup saat webcam tidak terdeteksi.",
    )
    parser.add_argument(
        "--no-signal-seconds",
        type=float,
        default=2.0,
        help="Durasi frame kosong/flat sebelum dianggap tidak ada input kamera.",
    )
    parser.add_argument(
        "--flat-frame-threshold",
        type=float,
        default=3.0,
        help="Ambang standar deviasi frame untuk mendeteksi output kamera yang kosong/flat.",
    )
    parser.add_argument(
        "--read-fail-seconds",
        type=float,
        default=2.0,
        help="Toleransi durasi kegagalan baca frame sebelum aplikasi menutup.",
    )
    parser.add_argument(
        "--reconnect-wait",
        type=float,
        default=1.0,
        help="Jeda sebelum mencoba reconnect saat stream kamera IP putus.",
    )
    return parser.parse_args()


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def angle_degrees(a, b, c):
    """Sudut ABC dalam derajat."""
    ab = (a.x - b.x, a.y - b.y)
    cb = (c.x - b.x, c.y - b.y)
    dot = ab[0] * cb[0] + ab[1] * cb[1]
    len_ab = math.hypot(*ab)
    len_cb = math.hypot(*cb)

    if len_ab == 0 or len_cb == 0:
        return 0.0

    cosine = max(-1.0, min(1.0, dot / (len_ab * len_cb)))
    return math.degrees(math.acos(cosine))


def finger_extended(landmarks, mcp, pip, dip, tip, palm_size):
    """Deteksi jari terbuka dengan gabungan sudut dan jarak dari pergelangan."""
    wrist = landmarks[WRIST]
    pip_angle = angle_degrees(landmarks[mcp], landmarks[pip], landmarks[tip])
    dip_angle = angle_degrees(landmarks[pip], landmarks[dip], landmarks[tip])

    tip_farther_than_pip = (
        distance(wrist, landmarks[tip]) > distance(wrist, landmarks[pip]) + 0.12 * palm_size
    )

    return pip_angle > 155 and dip_angle > 145 and tip_farther_than_pip


def thumb_extended(landmarks, palm_size):
    """Perkiraan ibu jari terbuka; dipakai untuk menolak gesture selain V."""
    wrist = landmarks[WRIST]
    thumb_mcp_angle = angle_degrees(
        landmarks[THUMB_CMC], landmarks[THUMB_MCP], landmarks[THUMB_TIP]
    )
    thumb_ip_angle = angle_degrees(
        landmarks[THUMB_MCP], landmarks[THUMB_IP], landmarks[THUMB_TIP]
    )

    tip_farther_than_ip = (
        distance(wrist, landmarks[THUMB_TIP])
        > distance(wrist, landmarks[THUMB_IP]) + 0.10 * palm_size
    )
    tip_away_from_palm = (
        distance(landmarks[THUMB_TIP], landmarks[MIDDLE_MCP]) > 0.65 * palm_size
    )

    return thumb_mcp_angle > 145 and thumb_ip_angle > 145 and tip_farther_than_ip and tip_away_from_palm


def is_peace_sign(hand_landmarks):
    """
    Gesture V: telunjuk dan tengah terbuka, jari lain tertutup.
    Logika ini tidak hanya membandingkan koordinat Y, sehingga lebih stabil
    saat tangan agak miring atau kamera sedikit berubah sudut.
    """
    landmarks = hand_landmarks.landmark if hasattr(hand_landmarks, "landmark") else hand_landmarks
    palm_size = max(distance(landmarks[WRIST], landmarks[MIDDLE_MCP]), 1e-6)

    index_open = finger_extended(
        landmarks, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP, palm_size
    )
    middle_open = finger_extended(
        landmarks, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP, palm_size
    )
    ring_open = finger_extended(
        landmarks, RING_MCP, RING_PIP, RING_DIP, RING_TIP, palm_size
    )
    pinky_open = finger_extended(
        landmarks, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP, palm_size
    )
    thumb_open = thumb_extended(landmarks, palm_size)

    tip_gap = distance(landmarks[INDEX_TIP], landmarks[MIDDLE_TIP])
    enough_v_gap = tip_gap > 0.20 * palm_size

    return (
        index_open
        and middle_open
        and not ring_open
        and not pinky_open
        and not thumb_open
        and enough_v_gap
    )


def resize_for_detection(frame, max_width):
    height, width = frame.shape[:2]
    if max_width <= 0 or width <= max_width:
        return frame

    scale = max_width / width
    new_size = (max_width, int(height * scale))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def gaussian_blur_frame(frame, sigma=22, max_width=1280):
    """Gaussian blur seluruh frame, dengan downscale opsional untuk performa."""
    height, width = frame.shape[:2]
    if max_width > 0 and width > max_width:
        scale = max_width / width
        small = cv2.resize(frame, (max_width, int(height * scale)), interpolation=cv2.INTER_AREA)
        blurred_small = cv2.GaussianBlur(
            small, (0, 0), sigmaX=sigma * scale, sigmaY=sigma * scale
        )
        return cv2.resize(blurred_small, (width, height), interpolation=cv2.INTER_LINEAR)

    return cv2.GaussianBlur(frame, (0, 0), sigmaX=sigma, sigmaY=sigma)


def setup_window(width, height):
    """Buat window yang bisa di-resize manual seperti aplikasi desktop biasa."""
    flags = cv2.WINDOW_NORMAL
    if hasattr(cv2, "WINDOW_KEEPRATIO"):
        flags |= cv2.WINDOW_KEEPRATIO

    cv2.namedWindow(WINDOW_NAME, flags)
    if width > 0 and height > 0:
        cv2.resizeWindow(WINDOW_NAME, width, height)


def window_is_open():
    try:
        return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def show_frame(frame):
    try:
        cv2.imshow(WINDOW_NAME, frame)
        return True
    except cv2.error:
        return False


def show_auto_close_message(title, detail, timeout_seconds, width, height):
    _ = (timeout_seconds, width, height)
    print(f"{title}: {detail}")


def is_flat_camera_frame(frame, threshold):
    return float(frame.std()) <= threshold


def draw_hand_landmarks(frame, landmarks):
    height, width = frame.shape[:2]

    for start, end in HAND_CONNECTIONS:
        p1 = landmarks[start]
        p2 = landmarks[end]
        x1, y1 = int(p1.x * width), int(p1.y * height)
        x2, y2 = int(p2.x * width), int(p2.y * height)
        cv2.line(frame, (x1, y1), (x2, y2), (70, 220, 255), 2, cv2.LINE_AA)

    for landmark in landmarks:
        x, y = int(landmark.x * width), int(landmark.y * height)
        cv2.circle(frame, (x, y), 4, (0, 120, 255), -1, cv2.LINE_AA)


def safe_camera_set(cap, prop, value, label):
    """Set properti kamera tanpa menghentikan aplikasi jika driver menolak."""
    try:
        return cap.set(prop, value)
    except cv2.error as exc:
        print(f"Peringatan: tidak bisa set {label}: {exc}")
        return False


def _camera_candidates(camera_index):
    if camera_index >= 0:
        # Jika user pilih index tertentu, tetap fallback ke index umum lain
        # saat index utama terbuka tapi tidak mengirim frame.
        order = [camera_index, 0, 1, 2]
    else:
        order = [0, 1, 2]

    seen = set()
    for idx in order:
        if idx not in seen:
            seen.add(idx)
            yield idx


def _backend_candidates():
    backends = []
    for backend_name in ("CAP_AVFOUNDATION", "CAP_ANY"):
        backend = getattr(cv2, backend_name, None)
        if backend is not None:
            backends.append(backend)

    if os.name == "nt":
        backends = []
        for backend_name in ("CAP_DSHOW", "CAP_MSMF", "CAP_ANY"):
            backend = getattr(cv2, backend_name, None)
            if backend is not None:
                backends.append(backend)

    # Deduplicate sambil menjaga urutan.
    unique_backends = []
    seen = set()
    for backend in backends:
        if backend not in seen:
            seen.add(backend)
            unique_backends.append(backend)
    return unique_backends


def wait_first_valid_frame(cap, timeout_seconds=2.5):
    deadline = time.perf_counter() + timeout_seconds
    while time.perf_counter() < deadline:
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            return True, frame
        time.sleep(0.04)
    return False, None


def open_camera(camera_index, width, height, fps):
    for cam_idx in _camera_candidates(camera_index):
        for backend in _backend_candidates():
            cap = cv2.VideoCapture(cam_idx, backend)
            if not cap.isOpened():
                cap.release()
                continue

            # Validasi dulu bahwa kamera benar-benar mengirim frame.
            ready, _ = wait_first_valid_frame(cap)
            if not ready:
                cap.release()
                continue

            safe_camera_set(cap, cv2.CAP_PROP_FRAME_WIDTH, width, "lebar frame")
            safe_camera_set(cap, cv2.CAP_PROP_FRAME_HEIGHT, height, "tinggi frame")
            safe_camera_set(cap, cv2.CAP_PROP_FPS, fps, "fps kamera")

            if os.name == "nt":
                # MJPG biasanya membantu performa di Windows.
                safe_camera_set(
                    cap,
                    cv2.CAP_PROP_FOURCC,
                    cv2.VideoWriter_fourcc(*"MJPG"),
                    "format MJPG",
                )

            if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                safe_camera_set(cap, cv2.CAP_PROP_BUFFERSIZE, 1, "buffer kamera")
            return cap

    return cv2.VideoCapture()


def open_video_source(source, camera_index, width, height, fps):
    source = (source or "").strip()
    if not source:
        return open_camera(camera_index, width, height, fps)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        return cv2.VideoCapture()

    safe_camera_set(cap, cv2.CAP_PROP_FRAME_WIDTH, width, "lebar frame")
    safe_camera_set(cap, cv2.CAP_PROP_FRAME_HEIGHT, height, "tinggi frame")
    safe_camera_set(cap, cv2.CAP_PROP_FPS, fps, "fps kamera")
    ready, _ = wait_first_valid_frame(cap, timeout_seconds=4.0)
    if ready:
        return cap

    cap.release()
    return cv2.VideoCapture()


def ensure_hand_model(model_path):
    if os.path.exists(model_path) and os.path.getsize(model_path) > 0:
        return model_path

    print("Model hand_landmarker.task belum ada, mencoba download dari MediaPipe...")
    try:
        urllib.request.urlretrieve(HAND_MODEL_URL, model_path)
    except OSError as exc:
        raise RuntimeError(
            "Gagal download model MediaPipe Hand Landmarker. "
            f"Download manual dari {HAND_MODEL_URL}, lalu simpan sebagai {model_path}"
        ) from exc

    return model_path


def create_hand_landmarker(model_path):
    try:
        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode
    except AttributeError:
        try:
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise RuntimeError(
                "MediaPipe Tasks tidak tersedia di instalasi ini. "
                "Coba jalankan: python -m pip install --upgrade --force-reinstall mediapipe"
            ) from exc

        BaseOptions = python.BaseOptions
        HandLandmarker = vision.HandLandmarker
        HandLandmarkerOptions = vision.HandLandmarkerOptions
        VisionRunningMode = vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.70,
        min_hand_presence_confidence=0.60,
        min_tracking_confidence=0.60,
    )
    return HandLandmarker.create_from_options(options)


def main():
    args = parse_args()
    cv2.setUseOptimized(True)
    setup_window(args.window_width, args.window_height)
    cap = None

    try:
        cap = open_video_source(args.source, args.camera, args.width, args.height, args.fps)
        if not cap.isOpened():
            show_auto_close_message(
                "WEBCAM TIDAK TERDETEKSI",
                "Cek izin kamera/sumber stream. Coba --camera 1/2 atau isi --source untuk kamera IP.",
                args.auto_close_seconds,
                args.window_width,
                args.window_height,
            )
            return

        model_path = ensure_hand_model(args.model)
        manual_blur = False
        gesture_blur = False
        no_signal_since = None
        read_fail_since = None
        started_at = time.perf_counter()
        previous_timestamp_ms = -1

        with create_hand_landmarker(model_path) as landmarker:
            while True:
                ok, frame = cap.read()
                now = time.perf_counter()

                if not ok or frame is None:
                    if read_fail_since is None:
                        read_fail_since = now
                    if now - read_fail_since >= args.read_fail_seconds:
                        if args.source:
                            print("Stream kamera IP terputus. Mencoba reconnect...")
                            cap.release()
                            time.sleep(max(args.reconnect_wait, 0.0))
                            cap = open_video_source(
                                args.source,
                                args.camera,
                                args.width,
                                args.height,
                                args.fps,
                            )
                            if cap.isOpened():
                                read_fail_since = None
                                no_signal_since = None
                                continue

                        show_auto_close_message(
                            "WEBCAM TIDAK TERDETEKSI",
                            "Aplikasi tidak menerima frame dari kamera.",
                            args.auto_close_seconds,
                            args.window_width,
                            args.window_height,
                        )
                        break
                    time.sleep(0.02)
                    continue
                read_fail_since = None

                if is_flat_camera_frame(frame, args.flat_frame_threshold):
                    if no_signal_since is None:
                        no_signal_since = now
                    if now - no_signal_since >= args.no_signal_seconds:
                        show_auto_close_message(
                            "WEBCAM TIDAK TERDETEKSI",
                            "Kamera terbuka, tapi tidak ada input video yang valid.",
                            args.auto_close_seconds,
                            args.window_width,
                            args.window_height,
                        )
                        break
                else:
                    no_signal_since = None

                frame = cv2.flip(frame, 1)
                detection_frame = resize_for_detection(frame, args.process_width)
                rgb = cv2.cvtColor(detection_frame, cv2.COLOR_BGR2RGB)
                timestamp_ms = max(int((now - started_at) * 1000), previous_timestamp_ms + 1)
                previous_timestamp_ms = timestamp_ms

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                results = landmarker.detect_for_video(mp_image, timestamp_ms)
                peace_now = False

                if results.hand_landmarks:
                    for landmarks in results.hand_landmarks:
                        if is_peace_sign(landmarks):
                            peace_now = True
                            break

                    if args.draw_landmarks:
                        for landmarks in results.hand_landmarks:
                            draw_hand_landmarks(frame, landmarks)

                gesture_blur = peace_now

                blur_active = manual_blur or gesture_blur
                output = gaussian_blur_frame(frame, max_width=args.blur_width) if blur_active else frame

                if not show_frame(output):
                    break

                key = cv2.waitKey(1) & 0xFF
                if key == 27 or not window_is_open():
                    break
                if key in (ord("b"), ord("B")):
                    manual_blur = not manual_blur
    except KeyboardInterrupt:
        print("Aplikasi dihentikan oleh pengguna.")
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
