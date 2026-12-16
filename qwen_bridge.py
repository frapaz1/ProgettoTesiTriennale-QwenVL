import argparse
import base64
import collections
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
import cv2
import httpx
import numpy as np

try:
    import imageio.v2 as imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False

try:
    from redis import Redis
    from rq import Queue
    HAS_RQ = True
except ImportError:
    HAS_RQ = False

# =====================================================================
# CONFIGURAZIONE PREDEFINITA
# =====================================================================
DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_QWEN_MODEL = "qwen3-vl:8b"
DEFAULT_REDIS_URL = "redis://127.0.0.1:6379/0"

VALID_EVENT_CATEGORIES = {
    "normal_activity",
    "fall",
    "running",
    "aggression",
    "abandoned_object",
    "crowd_gathering",
    "intrusion",
}

SYSTEM_PROMPT_TEMPLATE = (
    "You are an AI video surveillance analyst monitoring {context}. "
    "Your job is to carefully track human posture, speed, and actions across consecutive frames "
    "and detect safety or security anomalies."
)

TURN_1_PROMPT_TEMPLATE = (
    "These {num_frames} chronological frames span {duration:.1f} seconds (from {t_start} to {t_end}). "
    "Examine the sequence frame by frame and describe:\n"
    "1. Who is in the scene and how their posture or position changes across frames.\n"
    "2. Whether any of the following anomalies occur:\n"
    "   - FALL: a person slips, trips, collapses, falls down, or is lying/crouching abnormally on the floor.\n"
    "   - RUNNING: a person is running, sprinting, or moving abruptly/frantically across the room (unlike calm walking).\n"
    "   - AGGRESSION: fighting, pushing, hitting, or violent physical struggle.\n"
    "   - ABANDONED_OBJECT: a bag, backpack, or package left unattended on the floor or in a walkway.\n"
    "   - CROWD_GATHERING: an unusual crowd or agitated group clustering together.\n"
    "   - INTRUSION: unauthorized entry or suspicious tampering with equipment.\n"
    "{extra_instruction}"
    "Note: Calm walking, standing, sitting, or working at desks is NORMAL. "
    "Any fall, person lying on the floor, or sudden running/sprinting is ALWAYS ANOMALOUS."
)

TURN_2_PROMPT = (
    "Based on your frame-by-frame analysis, classify this video clip.\n"
    "Reply in this exact format: VERDICT | CATEGORY\n"
    "Where VERDICT is either ANOMALOUS or NORMAL, and CATEGORY is one of:\n"
    "normal_activity, fall, running, aggression, abandoned_object, crowd_gathering, intrusion.\n"
    "Examples:\n"
    "ANOMALOUS | fall\n"
    "ANOMALOUS | running\n"
    "NORMAL | normal_activity"
)


class EquirectangularDewarper:
    """Proietta un frame equirettangolare 360° in una vista prospettica rettilinea (flat)."""

    def __init__(
        self,
        eq_width: int,
        eq_height: int,
        out_width: int = 640,
        out_height: int = 640,
        fov: float = 95.0,
    ):
        self.eq_width = eq_width
        self.eq_height = eq_height
        self.out_width = out_width
        self.out_height = out_height
        self.fov = fov
        self._maps_cache: dict[tuple[float, float], tuple[np.ndarray, np.ndarray]] = {}

    def _build_maps(self, yaw_deg: float, pitch_deg: float) -> tuple[np.ndarray, np.ndarray]:
        key = (round(yaw_deg, 2), round(pitch_deg, 2))
        if key in self._maps_cache:
            return self._maps_cache[key]

        fov_rad = np.deg2rad(self.fov)
        f = 0.5 * self.out_width / np.tan(0.5 * fov_rad)

        u, v = np.meshgrid(np.arange(self.out_width), np.arange(self.out_height))
        x = u - 0.5 * self.out_width
        y = 0.5 * self.out_height - v
        z = np.full_like(x, f, dtype=np.float32)

        norm = np.sqrt(x**2 + y**2 + z**2)
        dirs = np.stack([x / norm, y / norm, z / norm], axis=-1)

        pitch = np.deg2rad(pitch_deg)
        yaw = np.deg2rad(yaw_deg)

        rx = np.array(
            [
                [1, 0, 0],
                [0, np.cos(pitch), -np.sin(pitch)],
                [0, np.sin(pitch), np.cos(pitch)],
            ],
            dtype=np.float32,
        )

        ry = np.array(
            [
                [np.cos(yaw), 0, np.sin(yaw)],
                [0, 1, 0],
                [-np.sin(yaw), 0, np.cos(yaw)],
            ],
            dtype=np.float32,
        )

        rot = ry @ rx
        rotated = dirs @ rot.T

        rx_dir = rotated[..., 0]
        ry_dir = rotated[..., 1]
        rz_dir = rotated[..., 2]

        lon = np.arctan2(rx_dir, rz_dir)
        lat = np.arcsin(np.clip(ry_dir, -1.0, 1.0))

        map_x = ((lon / np.pi + 1.0) * 0.5 * self.eq_width).astype(np.float32)
        map_y = ((0.5 - lat / np.pi) * self.eq_height).astype(np.float32)

        self._maps_cache[key] = (map_x, map_y)
        return map_x, map_y

    def project(self, eq_frame: np.ndarray, yaw_deg: float = 0.0, pitch_deg: float = 22.0) -> np.ndarray:
        map_x, map_y = self._build_maps(yaw_deg, pitch_deg)
        return cv2.remap(
            eq_frame,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )


class CircularStreamBuffer:
    """
    Mantiene un buffer circolare temporale dei frame sottocampionati dallo stream RTMP.
    Sovrascrive automaticamente i fotogrammi più vecchi oltre `buffer_seconds`.
    """

    def __init__(self, stream_url: str, buffer_seconds: float = 4.0, sample_fps: float = 5.0):
        self.stream_url = stream_url
        self.buffer_seconds = buffer_seconds
        self.sample_fps = sample_fps
        self.sample_interval = 1.0 / max(sample_fps, 0.5)
        max_items = max(2, int(round(buffer_seconds * sample_fps)))

        self._buffer: collections.deque[tuple[float, np.ndarray]] = collections.deque(maxlen=max_items)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: Exception | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _reader_loop(self) -> None:
        cap = cv2.VideoCapture(self.stream_url)
        if not cap.isOpened():
            self.error = RuntimeError(f"Impossibile aprire lo stream RTMP: {self.stream_url}")
            return

        last_sample = 0.0
        try:
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.02)
                    continue

                now = time.time()
                if now - last_sample >= self.sample_interval:
                    with self._lock:
                        self._buffer.append((now, frame))
                    last_sample = now
        finally:
            cap.release()

    def snapshot(self) -> list[tuple[float, np.ndarray]]:
        """Restituisce una copia istantanea [(timestamp_epoch, frame_bgr), ...] del buffer."""
        with self._lock:
            return list(self._buffer)


def detect_motion_every_second(
    timestamps: list[float],
    frames_bgr: list[np.ndarray],
    threshold: float = 2.0,
    interval_sec: float = 1.0,
) -> tuple[bool, float]:
    """
    Pre-filtro leggero di movimento con OpenCV:
    campiona i frame a distanza di `interval_sec` (default 1.0s) e calcola la
    differenza media assoluta in scala di grigi (con blur per filtrare il rumore).
    """
    if len(frames_bgr) < 2:
        return False, 0.0

    sampled_1s: list[np.ndarray] = [frames_bgr[0]]
    last_t = timestamps[0]

    for t, frm in zip(timestamps[1:], frames_bgr[1:]):
        if (t - last_t) >= (interval_sec - 0.05):
            sampled_1s.append(frm)
            last_t = t

    if len(sampled_1s) < 2:
        sampled_1s.append(frames_bgr[-1])

    gray_frames = []
    for frm in sampled_1s:
        small = cv2.resize(frm, (320, 320))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        gray_frames.append(gray)

    max_diff = 0.0
    for prev_g, curr_g in zip(gray_frames[:-1], gray_frames[1:]):
        diff = cv2.absdiff(prev_g, curr_g)
        mean_diff = float(np.mean(diff))
        if mean_diff > max_diff:
            max_diff = mean_diff

    return max_diff >= threshold, round(max_diff, 3)


def save_clip_mp4(frames: list[np.ndarray], output_path: Path, fps: float) -> Path:
    """Salva la sequenza di frame del buffer in un file video .mp4 H.264 compatibile con i browser."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    target_fps = max(fps, 1.0)

    if HAS_IMAGEIO:
        try:
            with imageio.get_writer(
                str(output_path),
                fps=target_fps,
                codec="libx264",
                pixelformat="yuv420p",
                macro_block_size=1,
            ) as writer:
                for frm in frames:
                    writer.append_data(cv2.cvtColor(frm, cv2.COLOR_BGR2RGB))
            return output_path
        except Exception as ex:
            print(f"Avviso: codifica H.264 imageio fallita ({ex}), uso fallback OpenCV...")

    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(str(output_path), fourcc, target_fps, (w, h))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, target_fps, (w, h))
    try:
        for frm in frames:
            writer.write(frm)
    finally:
        writer.release()
    return output_path


def upload_clip_to_backend(clip_path: Path, backend_url: str) -> bool:
    """Carica la clip .mp4 salvata sul backend FastAPI per renderla disponibile su Streamlit."""
    try:
        with clip_path.open("rb") as f:
            response = httpx.post(
                f"{backend_url}/clips",
                files={"file": (clip_path.name, f, "video/mp4")},
                timeout=30.0,
            )
        if response.status_code == 201:
            return True
        print(f"Errore upload clip ({response.status_code}): {response.text}")
        return False
    except Exception as ex:
        print(f"Impossibile caricare la clip su {backend_url}: {ex}")
        return False


def push_live_frame_to_backend(camera_id: str, frame_bgr: np.ndarray, backend_url: str) -> None:
    """Invia l'ultimo fotogramma JPEG della vista al backend per l'anteprima live su Streamlit."""
    try:
        small = cv2.resize(frame_bgr, (480, 480)) if frame_bgr.shape[0] == frame_bgr.shape[1] else cv2.resize(frame_bgr, (640, 360))
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if not ok:
            return
        httpx.post(
            f"{backend_url}/live_frame/{camera_id}",
            content=buf.tobytes(),
            headers={"Content-Type": "image/jpeg"},
            timeout=2.0,
        )
    except Exception:
        pass


def encode_image_base64(image_path: Path) -> str:
    """Converte un frame su disco (JPG/PNG) in stringa Base64."""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode("utf-8")


def encode_frame_bgr_base64(frame: np.ndarray, quality: int = 85) -> str:
    """Codifica un frame OpenCV (BGR) in stringa Base64 JPEG."""
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Errore durante la codifica JPEG del frame.")
    return base64.b64encode(buf).decode("utf-8")


def collect_frames(folder: Path, max_frames: int = 8) -> list[str]:
    """Raccoglie, campiona e codifica in Base64 i fotogrammi dalla cartella."""
    extensions = ("*.jpg", "*.jpeg", "*.png")
    frames = []
    for ext in extensions:
        frames.extend(folder.glob(ext))
    frames = sorted(frames)

    if not frames:
        return []

    if len(frames) > max_frames:
        step = len(frames) / max_frames
        frames = [frames[int(i * step)] for i in range(max_frames)]

    return [encode_image_base64(p) for p in frames]


def sample_uniform(items: list, max_items: int) -> list:
    """Estrae `max_items` elementi distribuiti uniformemente lungo la lista."""
    if len(items) <= max_items:
        return items
    step = len(items) / max_items
    return [items[int(i * step)] for i in range(max_items)]


def _parse_verdict_and_category(verdict_raw: str, description: str) -> tuple[bool, str]:
    """Estrae verdetto (ANOMALOUS/NORMAL) e categoria evento dalla risposta del Turno 2."""
    upper = verdict_raw.upper()
    is_anomalous = "ANOMALOUS" in upper and "NOT ANOMALOUS" not in upper

    detected_cat = None
    for cat in VALID_EVENT_CATEGORIES:
        if cat.upper() in upper:
            detected_cat = cat
            break

    if detected_cat is None:
        desc_l = description.lower()
        if any(w in desc_l for w in ["fall", "fell", "lying on the floor", "collapse", "slumped"]):
            detected_cat = "fall"
        elif any(w in desc_l for w in ["run", "running", "sprint", "rushing"]):
            detected_cat = "running"
        elif any(w in desc_l for w in ["fight", "hit", "push", "aggression", "punch"]):
            detected_cat = "aggression"
        elif any(w in desc_l for w in ["bag", "backpack", "unattended", "abandoned"]):
            detected_cat = "abandoned_object"
        elif any(w in desc_l for w in ["crowd", "gathering", "group"]):
            detected_cat = "crowd_gathering"
        elif is_anomalous:
            detected_cat = "intrusion"
        else:
            detected_cat = "normal_activity"

    if detected_cat != "normal_activity" and not is_anomalous:
        is_anomalous = True
    if not is_anomalous:
        detected_cat = "normal_activity"

    return is_anomalous, detected_cat


def analyze_frames_with_qwen(
    images_b64: list[str],
    ollama_url: str,
    model_name: str,
    context: str = "a university computer science research laboratory",
    duration_sec: float = 4.0,
    t_start: str = "",
    t_end: str = "",
    is_360: bool = False,
    mock: bool = False,
) -> dict:
    """Interroga Qwen-VL tramite Ollama seguendo il protocollo a 2 turni."""
    keyframe_b64 = images_b64[len(images_b64) // 2]

    if mock:
        print("[MOCK] Simulazione risposta ANOMALOUS di Qwen3-VL-8B...")
        return {
            "description": (
                f"Between {t_start} and {t_end}, a person suddenly falls to the floor "
                "near the laboratory desks and remains motionless."
            ),
            "verdict": "ANOMALOUS",
            "event_type": "fall",
            "confidence": 0.94,
            "keyframe_b64": keyframe_b64,
        }

    extra_instruction = (
        "Note: the frames come from a 360-degree equirectangular panoramic camera, "
        "so curved lines at the top and bottom edges are normal optical projections, not anomalies.\n"
        if is_360
        else ""
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_TEMPLATE.format(context=context)},
        {
            "role": "user",
            "content": TURN_1_PROMPT_TEMPLATE.format(
                num_frames=len(images_b64),
                duration=duration_sec,
                t_start=t_start or "start",
                t_end=t_end or "end",
                extra_instruction=extra_instruction,
            ),
            "images": images_b64,
        },
    ]

    with httpx.Client(timeout=180.0) as client:
        res_turn1 = client.post(
            ollama_url,
            json={
                "model": model_name,
                "messages": messages,
                "stream": False,
                "think": False,
                "options": {"num_ctx": 16384, "temperature": 0.1},
            },
        )
        res_turn1.raise_for_status()
        msg1 = res_turn1.json()["message"]
        description = (msg1.get("content") or msg1.get("thinking") or "").strip()

        messages.append({"role": "assistant", "content": description})
        messages.append({"role": "user", "content": TURN_2_PROMPT})

        res_turn2 = client.post(
            ollama_url,
            json={
                "model": model_name,
                "messages": messages,
                "stream": False,
                "think": False,
                "options": {"num_ctx": 8192, "temperature": 0.0},
            },
        )
        res_turn2.raise_for_status()
        msg2 = res_turn2.json()["message"]
        verdict_raw = (msg2.get("content") or msg2.get("thinking") or "").strip()

    is_anomalous, event_category = _parse_verdict_and_category(verdict_raw, description)

    return {
        "description": description,
        "verdict": "ANOMALOUS" if is_anomalous else "NORMAL",
        "event_type": event_category,
        "confidence": 0.95 if is_anomalous else 0.15,
        "keyframe_b64": keyframe_b64,
    }


def send_event_to_backend(
    qwen_result: dict,
    backend_url: str,
    camera_id: str,
    location: str,
    event_timestamp: str,
    window_start: str = "",
    window_end: str = "",
    clip_filename: str | None = None,
) -> bool:
    """Invia l'evento formattato a POST /events di backend.py."""
    tags = ["person"]
    if qwen_result["verdict"] == "ANOMALOUS":
        tags.append("anomaly")

    metadata: dict = {
        "confidence": qwen_result["confidence"],
        "tags": tags,
        "frame_base64": qwen_result["keyframe_b64"],
    }
    if window_start and window_end:
        metadata["window_start"] = window_start
        metadata["window_end"] = window_end
    if clip_filename:
        metadata["clip_filename"] = clip_filename

    event_type = qwen_result.get("event_type") or (
        "intrusion" if qwen_result["verdict"] == "ANOMALOUS" else "normal_activity"
    )

    payload = {
        "timestamp": event_timestamp,
        "camera_id": camera_id,
        "location": location,
        "description": qwen_result["description"],
        "event_type": event_type,
        "metadata": metadata,
    }

    try:
        response = httpx.post(f"{backend_url}/events", json=payload, timeout=10.0)
        if response.status_code == 201:
            data = response.json()
            clip_info = f" | Clip: {clip_filename}" if clip_filename else ""
            print(
                f"Evento salvato su MongoDB | ID: {data['id']} | Camera: {camera_id} | "
                f"Tipo: {data['event_type']} | Verdetto: {qwen_result['verdict']}{clip_info}"
            )
            return True
        print(f"Errore backend ({response.status_code}): {response.text}")
        return False
    except httpx.ConnectError:
        print(f"Impossibile connettersi al backend su {backend_url}. Docker è avviato?")
        return False


def main():
    parser = argparse.ArgumentParser(description="Bridge Qwen-VL -> FastAPI Backend (Producer con Motion Filter 1s e RQ)")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--folder",
        help="Percorso della cartella contenente i frame estratti (es. frames_qwen/video_01)",
    )
    source_group.add_argument(
        "--stream",
        help="URL dello stream RTMP live (es. rtmp://127.0.0.1:1935/live/live)",
    )

    parser.add_argument("--camera", default="micc_lab", help="ID telecamera (default: micc_lab)")
    parser.add_argument("--location", default="Laboratorio MICC", help="Descrizione luogo")
    parser.add_argument(
        "--split-camera-ids",
        action="store_true",
        help="Usa ID camera distinti per ciascuna vista (es. micc_lab_v1, micc_lab_v2)",
    )
    parser.add_argument(
        "--context",
        default="a university computer science research laboratory with desks and computers",
        help="Contesto inglese per il prompt VLM",
    )
    parser.add_argument("--is-360", action="store_true", help="Attiva istruzione anti-distorsione 360°")
    parser.add_argument(
        "--dewarp-views",
        default="",
        help="Angoli yaw separati da virgola per viste flat rettilinee (es. '-80,80')",
    )
    parser.add_argument("--dewarp-pitch", type=float, default=22.0, help="Inclinazione verso il basso (default: 22.0)")
    parser.add_argument("--dewarp-fov", type=float, default=95.0, help="Campo visivo orizzontale (default: 95.0)")
    parser.add_argument("--dewarp-size", type=int, default=640, help="Risoluzione quadrata viste flat (default: 640)")

    # Parametri Buffer Circolare e Pre-filtro Movimento
    parser.add_argument("--buffer-seconds", type=float, default=4.0, help="Durata del buffer circolare in secondi (default: 4.0)")
    parser.add_argument("--sample-fps", type=float, default=5.0, help="FPS di sottocampionamento nel buffer (default: 5.0)")
    parser.add_argument("--step-seconds", type=float, default=2.0, help="Intervallo tra scansioni del producer in --loop (default: 2.0)")
    parser.add_argument("--max-frames", type=int, default=8, help="Numero di frame estratti dal buffer per Qwen (default: 8)")
    parser.add_argument(
        "--motion-threshold",
        type=float,
        default=2.0,
        help="Soglia minima di differenza pixel (campionamento ogni 1s) per attivare Qwen (0 = disattiva filtro)",
    )
    parser.add_argument("--clips-dir", default="clips", help="Cartella locale dove salvare le clip .mp4 anomale")
    parser.add_argument(
        "--only-anomalies",
        action="store_true",
        help="Invia al database solo gli eventi classificati come ANOMALOUS (scarta i NORMAL)",
    )

    # Coda Redis (RQ)
    parser.add_argument(
        "--use-rq",
        action="store_true",
        help="Accoda le finestre con movimento su Redis Queue (RQ) invece di bloccare l'acquisizione",
    )
    parser.add_argument(
        "--redis-url",
        default=os.getenv("REDIS_URL", DEFAULT_REDIS_URL),
        help="URL server Redis per RQ (default: redis://127.0.0.1:6379/0)",
    )
    parser.add_argument("--rq-queue", default="qwen_inference", help="Nome coda RQ (default: qwen_inference)")

    parser.add_argument("--backend", default=DEFAULT_BACKEND_URL, help="URL backend FastAPI")
    parser.add_argument("--ollama", default=DEFAULT_OLLAMA_URL, help="URL API chat di Ollama")
    parser.add_argument("--model", default=DEFAULT_QWEN_MODEL, help="Nome modello Qwen su Ollama")
    parser.add_argument("--loop", action="store_true", help="Monitoraggio continuo sullo stream RTMP")
    parser.add_argument("--mock", action="store_true", help="Simula risposta ANOMALOUS per test senza GPU")
    args = parser.parse_args()

    rq_queue = None
    if args.use_rq:
        if not HAS_RQ:
            print("Errore: librerie 'redis' e 'rq' non installate. Esegui: pip install redis rq")
            sys.exit(1)
        redis_conn = Redis.from_url(args.redis_url)
        redis_conn.ping()
        rq_queue = Queue(args.rq_queue, connection=redis_conn)
        print(f"Connesso a Redis Queue '{args.rq_queue}' su {args.redis_url}")

    dewarp_yaws = [float(y.strip()) for y in args.dewarp_views.split(",") if y.strip()]

    # Modalità cartella statica (retrocompatibile)
    if args.folder:
        folder_path = Path(args.folder)
        if not folder_path.exists() or not folder_path.is_dir():
            print(f"Cartella non trovata: {folder_path}")
            sys.exit(1)

        images_b64 = collect_frames(folder_path, max_frames=args.max_frames)
        if not images_b64:
            print(f"Nessuna immagine (.jpg/.png) trovata in {folder_path}")
            sys.exit(1)

        now_iso = datetime.now().isoformat(timespec="seconds")
        result = analyze_frames_with_qwen(
            images_b64=images_b64,
            ollama_url=args.ollama,
            model_name=args.model,
            context=args.context,
            is_360=args.is_360,
            mock=args.mock,
        )
        print(f"Verdetto: {result['verdict']} ({result['event_type']}) | {result['description']}\n")
        send_event_to_backend(
            qwen_result=result,
            backend_url=args.backend,
            camera_id=args.camera,
            location=args.location,
            event_timestamp=now_iso,
        )
        return

    # Modalità stream RTMP con Buffer Circolare Temporale + Pre-filtro Movimento 1s
    stream_buffer = CircularStreamBuffer(
        stream_url=args.stream,
        buffer_seconds=args.buffer_seconds,
        sample_fps=args.sample_fps,
    )
    stream_buffer.start()
    print(
        f"Avvio buffer circolare su '{args.stream}' "
        f"(finestra={args.buffer_seconds}s @ {args.sample_fps} FPS | soglia movimento 1s={args.motion_threshold})..."
    )

    dewarper: EquirectangularDewarper | None = None
    clips_dir = Path(args.clips_dir)

    try:
        target_min_frames = max(args.max_frames, int(args.buffer_seconds * args.sample_fps * 0.8))
        wait_start = time.time()
        while len(stream_buffer.snapshot()) < target_min_frames:
            if stream_buffer.error:
                raise stream_buffer.error
            if time.time() - wait_start > 20.0:
                raise TimeoutError("Timeout durante il riempimento iniziale del buffer RTMP.")
            time.sleep(0.1)

        while True:
            if stream_buffer.error:
                raise stream_buffer.error

            window = stream_buffer.snapshot()
            if len(window) < 2:
                time.sleep(0.2)
                continue

            timestamps = [ts for ts, _ in window]
            ts_start_epoch = timestamps[0]
            ts_end_epoch = timestamps[-1]
            duration_sec = max(0.1, ts_end_epoch - ts_start_epoch)
            t_start_str = datetime.fromtimestamp(ts_start_epoch).isoformat(timespec="seconds")
            t_end_str = datetime.fromtimestamp(ts_end_epoch).isoformat(timespec="seconds")
            raw_frames = [frm for _, frm in window]

            # Prepara le viste da analizzare
            views_frames: list[tuple[str, str, str, list[np.ndarray]]] = []
            if dewarp_yaws:
                if dewarper is None:
                    h, w = raw_frames[0].shape[:2]
                    dewarper = EquirectangularDewarper(
                        eq_width=w,
                        eq_height=h,
                        out_width=args.dewarp_size,
                        out_height=args.dewarp_size,
                        fov=args.dewarp_fov,
                    )
                for idx, yaw in enumerate(dewarp_yaws):
                    view_tag = f"{args.camera}_v{idx + 1}" if len(dewarp_yaws) > 1 else args.camera
                    cam_id = view_tag if args.split_camera_ids else args.camera
                    loc_label = (
                        f"{args.location} (vista {idx + 1}, yaw {int(yaw)}°)"
                        if len(dewarp_yaws) > 1
                        else args.location
                    )
                    projected = [dewarper.project(f, yaw_deg=yaw, pitch_deg=args.dewarp_pitch) for f in raw_frames]
                    views_frames.append((cam_id, view_tag, loc_label, projected))
                effective_is_360 = False
            else:
                resized_frames = [cv2.resize(f, (1280, 640)) for f in raw_frames]
                views_frames.append((args.camera, args.camera, args.location, resized_frames))
                effective_is_360 = args.is_360

            for cam_id, view_tag, loc_label, view_seq in views_frames:
                # Aggiorna il fotogramma live su FastAPI per l'anteprima nella dashboard Streamlit
                push_live_frame_to_backend(cam_id, view_seq[-1], args.backend)

                # 1. Pre-filtro di movimento su frame campionati a distanza di 1 secondo
                if args.motion_threshold > 0 and not args.mock:
                    has_motion, motion_score = detect_motion_every_second(
                        timestamps=timestamps,
                        frames_bgr=view_seq,
                        threshold=args.motion_threshold,
                        interval_sec=1.0,
                    )
                    if not has_motion:
                        print(
                            f"[{t_end_str}] [{view_tag}] Scena statica (diff 1s={motion_score} < {args.motion_threshold}) "
                            "-> Skip inferenza Qwen."
                        )
                        continue
                    print(f"[{t_end_str}] [{view_tag}] Movimento rilevato (diff 1s={motion_score} >= {args.motion_threshold})")

                # 2A. Modalità disaccoppiata con Redis Queue (RQ)
                if rq_queue is not None:
                    full_buffer_b64 = [encode_frame_bgr_base64(f) for f in view_seq]
                    job_payload = {
                        "frames_b64": full_buffer_b64,
                        "camera_id": cam_id,
                        "view_tag": view_tag,
                        "location": loc_label,
                        "ts_end_epoch": ts_end_epoch,
                        "duration_sec": duration_sec,
                        "window_start": t_start_str,
                        "window_end": t_end_str,
                        "sample_fps": args.sample_fps,
                        "max_frames": args.max_frames,
                        "context": args.context,
                        "is_360": effective_is_360,
                        "only_anomalies": args.only_anomalies,
                        "mock": args.mock,
                        "ollama_url": args.ollama,
                        "model_name": args.model,
                        "backend_url": args.backend,
                        "clips_dir": str(clips_dir),
                    }
                    job = rq_queue.enqueue("rq_worker.process_qwen_window_job", job_payload, job_timeout=300)
                    print(f"[{t_end_str}] [{view_tag}] Finestra accodata su RQ (job_id={job.id}, coda={len(rq_queue)})\n")
                    continue

                # 2B. Modalità sincrona diretta (fallback senza RQ)
                sampled_seq = sample_uniform(view_seq, args.max_frames)
                images_b64 = [encode_frame_bgr_base64(f) for f in sampled_seq]

                print(
                    f"[{t_end_str}] Analisi finestra {duration_sec:.1f}s ({len(view_seq)} frame nel buffer, "
                    f"{len(images_b64)} inviati a Qwen) per '{view_tag}'..."
                )
                result = analyze_frames_with_qwen(
                    images_b64=images_b64,
                    ollama_url=args.ollama,
                    model_name=args.model,
                    context=args.context,
                    duration_sec=duration_sec,
                    t_start=t_start_str,
                    t_end=t_end_str,
                    is_360=effective_is_360,
                    mock=args.mock,
                )
                print(
                    f"[{view_tag}] Verdetto: {result['verdict']} ({result['event_type']}) | "
                    f"{result['description']}\n"
                )

                clip_filename: str | None = None
                if result["verdict"] == "ANOMALOUS":
                    safe_ts = datetime.fromtimestamp(ts_end_epoch).strftime("%Y%m%d_%H%M%S")
                    clip_path = clips_dir / f"{view_tag}_{safe_ts}.mp4"
                    save_clip_mp4(view_seq, clip_path, fps=args.sample_fps)
                    clip_filename = clip_path.name
                    print(f"ANOMALIA RILEVATA -> Clip salvata in '{clip_path}' ({len(view_seq)} frame)")
                    upload_clip_to_backend(clip_path, args.backend)
                else:
                    if args.only_anomalies:
                        print(f"[{view_tag}] Nessuna anomalia: buffer scartato.")
                        continue

                send_event_to_backend(
                    qwen_result=result,
                    backend_url=args.backend,
                    camera_id=cam_id,
                    location=loc_label,
                    event_timestamp=t_end_str,
                    window_start=t_start_str,
                    window_end=t_end_str,
                    clip_filename=clip_filename,
                )

            if not args.loop:
                break

            time.sleep(args.step_seconds)
    finally:
        stream_buffer.stop()


if __name__ == "__main__":
    main()