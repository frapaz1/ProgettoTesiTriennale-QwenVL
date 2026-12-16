import argparse
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from qwen_bridge import EquirectangularDewarper

try:
    import imageio.v2 as imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False


def open_writer(path: Path, fps: float, width: int, height: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    if HAS_IMAGEIO:
        try:
            return (
                "imageio",
                imageio.get_writer(
                    str(path),
                    fps=fps,
                    codec="libx264",
                    pixelformat="yuv420p",
                    macro_block_size=1,
                ),
            )
        except Exception as ex:
            print(f"Avviso: fallback OpenCV per {path.name} ({ex})")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    return ("cv2", writer)


def write_frame(writer_tuple, frame_bgr: np.ndarray) -> None:
    kind, writer = writer_tuple
    if kind == "imageio":
        writer.append_data(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    else:
        writer.write(frame_bgr)


def close_writer(writer_tuple) -> None:
    _, writer = writer_tuple
    writer.close() if writer_tuple[0] == "imageio" else writer.release()


def main():
    parser = argparse.ArgumentParser(
        description="Registra clip reali dallo stream RTMP (raw 360° + viste dewarped flat)"
    )
    parser.add_argument(
        "--stream",
        default="rtmp://127.0.0.1:1935/live/live",
        help="URL dello stream RTMP della telecamera (default: rtmp://127.0.0.1:1935/live/live)",
    )
    parser.add_argument(
        "--label",
        default="sessione_test",
        help="Etichetta della scena registrata (es. camminata, corsa, caduta, oggetto_abbandonato)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=15.0,
        help="Durata massima registrazione in secondi (0 = registra fino a Ctrl+C)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="FPS target dei file MP4 salvati (default: 10.0)",
    )
    parser.add_argument(
        "--dewarp-views",
        default="-80,80",
        help="Angoli yaw separati da virgola per salvare anche le viste flat (vuoto = solo raw 360°)",
    )
    parser.add_argument("--dewarp-pitch", type=float, default=22.0, help="Pitch dewarping (default: 22.0)")
    parser.add_argument("--dewarp-fov", type=float, default=95.0, help="FOV dewarping (default: 95.0)")
    parser.add_argument("--dewarp-size", type=int, default=640, help="Risoluzione viste flat (default: 640)")
    parser.add_argument("--out-dir", default="recorded_dataset", help="Cartella di destinazione")
    args = parser.parse_args()

    stop_requested = False

    def _handle_sigint(sig, frame):
        nonlocal stop_requested
        stop_requested = True
        print("\nInterruzione ricevuta, chiusura e finalizzazione dei file MP4...")

    signal.signal(signal.SIGINT, _handle_sigint)

    cap = cv2.VideoCapture(args.stream)
    if not cap.isOpened():
        print(f"Errore: impossibile aprire lo stream RTMP '{args.stream}'")
        sys.exit(1)

    ret, first_frame = cap.read()
    if not ret or first_frame is None:
        print("Errore: stream aperto ma nessun frame ricevuto.")
        cap.release()
        sys.exit(1)

    eq_h, eq_w = first_frame.shape[:2]
    yaws = [float(y.strip()) for y in args.dewarp_views.split(",") if y.strip()]

    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = Path(args.out_dir) / f"{ts_tag}_{args.label}"
    session_dir.mkdir(parents=True, exist_ok=True)

    raw_path = session_dir / f"{args.label}_raw360.mp4"
    raw_writer = open_writer(raw_path, args.fps, eq_w, eq_h)

    dewarper = None
    view_writers = []
    if yaws:
        dewarper = EquirectangularDewarper(
            eq_width=eq_w,
            eq_height=eq_h,
            out_width=args.dewarp_size,
            out_height=args.dewarp_size,
            fov=args.dewarp_fov,
        )
        for idx, yaw in enumerate(yaws):
            v_path = session_dir / f"{args.label}_v{idx + 1}_yaw{int(yaw)}.mp4"
            view_writers.append((yaw, open_writer(v_path, args.fps, args.dewarp_size, args.dewarp_size)))

    print(f"Registrazione avviata in: {session_dir}")
    print(f"Risoluzione stream 360°: {eq_w}x{eq_h} @ {args.fps} FPS | Viste flat: {yaws}")
    if args.duration > 0:
        print(f"Durata impostata: {args.duration:.1f}s (premi Ctrl+C per fermare prima)...")
    else:
        print("Registrazione continua attiva (premi Ctrl+C per fermare e salvare)...")

    frame_interval = 1.0 / max(args.fps, 1.0)
    start_time = time.time()
    last_write = 0.0
    saved_frames = 0

    try:
        current_frame = first_frame
        while not stop_requested:
            now = time.time()
            if args.duration > 0 and (now - start_time) >= args.duration:
                break

            if now - last_write >= frame_interval:
                write_frame(raw_writer, current_frame)
                if dewarper is not None:
                    for yaw, vw in view_writers:
                        flat = dewarper.project(current_frame, yaw_deg=yaw, pitch_deg=args.dewarp_pitch)
                        write_frame(vw, flat)
                saved_frames += 1
                last_write = now

            ret, frm = cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            current_frame = frm
    finally:
        cap.release()
        close_writer(raw_writer)
        for _, vw in view_writers:
            close_writer(vw)

    elapsed = time.time() - start_time
    print(f"Registrazione completata ({elapsed:.1f}s, {saved_frames} frame salvati) in '{session_dir}'.")


if __name__ == "__main__":
    main()