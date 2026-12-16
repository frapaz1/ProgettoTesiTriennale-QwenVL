import argparse
import base64
import os
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from redis import Redis
from rq import Queue, Worker

from qwen_bridge import (
    DEFAULT_BACKEND_URL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_QWEN_MODEL,
    analyze_frames_with_qwen,
    sample_uniform,
    save_clip_mp4,
    send_event_to_backend,
    upload_clip_to_backend,
)


def decode_b64_to_bgr(img_b64: str) -> np.ndarray:
    raw = base64.b64decode(img_b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError("Impossibile decodificare frame JPEG da Base64.")
    return frame


def process_qwen_window_job(job_payload: dict) -> dict:
    """
    Job eseguito da Redis Queue (RQ) per analizzare una finestra video con Qwen-VL
    in modo disaccoppiato dall'acquisizione RTMP.
    """
    frames_b64: list[str] = job_payload["frames_b64"]
    cam_id: str = job_payload["camera_id"]
    view_tag: str = job_payload["view_tag"]
    loc_label: str = job_payload["location"]
    ts_end_epoch: float = job_payload["ts_end_epoch"]
    duration_sec: float = job_payload["duration_sec"]
    t_start_str: str = job_payload["window_start"]
    t_end_str: str = job_payload["window_end"]
    sample_fps: float = job_payload.get("sample_fps", 5.0)
    max_frames: int = job_payload.get("max_frames", 6)
    context: str = job_payload["context"]
    is_360: bool = job_payload.get("is_360", False)
    only_anomalies: bool = job_payload.get("only_anomalies", False)
    mock: bool = job_payload.get("mock", False)

    ollama_url: str = job_payload.get("ollama_url", DEFAULT_OLLAMA_URL)
    model_name: str = job_payload.get("model_name", DEFAULT_QWEN_MODEL)
    backend_url: str = job_payload.get("backend_url", DEFAULT_BACKEND_URL)
    clips_dir = Path(job_payload.get("clips_dir", "clips"))

    sampled_b64 = sample_uniform(frames_b64, max_frames)

    print(
        f"[RQ WORKER] Analisi '{view_tag}' ({t_start_str} -> {t_end_str}) | "
        f"{len(frames_b64)} frame nel buffer, {len(sampled_b64)} inviati a Qwen..."
    )

    result = analyze_frames_with_qwen(
        images_b64=sampled_b64,
        ollama_url=ollama_url,
        model_name=model_name,
        context=context,
        duration_sec=duration_sec,
        t_start=t_start_str,
        t_end=t_end_str,
        is_360=is_360,
        mock=mock,
    )

    print(f"[RQ WORKER] [{view_tag}] Verdetto: {result['verdict']} | {result['description']}\n")

    clip_filename: str | None = None
    if result["verdict"] == "ANOMALOUS":
        safe_ts = datetime.fromtimestamp(ts_end_epoch).strftime("%Y%m%d_%H%M%S")
        clip_path = clips_dir / f"{view_tag}_{safe_ts}.mp4"
        bgr_frames = [decode_b64_to_bgr(b) for b in frames_b64]
        save_clip_mp4(bgr_frames, clip_path, fps=sample_fps)
        clip_filename = clip_path.name
        print(f"[RQ WORKER] ANOMALIA -> Clip salvata '{clip_path}' ({len(bgr_frames)} frame)")
        upload_clip_to_backend(clip_path, backend_url)
    else:
        if only_anomalies:
            print(f"[RQ WORKER] [{view_tag}] Nessuna anomalia: evento scartato.")
            return {"verdict": "NORMAL", "saved": False}

    saved = send_event_to_backend(
        qwen_result=result,
        backend_url=backend_url,
        camera_id=cam_id,
        location=loc_label,
        event_timestamp=t_end_str,
        window_start=t_start_str,
        window_end=t_end_str,
        clip_filename=clip_filename,
    )
    return {"verdict": result["verdict"], "saved": saved, "clip_filename": clip_filename}


def main():
    parser = argparse.ArgumentParser(description="Worker Redis Queue (RQ) per inferenza Qwen-VL")
    parser.add_argument(
        "--redis-url",
        default=os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0"),
        help="URL di connessione a Redis (default: redis://127.0.0.1:6379/0)",
    )
    parser.add_argument("--queue", default="qwen_inference", help="Nome coda RQ (default: qwen_inference)")
    parser.add_argument("--burst", action="store_true", help="Elabora i job presenti e termina")
    args = parser.parse_args()

    redis_conn = Redis.from_url(args.redis_url)
    queue = Queue(args.queue, connection=redis_conn)
    print(f"Avvio RQ Worker in ascolto sulla coda '{args.queue}' ({args.redis_url})...")
    worker = Worker([queue], connection=redis_conn)
    worker.work(burst=args.burst)


if __name__ == "__main__":
    main()