import argparse
import cv2
import numpy as np


class EquirectangularDewarper:
    """Proietta un frame equirettangolare 360° in una vista prospettica rettilinea (flat)."""

    def __init__(self, eq_width: int, eq_height: int, out_width: int = 640, out_height: int = 640, fov: float = 90.0):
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

        # Griglia pixel dell'immagine di output (vista flat)
        u, v = np.meshgrid(np.arange(self.out_width), np.arange(self.out_height))
        x = u - 0.5 * self.out_width
        y = 0.5 * self.out_height - v
        z = np.full_like(x, f, dtype=np.float32)

        # Normalizzazione dei raggi 3D nello spazio camera
        norm = np.sqrt(x**2 + y**2 + z**2)
        dirs = np.stack([x / norm, y / norm, z / norm], axis=-1)

        # Matrici di rotazione (pitch intorno a X, yaw intorno a Y)
        pitch = np.deg2rad(pitch_deg)
        yaw = np.deg2rad(yaw_deg)

        rx = np.array([
            [1, 0, 0],
            [0, np.cos(pitch), -np.sin(pitch)],
            [0, np.sin(pitch), np.cos(pitch)],
        ], dtype=np.float32)

        ry = np.array([
            [np.cos(yaw), 0, np.sin(yaw)],
            [0, 1, 0],
            [-np.sin(yaw), 0, np.cos(yaw)],
        ], dtype=np.float32)

        rot = ry @ rx
        rotated = dirs @ rot.T

        rx_dir = rotated[..., 0]
        ry_dir = rotated[..., 1]
        rz_dir = rotated[..., 2]

        # Conversione da coordinate sferiche (lon, lat) a pixel equirettangolari
        lon = np.arctan2(rx_dir, rz_dir)
        lat = np.arcsin(np.clip(ry_dir, -1.0, 1.0))

        map_x = ((lon / np.pi + 1.0) * 0.5 * self.eq_width).astype(np.float32)
        map_y = ((0.5 - lat / np.pi) * self.eq_height).astype(np.float32)

        self._maps_cache[key] = (map_x, map_y)
        return map_x, map_y

    def project(self, eq_frame: np.ndarray, yaw_deg: float = 0.0, pitch_deg: float = -10.0) -> np.ndarray:
        map_x, map_y = self._build_maps(yaw_deg, pitch_deg)
        return cv2.remap(
            eq_frame,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )


def main():
    parser = argparse.ArgumentParser(description="Test dewarping da frame 360° a viste prospettiche flat")
    parser.add_argument("--source", required=True, help="Percorso immagine/video locale oppure URL RTMP (es. rtmp://127.0.0.1:1935/live/live)")
    parser.add_argument("--views", default="-90,90", help="Angoli yaw separati da virgola (es. -90,90 oppure -120,0,120)")
    parser.add_argument("--pitch", type=float, default=-10.0, help="Inclinazione verticale in gradi (negativo = guarda leggermente verso il basso)")
    parser.add_argument("--fov", type=float, default=90.0, help="Campo visivo orizzontale in gradi (default: 90)")
    parser.add_argument("--size", type=int, default=640, help="Risoluzione quadrata di ciascuna vista flat (default: 640)")
    args = parser.parse_args()

    # Lettura di un singolo frame da immagine, video o stream RTMP
    if args.source.lower().endswith((".jpg", ".jpeg", ".png")):
        frame = cv2.imread(args.source)
    else:
        cap = cv2.VideoCapture(args.source)
        # Scarta i primi frame per stabilizzare lo stream RTMP
        frame = None
        for _ in range(15):
            ret, frm = cap.read()
            if ret:
                frame = frm
        cap.release()

    if frame is None:
        raise RuntimeError(f"Impossibile leggere un frame valido da: {args.source}")

    h, w = frame.shape[:2]
    dewarper = EquirectangularDewarper(eq_width=w, eq_height=h, out_width=args.size, out_height=args.size, fov=args.fov)

    cv2.imwrite("debug_360_originale.jpg", frame)
    print(f"Salvato: debug_360_originale.jpg ({w}x{h})")

    yaws = [float(y.strip()) for y in args.views.split(",") if y.strip()]
    for idx, yaw in enumerate(yaws):
        flat = dewarper.project(frame, yaw_deg=yaw, pitch_deg=args.pitch)
        out_name = f"debug_flat_view{idx+1}_yaw{int(yaw)}.jpg"
        cv2.imwrite(out_name, flat)
        print(f"Salvato: {out_name} (yaw={yaw}°, pitch={args.pitch}°, fov={args.fov}°)")


if __name__ == "__main__":
    main()