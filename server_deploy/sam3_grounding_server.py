#!/usr/bin/env python3
"""【租用 GPU 卡 2】项目 B (RPent / Harness VLA) 专用 Meta SAM 3 开放词汇分割定位服务 (port 8001)。

与租卡 1 (`pi05_rtc_server.py`) 完全物理分卡隔离，避免双大模型 OOM 与延迟抖动：
  - 加载官方 Meta `sam3` (`build_sam3_image_model` + `Sam3Processor` + `SAM3_CHECKPOINT_PATH`)；
  - 对外提供 `GET /health` 与 `POST /segment`（严格对齐 `rpent_piper/robots/piper/toolkit.py` 契约）；
  - 对分割掩码自动执行**内缩腐蚀（distance-transform / interior erosion）**，返回落在物体内部而非边缘的
    鲁棒质心 `(u, v)` 与多点内部采样坐标 `sample_points`，防止 D405 边缘深度飞点导致 3D 漂移！
"""
from __future__ import annotations

import argparse
import base64
import inspect
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple


def compute_robust_mask_anchor(
    mask_2d: Any,
    max_sample_points: int = 9,
) -> Tuple[float, float, List[float], int, List[List[float]]]:
    """Compute interior centroid (u, v), bbox [x1, y1, x2, y2], area, and interior sample points."""
    import numpy as np  # type: ignore

    m = np.asarray(mask_2d, dtype=bool)
    ys, xs = np.where(m)
    if ys.size == 0:
        raise ValueError("Empty segmentation mask")

    x1, x2 = float(xs.min()), float(xs.max())
    y1, y2 = float(ys.min()), float(ys.max())
    area = int(ys.size)

    # Erode 2-3 px inward (pure NumPy, zero OpenCV/SciPy requirement) so depth sampling avoids edges
    interior = m.copy()
    for _ in range(2):
        if interior.shape[0] < 3 or interior.shape[1] < 3:
            break
        eroded = (
            interior[1:-1, 1:-1]
            & interior[:-2, 1:-1]
            & interior[2:, 1:-1]
            & interior[1:-1, :-2]
            & interior[1:-1, 2:]
        )
        if int(eroded.sum()) < 12:
            break
        nxt = np.zeros_like(interior)
        nxt[1:-1, 1:-1] = eroded
        interior = nxt

    iy, ix = np.where(interior)
    if iy.size == 0:
        iy, ix = ys, xs

    # Pick interior point closest to geometric mean (handles concave/C-shaped objects like open boxes!)
    mean_x = float(ix.mean())
    mean_y = float(iy.mean())
    dists = (ix.astype(np.float32) - mean_x) ** 2 + (iy.astype(np.float32) - mean_y) ** 2
    best = int(np.argmin(dists))
    u = float(ix[best])
    v = float(iy[best])

    # Sample evenly spaced interior coordinates for robust median D405 depth estimation
    step = max(1, iy.size // max_sample_points)
    pts = [[float(ix[i]), float(iy[i])] for i in range(0, iy.size, step)[:max_sample_points]]
    return u, v, [x1, y1, x2, y2], area, pts


class SAM3GroundingEngine:
    """Thread-safe Meta SAM 3 text-prompted segmentation engine."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: str = "cuda",
        score_threshold: float = 0.25,
    ) -> None:
        import torch  # type: ignore
        from sam3.model.sam3_image_processor import Sam3Processor  # type: ignore
        from sam3.model_builder import build_sam3_image_model  # type: ignore

        self.torch = torch
        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.score_threshold = float(score_threshold)
        self.checkpoint_path = checkpoint_path or os.environ.get("SAM3_CHECKPOINT_PATH", "")
        self._lock = threading.Lock()
        self._req_count = 0

        build_kwargs: Dict[str, Any] = {}
        sig = inspect.signature(build_sam3_image_model)
        if self.checkpoint_path:
            if "checkpoint_path" in sig.parameters:
                build_kwargs["checkpoint_path"] = self.checkpoint_path
            elif "checkpoint" in sig.parameters:
                build_kwargs["checkpoint"] = self.checkpoint_path
        if "device" in sig.parameters:
            build_kwargs["device"] = self.device

        print(f"[Card2] Loading Meta SAM 3 model (ckpt={self.checkpoint_path or 'default'}, device={self.device})...", flush=True)
        self.model = build_sam3_image_model(**build_kwargs)
        if hasattr(self.model, "to"):
            self.model = self.model.to(self.device)
        if hasattr(self.model, "eval"):
            self.model.eval()
        self.processor = Sam3Processor(self.model)
        print("[Card2] SAM 3 Grounding Engine ready!", flush=True)

    def segment(self, image_b64: str, prompt: str) -> Dict[str, Any]:
        import numpy as np  # type: ignore
        from PIL import Image  # type: ignore

        raw = base64.b64decode(image_b64)
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")

        with self._lock:
            t0 = time.monotonic()
            with self.torch.inference_mode():
                state = self.processor.set_image(pil_img)
                output = self.processor.set_text_prompt(state=state, prompt=prompt)

            masks = output.get("masks")
            scores = output.get("scores")
            self._req_count += 1
            infer_ms = (time.monotonic() - t0) * 1000.0

        if masks is None or len(masks) == 0:
            return {"ok": False, "prompt": prompt, "error": "no_mask_detected", "infer_ms": round(infer_ms, 2)}

        if hasattr(scores, "detach"):
            scores_np = scores.detach().float().cpu().numpy().reshape(-1)
        else:
            scores_np = np.asarray(scores, dtype=np.float32).reshape(-1)

        best_idx = int(np.argmax(scores_np))
        best_score = float(scores_np[best_idx])
        if best_score < self.score_threshold:
            return {
                "ok": False,
                "prompt": prompt,
                "error": f"low_confidence ({best_score:.3f} < {self.score_threshold})",
                "score": best_score,
                "infer_ms": round(infer_ms, 2),
            }

        best_mask = masks[best_idx]
        if hasattr(best_mask, "detach"):
            best_mask = best_mask.detach().cpu().numpy()
        best_mask = np.squeeze(best_mask) > 0.5

        u, v, bbox, area, sample_points = compute_robust_mask_anchor(best_mask)
        return {
            "ok": True,
            "prompt": prompt,
            "u": round(u, 2),
            "v": round(v, 2),
            "bbox": [round(c, 2) for c in bbox],
            "area_px": area,
            "score": round(best_score, 4),
            "sample_points": sample_points,
            "infer_ms": round(infer_ms, 2),
        }

    def health_info(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "service": "piper_sam3_grounding_server",
            "device": self.device,
            "checkpoint": self.checkpoint_path or "hf_default",
            "requests": self._req_count,
        }


def make_handler(engine: SAM3GroundingEngine):
    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, engine.health_info())
                return
            self._send_json(404, {"ok": False, "error": f"Unknown path: {self.path}"})

        def do_POST(self) -> None:
            if self.path != "/segment":
                self._send_json(404, {"ok": False, "error": f"Unknown path: {self.path}"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            try:
                prompt = str(body.get("prompt", "")).strip()
                img_b64 = str(body.get("image_png_b64") or body.get("image_b64") or "")
                if not prompt or not img_b64:
                    raise ValueError("Both `prompt` and `image_png_b64` (or `image_b64`) are required.")
                res = engine.segment(image_b64=img_b64, prompt=prompt)
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

        def log_message(self, fmt: str, *args: object) -> None:
            return

    return _Handler


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Card 2 Meta SAM 3 Grounding Server for Project B (RPent)")
    p.add_argument("--checkpoint", default="", help="Path to sam3.pt (or set SAM3_CHECKPOINT_PATH)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--device", default="cuda")
    p.add_argument("--score-threshold", type=float, default=0.25)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    engine = SAM3GroundingEngine(
        checkpoint_path=args.checkpoint or None,
        device=args.device,
        score_threshold=args.score_threshold,
    )
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[Card2] SAM 3 Grounding listening on http://{args.host}:{args.port} (GET /health, POST /segment)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[Card2] Shutting down cleanly...", flush=True)
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
