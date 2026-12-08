"""Real localhost dual-port TCP/HTTP servers simulating Rented GPU Card 1 (VLA+RTC) & Card 2 (SAM 3).

用于在 Mac 本机零 GPU 条件下，真实走通跨 Socket 网络延迟、RTC 前缀透传、
超时容错、以及项目 B 双卡分卡部署（port 8000 + port 8001）的完整通信链路。
"""
from __future__ import annotations

import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple


class LocalCard1VLAServer:
    """Simulates GPU Card 1 (`lerobot-policy-server` pi05 + RTC) on 127.0.0.1:<port>."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        latency_ms: float = 95.0,
        ready_pose_rad: Optional[List[float]] = None,
        chunk_size: int = 50,
    ) -> None:
        self.host = host
        self.latency_ms = latency_ms
        self.ready_pose = ready_pose_rad or [0.0, 1.25, -0.75, 0.0, 0.35, 0.0]
        self.chunk_size = chunk_size
        self.request_count = 0
        self.rtc_requests_seen = 0
        self._phase_tick = 0
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer((host, port), self._make_handler())
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def reset_phase(self) -> None:
        with self._lock:
            self._phase_tick = 0

    def _make_handler(self):
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    out = json.dumps(
                        {
                            "ok": True,
                            "service": "local_mock_vla_card1",
                            "policy_path": "mock/pi05_lora",
                            "rtc_supported": True,
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                if self.path == "/reset":
                    parent.reset_phase()
                    out = json.dumps({"ok": True}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    return
                if self.path != "/infer":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))

                time.sleep(parent.latency_ms / 1000.0)

                state = [float(x) for x in payload["state"]]
                rtc = payload.get("rtc", {}) or {}
                prev_tail = rtc.get("prev_chunk_tail")
                delay_steps = int(rtc.get("delay_steps", 0))

                with parent._lock:
                    parent.request_count += 1
                    if prev_tail:
                        parent.rtc_requests_seen += 1
                    phase_start = parent._phase_tick
                    parent._phase_tick += max(1, parent.chunk_size // 3)

                actions: List[List[float]] = []
                base = parent.ready_pose
                for step in range(parent.chunk_size):
                    t = phase_start + step
                    if t < 16:
                        s = t / 16.0
                        q = [
                            base[0] + 0.10 * s,
                            base[1] + 0.18 * s,
                            base[2] - 0.12 * s,
                            base[3],
                            base[4] + 0.08 * s,
                            base[5],
                        ]
                        g = 0.068
                    elif t < 34:
                        q = [
                            base[0] + 0.10,
                            base[1] + 0.18,
                            base[2] - 0.12,
                            base[3],
                            base[4] + 0.08,
                            base[5],
                        ]
                        g = 0.005  # Command closed to grasp blue cube (~27mm)
                    else:
                        s = min(1.0, (t - 34) / 18.0)
                        q = [
                            base[0] + 0.10 - 0.06 * s,
                            base[1] + 0.18 - 0.22 * s,
                            base[2] - 0.12 + 0.18 * s,
                            base[3],
                            base[4] + 0.08 - 0.06 * s,
                            base[5],
                        ]
                        g = 0.005

                    # RTC soft-prefix guidance simulation: anchor first `delay_steps` to `prev_tail`
                    if prev_tail and step < len(prev_tail):
                        if step < max(1, delay_steps):
                            w = 1.0
                        elif step < delay_steps + 6:
                            c = (delay_steps + 6 - step) / 7.0
                            w = c * (math.exp(c) - 1.0) / (math.e - 1.0)
                        else:
                            w = 0.0
                        if w > 0.0:
                            ref = prev_tail[step]
                            q = [(1.0 - w) * nv + w * rv for nv, rv in zip(q, ref[:6])]
                            g = (1.0 - w) * g + w * ref[6]
                    elif step < 3:
                        w = (step + 1) / 3.0
                        q = [(1.0 - w) * cur + w * nv for cur, nv in zip(state[:6], q)]

                    actions.append(q + [g])

                out = json.dumps({"actions": actions, "rtc_applied": bool(prev_tail)}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        return _Handler

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class LocalCard2SAM3Server:
    """Simulates GPU Card 2 (RPent SAM 3 Segmentation Service) on 127.0.0.1:<port>."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0, latency_ms: float = 40.0) -> None:
        self.host = host
        self.latency_ms = latency_ms
        self.request_count = 0
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer((host, port), self._make_handler())
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def _make_handler(self):
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    out = json.dumps(
                        {"ok": True, "service": "local_mock_sam3_card2"}
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                if self.path != "/segment":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                time.sleep(parent.latency_ms / 1000.0)

                prompt = str(payload.get("prompt", "")).lower()
                scene_hint: Dict[str, Any] = payload.get("scene_hint") or {}

                with parent._lock:
                    parent.request_count += 1

                # Match target object in scene_hint (simulating SAM 3 open-vocabulary mask centroid + depth)
                matched_key = None
                for k in scene_hint:
                    if k.lower() in prompt or prompt in k.lower():
                        matched_key = k
                        break
                if matched_key is None and scene_hint:
                    matched_key = next(iter(scene_hint))

                if matched_key is None:
                    resp = {"ok": False, "error": f"No object matching '{prompt}'"}
                else:
                    info = scene_hint[matched_key]
                    resp = {
                        "ok": True,
                        "label": matched_key,
                        "u": float(info["u"]),
                        "v": float(info["v"]),
                        "depth_m": float(info["depth_m"]),
                        "confidence": 0.96,
                    }

                out = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        return _Handler

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
