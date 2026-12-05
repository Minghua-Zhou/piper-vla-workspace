from __future__ import annotations

import math
import random
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence

from client_piper.cameras import DualCameraFrame
from client_piper.config import WorkspaceConfig


class PolicyClient(ABC):
    @abstractmethod
    def infer(
        self,
        frame: DualCameraFrame,
        state_7d: Sequence[float],
        prompt: str,
    ) -> List[List[float]]:
        """Query remote VLA policy server and return an H x 7 action chunk."""
        ...


class OpenPIWebSocketClient(PolicyClient):
    """Client adapter for OpenPI `scripts/serve_policy.py` running on rented GPU Card 1."""

    def __init__(self, cfg: WorkspaceConfig) -> None:
        self.cfg = cfg
        try:
            from openpi_client import websocket_client_policy  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "openpi-client is not installed. Run on Linux:\n"
                '  pip install "git+https://github.com/Physical-Intelligence/openpi.git#subdirectory=packages/openpi-client"'
            ) from exc

        self._client = websocket_client_policy.WebsocketClientPolicy(
            host=cfg.vla_endpoint.host,
            port=cfg.vla_endpoint.port,
        )

    def infer(
        self,
        frame: DualCameraFrame,
        state_7d: Sequence[float],
        prompt: str,
    ) -> List[List[float]]:
        import numpy as np  # type: ignore

        observation: Dict[str, Any] = {
            self.cfg.exterior_camera.openpi_key: np.asarray(frame.exterior_rgb, dtype=np.uint8),
            self.cfg.wrist_camera.openpi_key: np.asarray(frame.wrist_rgb, dtype=np.uint8),
            "observation/state": np.asarray(state_7d, dtype=np.float32),
            "prompt": prompt,
        }
        result = self._client.infer(observation)
        actions = result["actions"]
        return [[float(v) for v in row[:7]] for row in actions]


class MockPolicyClient(PolicyClient):
    """Simulates a remote rented GPU running OpenPI pi0.5 with realistic RTT latency & jitter."""

    def __init__(
        self,
        cfg: WorkspaceConfig,
        mean_latency_ms: float = 95.0,
        jitter_ms: float = 20.0,
        stall_on_call_idx: Optional[int] = None,
        stall_duration_s: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.cfg = cfg
        self.mean_latency_ms = mean_latency_ms
        self.jitter_ms = jitter_ms
        self.stall_on_call_idx = stall_on_call_idx
        self.stall_duration_s = stall_duration_s
        self._rng = random.Random(seed)
        self.call_count = 0
        self._phase_tick = 0

    def reset_phase(self) -> None:
        self._phase_tick = 0

    def infer(
        self,
        frame: DualCameraFrame,
        state_7d: Sequence[float],
        prompt: str,
    ) -> List[List[float]]:
        self.call_count += 1
        if self.stall_on_call_idx is not None and self.call_count == self.stall_on_call_idx:
            time.sleep(self.stall_duration_s)
            raise TimeoutError("Simulated rented GPU network timeout")

        delay_ms = max(
            5.0, self.mean_latency_ms + self._rng.uniform(-self.jitter_ms, self.jitter_ms)
        )
        time.sleep(delay_ms / 1000.0)

        # Generate a smooth realistic pick-and-lift trajectory chunk relative to current state:
        # Phase 0..25: descend smoothly toward tabletop target with open gripper
        # Phase 25..55: close gripper firmly to grasp object
        # Phase 55..110: lift object smoothly while holding gripper closed
        h = self.cfg.async_chunking.chunk_size
        base = list(self.cfg.robot.ready_pose_rad)
        cur = [float(x) for x in state_7d[:6]]
        chunk: List[List[float]] = []

        for step in range(h):
            t = self._phase_tick + step
            if t < 25:
                s = t / 25.0
                target = [
                    base[0] + 0.12 * s,
                    base[1] + 0.22 * s,
                    base[2] - 0.15 * s,
                    base[3],
                    base[4] + 0.10 * s,
                    base[5],
                ]
                g = self.cfg.robot.gripper_max_m
            elif t < 55:
                target = [
                    base[0] + 0.12,
                    base[1] + 0.22,
                    base[2] - 0.15,
                    base[3],
                    base[4] + 0.10,
                    base[5],
                ]
                g = 0.005  # Command closed to grasp
            else:
                s = min(1.0, (t - 55) / 35.0)
                target = [
                    base[0] + 0.12 - 0.08 * s,
                    base[1] + 0.22 - 0.25 * s,
                    base[2] - 0.15 + 0.20 * s,
                    base[3],
                    base[4] + 0.10 - 0.08 * s,
                    base[5],
                ]
                g = 0.005

            # Gently blend start of chunk from current measured state to prevent artificial jumps
            if step < 4:
                w = (step + 1) / 4.0
                q = [(1.0 - w) * c + w * tgt for c, tgt in zip(cur, target)]
            else:
                q = target
            # Tiny realistic smooth ripple
            q[0] += 0.002 * math.sin(0.1 * t)
            chunk.append(q + [g])

        self._phase_tick += max(1, h // 2)
        return chunk
