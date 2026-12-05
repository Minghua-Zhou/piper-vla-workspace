"""Official LeRobot Async Inference / RTC Client Adapter + Local Loopback HTTP Client.

严格遵循双轨原则：
  1. 真实部署（Linux 控臂机 -> 租卡 1）：直接对接官方 `huggingface/lerobot` 的
     `lerobot.async_inference` / `lerobot-policy-server` + 官方 RTC `ActionQueue`；
  2. Mac 本地 Pipeline / MuJoCo 联调验证：支持通过标准 HTTP JSON-RPC 访问本机
     `127.0.0.1:8000` 模拟策略服务端，真实走通跨进程网络 RTT、异步预取、延迟跳帧、
     RTC 前缀同步与断联看门狗，无需 GPU 即可 100% 验真整条软件管线！
"""
from __future__ import annotations

import json
import urllib.request
from typing import Any, Dict, List, Optional, Sequence

from client_piper.cameras import DualCameraFrame
from client_piper.config import WorkspaceConfig
from client_piper.policy_client import PolicyClient


class HTTPPolicyClient(PolicyClient):
    """Zero-dependency HTTP JSON client for Mac local / MuJoCo dual-process RTC pipeline testing."""

    def __init__(self, cfg: WorkspaceConfig) -> None:
        self.cfg = cfg
        self.url = f"http://{cfg.vla_endpoint.host}:{cfg.vla_endpoint.port}/infer"
        self.timeout_s = cfg.vla_endpoint.timeout_s
        # Bypass macOS/Linux system HTTP proxies (e.g. Clash/Surge) for local/SSH-tunnel endpoints!
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def infer(
        self,
        frame: DualCameraFrame,
        state_7d: Sequence[float],
        prompt: str,
        prev_chunk_tail: Optional[Sequence[Sequence[float]]] = None,
        delay_steps: int = 0,
    ) -> List[List[float]]:
        payload: Dict[str, Any] = {
            "state": [float(x) for x in state_7d],
            "prompt": prompt,
            "cameras": {
                self.cfg.exterior_camera.openpi_key: _summarize_frame(frame.exterior_rgb),
                self.cfg.wrist_camera.openpi_key: _summarize_frame(frame.wrist_rgb),
            },
            "rtc": {
                "delay_steps": int(delay_steps),
                "has_prev_chunk": prev_chunk_tail is not None,
                "prev_chunk_tail": (
                    [[float(v) for v in step] for step in prev_chunk_tail]
                    if prev_chunk_tail is not None
                    else None
                ),
            },
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        actions = data["actions"]
        return [[float(v) for v in row[:7]] for row in actions]


def _summarize_frame(img: Any) -> Dict[str, Any]:
    """Serialize lightweight metadata or shape for local pipeline verification."""
    if hasattr(img, "shape"):
        return {"shape": list(img.shape), "dtype": str(getattr(img, "dtype", "uint8"))}
    if isinstance(img, dict):
        return img
    return {"type": type(img).__name__}


def build_official_lerobot_client_cmd(
    server_host: str,
    server_port: int,
    policy_path: str,
    task_prompt: str,
    fps: int = 15,
    actions_per_chunk: int = 50,
    execution_horizon: int = 15,
) -> List[str]:
    """Build the canonical upstream `huggingface/lerobot` remote RTC client CLI command."""
    return [
        "lerobot-rollout",
        "--strategy.type=base",
        f"--policy.path={policy_path}",
        "--inference.type=rtc",
        "--inference.rtc.mode=guided",
        f"--inference.rtc.execution_horizon={execution_horizon}",
        f"--server_address={server_host}:{server_port}",
        f"--fps={fps}",
        f"--actions_per_chunk={actions_per_chunk}",
        f"--task={task_prompt}",
    ]
