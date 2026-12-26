"""Official LeRobot Async Inference / RTC Client Adapter + Local Loopback HTTP Client.

严格遵循双轨原则：
  1. 真实部署（Linux 控臂机 -> GPU 卡 1 `lerobot-policy-server`）：
     `LeRobotAsyncPolicyClient` 通过官方 `huggingface/lerobot` gRPC 协议
     (`AsyncInferenceStub` + `RemotePolicyConfig` + `pi05` + 官方 RTC 配置) 对接远程推理服务；
  2. Mac 本地 Pipeline / MuJoCo 联调验证：
     `HTTPPolicyClient` 通过标准 HTTP JSON-RPC 访问本机 `127.0.0.1:8000` 模拟策略服务端，
     真实走通跨进程 RTT、异步预取、延迟跳帧、RTC 前缀同步与断联看门狗。
"""
from __future__ import annotations

import base64
import io
import json
import pickle
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence

from client_piper.cameras import DualCameraFrame
from client_piper.config import WorkspaceConfig
from client_piper.policy_client import PolicyClient


class LeRobotAsyncPolicyClient(PolicyClient):
    """Official `huggingface/lerobot` gRPC client talking to `lerobot-policy-server` (pi05 + RTC)."""

    def __init__(
        self,
        cfg: WorkspaceConfig,
        pretrained_name_or_path: str = "lerobot/pi05_base",
        policy_device: str = "cuda",
        rtc_enabled: bool = True,
        execution_horizon: int = 15,
    ) -> None:
        self.cfg = cfg
        self.pretrained_name_or_path = pretrained_name_or_path
        self.policy_device = policy_device
        self.rtc_enabled = rtc_enabled
        self.execution_horizon = execution_horizon
        self.server_address = f"{cfg.vla_endpoint.host}:{cfg.vla_endpoint.port}"

        self._channel: Any = None
        self._stub: Any = None
        self._services_pb2: Any = None
        self._send_bytes_fn: Any = None
        self._timed_obs_cls: Any = None
        self._remote_cfg_cls: Any = None
        self._initialized = False
        self._timestep = 0

    def build_remote_policy_config_dict(self) -> Dict[str, Any]:
        """Exact LeRobot v3.0 `pi05` + RTC feature contract sent to `lerobot-policy-server`."""
        return {
            "policy_type": "pi05",
            "pretrained_name_or_path": self.pretrained_name_or_path,
            "device": self.policy_device,
            "actions_per_chunk": int(self.cfg.async_chunking.chunk_size),
            "fps": float(self.cfg.robot.control_hz),
            "rtc_enabled": bool(self.rtc_enabled),
            "rtc_execution_horizon": int(self.execution_horizon),
            "lerobot_features": {
                "observation.state": {"dtype": "float32", "shape": [7]},
                self.cfg.exterior_camera.openpi_key: {
                    "dtype": "image",
                    "shape": [
                        int(self.cfg.exterior_camera.height),
                        int(self.cfg.exterior_camera.width),
                        3,
                    ],
                },
                self.cfg.wrist_camera.openpi_key: {
                    "dtype": "image",
                    "shape": [
                        int(self.cfg.wrist_camera.height),
                        int(self.cfg.wrist_camera.width),
                        3,
                    ],
                },
            },
        }

    def build_observation_dict(
        self,
        frame: DualCameraFrame,
        state_7d: Sequence[float],
        prompt: str,
    ) -> Dict[str, Any]:
        """Build the exact LeRobot v3.0 observation dict matching our 15 Hz PiPER dataset."""
        obs: Dict[str, Any] = {
            "joint1.pos": float(state_7d[0]),
            "joint2.pos": float(state_7d[1]),
            "joint3.pos": float(state_7d[2]),
            "joint4.pos": float(state_7d[3]),
            "joint5.pos": float(state_7d[4]),
            "joint6.pos": float(state_7d[5]),
            "gripper.pos": float(state_7d[6]),
            "observation.state": [float(x) for x in state_7d[:7]],
            self.cfg.exterior_camera.openpi_key: frame.exterior_rgb,
            self.cfg.wrist_camera.openpi_key: frame.wrist_rgb,
            "task": str(prompt),
        }
        return obs

    def connect(self) -> None:
        """Open gRPC channel and negotiate `RemotePolicyConfig` with official `lerobot-policy-server`."""
        try:
            import grpc  # type: ignore
            from lerobot.transport import services_pb2, services_pb2_grpc  # type: ignore
            from lerobot.transport.utils import send_bytes_in_chunks  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Official LeRobot remote gRPC client requires `lerobot[async]` (v0.4-0.6) or "
                "`lerobot[remote]` (v0.7+) + `grpcio` on the Linux client host:\n"
                '  pip install "lerobot[async]" grpcio   # or pip install "lerobot[remote]"'
            ) from exc

        # Resolve helper dataclasses across LeRobot v0.4-0.6 (`async_inference`) and v0.7+ (`remote`)
        try:
            from lerobot.async_inference.helpers import (  # type: ignore
                RemotePolicyConfig,
                TimedObservation,
            )
        except ImportError:
            from lerobot.remote.helpers import (  # type: ignore
                RemotePolicyConfig,
                TimedObservation,
            )

        self._services_pb2 = services_pb2
        self._send_bytes_fn = send_bytes_in_chunks
        self._timed_obs_cls = TimedObservation
        self._remote_cfg_cls = RemotePolicyConfig

        self._channel = grpc.insecure_channel(
            self.server_address,
            options=[
                ("grpc.max_send_message_length", 32 * 1024 * 1024),
                ("grpc.max_receive_message_length", 32 * 1024 * 1024),
            ],
        )
        self._stub = services_pb2_grpc.AsyncInferenceStub(self._channel)
        self._stub.Ready(services_pb2.Empty(), timeout=self.cfg.vla_endpoint.timeout_s)

        cfg_dict = self.build_remote_policy_config_dict()
        remote_cfg = RemotePolicyConfig(
            policy_type=cfg_dict["policy_type"],
            pretrained_name_or_path=cfg_dict["pretrained_name_or_path"],
            lerobot_features=cfg_dict["lerobot_features"],
            actions_per_chunk=cfg_dict["actions_per_chunk"],
            device=cfg_dict["device"],
        )
        cfg_bytes = pickle.dumps(remote_cfg)
        self._stub.SendPolicyInstructions(
            services_pb2.PolicySetup(data=cfg_bytes),
            timeout=max(10.0, self.cfg.vla_endpoint.timeout_s),
        )
        self._initialized = True

    def infer(
        self,
        frame: DualCameraFrame,
        state_7d: Sequence[float],
        prompt: str,
    ) -> List[List[float]]:
        if not self._initialized:
            self.connect()

        self._timestep += 1
        obs_dict = self.build_observation_dict(frame, state_7d, prompt)
        timed_obs = self._timed_obs_cls(
            timestamp=time.time(),
            observation=obs_dict,
            timestep=self._timestep,
            must_go=True,
        )
        raw_obs = pickle.dumps(timed_obs)
        self._send_bytes_fn(
            raw_obs,
            self._services_pb2.Observation,
            self._stub.SendObservations,
        )
        resp = self._stub.GetActions(
            self._services_pb2.Empty(),
            timeout=self.cfg.vla_endpoint.timeout_s,
        )
        timed_actions = pickle.loads(resp.data)
        chunk: List[List[float]] = []
        for ta in timed_actions:
            act = ta.get_action() if hasattr(ta, "get_action") else ta
            if hasattr(act, "tolist"):
                act = act.tolist()
            chunk.append([float(v) for v in act[:7]])
        return chunk

    def close(self) -> None:
        if self._channel is not None:
            self._channel.close()
            self._channel = None
            self._initialized = False


class HTTPPolicyClient(PolicyClient):
    """Zero-dependency HTTP JSON + JPEG client talking to Card 1 `pi05_rtc_server.py` (or local mock server)."""

    def __init__(
        self,
        cfg: WorkspaceConfig,
        rtc_enabled: bool = True,
        jpeg_quality: int = 85,
        max_upload_width: int = 320,
    ) -> None:
        self.cfg = cfg
        self.base_url = f"http://{cfg.vla_endpoint.host}:{cfg.vla_endpoint.port}"
        self.url = f"{self.base_url}/infer"
        self.timeout_s = cfg.vla_endpoint.timeout_s
        self.rtc_enabled = bool(rtc_enabled)
        self.jpeg_quality = int(jpeg_quality)
        self.max_upload_width = int(max_upload_width)
        # Bypass macOS/Linux system HTTP proxies (e.g. Clash/Surge) for local/SSH-tunnel endpoints!
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def health_check(self, timeout_s: float = 3.0) -> Dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}/health", method="GET")
        with self._opener.open(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def reset(self) -> None:
        try:
            req = urllib.request.Request(
                f"{self.base_url}/reset",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self._opener.open(req, timeout=min(2.0, self.timeout_s)):
                pass
        except Exception:
            pass

    def infer(
        self,
        frame: DualCameraFrame,
        state_7d: Sequence[float],
        prompt: str,
        prev_chunk_tail: Optional[Sequence[Sequence[float]]] = None,
        delay_steps: int = 0,
        steps_consumed: int = 0,
    ) -> List[List[float]]:
        payload: Dict[str, Any] = {
            "state": [float(x) for x in state_7d[:7]],
            "prompt": prompt,
            "cameras": {
                self.cfg.exterior_camera.openpi_key: _encode_frame_payload(
                    frame.exterior_rgb,
                    jpeg_quality=self.jpeg_quality,
                    max_width=self.max_upload_width,
                ),
                self.cfg.wrist_camera.openpi_key: _encode_frame_payload(
                    frame.wrist_rgb,
                    jpeg_quality=self.jpeg_quality,
                    max_width=self.max_upload_width,
                ),
            },
            "rtc": {
                "enabled": bool(self.rtc_enabled),
                "delay_steps": int(delay_steps),
                "steps_consumed": int(steps_consumed),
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
        if data.get("ok") is False:
            raise RuntimeError(f"Card 1 VLA server error: {data.get('error', data)}")
        actions = data["actions"]
        return [[float(v) for v in row[:7]] for row in actions]


def _encode_frame_payload(
    img: Any, jpeg_quality: int = 85, max_width: int = 320
) -> Dict[str, Any]:
    """Encode a real HxWx3 uint8 NumPy RGB array as aspect-preserving base64 JPEG.

    Downscaling 640x480 -> 320x240 preserves exact 4:3 aspect ratio (matching PI05's internal
    `resize_with_pad(224, 224)` letterbox) while cutting SSH tunnel upload size ~8x!
    """
    if hasattr(img, "shape") and len(getattr(img, "shape", ())) == 3:
        meta: Dict[str, Any] = {
            "shape": list(img.shape),
            "dtype": str(getattr(img, "dtype", "uint8")),
        }
        try:
            from PIL import Image  # type: ignore

            pil_img = Image.fromarray(img)
            if max_width > 0 and pil_img.width > max_width:
                new_h = max(1, int(round(pil_img.height * (max_width / pil_img.width))))
                pil_img = pil_img.resize((max_width, new_h), Image.Resampling.BILINEAR)
                meta["shape"] = [new_h, max_width, 3]
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=jpeg_quality)
            meta["image_b64"] = base64.b64encode(buf.getvalue()).decode("ascii")
            meta["format"] = "jpeg"
        except Exception:
            pass
        return meta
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
    """Build the canonical upstream `huggingface/lerobot` remote RTC rollout CLI command."""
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
