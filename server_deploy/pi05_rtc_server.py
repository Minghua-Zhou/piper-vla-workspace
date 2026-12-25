#!/usr/bin/env python3
"""【租用 GPU 卡 1】LeRobot 原生 PyTorch π₀.₅ + PEFT LoRA + 官方 RTC 远程推理服务端。

严格使用上游 `huggingface/lerobot` 官方组件：
  - 模型加载：`PI05Config.from_pretrained` + `PI05Policy.from_pretrained` + 自动检测 `adapter_config.json`
    加载 PEFT LoRA 并可选 `merge_and_unload()`（零 LoRA 运行时开销）；
  - 前后处理：官方 `make_pre_post_processors`（自动加载训练期 `QUANTILES` q01/q99 统计量与 PaliGemma tokenizer）；
  - 官方 RTC：配置 `RTCConfig(enabled=True, execution_horizon=..., max_guidance_weight=10.0)`，
    调用 `policy.predict_action_chunk(batch, inference_delay=..., prev_chunk_left_over=...)`
    并在服务端精确缓存归一化空间前序动作块（避免二次归一化漂移）；
  - 协议：`GET /health`、`POST /infer`、`POST /reset`，支持真实 JPEG/PNG Base64 双相机图像传输，
    让 Linux 控臂宿主机完全免装 PyTorch / LeRobot / gRPC，零依赖冲突。
"""
from __future__ import annotations

import argparse
import base64
import inspect
import io
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def decode_b64_rgb(img_b64: str) -> Any:
    """Decode a base64 JPEG/PNG string into an HxWx3 uint8 NumPy RGB array."""
    import numpy as np  # type: ignore
    from PIL import Image  # type: ignore

    raw = base64.b64decode(img_b64)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _resolve_policy_dir(policy_path: str, subfolder: str = "") -> str:
    """Resolve a local path or HF repo (+ optional subfolder like `checkpoints/017500`) to a clean local model dir.

    Downloading a subfolder via `snapshot_download` and handing a normal local directory to
    `PI05Config` / `PI05Policy` / `PeftModel` / `make_pre_post_processors` avoids every `subfolder=`
    forwarding quirk across `lerobot`, `peft`, and `transformers`!
    """
    p = Path(policy_path)
    if p.exists():
        resolved = p / subfolder if subfolder else p
        if not resolved.exists():
            raise FileNotFoundError(f"Local policy path not found: {resolved}")
        return str(resolved)

    # Remote Hugging Face Hub repo
    token = os.environ.get("HF_TOKEN") or None
    try:
        from huggingface_hub import HfApi, snapshot_download  # type: ignore

        api = HfApi(token=token)
        files = api.list_repo_files(repo_id=policy_path, repo_type="model")
        chosen_sub = subfolder.strip("/")
        if not chosen_sub and "config.json" not in files:
            # Auto-pick highest numbered `checkpoints/<step>/config.json` when root has no final export
            ckpt_steps = sorted(
                {
                    f.split("/")[1]
                    for f in files
                    if f.startswith("checkpoints/") and f.endswith("/config.json") and len(f.split("/")) == 3
                }
            )
            if ckpt_steps:
                chosen_sub = f"checkpoints/{ckpt_steps[-1]}"
                print(
                    f"[Card1] Auto-selected latest milestone checkpoint `{chosen_sub}` in `{policy_path}`.",
                    flush=True,
                )

        if chosen_sub:
            snap_dir = snapshot_download(
                repo_id=policy_path,
                repo_type="model",
                allow_patterns=[f"{chosen_sub}/*"],
                token=token,
            )
            local_dir = Path(snap_dir) / chosen_sub
            if not (local_dir / "config.json").is_file():
                raise FileNotFoundError(
                    f"Downloaded `{policy_path}/{chosen_sub}` but `config.json` is missing."
                )
            print(f"[Card1] Materialized HF subfolder to local dir: {local_dir}", flush=True)
            return str(local_dir)
    except FileNotFoundError:
        raise
    except Exception as exc:
        if subfolder:
            raise RuntimeError(
                f"Failed to download HF subfolder `{policy_path}/{subfolder}`: {exc}"
            ) from exc
    return policy_path


def _has_peft_adapter(policy_path: str) -> bool:
    p = Path(policy_path)
    if p.exists():
        return (p / "adapter_config.json").is_file()
    try:
        from huggingface_hub import HfApi  # type: ignore

        files = HfApi(token=os.environ.get("HF_TOKEN") or None).list_repo_files(
            repo_id=policy_path, repo_type="model"
        )
        return "adapter_config.json" in files
    except Exception:
        return False


def _resolve_pi05_dtype(torch_mod: Any, dtype_str: str, policy_cfg: Any) -> Any:
    """Resolve the exact precision value (`torch.bfloat16`, `'bf16'`, or `'bfloat16'`) expected by this lerobot build."""
    want_bf16 = str(dtype_str).lower() in ("bfloat16", "bf16", "torch.bfloat16")
    try:
        from lerobot.policies.pi05.modeling_pi05 import PaliGemmaWithExpertModel  # type: ignore

        fn = PaliGemmaWithExpertModel.to_bfloat16_for_selected_params
        sig = inspect.signature(fn)
        prec_param = sig.parameters.get("precision")
        default_val = prec_param.default if prec_param is not None else inspect.Parameter.empty
        if isinstance(default_val, torch_mod.dtype):
            return torch_mod.bfloat16 if want_bf16 else torch_mod.float32
        if isinstance(default_val, str):
            if default_val in ("bf16", "fp32"):
                return "bf16" if want_bf16 else "fp32"
            if default_val in ("bfloat16", "float32"):
                return "bfloat16" if want_bf16 else "float32"
        src = inspect.getsource(fn)
        if '"bfloat16"' in src or "'bfloat16'" in src:
            return "bfloat16" if want_bf16 else "float32"
        if '"bf16"' in src or "'bf16'" in src:
            return "bf16" if want_bf16 else "fp32"
        if "torch.bfloat16" in src:
            return torch_mod.bfloat16 if want_bf16 else torch_mod.float32
    except Exception:
        pass
    existing = getattr(policy_cfg, "dtype", None)
    if isinstance(existing, torch_mod.dtype):
        return torch_mod.bfloat16 if want_bf16 else torch_mod.float32
    if isinstance(existing, str) and existing in ("bf16", "fp32"):
        return "bf16" if want_bf16 else "fp32"
    return "bfloat16" if want_bf16 else "float32"


class Pi05RTCEngine:
    """Thread-safe PyTorch LeRobot π₀.₅ + PEFT LoRA + Official RTC inference engine."""

    def __init__(
        self,
        policy_path: str,
        subfolder: str = "",
        device: str = "cuda",
        rtc_enabled: bool = True,
        rtc_execution_horizon: int = 15,
        rtc_max_guidance_weight: float = 10.0,
        dtype: str = "bfloat16",
        merge_lora: bool = True,
    ) -> None:
        import torch  # type: ignore
        from lerobot.policies.factory import make_pre_post_processors  # type: ignore
        from lerobot.policies.pi05 import PI05Config, PI05Policy  # type: ignore

        # Ensure private HF Hub repos authenticate cleanly across huggingface_hub / peft / transformers
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
        if hf_token:
            os.environ.setdefault("HF_TOKEN", hf_token)
            os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", hf_token)

        self.torch = torch
        self.policy_label = f"{policy_path}/{subfolder}".rstrip("/") if subfolder else policy_path
        self.policy_path = _resolve_policy_dir(policy_path, subfolder=subfolder)
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.rtc_enabled_default = bool(rtc_enabled)
        self.rtc_execution_horizon = int(rtc_execution_horizon)
        self.rtc_max_guidance_weight = float(rtc_max_guidance_weight)
        self._lock = threading.Lock()
        self._last_norm_chunk: Optional[Any] = None  # Cached normalized tensor [1, chunk_size, action_dim]
        self._chunk_seq: int = 0

        print(f"[Card1] Loading PI05Config from: {self.policy_path} (source={self.policy_label})", flush=True)
        self.policy_cfg = PI05Config.from_pretrained(self.policy_path)
        self.policy_cfg.device = str(self.device)
        if hasattr(self.policy_cfg, "dtype"):
            resolved_dtype = _resolve_pi05_dtype(torch, dtype, self.policy_cfg)
            self.policy_cfg.dtype = resolved_dtype
            print(f"[Card1] Resolved PI05 precision: {resolved_dtype!r}", flush=True)

        # Configure official LeRobot RTCConfig when available
        self._rtc_supported = False
        try:
            from lerobot.policies.rtc import RTCConfig  # type: ignore

            rtc_kwargs: Dict[str, Any] = {
                "enabled": bool(rtc_enabled),
                "execution_horizon": int(rtc_execution_horizon),
                "max_guidance_weight": float(rtc_max_guidance_weight),
            }
            sig = inspect.signature(RTCConfig)
            filtered = {k: v for k, v in rtc_kwargs.items() if k in sig.parameters}
            self.policy_cfg.rtc_config = RTCConfig(**filtered)
            self._rtc_supported = True
            print(f"[Card1] Official LeRobot RTCConfig enabled: {self.policy_cfg.rtc_config}", flush=True)
        except Exception as exc:
            print(f"[Card1][Warn] Could not configure official RTCConfig ({exc}); standard chunking active.", flush=True)

        # Load policy (auto-detecting PEFT LoRA checkpoints cleanly)
        is_peft = _has_peft_adapter(self.policy_path)
        policy = None
        if is_peft:
            print("[Card1] Detected PEFT LoRA adapter (`adapter_config.json`) -> explicitly loading base + LoRA adapter...", flush=True)
            import copy
            from peft import PeftConfig, PeftModel  # type: ignore

            peft_cfg = PeftConfig.from_pretrained(self.policy_path)
            raw_base = getattr(peft_cfg, "base_model_name_or_path", None) or ""
            print(
                f"[Card1] PEFT adapter_config: r={getattr(peft_cfg, 'r', '?')} "
                f"alpha={getattr(peft_cfg, 'lora_alpha', '?')} base={raw_base!r}",
                flush=True,
            )
            # Clean base_cfg (disable use_peft flag so PI05Policy.from_pretrained ALWAYS loads full base model.safetensors!)
            base_cfg = copy.deepcopy(self.policy_cfg)
            if hasattr(base_cfg, "use_peft"):
                base_cfg.use_peft = False

            parent_match = re.search(r"(checkpoints/\d+)", raw_base)
            if raw_base.startswith("/") and not Path(raw_base).exists() and parent_match and "/" in policy_path:
                parent_sub = parent_match.group(1)
                print(
                    f"[Card1] Detected stacked continuation LoRA on `{parent_sub}` -> "
                    f"reconstructing full chain: lerobot/pi05_base + {parent_sub} + {self.policy_label}!",
                    flush=True,
                )
                parent_dir = _resolve_policy_dir(policy_path, subfolder=parent_sub)
                base_policy = PI05Policy.from_pretrained("lerobot/pi05_base", config=base_cfg)
                base_policy = PeftModel.from_pretrained(base_policy, parent_dir).merge_and_unload()
            else:
                if not raw_base or (raw_base.startswith("/") and not Path(raw_base).exists()):
                    base_id = "lerobot/pi05_base"
                else:
                    base_id = raw_base
                print(f"[Card1] Loading full base PI05Policy weights from: {base_id}", flush=True)
                base_policy = PI05Policy.from_pretrained(base_id, config=base_cfg)

            # Snapshot LoRA-adapted weights BEFORE merge to verify adapter weights actually applied (non-zero delta!)
            snap_params: Dict[str, Any] = {}
            for pname, pval in base_policy.named_parameters():
                if "action_out_proj.weight" in pname or (
                    "gemma_expert" in pname and "self_attn.q_proj.weight" in pname and len(snap_params) < 2
                ):
                    snap_params[pname] = pval.detach().float().clone()

            print(f"[Card1] Applying PEFT LoRA adapter from: {self.policy_path}", flush=True)
            policy = PeftModel.from_pretrained(base_policy, self.policy_path)
            if merge_lora and hasattr(policy, "merge_and_unload"):
                policy = policy.merge_and_unload()
                print("[Card1] Merged LoRA weights into base PI05Policy.", flush=True)

            if snap_params:
                after_map = dict(policy.named_parameters())
                max_delta = 0.0
                for pname, before_w in snap_params.items():
                    after_w = after_map.get(pname)
                    if after_w is not None:
                        d = float((after_w.detach().float() - before_w).norm().item())
                        max_delta = max(max_delta, d)
                        print(f"[Card1] Verified LoRA merge delta on `{pname}`: L2={d:.6f}", flush=True)
                if max_delta < 1e-6:
                    raise RuntimeError(
                        f"LoRA adapter `{self.policy_path}` produced ZERO weight change! "
                        "Refusing to serve unadapted weights."
                    )
        else:
            policy = PI05Policy.from_pretrained(self.policy_path, config=self.policy_cfg)

        self.policy = policy.to(self.device).eval()

        # Re-bind RTCConfig onto loaded policy.config (in case from_pretrained loaded config.json with rtc_config=None)
        if self._rtc_supported and getattr(self.policy_cfg, "rtc_config", None) is not None:
            if hasattr(self.policy, "config") and self.policy.config is not None:
                self.policy.config.rtc_config = self.policy_cfg.rtc_config
            if hasattr(self.policy, "init_rtc_processor"):
                try:
                    self.policy.init_rtc_processor()
                    print("[Card1] Initialized official policy.rtc_processor for Guided RTC.", flush=True)
                except Exception as rtc_init_exc:
                    print(f"[Card1][Warn] init_rtc_processor note ({rtc_init_exc}).", flush=True)

        # Load official pre/post processors (including trained QUANTILES stats & tokenizer)
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy_cfg,
            pretrained_path=self.policy_path,
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
        )
        self._predict_sig = inspect.signature(self.policy.predict_action_chunk)
        self._infer_count = 0
        self._warmup()

    def _warmup(self) -> None:
        """Run one dummy inference pass at startup so tick 1 on the real robot has zero cold-start lag."""
        import numpy as np  # type: ignore

        print("[Card1] Running startup warmup inference pass...", flush=True)
        t0 = time.monotonic()
        dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
        dummy_state = [0.0, 0.39, -0.13, 0.05, 0.75, -0.13, 0.068]
        dummy_cams = {
            "observation.images.global": dummy_img,
            "observation.images.wrist": dummy_img,
        }
        dummy_prompt = "put the blue cube into the brown container"
        out, ms = self.infer(
            state_7d=dummy_state,
            images=dummy_cams,
            prompt=dummy_prompt,
            rtc_enabled=False,
            delay_steps=0,
            steps_consumed=0,
        )
        rtc_note = ""
        if self._rtc_supported and self.rtc_enabled_default:
            # Verify Guided RTC (`prev_chunk_left_over` + autograd vjp) at startup so call #2 never surprises us on hardware
            _, rtc_ms = self.infer(
                state_7d=dummy_state,
                images=dummy_cams,
                prompt=dummy_prompt,
                rtc_enabled=True,
                delay_steps=2,
                steps_consumed=3,
            )
            rtc_note = f", rtc_guided={rtc_ms:.1f} ms"
        self.reset()
        s0 = [round(v, 3) for v in out[0][:7]] if out else []
        s_end = [round(v, 3) for v in out[-1][:7]] if out else []
        print(
            f"[Card1] Warmup OK in {(time.monotonic() - t0)*1000:.0f} ms "
            f"(action_chunk={len(out)}x{len(out[0]) if out else 0}, forward={ms:.1f} ms{rtc_note}) "
            f"step0={s0} stepEnd={s_end}.",
            flush=True,
        )

    def reset(self) -> None:
        with self._lock:
            self._last_norm_chunk = None
            self._chunk_seq = 0
            if hasattr(self.policy, "reset"):
                self.policy.reset()

    def _build_batch(
        self,
        state_7d: List[float],
        images: Dict[str, Any],
        prompt: str,
    ) -> Dict[str, Any]:
        import numpy as np  # type: ignore

        raw_obs: Dict[str, Any] = {
            "observation.state": np.asarray(state_7d[:7], dtype=np.float32),
        }
        for key, img_hwc in images.items():
            raw_obs[key] = img_hwc

        # Prefer official LeRobot helper when present
        try:
            from lerobot.policies.utils import prepare_observation_for_inference  # type: ignore

            batch = prepare_observation_for_inference(
                raw_obs,
                device=self.device,
                task=prompt,
            )
            return self.preprocess(batch)
        except Exception:
            batch_fallback: Dict[str, Any] = {
                "observation.state": self.torch.tensor(
                    state_7d[:7], dtype=self.torch.float32
                ),
                "task": prompt,
            }
            for key, img_hwc in images.items():
                arr = np.asarray(img_hwc, dtype=np.float32) / 255.0
                if arr.ndim == 3 and arr.shape[-1] == 3:
                    arr = np.transpose(arr, (2, 0, 1))
                batch_fallback[key] = self.torch.from_numpy(arr)
            return self.preprocess(batch_fallback)

    def _postprocess_chunk(self, norm_chunk: Any) -> List[List[float]]:
        """Unnormalize [1, T, D] or [T, D] action chunk tensor into Python list of 7D floats."""
        t = norm_chunk.detach()
        if t.ndim == 3:
            t = t[0]  # [T, D]
        # Try whole-chunk postprocess first; fall back to step-by-step if pipeline expects [1, D]
        try:
            unnorm = self.postprocess(t)
            if hasattr(unnorm, "detach"):
                unnorm = unnorm.detach().float().cpu().numpy()
                if unnorm.ndim == 3:
                    unnorm = unnorm[0]
                if unnorm.shape[0] == t.shape[0]:
                    return [[float(v) for v in row[:7]] for row in unnorm.tolist()]
        except Exception:
            pass

        rows: List[List[float]] = []
        for idx in range(t.shape[0]):
            step_out = self.postprocess(t[idx : idx + 1])
            if isinstance(step_out, dict):
                step_out = step_out.get("action", next(iter(step_out.values())))
            arr = step_out.detach().float().cpu().reshape(-1).tolist()
            rows.append([float(v) for v in arr[:7]])
        return rows

    def infer(
        self,
        state_7d: List[float],
        images: Dict[str, Any],
        prompt: str,
        rtc_enabled: Optional[bool] = None,
        delay_steps: int = 0,
        steps_consumed: int = 0,
    ) -> Tuple[List[List[float]], float]:
        use_rtc = self.rtc_enabled_default if rtc_enabled is None else bool(rtc_enabled)

        with self._lock:
            t0 = time.monotonic()
            batch = self._build_batch(state_7d=state_7d, images=images, prompt=prompt)

            # Toggle official RTC flag dynamically so Sync vs RTC ablation works live without restart
            if self._rtc_supported and getattr(self.policy_cfg, "rtc_config", None) is not None:
                self.policy_cfg.rtc_config.enabled = use_rtc
                if hasattr(self.policy, "config") and getattr(self.policy.config, "rtc_config", None) is not None:
                    self.policy.config.rtc_config.enabled = use_rtc
                rtc_proc = getattr(self.policy, "rtc_processor", None)
                if rtc_proc is not None and getattr(rtc_proc, "rtc_config", None) is not None:
                    rtc_proc.rtc_config.enabled = use_rtc

            kwargs: Dict[str, Any] = {}
            if use_rtc and self._last_norm_chunk is not None:
                # Slice exact server-side cached normalized leftover chunk (zero re-normalization drift!)
                start_idx = max(0, int(steps_consumed))
                if start_idx < self._last_norm_chunk.shape[1]:
                    leftover = self._last_norm_chunk[:, start_idx:, :]
                    if "prev_chunk_left_over" in self._predict_sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in self._predict_sig.parameters.values()
                    ):
                        kwargs["prev_chunk_left_over"] = leftover
                        kwargs["inference_delay"] = max(0, int(delay_steps))
                        kwargs["execution_horizon"] = self.rtc_execution_horizon

            # MUST use torch.no_grad() (NOT torch.inference_mode()): official Guided RTC uses
            # `with torch.enable_grad(): x_t.detach().requires_grad_(True)` + `torch.autograd.grad`,
            # which raises RuntimeError on inference tensors created under inference_mode()!
            with self.torch.no_grad():
                raw_chunk = self.policy.predict_action_chunk(batch, **kwargs)

            if raw_chunk.ndim == 2:
                raw_chunk = raw_chunk.unsqueeze(0)
            self._last_norm_chunk = raw_chunk.detach().clone()
            self._chunk_seq += 1
            self._infer_count += 1

            actions = self._postprocess_chunk(raw_chunk)
            infer_ms = (time.monotonic() - t0) * 1000.0
            return actions, infer_ms

    def health_info(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "service": "piper_pi05_rtc_server",
            "policy_path": self.policy_label,
            "local_dir": self.policy_path,
            "device": str(self.device),
            "rtc_supported": self._rtc_supported,
            "rtc_enabled_default": self.rtc_enabled_default,
            "infer_count": self._infer_count,
        }


def make_handler(engine: Pi05RTCEngine):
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
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            if self.path == "/reset":
                engine.reset()
                self._send_json(200, {"ok": True})
                return
            if self.path != "/infer":
                self._send_json(404, {"ok": False, "error": f"Unknown path: {self.path}"})
                return
            try:
                state_7d = [float(x) for x in body["state"][:7]]
                prompt = str(body.get("prompt", ""))
                cams_in = body.get("cameras", {})
                images: Dict[str, Any] = {}
                for k, v in cams_in.items():
                    if isinstance(v, dict) and v.get("image_b64"):
                        images[k] = decode_b64_rgb(str(v["image_b64"]))
                    elif isinstance(v, str):
                        images[k] = decode_b64_rgb(v)
                if not images:
                    raise ValueError(
                        "Missing camera image_b64 payloads in `cameras` dict. "
                        "Ensure client sends real RGB frames."
                    )
                rtc_meta = body.get("rtc", {}) or {}
                actions, infer_ms = engine.infer(
                    state_7d=state_7d,
                    images=images,
                    prompt=prompt,
                    rtc_enabled=rtc_meta.get("enabled", None),
                    delay_steps=int(rtc_meta.get("delay_steps", 0)),
                    steps_consumed=int(rtc_meta.get("steps_consumed", 0)),
                )
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "actions": actions,
                        "chunk_size": len(actions),
                        "infer_ms": round(infer_ms, 2),
                    },
                )
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

        def log_message(self, fmt: str, *args: object) -> None:
            return

    return _Handler


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Card 1 LeRobot PyTorch pi05 + LoRA + Official RTC Server")
    p.add_argument("--policy-path", required=True, help="HF repo ID or local pretrained_model dir")
    p.add_argument(
        "--subfolder",
        default="",
        help="Optional HF repo subfolder (e.g. `checkpoints/017500`); auto-picks latest checkpoint if root has no config.json",
    )
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--rtc-enabled", action="store_true", default=True)
    p.add_argument("--no-rtc", dest="rtc_enabled", action="store_false")
    p.add_argument("--execution-horizon", type=int, default=15)
    p.add_argument("--max-guidance-weight", type=float, default=10.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    engine = Pi05RTCEngine(
        policy_path=args.policy_path,
        subfolder=args.subfolder,
        device=args.device,
        rtc_enabled=args.rtc_enabled,
        rtc_execution_horizon=args.execution_horizon,
        rtc_max_guidance_weight=args.max_guidance_weight,
        dtype=args.dtype,
    )
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[Card1] Listening on http://{args.host}:{args.port} (GET /health, POST /infer, POST /reset)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[Card1] Shutting down cleanly...", flush=True)
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
