"""RPent 3-Tier Hierarchical Memory Manager & Flash Mode Executor (RLinf/RPent-memory layout).

完全对齐官方 `RLinf/RPent-memory` 目录结构：
  memory_dir/
  ├── global/MEMORY.md               # 全局跨任务规则与失败诊断模型
  ├── task-family/<family>.md        # 同类任务族策略
  ├── task-specific/
  │   ├── <task_slug>_card.md        # 任务卡（前置条件、物体名、成功标准）
  │   └── recipe_<task_slug>.jsonl   # 参数化逻辑方案（存语义动作骨架，绝不死存绝对坐标！）
  └── flash/<task_slug>_anchors.json # Flash Mode 极速重放锚点配置
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


DEFAULT_GLOBAL_MEMORY = """# PiPER Global Physical Memory (Harness VLA / RPent)

## Universal Physical Rules
1. Always call `segment` + `back_project` before `move_to` Staging; never hardcode absolute tabletop coordinates.
2. Stage the end-effector 12~15 cm directly above target `(x, y, z)` so RealSense D405 wrist view lies cleanly inside pi05's training distribution.
3. Keep RealSense D405 observation distance within 0.15~0.45 m (optimal 7~50 cm stereo depth accuracy).
4. Single-process exclusive CAN ownership via `agx_arm_ros`; never send concurrent commands from two processes.

## Failure Diagnosis Models
- **Empty Grasp**: After `pi0_pick`, if actual gripper width <= 10 mm while grasping a ~27 mm cube, classify as empty grasp -> lift +15 cm, open gripper, re-ground with SAM 3, and retry.
- **Spatial OOD**: If object is near workspace boundary, always `stage_above` first instead of invoking `pi0_pick` directly from home pose.
"""


@dataclass
class RecipeStep:
    step_id: int
    tool: str
    args: Dict[str, Any]
    bind_as: Optional[str] = None
    comment: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_id": self.step_id,
            "tool": self.tool,
            "args": self.args,
            "bind_as": self.bind_as,
            "comment": self.comment,
        }


@dataclass
class FlashExecutionReport:
    task_name: str
    steps_executed: int
    llm_calls: int
    rebound_anchors: Dict[str, List[float]] = field(default_factory=dict)
    success: bool = True
    log: List[str] = field(default_factory=list)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "default_task"


class RPentMemoryManager:
    """Manages Global, Task-Family, Task-Specific (Recipe JSONL), and Flash Mode memory."""

    def __init__(self, memory_dir: str | Path) -> None:
        self.root = Path(memory_dir)
        self.global_dir = self.root / "global"
        self.family_dir = self.root / "task-family"
        self.specific_dir = self.root / "task-specific"
        self.flash_dir = self.root / "flash"
        for d in (self.global_dir, self.family_dir, self.specific_dir, self.flash_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.global_memory_path = self.global_dir / "MEMORY.md"
        if not self.global_memory_path.exists():
            self.global_memory_path.write_text(DEFAULT_GLOBAL_MEMORY, encoding="utf-8")

    def read_global_memory(self) -> str:
        return self.global_memory_path.read_text(encoding="utf-8")

    def append_global_lesson(self, lesson: str) -> None:
        cur = self.read_global_memory()
        if lesson.strip() not in cur:
            self.global_memory_path.write_text(
                cur.rstrip() + f"\n- {lesson.strip()}\n", encoding="utf-8"
            )

    def save_task_family_note(self, family: str, note: str) -> Path:
        path = self.family_dir / f"{_slugify(family)}.md"
        path.write_text(note.strip() + "\n", encoding="utf-8")
        return path

    def save_verified_recipe(
        self,
        task_name: str,
        steps: List[RecipeStep],
        task_card_md: str,
        anchor_targets: List[str],
    ) -> Path:
        slug = _slugify(task_name)
        card_path = self.specific_dir / f"{slug}_card.md"
        card_path.write_text(task_card_md.strip() + "\n", encoding="utf-8")

        recipe_path = self.specific_dir / f"recipe_{slug}.jsonl"
        lines = [json.dumps(s.to_dict(), ensure_ascii=False) for s in steps]
        recipe_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        flash_path = self.flash_dir / f"{slug}_anchors.json"
        flash_path.write_text(
            json.dumps(
                {
                    "task_name": task_name,
                    "recipe_file": str(recipe_path.name),
                    "dynamic_anchors": anchor_targets,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return recipe_path

    def load_recipe(self, task_name: str) -> List[RecipeStep]:
        slug = _slugify(task_name)
        recipe_path = self.specific_dir / f"recipe_{slug}.jsonl"
        if not recipe_path.exists():
            raise FileNotFoundError(f"No verified recipe found for `{task_name}` at {recipe_path}")
        steps: List[RecipeStep] = []
        for line in recipe_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            steps.append(
                RecipeStep(
                    step_id=int(d["step_id"]),
                    tool=str(d["tool"]),
                    args=dict(d.get("args", {})),
                    bind_as=d.get("bind_as"),
                    comment=str(d.get("comment", "")),
                )
            )
        return steps

    def execute_flash_mode(
        self,
        task_name: str,
        execute_tool_fn: Callable[..., Dict[str, Any]],
    ) -> FlashExecutionReport:
        """Replay a verified parameterized Recipe with ZERO LLM Planner calls!

        Dynamic placeholder strings like `$cube_xyz` are resolved live from fresh SAM 3 + D405
        3D grounding results in the shuffled scene.
        """
        steps = self.load_recipe(task_name)
        bindings: Dict[str, Any] = {}
        report = FlashExecutionReport(task_name=task_name, steps_executed=0, llm_calls=0)

        for step in steps:
            resolved_args = _resolve_bindings(step.args, bindings)
            res = execute_tool_fn(step.tool, **resolved_args)
            report.steps_executed += 1
            report.log.append(f"[Step {step.step_id}] {step.tool}({resolved_args}) -> {res}")
            if step.bind_as:
                bindings[step.bind_as] = res
                if isinstance(res, dict) and "xyz_base" in res:
                    report.rebound_anchors[step.bind_as] = list(res["xyz_base"])
            if isinstance(res, dict) and res.get("ok") is False:
                report.success = False
                break

        return report


def _resolve_bindings(obj: Any, bindings: Dict[str, Any]) -> Any:
    if isinstance(obj, str) and obj.startswith("$"):
        # Support `$anchor.xyz_base` or `$anchor`
        path = obj[1:].split(".")
        cur: Any = bindings
        for part in path:
            cur = cur[part]
        return cur
    if isinstance(obj, dict):
        return {k: _resolve_bindings(v, bindings) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_bindings(v, bindings) for v in obj]
    return obj
