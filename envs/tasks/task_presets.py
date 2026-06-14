# envs/tasks/task_presets.py
#
# Task registry：collect 與 eval 的 per-task 規格**單一事實來源**。
#   - collect（SM oracle）：env cfg + state machine + 收集成功判定。push 為 eval-only（走 RL 收集）。
#   - eval（ACT policy）：eval env cfg + place target + 成功判定（threshold / target_object /
#     require_gripper_open / chained）。
#   - place_target：collect 與 eval **共用同一份**（消滅 pick 目標寫兩處的 footgun）。
#
# ⚠️ import 時機約束：env cfg 模組（envs.tasks.*/envs.base.*）必須在 AppLauncher 之後才 import，
#    故本檔**模組層不 import 任何 env/controller**，全部放進 factory 內（lazy）。
#    collect_demos / eval_policy 也在 main()（AppLauncher 後）才 import 本模組的 get_preset。

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch

# pick 的放置目標（collect 與 eval 共用單一來源；barrier/push 用各自的 env 常數）。
PICK_PLACE_TARGET = (0.5, 0.2, 0.02)


@dataclass(frozen=True)
class EvalSpec:
    """eval 端 per-task 成功規格（給 EvalRunner）。"""
    make_env_cfg:         Callable[[], object]          # eval env factory（lazy）
    success_threshold:    float = 0.05
    max_steps:            int   = 300                   # barrier demo ~290 → 需 500，否則必 timeout/0%
    n_action_steps:       Optional[int] = None          # ACT replan 週期；None=沿用 checkpoint(100,open-loop)
    target_object:        str   = "object"              # push=object2
    require_gripper_open: bool  = True                  # push 推桿恆閉合 → False
    chained_object:       Optional[str] = None          # push=object（box1 須貼 box2）
    chained_gap:          float = 0.12
    # OOD init 的物理安全窗（abs env-local：xmin,xmax,ymin,ymax）；--init_scale/--init_range
    # 擴張後夾到此範圍，避免 cube 生成在牆內/超出可達 → 假性失敗。None=不夾。
    init_safe:            Optional[tuple] = None


@dataclass(frozen=True)
class TaskPreset:
    place_target: Callable[[], tuple]   # () -> (x,y,z) env-local（lazy）— collect & eval 共用
    task_lang:    str
    eval:         EvalSpec
    # ── collect（SM）；push=None（走 RL 收集 scripts/collect_push_rl_demos.py）──
    make_env_cfg:              Optional[Callable[[], object]] = None
    make_sm:                   Optional[Callable[[float, int, object], object]] = None
    collect_success_metric:    Optional[str]   = None   # "sm_done" | "object_to_target" | "object2_to_target"
    collect_success_threshold: Optional[float] = None

    def collect_target(self, num_envs, device) -> "torch.Tensor":
        return torch.tensor(self.place_target(), device=device).repeat(num_envs, 1)


# ── pick_place ────────────────────────────────────────────────────────────────
def _pick() -> TaskPreset:
    def make_env_cfg():
        from envs.base.franka_base_env import FrankaPickVLAEnvCfg
        return FrankaPickVLAEnvCfg()

    def make_sm(dt, num_envs, device):
        from controllers.pick_place_cube_sm import PickAndPlaceSm
        return PickAndPlaceSm(dt, num_envs, device, position_threshold=0.01)

    def make_eval_env_cfg():
        from envs.base.franka_base_env import FrankaPickVLAEvalEnvCfg
        return FrankaPickVLAEvalEnvCfg()

    return TaskPreset(
        place_target=lambda: PICK_PLACE_TARGET,
        task_lang="pick up the cube and place it on the target",
        eval=EvalSpec(make_eval_env_cfg, success_threshold=0.05),
        make_env_cfg=make_env_cfg, make_sm=make_sm,
        collect_success_metric="sm_done", collect_success_threshold=None,
    )


# ── barrier（pick 越過屏障）───────────────────────────────────────────────────
def _barrier() -> TaskPreset:
    def make_env_cfg():
        from envs.tasks.barrier.collect_env import FrankaBarrierEnvCfg
        return FrankaBarrierEnvCfg()

    def make_sm(dt, num_envs, device):
        from controllers.pick_place_cube_sm import PickAndPlaceSm
        from envs.tasks.barrier.collect_env import (
            BARRIER_LIFT_HEIGHT, BARRIER_APPROACH_HEIGHT, BARRIER_RETREAT_POS,
        )
        return PickAndPlaceSm(
            dt, num_envs, device, position_threshold=0.01,
            lift_height=BARRIER_LIFT_HEIGHT, approach_height=BARRIER_APPROACH_HEIGHT,
            retreat_pos=BARRIER_RETREAT_POS,
        )

    def make_eval_env_cfg():
        from envs.tasks.barrier.eval_env import FrankaBarrierVLAEvalEnvCfg
        return FrankaBarrierVLAEvalEnvCfg()

    def place():
        from envs.tasks.barrier.collect_env import BARRIER_PLACE_TARGET
        return tuple(BARRIER_PLACE_TARGET)

    return TaskPreset(
        place_target=place,
        task_lang="pick the cube over the barrier and place it on the target",
        eval=EvalSpec(make_eval_env_cfg, success_threshold=0.08, max_steps=400, n_action_steps=50,
                      # 安全窗：x=牆跨度[0.30,0.70]、y=離牆淨空0.10～可達上限0.33
                      init_safe=(0.30, 0.70, 0.10, 0.33)),
        make_env_cfg=make_env_cfg, make_sm=make_sm,
        collect_success_metric="object_to_target", collect_success_threshold=0.12,
    )


# ── push（eval-only：collect 走 RL → scripts/collect_push_rl_demos.py）─────────
def _push() -> TaskPreset:
    def make_eval_env_cfg():
        from envs.tasks.push.eval_env import FrankaPushVLAEvalEnvCfg
        return FrankaPushVLAEvalEnvCfg()

    def place():
        from envs.tasks.push import PUSH_CORNER
        return tuple(PUSH_CORNER)

    return TaskPreset(
        place_target=place,
        task_lang="push the cube so the second cube reaches the corner",
        eval=EvalSpec(
            make_eval_env_cfg, success_threshold=0.05,
            target_object="object2", require_gripper_open=False,
            chained_object="object", chained_gap=0.12,
            n_action_steps=50,
        ),
        # collect 欄位 None：push 不走 collect_demos（SM push 已移除）
    )


_PRESETS: dict[str, Callable[[], TaskPreset]] = {
    "pick_place": _pick,
    "barrier":    _barrier,
    "push":       _push,   # eval-only
}


def get_preset(task: str) -> TaskPreset:
    if task not in _PRESETS:
        raise ValueError(f"unknown task {task!r}; choices={list(_PRESETS)}")
    return _PRESETS[task]()


def compute_success(preset: TaskPreset, env, sm, target) -> "torch.Tensor":
    """(N,) bool 收集成功旗標。集中原本 collect_demos 的 per-task success if/elif。"""
    metric = preset.collect_success_metric
    if metric == "sm_done":
        return sm.is_done()
    scene = env.unwrapped.scene
    name = "object2" if metric == "object2_to_target" else "object"
    pos = scene[name].data.root_pos_w - scene.env_origins
    return torch.norm(pos - target, dim=-1) < preset.collect_success_threshold
