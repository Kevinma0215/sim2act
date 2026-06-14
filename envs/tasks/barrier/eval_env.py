# envs/franka_barrier_eval_env.py
#
# barrier 任務的 ACT eval 環境。
#
# 與 FrankaPickVLAEvalEnvCfg 一樣是「感知層 + 無 recorder + 短 episode」，
# 但**加上 barrier 牆 + +y cube init**（與收集/訓練分布一致），讓訓好的 ACT
# 在「正確的 barrier 場景」被評估。
#
# 之前的 bug：eval_policy.py 對 --task barrier 誤用 FrankaPickVLAEvalEnvCfg
# （pick 場景：無牆、cube 在 pick 起點）→ 等於在錯的場景評估 → 必 0%。
#
# barrier 場景設定由 franka_barrier_env.apply_barrier_scene() 提供（與收集 env 共用，
# 單一事實來源；牆位/起點/init 隨機化不會兩邊漂移）。
#
# 放置目標 BARRIER_PLACE_TARGET 固定在 -y，由 eval_policy 以 --place_pos 傳入成功判定。

from isaaclab.utils import configclass

from envs.base.franka_base_env import FrankaPickVLAEvalEnvCfg
from envs.tasks.barrier.collect_env import apply_barrier_scene, BARRIER_PLACE_TARGET  # noqa: F401


@configclass
class FrankaBarrierVLAEvalEnvCfg(FrankaPickVLAEvalEnvCfg):
    """barrier ACT eval：感知層（無 recorder/短 episode）+ barrier 牆 + +y cube init。"""

    def __post_init__(self):
        super().__post_init__()
        apply_barrier_scene(self)
