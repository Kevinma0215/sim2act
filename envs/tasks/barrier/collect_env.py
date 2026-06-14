# envs/franka_barrier_env.py
#
# Goal 4：在桌面左右之間設一道屏障（約 1/3 手臂高），把方塊從一側抓起、
#          越過屏障，放到另一側。
#
# 場景設計（env-local frame，沿用 push/two-box 已驗證的高度）：
#   - 桌面頂面 z ≈ 0.03（SeattleLabTable，FrankaCubeLiftEnvCfg 內建）。
#   - 屏障：沿 x 軸（桌面深度方向）橫跨、位於 y = 0 的一道薄牆，
#     分隔左側（-y）與右側（+y）。靜態剛體（只有碰撞、無重力/質量）。
#   - 方塊（scene.object）起點在 -y 側，放置目標在 +y 側。
#
# 任務沿用 controllers/pick_place_cube_sm.py 的 PickAndPlaceSm：
#   pick → lift → move_to_place → place → retreat。
#   為了越過屏障，collect 腳本會把 SM 的 lift_height / approach_height 調高，
#   讓方塊「在高處水平橫越」屏障後，才在另一側垂直下降（見下方常數）。
#
# 繼承 FrankaBaseEnvCfg → 自動帶 overhead/wrist 相機、Goal 5 多模態感測、recorder。
# 屏障是 AssetBaseCfg（非 RigidObject），不會被 custom_recorders 當成物件錄入。

from isaaclab.utils import configclass
from isaaclab.assets import AssetBaseCfg
import isaaclab.sim as sim_utils

from envs.base.franka_base_env import FrankaBaseEnvCfg

# ── 場景高度（與 two_box_table_env / franka_push_env 一致）──────────────────────
TABLE_TOP_Z = 0.03        # SeattleLabTable 頂面高度（env-local）
BOX_REST_Z = 0.055        # 方塊靜置時的中心高度

# ── 屏障幾何 ────────────────────────────────────────────────────────────────────
# 高度 ≈ 1/3 Franka Panda 高度（整臂 ~0.9 m → ~0.30 m）。可調；下方的 lift/approach
# 高度即為配合此值設定，調高屏障時請一併調高它們以維持越障淨空。
BARRIER_HEIGHT = 0.30
# (x 長度沿桌深, y 厚度, z 高度)；薄牆，沿 x 橫跨、在 y=0 分隔左右。
BARRIER_SIZE = (0.40, 0.01, BARRIER_HEIGHT)
# 牆中心：x 與工作區對齊、y=0、z 使牆底貼齊桌面。
BARRIER_POS = (0.50, 0.0, TABLE_TOP_Z + BARRIER_HEIGHT / 2.0)

# ── pick / place 位置（env-local frame）────────────────────────────────────────
# 方塊起點在 +y 側，放置目標固定在 -y 側（越過屏障）。
# 翻邊設計（D8 更新）：原本 pick 在 -y，但收集時 oracle 易撞牆。改成 cube init 在 +y
# 側、target 固定在 -y 側，並把 cube 起點再拉遠離牆（y 中心 0.20）增加抓取淨空。
# 注意：base 在 y=0、屏障亦在 y=0，左右鏡像對稱——翻邊的助益主要來自 IK 冗餘解差異
# 與更大的離牆淨空；若橫越掃牆仍嚴重，需走「base 旁開放走廊」waypoint 或 cuRobo。
BARRIER_PICK_POS = (0.50, 0.25, BOX_REST_Z)
BARRIER_PLACE_TARGET = (0.50, -0.25, BOX_REST_Z)

# Cube init 隨機化範圍（相對 BARRIER_PICK_POS 的偏移；D8 寬 init）：
#   x ∈ [0.37,0.63]（在屏障 x 跨度內 → 必須越過）；y ∈ [+0.18,+0.32]（+y 抓取側、離牆夠遠）。
# 收集 env 與 eval env **共用此常數**，確保分布一致（避免漂移）。
BARRIER_INIT_POSE_RANGE = {"x": (-0.13, 0.13), "y": (-0.07, 0.07), "z": (0.0, 0.0)}

# ── 給 PickAndPlaceSm 的越障參數（由 collect_demos 傳入）────────────────────────
# lift_height：抓取後抬升到的高度（> 屏障頂 + 方塊 + 淨空）。
# approach_height：MOVE_TO_PLACE 時停留在放置點上方的高度 → 讓水平橫越在高處完成，
#                  之後才在另一側由 PLACE 垂直下降；藉此清掉屏障。
# retreat_pos：退回點設在另一側高處，避免回程又越過屏障。
#   屏障頂 = TABLE_TOP_Z + BARRIER_HEIGHT = 0.33；橫越路徑最低點 ≈ 0.41（淨空 ~0.08 m）。
BARRIER_LIFT_HEIGHT = 0.50
BARRIER_APPROACH_HEIGHT = 0.32
# 退回點設在放置側（-y）高處，避免回程又越過屏障。
BARRIER_RETREAT_POS = (0.50, -0.22, 0.45)


def apply_barrier_scene(cfg) -> None:
    """把 barrier 場景設定套到任一 Franka cfg（收集 env 與 eval env 共用，單一事實來源）。

    做三件事：
      1. cube 起點 = BARRIER_PICK_POS（+y 抓取側）
      2. cube init 隨機化 = BARRIER_INIT_POSE_RANGE（D8 寬 init）
      3. 加 barrier 靜態碰撞牆（AssetBaseCfg，只有碰撞、不受重力）

    放置目標 BARRIER_PLACE_TARGET 固定在 -y，由 collect/eval 腳本傳入（非 env 層）。
    """
    cfg.scene.object.init_state.pos = BARRIER_PICK_POS
    cfg.events.reset_object_position.params["pose_range"] = dict(BARRIER_INIT_POSE_RANGE)
    cfg.scene.barrier = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Barrier",
        spawn=sim_utils.CuboidCfg(
            size=BARRIER_SIZE,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.6, 0.6, 0.65), metallic=0.1,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=BARRIER_POS, rot=(1.0, 0.0, 0.0, 0.0)),
    )


@configclass
class FrankaBarrierEnvCfg(FrankaBaseEnvCfg):
    """Goal 4：越過屏障的 pick-and-place task（收集層：含 recorder/contact）。"""

    def __post_init__(self):
        super().__post_init__()
        apply_barrier_scene(self)


def barrier_collision_cuboids(include_table: bool = True) -> list[dict]:
    """碰撞障礙物的單一事實來源（env-local frame）。

    回傳「與 planner 無關」的通用 cuboid 規格，供 experimental/curobo_planner.py
    （或任何 motion planner）建立 collision world。刻意不 import cuRobo，維持依賴乾淨。

    規格格式（每個障礙物一個 dict）：
        {
          "name": str,
          "dims": (lx, ly, lz),                 # 邊長 (m)
          "pose": (x, y, z, qw, qx, qy, qz),    # 中心位姿，env-local frame
        }

    座標框架注意事項（接到 planner 時務必確認）：
      - 這裡是 env-local frame（world - env_origins）。cuRobo 在「機械臂 base frame」
        規劃；本場景機械臂 root 生成在 env 原點，故兩者多半一致，但若 base 有掛載
        高度偏移，需在 planner 端用 base_frame_offset 補正（見 curobo_planner.py）。
      - quaternion 用 wxyz（與 IsaacLab / cuRobo Pose 一致）。
    """
    obstacles: list[dict] = [
        {
            "name": "barrier",
            "dims": BARRIER_SIZE,
            "pose": (BARRIER_POS[0], BARRIER_POS[1], BARRIER_POS[2], 1.0, 0.0, 0.0, 0.0),
        },
    ]
    if include_table:
        # 桌面以一塊薄板近似（頂面對齊 z=TABLE_TOP_Z），避免 planner 規劃出穿桌軌跡。
        table_thickness = 0.06
        obstacles.append(
            {
                "name": "table",
                "dims": (1.0, 1.6, table_thickness),
                "pose": (0.5, 0.0, TABLE_TOP_Z - table_thickness / 2.0, 1.0, 0.0, 0.0, 0.0),
            }
        )
    return obstacles
