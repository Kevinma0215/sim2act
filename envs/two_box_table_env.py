# envs/two_box_table_env.py
#
# Standalone minimal scene for Goal 1 + Goal 2.
#
#   Goal 1: Place a virtual box (box1) on a table in a 3D engine.
#   Goal 2: Add a second box (box2).
#
# This deliberately does NOT inherit from FrankaCubeLiftEnvCfg / FrankaBaseEnvCfg:
# no arm, no cameras, no recorder, no VLA pipeline. It builds the scene directly
# with an InteractiveScene by spawning:
#   ground plane + dome light + lab table (SeattleLabTable) + two boxes.
# This keeps Goal 1 and 2 isolated so they can be demonstrated and verified on
# their own.
#
# The table and box heights reuse the values already validated in
# envs/franka_push_env.py (SeattleLabTable top surface at z ~= 0.03; a box rests
# with its center at z = 0.055).

from isaaclab.scene import InteractiveSceneCfg
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.utils import configclass
import isaaclab.sim as sim_utils
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR


# Box edge length (meters); half-height 0.025 + table top ~= 0.03 -> resting
# center at z ~= 0.055.
BOX_SIZE = 0.05
BOX_REST_Z = 0.055

# Horizontal placement of the two boxes on the table (env-local frame, near the
# center of the table in front of where the arm would be).
BOX1_XY = (0.45, -0.15)   # box1: front-left of the table
BOX2_XY = (0.45, 0.15)    # box2: front-right of the table


def _box_spawn(rgb: tuple[float, float, float]) -> sim_utils.CuboidCfg:
    """Build the spawn config for one colored, physics-enabled box."""
    return sim_utils.CuboidCfg(
        size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
            max_angular_velocity=1000.0,
            max_linear_velocity=1000.0,
            max_depenetration_velocity=5.0,
            disable_gravity=False,
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=0.8, dynamic_friction=0.8, restitution=0.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=rgb, metallic=0.1),
    )


@configclass
class TwoBoxTableSceneCfg(InteractiveSceneCfg):
    """Goal 1 + 2: a standalone scene with two boxes on a table.

    Assembled directly via InteractiveScene, with no arm or task logic. Load it
    with scripts/run_two_box_table.py to step the simulation and observe it.
    """

    # -- Ground plane (pushed below the table legs to avoid overlapping it) --
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
    )

    # -- Lighting --
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )

    # -- Lab table (same table as the Franka lift / push scenes; top at z ~= 0.03) --
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd",
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.5, 0.0, 0.0), rot=(0.707, 0.0, 0.0, 0.707),
        ),
    )

    # -- Goal 1: first box (red) --
    box1 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Box1",
        spawn=_box_spawn(rgb=(0.9, 0.1, 0.1)),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(BOX1_XY[0], BOX1_XY[1], BOX_REST_Z), rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )

    # -- Goal 2: second box (blue) --
    box2 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Box2",
        spawn=_box_spawn(rgb=(0.1, 0.3, 0.9)),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(BOX2_XY[0], BOX2_XY[1], BOX_REST_Z), rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )