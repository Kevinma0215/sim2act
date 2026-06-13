"""
run_two_box_table.py -- standalone demo for Goal 1 + Goal 2

What it shows:
  Goal 1: Place a virtual box on a table in a 3D simulation engine
          (Isaac Sim / Isaac Lab).
  Goal 2: Add a second box on the same table.

This script does NOT load an arm, cameras, or the VLA pipeline. It loads only
TwoBoxTableSceneCfg (ground + light + table + two boxes), steps the physics, and
periodically prints both box positions to confirm that two boxes exist and rest
stably on the table.

Usage (run inside the Isaac Lab virtual environment / via isaaclab.sh):
  # Windowed: watch the two boxes
  ./isaaclab.sh -p scripts/run_two_box_table.py

"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# -- AppLauncher must be created first --
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Goal 1 + 2 standalone demo: two boxes on a table")
parser.add_argument("--num_envs", type=int, default=1, help="Number of parallel envs (default: 1)")
parser.add_argument(
    "--num_steps", type=int, default=0,
    help="Number of simulation steps; 0 = run until the window is closed (default: 0)",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -- The imports below must come after AppLauncher --
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402

from envs.two_box_table_env import TwoBoxTableSceneCfg  # noqa: E402


def main():
    # -- Set up the simulation --
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args_cli.device)
    sim = SimulationContext(sim_cfg)

    # -- Load the Goal 1 + 2 scene --
    scene_cfg = TwoBoxTableSceneCfg(num_envs=args_cli.num_envs, env_spacing=2.5)
    scene = InteractiveScene(scene_cfg)

    sim.reset()
    print("\n[run_two_box_table] Scene loaded: 1 table + 2 boxes (box1 red / box2 blue)\n")

    sim_dt = sim.get_physics_dt()
    box1 = scene["box1"]
    box2 = scene["box2"]

    step = 0
    while simulation_app.is_running():
        sim.step()
        scene.update(sim_dt)

        # Every 60 steps, print both boxes' env-local positions to confirm they
        # rest stably on the table.
        if step % 60 == 0:
            p1 = (box1.data.root_pos_w - scene.env_origins)[0]
            p2 = (box2.data.root_pos_w - scene.env_origins)[0]
            print(
                f"  step {step:4d} | "
                f"box1 (red)  = [{p1[0]:+.3f}, {p1[1]:+.3f}, {p1[2]:+.3f}]   "
                f"box2 (blue) = [{p2[0]:+.3f}, {p2[1]:+.3f}, {p2[2]:+.3f}]"
            )

        step += 1
        if args_cli.num_steps > 0 and step >= args_cli.num_steps:
            print(f"\n[run_two_box_table] Done after {args_cli.num_steps} steps, exiting.")
            break


if __name__ == "__main__":
    main()
    simulation_app.close()