"""Launch Omniverse Toolkit first."""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Pick and lift state machine for lift environments.")
parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)  # 傳整個 namespace，才能讀到 --enable_cameras 等所有 flag
simulation_app = app_launcher.app

import torch
import gymnasium as gym

from isaaclab.assets.rigid_object.rigid_object_data import RigidObjectData

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.manager_based.manipulation.lift.lift_env_cfg import LiftEnvCfg
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
from controllers.pick_place_cube_sm import PickAndPlaceSm
from envs.franka_pick_vla_env import FrankaPickVLAEnvCfg


def main():
    # # parse configuration
    # env_cfg: LiftEnvCfg = parse_env_cfg(
    #     "Isaac-Lift-Cube-Franka-IK-Abs-v0",
    #     device=args_cli.device,
    #     num_envs=args_cli.num_envs,
    #     use_fabric=not args_cli.disable_fabric,
    # )

    env_cfg = FrankaPickVLAEnvCfg()
    # if args_cli.num_envs is not None:            # None 時保留 cfg 預設值
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    
    # create environment
    env = gym.make(
            "Isaac-Lift-Cube-Franka-IK-Abs-v0", 
            cfg=env_cfg
    )
    
    # reset environment at start
    env.reset()

    # create action buffers (position + quaternion)
    actions = torch.zeros(env.unwrapped.action_space.shape, device=env.unwrapped.device)
    actions[:, 3] = 1.0

    ee_frame          = env.unwrapped.scene["ee_frame"]

    # desired object orientation (we only do position control of object)
    desired_orientation = torch.zeros((env.unwrapped.num_envs, 4), device=env.unwrapped.device)
    desired_orientation[:, 1] = 1.0

    place_pos = torch.zeros((env.unwrapped.num_envs, 3), device=env.unwrapped.device)
    place_pos[:, 0] = 0.5   # 所有 env 的桌前方 0.5m
    place_pos[:, 1] = 0.2   # 所有 env 的右側 0.2m
    place_pos[:, 2] = 0.02   # 所有 env 的桌面高度


    # create state machine
    pick_sm = PickAndPlaceSm(
        env_cfg.sim.dt * env_cfg.decimation, env.unwrapped.num_envs, env.unwrapped.device, position_threshold=0.01
    )

    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():
            # step environment
            obs, reward, terminated, truncated, info = env.step(actions)
            dones = terminated | truncated

            # observations
            # # -- end-effector frame
            # ee_frame_sensor = env.unwrapped.scene["ee_frame"]
            # tcp_rest_position = ee_frame_sensor.data.target_pos_w[..., 0, :].clone() - env.unwrapped.scene.env_origins
            # tcp_rest_orientation = ee_frame_sensor.data.target_quat_w[..., 0, :].clone()

            # # -- object frame
            # object_data: RigidObjectData = env.unwrapped.scene["object"].data
            # object_position = object_data.root_pos_w - env.unwrapped.scene.env_origins

            # # -- target object frame
            # desired_position = env.unwrapped.command_manager.get_command("object_pose")[..., :3]

            # ② 讀 sensor（step 後，env-local frame）
            tcp_pos    = ee_frame.data.target_pos_w[..., 0, :] - env.unwrapped.scene.env_origins
            tcp_quat   = ee_frame.data.target_quat_w[..., 0, :]
            object_pos = env.unwrapped.scene["object"].data.root_pos_w - env.unwrapped.scene.env_origins

            # # advance state machine
            # actions = pick_sm.compute(
            #     torch.cat([tcp_rest_position, tcp_rest_orientation], dim=-1),
            #     torch.cat([object_position, desired_orientation], dim=-1),
            #     torch.cat([desired_position, desired_orientation], dim=-1),
            # )

            # ③ SM 計算 actions
            actions = pick_sm.compute(
                torch.cat([tcp_pos, tcp_quat], dim=-1),
                torch.cat([object_pos, desired_orientation], dim=-1),
                torch.cat([place_pos, desired_orientation], dim=-1),
            )

            # reset state machine
            if dones.any():
                pick_sm.reset_idx(dones.nonzero(as_tuple=False).squeeze(-1))
            if pick_sm.is_done().any():
                done_envs = pick_sm.is_done().nonzero(as_tuple=False).squeeze(-1)
                pick_sm.reset_idx(done_envs)

    # close the environment
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()