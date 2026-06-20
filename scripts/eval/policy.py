# scripts/eval_policy.py
# VLA Policy Evaluation Entry Point for IsaacLab Franka Pick-and-Place
#
# Usage:
#   # Phase 1: Verify pipeline with dummy random policy
#   ./isaaclab.sh -p scripts/eval_policy.py \
#       --policy dummy \
#       --num_rollouts 20 \
#       --headless --enable_cameras
#
#   # Phase 2: Evaluate fine-tuned OpenVLA
#   ./isaaclab.sh -p scripts/eval_policy.py \
#       --policy openvla \
#       --model_path /path/to/finetuned-openvla \
#       --unnorm_key franka_pick \
#       --num_rollouts 50 --num_envs 4 \
#       --headless --enable_cameras
#
# Expected output (_out/eval/eval_YYYY-MM-DD_HH-MM-SS.json):
#   { "policy": "OpenVLAWrapper", "success_rate": 0.xx, "avg_steps": ... }

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="VLA Policy Evaluation — FrankaPickVLA")

# ── Policy selection ────────────────────────────────────────────────────────────
parser.add_argument(
    "--policy",
    type=str,
    default="dummy",
    choices=["dummy", "openvla", "act", "oracle"],
    help="Policy to evaluate. act=in-process ACT（需 eval env 裝 lerobot v0.4.x）；"
         "oracle=SM oracle baseline（pick/barrier），配 --oracle-pose 比較 privileged vs 去 privilege",
)

# ── oracle baseline（--policy oracle）：去 privilege 比較用 ────────────────────────
parser.add_argument("--oracle-pose", type=str, default="gt", choices=["gt", "noisy"],
                    help="[oracle] 物件位姿來源：gt=privileged ground-truth；noisy=GT＋模擬相機噪聲")
parser.add_argument("--pose-noise-sigma-xy", type=float, default=0.01,
                    help="[oracle/noisy] 物件中心橫向估計誤差 per-episode Gaussian std (m)；"
                         "預設 0.01（RGB-D+偵測量級）。進階噪聲（z/bias/outlier）見 oracle_noise_sweep.py")

# ACT in-process（--policy act）：用 --model_path 指 checkpoint 的 pretrained_model 目錄
parser.add_argument("--act_state_keys", type=str, default="joint_pos,joint_vel",
                    help="[act] obs state 串接順序（須與訓練資料一致）")
parser.add_argument("--n_action_steps", type=int, default=None,
                    help="[act] ACT 每次推論執行幾步才 replan（≤chunk_size=100）；"
                         "不給=沿用 checkpoint(100,≈open-loop)。降到 25/10 提高 replan 頻率拉 SR（免重訓，見 note 12 §B）")
parser.add_argument("--ablate_camera", type=str, default=None,
                    choices=["overhead", "wrist"],
                    help="[act] input ablation：把指定相機影像清零後送進 policy（量測各相機貢獻；不影響權重）")
parser.add_argument("--task", type=str, default="pick_place",
                    choices=["pick_place", "barrier", "push"],
                    help="評估任務；push 會自動換 push 場景(含 box2)+桌角目標+鏈式成功判定")
parser.add_argument("--place_pos", type=str, default=None,
                    help="放置目標 env-local 'x,y,z'（barrier 用 0.5,-0.25,0.055）；"
                         "預設沿用 pick-place 目標")

# OpenVLA-specific args (ignored when --policy dummy)
parser.add_argument(
    "--model_path",
    type=str,
    default=None,
    help="[openvla] HuggingFace repo ID or local path to fine-tuned checkpoint.",
)
parser.add_argument(
    "--unnorm_key",
    type=str,
    default="franka_pick",
    help="[openvla] Dataset key for action un-normalization (must match "
         "dataset_statistics.json in the checkpoint).",
)
parser.add_argument(
    "--camera",
    type=str,
    default="rgb_overhead",
    choices=["rgb_overhead", "rgb_wrist"],
    help="[openvla] Which camera to pass as VLA image input.",
)

# ── Rollout config ──────────────────────────────────────────────────────────────
parser.add_argument("--num_rollouts",      type=int,   default=20,
                    help="Total number of evaluation episodes")
parser.add_argument("--max_steps",         type=int,   default=None,
                    help="每 episode 步數上限；不給則用 registry 的 per-task 預設（barrier=500，其餘 300）")
parser.add_argument("--success_hold_steps", type=int,  default=1,
                    help="連續達標幾步就提早結束 episode（1=一達標就停；調高=要求停穩在目標更嚴格）")
parser.add_argument("--seed", type=int, default=0,
                    help="隨機種子：固定每次 eval 的 cube init 分布 → checkpoint / n_action_steps 比較可重現、apples-to-apples")
parser.add_argument("--init_scale", type=float, default=1.0,
                    help="[OOD] cube init 隨機化範圍相對訓練分布的倍率（1.0=訓練範圍；建議掃 [1,2]，2≈飽和到物理可用窗）。"
                         "僅影響 eval、不動收集/訓練分布；擴張後自動 clamp 到安全窗（不撞牆/不超可達）")
parser.add_argument("--num_envs",          type=int,   default=1,
                    help="Number of parallel environments (more = faster)")
parser.add_argument("--success_threshold", type=float, default=None,
                    help="成功距離門檻 (m)；不給則用 registry 的 per-task 預設（pick 0.05 / barrier 0.08 / push 0.05）")
parser.add_argument(
    "--task_lang",
    type=str,
    default=None,
    help="VLA 語言指令；不給則用 registry 的 per-task 預設 task_lang。",
)

# ── Output ──────────────────────────────────────────────────────────────────────
parser.add_argument("--output_dir", type=str, default="_out/eval",
                    help="Directory for eval result JSON file")

# ── Demo 影片錄製（overhead + wrist + side 三視角；僅 eval、不影響收集/訓練）────────────
parser.add_argument("--record_video", action="store_true",
                    help="錄製 demo 影片：env 0 的 overhead/wrist（policy obs）+ side（側錄視角）"
                         "各輸出一支 mp4，並產生三視角並排 composite。須搭配 --enable_cameras。"
                         "另：拿掉 --headless 可同時用 live viewport 螢幕錄（approach B）")
parser.add_argument("--video_dir", type=str, default="_out/viz/barrier",
                    help="[record_video] 影片輸出資料夾")
parser.add_argument("--video_fps", type=int, default=None,
                    help="[record_video] 輸出影片 fps；不給=自動由 control_dt 推導（=1/(sim.dt×decimation)，"
                         "本專案 50Hz → real-time、與 LeRobot 資料集 fps 一致）。設低於 50 會變慢動作")
parser.add_argument("--video_max_episodes", type=int, default=3,
                    help="[record_video] 最多錄前幾集（避免產出過多檔案）")
parser.add_argument("--video_env_id", type=int, default=0,
                    help="[record_video] 錄哪個 env（預設 0；ACT eval 通常 num_envs=1）")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

# ── AppLauncher 之後才能 import ─────────────────────────────────────────────────
import gymnasium as gym

from eval.vla_wrapper import ACTLocalWrapper, DummyVLAWrapper, OpenVLAWrapper, SMOracleWrapper
from eval.eval_runner import EvalRunner
from envs.tasks.task_presets import get_preset   # per-task eval 場景 + 成功規格（單一事實來源）


def _make_policy(args, preset=None, dt=None, num_envs=None, place_pos=None) -> "VLAWrapper":  # noqa: F821
    if args.policy == "dummy":
        return DummyVLAWrapper(device=args.device)

    if args.policy == "act":
        # in-process（需 eval env 裝 lerobot v0.4.x）
        return ACTLocalWrapper(
            model_path=args.model_path,
            device=args.device,
            state_keys=tuple(k.strip() for k in args.act_state_keys.split(",")),
            n_action_steps=args.n_action_steps,
            ablate_camera=args.ablate_camera,
        )

    if args.policy == "oracle":
        # SM oracle baseline：controller 用 preset.make_sm（與收集時相同），
        # 只切換 object_pos 來源（gt / GT＋noise）→ privilege 為唯一變數。
        from eval.perception.pose_noise import PoseNoiseCfg
        noise_cfg = PoseNoiseCfg(
            enabled  = (args.oracle_pose == "noisy"),
            sigma_xy = args.pose_noise_sigma_xy,   # 單一旋鈕；進階噪聲走 sweep 腳本
        )
        return SMOracleWrapper(
            preset=preset, dt=dt, num_envs=num_envs, place_pos=place_pos,
            device=args.device, oracle_pose=args.oracle_pose,
            noise_cfg=noise_cfg, seed=args.seed,
        )

    if args.policy == "openvla":
        if args.model_path is None:
            raise ValueError("--model_path is required when --policy openvla")
        return OpenVLAWrapper(
            model_path=args.model_path,
            unnorm_key=args.unnorm_key,
            device=args.device,
            camera=args.camera,
        )

    raise ValueError(f"Unknown policy: {args.policy!r}")


def _apply_init_override(env_cfg, args, preset) -> None:
    """[OOD] 對稱放大 eval env 的 cube init 隨機化範圍（只動 eval，不影響收集/訓練分布）。

    機制：把 reset_object_position event 的 pose_range（相對 nominal pick pos 的 offset）×init_scale，
    再**夾到 preset.eval.init_safe（物理安全窗）**，避免 cube 生成在牆內/超出可達 → 假性失敗。
    push eval 用 PushEventCfg（無此 event）→ 略過並警告。
    """
    if args.init_scale == 1.0:
        return
    ev = getattr(env_cfg.events, "reset_object_position", None)
    if ev is None:
        print(f"[eval] ⚠️ task={args.task} 無 reset_object_position event → init 範圍覆寫略過")
        return
    base = dict(ev.params["pose_range"])
    s = args.init_scale
    new = {k: ((v[0] * s, v[1] * s) if k in ("x", "y") else v) for k, v in base.items()}

    nom = env_cfg.scene.object.init_state.pos

    # ── clamp 到物理安全窗（abs）：避免撞牆 / 超可達 ──────────────────────────────
    safe = preset.eval.init_safe
    if safe is not None:
        xmin, xmax, ymin, ymax = safe
        ax_lo = max(nom[0] + new["x"][0], xmin); ax_hi = min(nom[0] + new["x"][1], xmax)
        ay_lo = max(nom[1] + new["y"][0], ymin); ay_hi = min(nom[1] + new["y"][1], ymax)
        ax_lo = min(ax_lo, ax_hi); ay_lo = min(ay_lo, ay_hi)   # 保證 lo ≤ hi
        clamped = {"x": (round(ax_lo - nom[0], 4), round(ax_hi - nom[0], 4)),
                   "y": (round(ay_lo - nom[1], 4), round(ay_hi - nom[1], 4)),
                   "z": new["z"]}
        if clamped["x"] != new["x"] or clamped["y"] != new["y"]:
            print(f"[eval] ✂️ 請求的 init 範圍超出安全窗 {safe} → 已 clamp（避免撞牆/超可達）")
        new = clamped

    ev.params["pose_range"] = new
    ax = lambda axis, i: (round(nom[i] + new[axis][0], 3), round(nom[i] + new[axis][1], 3))
    print(f"[eval] 🌐 OOD init override（eval-only）: offset → {new}")
    print(f"[eval]    絕對範圍 x={ax('x', 0)} y={ax('y', 1)}（nominal {tuple(nom)}）")


def main():
    # ── Environment（依 task 從 registry 取 eval env + 成功規格，單一事實來源）──
    preset  = get_preset(args_cli.task)
    env_cfg = preset.eval.make_env_cfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device     = args_cli.device
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed   # 固定 cube init 分布 → 可重現、公平比較
    _apply_init_override(env_cfg, args_cli, preset)   # [OOD] 寬 init + 安全窗 clamp（只動 eval）
    # n_action_steps：CLI 沒給就用 preset 的 per-task 預設（barrier=50 實測甜蜜點；其餘 None=checkpoint 100）
    if args_cli.n_action_steps is None:
        args_cli.n_action_steps = preset.eval.n_action_steps

    # [demo 影片] opt-in 掛載側錄相機（只動這個 eval env_cfg，收集/訓練零影響）
    if args_cli.record_video:
        from envs.base.franka_base_env import attach_side_camera
        attach_side_camera(env_cfg)

    env = gym.make("Isaac-Lift-Cube-Franka-IK-Abs-v0", cfg=env_cfg)

    # ── place target（oracle 需在建 policy 前先算；與下方 EvalRunner 共用）──────────
    place_pos = (
        tuple(float(v) for v in args_cli.place_pos.split(","))
        if args_cli.place_pos else preset.place_target()   # 未給 → registry 自動帶入正確目標
    )
    sm_dt = env_cfg.sim.dt * env_cfg.decimation   # SM 時間步（= collect 端算法）

    # ── Policy ──────────────────────────────────────────────────────────────────
    policy = _make_policy(
        args_cli, preset=preset, dt=sm_dt,
        num_envs=args_cli.num_envs, place_pos=place_pos,
    )

    print(f"[eval] Policy      : {type(policy).__name__}")
    print(f"[eval] Environments: {args_cli.num_envs}")
    _ms = args_cli.max_steps if args_cli.max_steps is not None else preset.eval.max_steps
    print(f"[eval] Rollouts    : {args_cli.num_rollouts}  (max {_ms} steps each)")
    print(f"[eval] Device      : {args_cli.device}")

    # ── Run（place target / threshold / task_lang / 成功規格 全由 registry 提供；CLI 可覆寫）──
    es = preset.eval
    # place_pos 已於上方（建 policy 前）算好，此處沿用
    threshold = (args_cli.success_threshold
                 if args_cli.success_threshold is not None else es.success_threshold)
    task_lang = args_cli.task_lang if args_cli.task_lang is not None else preset.task_lang
    max_steps = args_cli.max_steps if args_cli.max_steps is not None else es.max_steps

    # ── Demo 影片（approach A：存三視角 frame → mp4）──────────────────────────────
    video_recorder = None
    if args_cli.record_video:
        try:
            from eval.video_recorder import VideoRecorder
            tag = f"{args_cli.task}_{args_cli.policy}_scale{args_cli.init_scale:g}"
            # fps 不給 → 由 control_dt 推導（=1/sm_dt，本專案 50Hz=real-time、對齊資料集 fps）
            video_fps = args_cli.video_fps if args_cli.video_fps is not None else round(1.0 / sm_dt)
            video_recorder = VideoRecorder(
                env, env_id=args_cli.video_env_id, fps=video_fps,
                out_dir=args_cli.video_dir, tag=tag,
                max_episodes=args_cli.video_max_episodes,
            )
            print(f"[eval] 🎥 錄影開啟：tag={tag}，fps={video_fps}（real-time），"
                  f"前 {args_cli.video_max_episodes} 集 → {args_cli.video_dir}")
        except Exception as e:
            print(f"[eval] ⚠️ 錄影初始化失敗（{e}）→ 略過錄影（請確認 imageio[ffmpeg] 已裝）")
        # approach B：非 headless 時把 live viewport 視角設成同一個 3/4 側視，方便螢幕錄
        if not getattr(args_cli, "headless", False):
            try:
                env.unwrapped.sim.set_camera_view(eye=(1.5, 1.2, 0.9), target=(0.5, 0.0, 0.15))
            except Exception:
                pass

    runner = EvalRunner(
        env=env,
        policy=policy,
        num_rollouts=args_cli.num_rollouts,
        max_steps=max_steps,
        success_threshold=threshold,
        task_lang=task_lang,
        output_dir=args_cli.output_dir,
        device=args_cli.device,
        place_pos=place_pos,
        target_object=es.target_object,
        require_gripper_open=es.require_gripper_open,
        chained_object=es.chained_object,
        chained_gap=es.chained_gap,
        success_hold_steps=args_cli.success_hold_steps,
        video_recorder=video_recorder,
    )
    runner.run()

    env.close()


if __name__ == "__main__":
    main()
    sim_app.close()
