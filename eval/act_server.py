#!/usr/bin/env python3
# eval/act_server.py
#
# ACT policy 推論伺服器，**跑在 lerobot conda env（py3.12）**。
# eval（isaaclab env, py3.11）透過 socket 當 client，每步送 obs、收 8 維 IK-Abs action。
#
# 為何需要這個 server：lerobot 用 py3.12-only 語法，無法在 Isaac Lab 的 py3.11 環境
# import → ACT 推論只能獨立進程跑在 lerobot env，再以 _sockproto 橋接。
#
# 用法：
#   conda activate lerobot
#   python eval/act_server.py \
#       --model_path outputs/train/act_franka_barrier_lean_smoke_XXXX/checkpoints/last/pretrained_model
#   # 預設監聽 127.0.0.1:5556；接著在另一個終端（isaaclab env）跑 eval_policy.py --policy act
#
# 影像格式轉換（uint8 HWC[0,255] → float CHW[0,1]）與 state 串接都在 server 端完成，
# 讓 client 維持「直接送 sim 原始 obs」的簡單協定。

import argparse
import socket
import sys
from pathlib import Path

import numpy as np
import torch

# 讓 `from eval._sockproto import ...` 在從 repo root 執行時可用
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval._sockproto import recv_msg, send_msg  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="ACT inference server (lerobot env)")
    ap.add_argument("--model_path", required=True,
                    help="checkpoint 的 pretrained_model 目錄")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5556)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--state_keys", default="joint_pos,joint_vel",
                    help="串接成 observation.state 的順序（須與訓練資料一致）")
    args = ap.parse_args()
    state_keys = [k.strip() for k in args.state_keys.split(",")]

    # ── 載入 ACT policy + pre/post processor（含 normalizer stats）────────────────
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    device = args.device
    # 本地目錄解析成絕對路徑，否則 from_pretrained 會把相對路徑誤判為 HF repo id
    model_path = args.model_path
    if Path(model_path).exists():
        model_path = str(Path(model_path).resolve())

    policy = ACTPolicy.from_pretrained(model_path).to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=model_path,
        preprocessor_overrides={"device_processor": {"device": device}},
    )

    image_keys = list(policy.config.image_features)            # e.g. ["observation.images.overhead", ...]
    exp_state_dim = policy.config.input_features["observation.state"].shape[0]
    print(f"[act_server] loaded: {args.model_path}")
    print(f"[act_server] state_keys={state_keys}  expect_state_dim={exp_state_dim}")
    print(f"[act_server] image_keys={image_keys}  device={device}")

    def build_batch(req: dict) -> dict:
        """client 原始 obs → policy 輸入 batch（已帶 batch 維、CHW、[0,1]）。

        送已批次的張量讓 AddBatchDimensionProcessorStep 變 no-op，避免重複加維。
        """
        comp = req["state"]
        parts = [np.asarray(comp[k], dtype=np.float32) for k in state_keys]
        parts = [p[None] if p.ndim == 1 else p for p in parts]   # → (N, d)
        state = np.concatenate(parts, axis=-1)                   # (N, D)
        if state.shape[-1] != exp_state_dim:
            raise ValueError(
                f"state dim {state.shape[-1]} != model expects {exp_state_dim} "
                f"(state_keys={state_keys})；確認 server 的 --state_keys 與訓練資料一致")
        batch = {"observation.state": torch.from_numpy(state).to(device)}

        for key in image_keys:
            name = key.split(".")[-1]                            # "overhead" / "wrist"
            img = np.asarray(req["images"][name])                # (N,H,W,3) or (H,W,3) uint8
            if img.ndim == 3:
                img = img[None]
            t = torch.from_numpy(img).to(device).float().permute(0, 3, 1, 2) / 255.0  # (N,3,H,W)
            batch[key] = t
        return batch

    # ── socket 主迴圈 ────────────────────────────────────────────────────────────
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(1)
    print(f"[act_server] listening on {args.host}:{args.port}  (Ctrl-C to stop)")

    while True:
        conn, addr = srv.accept()
        print(f"[act_server] client connected: {addr}")
        try:
            while True:
                req = recv_msg(conn)
                if req is None:
                    break
                cmd = req.get("cmd")
                if cmd == "predict":
                    obs = preprocessor(build_batch(req))
                    with torch.no_grad():
                        action = postprocessor(policy.select_action(obs))
                    send_msg(conn, {"action": action.detach().cpu().numpy().astype(np.float32)})
                elif cmd == "reset":
                    policy.reset()
                    send_msg(conn, {"ok": True})
                elif cmd == "ping":
                    send_msg(conn, {"ok": True, "state_dim": exp_state_dim, "image_keys": image_keys})
                else:
                    send_msg(conn, {"error": f"unknown cmd: {cmd!r}"})
        except (ConnectionResetError, BrokenPipeError):
            pass
        finally:
            conn.close()
            print("[act_server] client disconnected; awaiting next connection")


if __name__ == "__main__":
    main()
