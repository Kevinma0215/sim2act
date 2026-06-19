"""
eval/video_recorder.py
Demo-video recorder for VLA eval rollouts（approach A：直接存 policy 看到的相機 frame）。

只錄單一 env（預設 env 0）的三個視角：
  - overhead （policy obs 相機）
  - wrist    （policy obs 相機）
  - side     （側錄/電影視角；僅錄影用，須先 attach_side_camera，執行期自動對準場景）

每集分別輸出三支 per-view mp4，並（若有 Pillow）輸出三視角並排 composite。
檔名標註 success/fail 與步數，方便挑片。只錄前 max_episodes 集以免產生過多檔案。

設計要點
--------
- **不進 policy obs、不影響收集/訓練**：side camera 由 eval 端 opt-in 掛載。
- **headless 可用**：直接讀 TiledCamera 的 GPU buffer → CPU，不需 GUI（這是 approach A）。
  approach B（live viewport 螢幕錄）由 policy.py 在非 headless 時設定視角，與此類互補。
- **逐集 flush 後清 buffer**：只錄 env 0，記憶體有界。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class VideoRecorder:
    def __init__(
        self,
        env,
        *,
        cameras=("overhead_camera", "wrist_camera", "side_camera"),
        labels=("overhead", "wrist", "side"),
        env_id: int = 0,
        fps: int = 50,   # 控制率 50Hz（control_dt=0.02s）；policy.py 會自動由 control_dt 帶入
        out_dir: str = "_out/eval/videos",
        tag: str = "",
        max_episodes: int = 3,
        composite: bool = True,
    ):
        self.env          = env
        self.cameras      = list(cameras)
        self.labels       = list(labels)
        self.env_id       = env_id
        self.fps          = fps
        self.out_dir      = Path(out_dir)
        self.tag          = tag
        self.max_episodes = max_episodes
        self.composite    = composite

        self._buffers  = {l: [] for l in self.labels}   # label -> list[(H,W,3) uint8]
        self._episode  = 0
        self._aimed    = False
        self.out_dir.mkdir(parents=True, exist_ok=True)

        # lazy deps：imageio[ffmpeg] 在 lerobot extra；Pillow 為 composite 選配
        import imageio
        self._imageio = imageio
        try:
            from PIL import Image
            self._Image = Image
        except Exception:
            self._Image = None
            self.composite = False
            print("[video] ⚠️ 找不到 Pillow → 略過三視角 composite（仍輸出 per-view mp4）")

    # ── episode 控制 ──────────────────────────────────────────────────────────────
    @property
    def active(self) -> bool:
        return self._episode < self.max_episodes

    def reset(self):
        for l in self._buffers:
            self._buffers[l] = []

    # ── 對準側錄相機（首次 capture 時 lazy 執行，此時 sim 已 step）────────────────────
    def _aim_side(self):
        scene = self.env.unwrapped.scene
        try:
            cam = scene["side_camera"]
        except KeyError:
            return
        origins = scene.env_origins                                   # (N,3) world
        dev     = origins.device
        eye = origins + torch.tensor([1.5, 1.2, 0.9], device=dev)     # 斜前上方 3/4 視角
        tgt = origins + torch.tensor([0.5, 0.0, 0.15], device=dev)    # 看向牆/動作區中心
        try:
            cam.set_world_poses_from_view(eye, tgt)
        except Exception as e:
            print(f"[video] ⚠️ side camera 對準失敗（沿用 cfg 朝向）：{e}")

    # ── 每個 control step 呼叫一次（env.step 後、相機 buffer 已更新）──────────────────
    def capture(self):
        if not self.active:
            return
        if not self._aimed:
            self._aim_side()
            self._aimed = True
        for cam, lab in zip(self.cameras, self.labels):
            f = self._grab(cam)
            if f is not None:
                self._buffers[lab].append(f)

    def _grab(self, cam_name) -> "np.ndarray | None":
        scene = self.env.unwrapped.scene
        try:
            cam = scene[cam_name]
        except KeyError:
            return None
        rgb = cam.data.output["rgb"]              # (N,H,W,3 or 4) uint8
        if rgb.shape[-1] == 4:
            rgb = rgb[..., :3]
        return rgb[self.env_id].detach().to("cpu", torch.uint8).numpy()

    # ── 一集結束時呼叫：寫 mp4 並清 buffer ──────────────────────────────────────────
    def flush(self, success: bool, steps: int):
        if not self.active:
            self.reset()
            return
        n = max((len(v) for v in self._buffers.values()), default=0)
        if n == 0:
            self.reset()
            return
        self._episode += 1
        res  = "success" if success else "fail"
        pre  = f"{self.tag}_" if self.tag else ""
        stem = f"{pre}ep{self._episode:02d}_{res}_{steps}steps"

        for lab, frames in self._buffers.items():
            if frames:
                self._write(self.out_dir / f"{stem}_{lab}.mp4", frames)

        if self.composite:
            comp = self._make_composite()
            if comp:
                self._write(self.out_dir / f"{stem}_3view.mp4", comp)

        print(f"[video] ✅ {stem}_*.mp4 （{n} frames）→ {self.out_dir}")
        self.reset()

    # ── 編碼 ─────────────────────────────────────────────────────────────────────
    def _write(self, path: Path, frames):
        try:
            w = self._imageio.get_writer(str(path), fps=self.fps, macro_block_size=1)
            for f in frames:
                w.append_data(f)
            w.close()
        except Exception as e:
            gif = path.with_suffix(".gif")
            print(f"[video] ⚠️ mp4 寫入失敗（{e}）→ 改存 {gif.name}")
            self._imageio.mimsave(str(gif), frames, duration=1.0 / max(self.fps, 1))

    def _resize_h(self, img: "np.ndarray", H: int) -> "np.ndarray":
        im = self._Image.fromarray(img)
        W  = max(1, round(im.width * H / im.height))
        return np.asarray(im.resize((W, H)))

    def _make_composite(self):
        labs = [l for l in self.labels if self._buffers[l]]
        if not labs:
            return None
        n = min(len(self._buffers[l]) for l in labs)
        H = 360
        out = []
        for i in range(n):
            panels = [self._resize_h(self._buffers[l][i], H) for l in labs]
            out.append(np.concatenate(panels, axis=1))
        return out
