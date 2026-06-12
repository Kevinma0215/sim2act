# Isaac_sim — Franka Pick-and-Place VLA Pipeline

基於 **IsaacLab** 建立的 Franka Pick-and-Place 示範收集與 VLA 訓練資料管線。

> **目標**：Env 設定 → State Machine 示範收集 → LeRobot v2.0 格式 → VLA Eval Harness

---

## Pipeline 概覽

```
FrankaPickVLAEnvCfg          pick_place_cube_sm.py
(overhead + wrist camera)  +  (States 0–9, Warp kernel)
              │
              ▼
     collect_demos.py
     (scripted rollout)
              │
              ▼
  datasets/franka_pick_demos.hdf5
  (actions + obs + rgb_overhead + rgb_wrist)
              │
              ▼
  data/convert_to_lerobot.py
              │
              ▼
  datasets/lerobot/frank_pick_place/
  (LeRobot v2.0: parquet + mp4)
```

---

## 目錄結構

```
Isaac_sim/
├── envs/
│   ├── franka_pick_vla_env.py    # FrankaPickVLAEnvCfg：繼承官方 FrankaCubeLiftEnvCfg
│   │                              #   + overhead camera (224×224, RGB+Depth)
│   │                              #   + wrist camera    (224×224, RGB)
│   │                              #   + RecorderManager (成功才存)
│   └── custom_recorders.py       # PreStepStructuredObsRecorder
│                                  #   → obs/joint_pos, joint_vel, object_pos,
│                                  #     object_quat, rgb_overhead, rgb_wrist
│
├── controllers/
│   └── pick_place_cube_sm.py     # PickAndPlaceSm（Warp GPU kernel）
│                                  #   States: REST→APPROACH_ABOVE→APPROACH→
│                                  #   GRASP→LIFT→MOVE_TO_PLACE→PLACE→
│                                  #   LIFT_AFTER_PLACE→RETREAT→DONE
│
├── scripts/
│   ├── collect_demos.py          # 主要入口：自動收集示範，輸出 HDF5
│   ├── run_scripted_pick_place.py # 視覺化 debug 用（不錄製）
│   ├── test_env.py               # 環境健全性測試
│   ├── test_hdf5_data.py         # 驗證 HDF5 輸出內容
│   └── visualize_pcd.py          # 點雲視覺化工具
│
├── data/
│   └── convert_to_lerobot.py     # HDF5 → LeRobot v2.0（parquet + mp4）
│
└── datasets/
    ├── franka_pick_demos/
    │   └── dataset.hdf5          # 原始示範資料
    └── lerobot/frank_pick_place/ # LeRobot v2.0 格式輸出
        ├── meta/                 # info.json, episodes.jsonl, stats.json
        ├── data/chunk-000/       # episode_XXXXXX.parquet
        └── videos/chunk-000/    # observation.images.{overhead,wrist}/
```

---

## 快速上手

### 前置需求

- Isaac Lab（需先完成安裝，使用 `./isaaclab.sh`）
- Python 相依套件：

```bash
pip install h5py numpy pandas pyarrow imageio[ffmpeg]
```

### Step 1：收集示範

```bash
# 收集 50 個成功 demo（headless + 開相機）
./isaaclab.sh -p scripts/collect_demos.py \
    --num_demos 50 \
    --headless \
    --enable_cameras

# 快速測試（只收 3 個）
./isaaclab.sh -p scripts/collect_demos.py \
    --num_demos 3 \
    --headless \
    --enable_cameras
```

**輸出** → `datasets/franka_pick_demos/dataset.hdf5`

| 資料欄位 | Shape |
|---------|-------|
| `actions` | `(T, 8)` arm(7) + gripper(1) |
| `obs/joint_pos` | `(T, 9)` |
| `obs/joint_vel` | `(T, 9)` |
| `obs/object_pos` | `(T, 3)` env-local frame |
| `obs/object_quat` | `(T, 4)` wxyz |
| `obs/rgb_overhead` | `(T, 224, 224, 3)` uint8 |
| `obs/rgb_wrist` | `(T, 224, 224, 3)` uint8 |

### Step 2：轉換為 LeRobot v2.0 格式

```bash
python data/convert_to_lerobot.py \
    --input  datasets/franka_pick_demos/dataset.hdf5 \
    --output datasets/lerobot/franka_pick_place \
    --fps    30

# 不編碼影片（更快，不需要 imageio）
python data/convert_to_lerobot.py \
    --input  datasets/franka_pick_demos/dataset.hdf5 \
    --output datasets/lerobot/franka_pick_place \
    --no_video
```

### Step 3（進行中）：VLA Eval Harness

VLA 評估框架設計中，詳見知識庫筆記。

---

## State Machine 狀態說明

| State | 說明 |
|-------|------|
| `REST (0)` | 等待初始化（0.2s） |
| `APPROACH_ABOVE_OBJECT (1)` | 移至物件正上方 +0.1m |
| `APPROACH_OBJECT (2)` | 下降至物件位置 |
| `GRASP_OBJECT (3)` | 閉合夾爪（0.3s） |
| `LIFT_OBJECT (4)` | 抬起至 z=0.3m |
| `MOVE_TO_PLACE (5)` | 移至放置目標正上方 |
| `PLACE (6)` | 下降至放置位置，開夾爪 |
| `LIFT_AFTER_PLACE (7)` | 垂直拉高（避免撞到方塊） |
| `RETREAT (8)` | 退回原點 (0.5, 0, 0.4) |
| `DONE (9)` | 保持位置，等待 env reset |

---

## 知識庫連結

對應 Obsidian 知識庫筆記位於 `2_DevOps-Tools/Isaac-Sim/07-FrankaPickVLA/`：

- `MOC-FrankaPickVLA.md` — 全域進度追蹤
- `01-env-config.md` — FrankaPickVLAEnvCfg 詳解
- `02-state-machine.md` — pick_place_cube_sm.py 詳解
- `03-demo-pipeline.md` — RecorderManager SOP
- `04-lerobot-conversion.md` — LeRobot v2.0 轉換詳解
- `05-eval-harness.md` — VLA Eval Harness（設計中）
- `decision-log.md` — 設計決策與 Bug 修復記錄
- `api-reference.md` — API 速查與常見坑
