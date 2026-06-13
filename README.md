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
     (scripted rollout，--task pick_place|push)
              │
              ▼
  datasets/franka_pick_demos.hdf5
  (actions + obs + rgb_overhead + rgb_wrist)
              │
              ▼
  data/convert_to_lerobot.py
              │
              ▼
  datasets/lerobot/frank_pick_place/         eval/ + scripts/eval_policy.py
  (LeRobot v2.0: parquet + mp4)  ──train──▶  (VLA rollout → results/eval_*.json)
```

---

## 目錄結構

僅含 Franka 操作（pick-place 主線 + push 推擠 + barrier 越障 + two-box 場景 + VLA eval）。

```
Isaac_sim/
├── envs/
│   ├── franka_pick_vla_env.py    # FrankaBaseEnvCfg / FrankaPickVLAEnvCfg / FrankaPickVLAEvalEnvCfg
│   │                              #   繼承官方 FrankaCubeLiftEnvCfg
│   │                              #   + overhead camera (224×224, RGB+Depth)
│   │                              #   + wrist camera    (224×224, RGB)
│   │                              #   + RecorderManager (成功才存)
│   ├── franka_push_env.py        # FrankaPushEnvCfg：繼承 FrankaBaseEnvCfg，加入第二顆方塊
│   │                              #   (Goal 2/3：用 box1 把 box2 推向桌角 PUSH_CORNER)
│   ├── franka_barrier_env.py     # FrankaBarrierEnvCfg：繼承 FrankaBaseEnvCfg，加入靜態屏障牆
│   │                              #   (Goal 4：把方塊從 -y 側抓起，越過屏障放到 +y 側)
│   ├── two_box_table_env.py      # TwoBoxTableSceneCfg：純場景（桌 + 兩方塊，無手臂）
│   │                              #   (Goal 1/2 獨立 demo)
│   └── custom_recorders.py       # PreStepStructuredObsRecorder
│                                  #   → obs/joint_pos, joint_vel, object_pos,
│                                  #     object_quat, rgb_overhead, rgb_wrist
│
├── controllers/
│   ├── pick_place_cube_sm.py     # PickAndPlaceSm（Warp GPU kernel）
│   │                              #   States: REST→APPROACH_ABOVE→APPROACH→
│   │                              #   GRASP→LIFT→MOVE_TO_PLACE→PLACE→
│   │                              #   LIFT_AFTER_PLACE→RETREAT→DONE
│   └── push_cube_sm.py           # PushSm：夾爪全程閉合當推桿，沿桌面把 box1 推向桌角
│
├── scripts/
│   ├── collect_demos.py          # 主要入口：自動收集示範，輸出 HDF5（--task pick_place|push）
│   ├── eval_policy.py            # VLA policy 評估入口（--policy dummy|openvla）
│   ├── run_scripted_pick_place.py # pick-place 視覺化 debug（不錄製）
│   ├── run_two_box_table.py      # two-box 場景視覺化 demo（Goal 1/2）
│   ├── test_env.py               # 環境健全性測試
│   ├── test_hdf5_data.py         # 驗證 HDF5 輸出內容
│   └── visualize_pcd.py          # 點雲視覺化工具
│
├── eval/
│   ├── vla_wrapper.py            # VLAWrapper (ABC) / DummyVLAWrapper / OpenVLAWrapper
│   ├── obs_adapter.py            # Isaac Lab scene state → VLA 輸入 dict（build_obs_dict）
│   └── eval_runner.py            # EvalRunner：多環境 rollout + success latch
│
├── data/
│   └── convert_to_lerobot.py     # HDF5 → LeRobot v2.0（parquet + mp4）
│
├── datasets/                     # 產生的資料（.gitignore）
│   ├── franka_pick_demos/dataset.hdf5     # 原始示範資料
│   └── lerobot/frank_pick_place/          # LeRobot v2.0 格式輸出
│       ├── meta/                 # info.json, episodes, stats.json
│       ├── data/chunk-000/       # parquet
│       └── videos/chunk-000/    # observation.images.{overhead,wrist}/
│
└── results/                      # eval_*.json 評估結果（.gitignore）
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

### Step 3：VLA Eval Harness

`eval/`（VLAWrapper / obs_adapter / EvalRunner）+ `scripts/eval_policy.py` 提供多環境
rollout 評估，結果輸出到 `results/eval_YYYY-MM-DD_HH-MM-SS.json`。

```bash
# Phase 1：用隨機 dummy policy 驗證 pipeline
./isaaclab.sh -p scripts/eval_policy.py \
    --policy dummy \
    --num_rollouts 20 \
    --headless --enable_cameras

# Phase 2：評估 fine-tuned OpenVLA
./isaaclab.sh -p scripts/eval_policy.py \
    --policy openvla \
    --model_path /path/to/finetuned-openvla \
    --unnorm_key franka_pick \
    --num_rollouts 50 --num_envs 4 \
    --headless --enable_cameras
```

### （選用）Push／Barrier 任務與 two-box 場景

`collect_demos.py` 以 `--task` 切換任務，三種 Franka 操作共用同一套收集迴圈與
HDF5 輸出（各自輸出到 `datasets/franka_<task>_demos/`）：

```bash
# Goal 3：用 box1 把 box2 推向桌角，收集 push 示範
./isaaclab.sh -p scripts/collect_demos.py --task push --num_demos 50 --headless --enable_cameras

# Goal 4：把方塊抓起越過屏障放到另一側，收集 barrier 示範
./isaaclab.sh -p scripts/collect_demos.py --task barrier --num_demos 50 --headless --enable_cameras

# Goal 1/2：純場景 demo（桌上兩顆方塊，無手臂）
./isaaclab.sh -p scripts/run_two_box_table.py
```

> **Barrier 越障原理**：屏障是 y=0 的一道靜態牆，高度 ≈ 1/3 手臂高（`BARRIER_HEIGHT`）。
> 越障靠的是把共用 `PickAndPlaceSm` 的 `lift_height` / `approach_height` 調高
> （見 `envs/franka_barrier_env.py` 常數），讓方塊在高處水平橫越屏障，之後才在另一側
> 垂直下降放置——不需另寫狀態機。屏障變高時，請一併調高這兩個高度以維持越障淨空。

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
