# Isaac_sim — Franka Pick-and-Place VLA Pipeline

基於 **IsaacLab** 建立的 Franka Pick-and-Place 示範收集與 VLA 訓練資料管線。

> **目標**：Env 設定 → State Machine 示範收集 → LeRobot v3.0 格式 → VLA Eval Harness

---

## Pipeline 概覽

```
FrankaPickVLAEnvCfg          pick_place_cube_sm.py
(overhead + wrist camera)  +  (States 0–9, Warp kernel)
              │
              ▼
     scripts/collect/demos.py
     (scripted rollout，--task pick_place|push|barrier)
              │
              ▼
  _out/datasets/franka_<task>_demos/dataset.hdf5
  (actions + obs + rgb_overhead/wrist + depth + contact)
              │
              ▼
  data/convert_to_lerobot.py
              │
              ▼
  _out/datasets/lerobot/franka_pick_place/        eval/ + scripts/eval/policy.py
  (LeRobot v3.0: parquet + mp4)  ──train──▶  (VLA rollout → _out/eval/eval_*.json)
```

---

## 目錄結構

```
Isaac_sim/
├── pyproject.toml                # editable 套件定義（移除 sys.path hack 的關鍵）
│
├── envs/                         # 環境 config（base / tasks / scenes 分層）
│   ├── base/                      # 共用基底（繼承鏈，每層只負責一件事）
│   │   ├── franka_base_env.py     #   FrankaSensorEnvCfg  (+ overhead RGB-D / wrist RGB)
│   │   │                          #     └ FrankaPickVLAEvalEnvCfg  (評估分支，無 recorder)
│   │   │                          #   FrankaBaseEnvCfg    (+ contact 感測 + RecorderManager)
│   │   │                          #     └ FrankaPickVLAEnvCfg      (pick-and-place)
│   │   └── recorders.py           #   PreStepStructuredObsRecorder → 結構化 obs/
│   │                              #     joint_pos/vel/torque, object_pos/quat,
│   │                              #     rgb_overhead/wrist, depth_overhead, contact_l/rfinger
│   ├── tasks/                     # 各任務（繼承 base，只加自己的場景/事件）
│   │   ├── push/                  #   push 走 RL oracle（SM push 已移除）
│   │   │   ├── __init__.py        #   PUSH_CORNER 桌角目標常數（RL reward/eval 共用）
│   │   │   ├── eval_env.py        #   FrankaPushVLAEvalEnvCfg（ACT eval）
│   │   │   └── rl/                #   push RL oracle 子系統（PPO teacher）
│   │   │       ├── action.py      #     PlanarPushActionCfg (x,y,yaw)
│   │   │       ├── mdp.py         #     push 專用 obs/reward 函式
│   │   │       ├── train_env.py   #     FrankaPushRLEnvCfg（4096 env，無相機）
│   │   │       ├── collect_env.py #     FrankaPushRLCollectEnvCfg（用 policy 收 demo）
│   │   │       └── ppo_cfg.py     #     PushPPORunnerCfg（rsl_rl 超參）
│   │   └── barrier/
│   │       ├── collect_env.py     #   FrankaBarrierEnvCfg + apply_barrier_scene（Goal 4）
│   │       └── eval_env.py        #   FrankaBarrierVLAEvalEnvCfg（ACT eval）
│   └── scenes/
│       └── two_box_table_env.py   #   TwoBoxTableSceneCfg：純場景（桌 + 兩方塊，無手臂，Goal 1/2）
│
├── controllers/                  # Warp GPU state machine（機器人無關 kernel）
│   └── pick_place_cube_sm.py     #   PickAndPlaceSm：REST→…→GRASP→LIFT→…→RETREAT→DONE
│                                  #   （pick + barrier 共用；push 走 RL，無 SM）
│
├── scripts/                      # pipeline entrypoints（依功能分子資料夾）
│   ├── collect/                  #   收集 demo
│   │   ├── demos.py              #     SM oracle（--task pick_place|barrier）→ HDF5
│   │   └── push_rl_demos.py      #     RL oracle（push）→ HDF5
│   ├── train/                    #   訓練
│   │   ├── act.py                #     ACT（IL）
│   │   └── push_rl.py            #     PPO（push RL teacher）
│   ├── eval/policy.py            #   VLA policy 評估入口（--policy dummy|act|openvla）
│   ├── rl/                       #   push RL 輔助
│   │   ├── export_push.py        #     checkpoint → policy.pt（jit）
│   │   └── play_push.py          #     播放/視覺化訓好的 policy
│   └── viz/                      #   場景視覺化 debug（不錄製）
│       ├── scripted_pick_place.py
│       └── two_box_table.py      #     two-box 場景（Goal 1/2）
│
├── tools/                        # 開發/驗證工具（依功能分子資料夾）
│   ├── checks/                   #   健全性/資料檢查（env / hdf5_data / push_demos）
│   ├── smoke/                    #   煙霧測試（planar_push / push_rl_env）
│   ├── viz/                      #   視覺化（pcd / push_demos）
│   └── migrate_outputs.sh        #   一次性：舊輸出 → _out/（dry-run 預設）
│
├── eval/                         # VLA Eval Harness（可安裝套件）
│   ├── vla_wrapper.py            #   VLAWrapper (ABC) / DummyVLAWrapper / OpenVLAWrapper
│   ├── obs_adapter.py            #   Isaac Lab scene state → VLA 輸入 dict（build_obs_dict）
│   └── eval_runner.py            #   EvalRunner：多環境 rollout + success latch
│
├── data/                         # 資料格式轉換
│   └── convert_to_lerobot.py     #   HDF5 → LeRobot v3.0（parquet + mp4）
│
├── experimental/                 # 非 MVP 關鍵路徑：進階/未驗證（scaffold）
│   ├── curobo_planner.py         #   BarrierMotionPlanner：cuRobo collision-aware 規劃接點
│   ├── run_barrier_curobo.py     #   hybrid「FSM + cuRobo」越障 rollout demo
│   └── barrier_curobo_integration.md  # 設計與分析（待裝 cuRobo 驗證）
│
└── _out/                         # ★所有 generated 產物統一根（.gitignore）
    ├── datasets/                 #   franka_<task>_demos/dataset.hdf5（raw）+ lerobot/（LeRobot v3.0）
    ├── eval/                     #   eval_*.json 評估結果
    ├── rl/                       #   rsl_rl 訓練 log + policy.pt / model_*.pt
    ├── act/                      #   ACT checkpoints
    ├── viz/                      #   demo gif
    └── debug/                    #   相機截圖 / 點雲
```
> 舊散落輸出（`datasets/` `results/` `logs/` `outputs/` `viz_demos/` `debug_images/`）整合進 `_out/`；
> 既有資料用 `bash tools/migrate_outputs.sh --run` 搬移（預設 dry-run 先預覽）。

> Goal 5 感測決策（D4）：**IMU 已移除**（固定基座下，hand 的線加速度/角速度可由 joint-state
> + FK 完全推得，屬冗餘）。保留的感測 = overhead RGB-D + wrist RGB + joint-state + gripper + 指尖 contact。

---

## 快速上手

### 前置需求

1. Isaac Lab（需先完成安裝，使用 `./isaaclab.sh`）。
2. **一次性：把本專案裝成 editable 套件**（這樣各 entrypoint 不需 `sys.path` hack 即可 `from envs...`）：

```bash
./isaaclab.sh -p -m pip install -e .
# 轉 LeRobot 的相依（通常在獨立 lerobot env）：./isaaclab.sh -p -m pip install -e ".[lerobot]"
# 點雲視覺化：./isaaclab.sh -p -m pip install -e ".[viz]"
```

### Step 1：收集示範

```bash
# 收集 50 個成功 demo（headless + 開相機）
./isaaclab.sh -p scripts/collect/demos.py --task pick_place --num_demos 50 --headless --enable_cameras

# 快速測試（只收 3 個）
./isaaclab.sh -p scripts/collect/demos.py --num_demos 3 --headless --enable_cameras
```

**輸出** → `_out/datasets/franka_pick_demos/dataset.hdf5`

| 資料欄位 | Shape |
|---------|-------|
| `actions` | `(T, 8)` arm(7) + gripper(1) |
| `obs/joint_pos` / `joint_vel` / `joint_torque` | `(T, 9)` |
| `obs/object_pos` | `(T, 3)` env-local frame |
| `obs/object_quat` | `(T, 4)` wxyz |
| `obs/rgb_overhead` / `rgb_wrist` | `(T, 224, 224, 3)` uint8 |
| `obs/depth_overhead` | `(T, 224, 224, 1)` float32 公尺 |
| `obs/contact_lfinger` / `contact_rfinger` | `(T, 3)` 淨接觸力 (N) |

### Step 2：轉換為 LeRobot v3.0 格式

```bash
python data/convert_to_lerobot.py \
    --input  _out/datasets/franka_pick_demos/dataset.hdf5 \
    --output _out/datasets/lerobot/franka_pick_place
# fps 預設讀 HDF5 的 fps attr（collect 寫入＝實際控制頻率 50）；
# 舊資料集無此 attr → fallback 30 並警告，請改用新版 collect 重收，或手動 --fps 50。

# 不編碼影片（更快，不需要 imageio）
python data/convert_to_lerobot.py \
    --input  _out/datasets/franka_pick_demos/dataset.hdf5 \
    --output _out/datasets/lerobot/franka_pick_place \
    --no_video
```

### Step 3：VLA Eval Harness

`eval/`（VLAWrapper / obs_adapter / EvalRunner）+ `scripts/eval/policy.py` 提供多環境
rollout 評估，結果輸出到 `_out/eval/eval_YYYY-MM-DD_HH-MM-SS.json`。

```bash
# Phase 1：用隨機 dummy policy 驗證 pipeline
./isaaclab.sh -p scripts/eval/policy.py --policy dummy --num_rollouts 20 --headless --enable_cameras

# Phase 2：評估 fine-tuned OpenVLA
./isaaclab.sh -p scripts/eval/policy.py --policy openvla \
    --model_path /path/to/finetuned-openvla --unnorm_key franka_pick \
    --num_rollouts 50 --num_envs 4 --headless --enable_cameras
```

### （選用）Push／Barrier 任務與 two-box 場景

`collect_demos.py` 以 `--task` 切換任務，三種 Franka 操作共用同一套收集迴圈與
HDF5 輸出（各自輸出到 `_out/datasets/franka_<task>_demos/`）：

```bash
# Goal 3：用 box1 把 box2 推向桌角，收集 push 示範
./isaaclab.sh -p scripts/collect/demos.py --task push --num_demos 50 --headless --enable_cameras

# Goal 4：把方塊抓起越過屏障放到另一側，收集 barrier 示範
./isaaclab.sh -p scripts/collect/demos.py --task barrier --num_demos 50 --headless --enable_cameras

# Goal 1/2：純場景 demo（桌上兩顆方塊，無手臂）
./isaaclab.sh -p scripts/viz/two_box_table.py
```

> **Barrier 越障原理**：屏障是 y=0 的一道靜態牆，高度 ≈ 1/3 手臂高（`BARRIER_HEIGHT`）。
> 越障靠的是把共用 `PickAndPlaceSm` 的 `lift_height` / `approach_height` 調高
> （見 `envs/tasks/barrier/collect_env.py` 常數），讓方塊在高處水平橫越屏障，之後才在另一側
> 垂直下降放置——不需另寫狀態機。屏障變高時，請一併調高這兩個高度以維持越障淨空。

### （選用）Experimental：cuRobo collision-aware 越障

`experimental/` 是**非 MVP 關鍵路徑**的進階探索（scaffold，需另裝 cuRobo 驗證）。
MVP 的 barrier 越障用上面「調高 lift_height」即可；cuRobo 路徑見 `experimental/barrier_curobo_integration.md`。

---

## State Machine 狀態說明

| State | 說明 |
|-------|------|
| `REST (0)` | 等待初始化（0.2s） |
| `APPROACH_ABOVE_OBJECT (1)` | 移至物件正上方 +0.1m |
| `APPROACH_OBJECT (2)` | 下降至物件位置 |
| `GRASP_OBJECT (3)` | 閉合夾爪（0.3s） |
| `LIFT_OBJECT (4)` | 抬起至 z=0.3m（越障時調高） |
| `MOVE_TO_PLACE (5)` | 移至放置目標正上方 |
| `PLACE (6)` | 下降至放置位置，開夾爪 |
| `LIFT_AFTER_PLACE (7)` | 垂直拉高（避免撞到方塊） |
| `RETREAT (8)` | 退回原點 (0.5, 0, 0.4) |
| `DONE (9)` | 保持位置，等待 env reset |

---

## 知識庫連結

- 實作細節（Obsidian）：`2_DevOps-Tools/Isaac-Sim/07-FrankaPickVLA/`
  （env-config / state-machine / demo-pipeline / lerobot-conversion / eval-harness / decision-log）
- 環境 config 繼承設計：`2_DevOps-Tools/Isaac-Sim/IsaacLab/`（env config 乾淨構築法）
- 專案框架與決策：`2_DevOps-Tools/Isaac-Sim/Project_Corvinus_Franka/`
