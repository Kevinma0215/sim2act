# ACT Push 失效分析（可復現實驗包）

> ACT 在 push 任務「**不推 box1、直接斜前奔 box2/桌角**」的根因分析。
> 每個推論都對應一份可復現的證據。對照組：同 pipeline 但成功的 barrier 任務。

## TL;DR 根因
push policy **學成幾乎只依賴「隨手移動的 wrist 第一人稱相機」、幾乎不用靜態 overhead**。
肇因是 **box1 init 隨機化只有 ±3cm（過窄）+ demo 短少**。
closed-loop 時 wrist 視角一偏離 demo 就 OOD → covariate shift 螺旋 → 退回「不靠視覺、奔桌角」的 prior。
barrier 因 DR 寬（±13/±7cm）、依賴穩健的 overhead，故同 pipeline 卻成功。

---

## 如何復現
```bash
conda activate lerobot           # 需 lerobot 0.5.2（與 eval 同 env）
bash experiments/act_push_failure/run_all.sh
```
產出在 `results/`：
- `push_replay.log` / `push_summary.json`
- `barrier_replay.log` / `barrier_summary.json`（對照組）
- `images/push_{wrist,overhead}_*.png`（訓練影像）

> 純資料集 + checkpoint，**不需啟動 Isaac Sim**，數分鐘可跑完。

---

## 實驗 ↔ 推論 ↔ 證據 對照表

| 實驗 | 做什麼 | 證據（push） | 排除/支持的結論 |
|------|--------|-------------|----------------|
| **E1 Teacher-forcing** | 逐幀餵 demo 真值 obs → 比 pred vs 記錄 action | EE xy L1 = **0.011 m**、整體 0.0087 | ✅ pipeline 正確、模型有學會 → 排除 **版本/normalizer 不一致、欠訓、mean-collapse** |
| **E2 逐相機 ablation** | 分別塗黑 overhead / wrist | 黑 wrist Δ=**0.197**；黑 overhead Δ=**0.038** | push **重度依賴 wrist**；排除 **causal confusion（忽略影像）**（反而過度依賴影像）|
| **E2 黑影像走向** | 看影像失效時 policy 往哪 | 黑 wrist → EE 停在 **[0.64, 0.25]**（越過 box2 奔桌角）| 完美**複製失敗症狀** → 證明「wrist 失效 ⇒ 觀察到的行為」 |
| **對照組 barrier** | 同腳本跑成功的 barrier | 黑 overhead Δ=**0.090**；黑 wrist Δ=**0.027** | barrier 依賴**穩健 overhead** → 解釋為何 barrier 成功、push 失敗 |
| **E3 dump 影像** | dump 訓練 wrist/overhead | wrist mean≈115（非黑）、為第一人稱視角 | 訓練影像正常；wrist 隨 EE 移動 → 視角脆弱 |

### 關鍵數字並排（push vs barrier）
| | 黑 overhead Δ | 黑 wrist Δ | 主要依賴 | eval 結果 |
|---|:---:|:---:|---|:---:|
| **push** | 0.038 | **0.197** | wrist（脆弱） | ❌ |
| **barrier** | **0.090** | 0.027 | overhead（穩健） | ✅ |

---

## 為什麼 push 押 wrist、barrier 押 overhead（相機 config 完全相同）
| 因素 | push | barrier |
|------|------|---------|
| box init DR | **±3cm**（`envs/tasks/push/rl/train_env.py::PushEventCfg.reset_box1`）| **±13/±7cm**（`envs/tasks/barrier/collect_env.py::BARRIER_INIT_POSE_RANGE`）|
| demo 長度 × 數量 | ~40 frame × 50 | ~287 frame |
| 任務性質 | 低高度接觸推桿（wrist 貼近物體、與動作高度相關）| pick-place（overhead 看全局）|

DR 太窄 → 靜態 overhead 視野在所有 demo 幾乎不變、無區辨力 → policy 改抓「會隨動作變化」的 wrist 當捷徑。

---

## 潛在解決方法（按 ROI）
1. **加大 push 收集 DR**：`PushEventCfg.reset_box1/reset_box2` 的 `pose_range` ±3cm → **±10~13cm**（對齊 barrier），用 RL expert 重收 demo（成本低）再重訓。
   → 已包成一鍵 pipeline：**`scripts/fix_push_widen_dr.sh`**（DR 由 `PUSH_BOX_DR` 環境變數控制；train/collect/eval 一致）。
   先 `SPEEDRUN=1` 驗整條通，再跑完整版。跑完用本資料夾的 `act_camera_ablation.py` 驗證相機依賴是否反轉。
2. **只留 overhead、拿掉 wrist** 重訓一版做快速驗證（若可跑 → 100% 坐實 wrist 依賴診斷）。
3. 收更多、更長 demo；wrist 影像增強（crop/color jitter）。
4. DAgger / 收集時加 action noise → 覆蓋偏離軌跡的 wrist 視角，直接對治 covariate shift。

## 檔案
- `act_camera_ablation.py` — 主診斷（E1 teacher-forcing + E2 逐相機 ablation），輸出 JSON。
- `dump_obs_images.py` — dump 訓練影像（E3）。
- `run_all.sh` — 一鍵復現 push + barrier + 影像。
- `results/` — 證據（log / json / png）。
