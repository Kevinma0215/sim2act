# 報告段落草稿：ACT Push 失效分析

> 可直接貼進報告。建議放在 Results/Challenges 章節。引用的數字皆出自
> `experiments/act_push_failure/results/`，可復現。

---

## Challenge: Camera-Reliance Shortcut in ACT Push Policy

### Problem（問題）
以 RL expert 蒐集的 demo 訓練 ACT 執行 push 任務（將 box1 推向 box2、再把 box2 推到桌角）時，
學成的 policy **完全無法執行**：機械臂不去接觸 box1，而是從第一步就直接朝斜前方的 box2／桌角移動。
相同的感知與訓練 pipeline 在 barrier（越障 pick-and-place）任務上卻能正常運作。

### Root Cause（根因）
push policy **學成幾乎只依賴隨末端執行器移動的 wrist（第一人稱）相機，而幾乎不使用靜態的 overhead 相機**。
wrist 視角與動作高度耦合，在訓練分佈內極易擬合（low loss），但在 closed-loop 推論時，
末端軌跡一旦稍微偏離 demo，wrist 看到的就是訓練中未見過的視角（out-of-distribution），
導致動作誤差被放大、形成 covariate-shift 螺旋，最終退化成「不依賴視覺、直奔桌角」的先驗行為。

此相機依賴偏差源於資料分佈：push 的 box 初始隨機化僅 **±3 cm**，使靜態 overhead 相機的畫面
在所有 demo 中幾乎不變、對「往哪推」缺乏區辨力，policy 因而轉向「會隨動作變化」的 wrist 相機作為捷徑。
相對地，barrier 的初始隨機化達 **±13 / ±7 cm**，迫使 policy 使用視角穩健的 overhead 相機，故得以泛化成功。

### Analysis & Evidence（分析與證據）
分析以兩個純資料集實驗完成（不需模擬器），並以成功的 barrier 任務作為對照：

1. **Teacher-forcing replay**：逐幀餵入 demo 的真值觀測，模型重現記錄動作的末端位置誤差僅
   **0.011 m**（整體 L1 0.0087）。證明推論 pipeline 正確、模型確實學會了動作，
   排除了版本／正規化不一致、欠訓、mean-collapse 等假設。
2. **逐相機影像 ablation**：對同一幀分別將相機影像塗黑，量測預測位移——

   | 任務 | 塗黑 overhead | 塗黑 wrist | 主要依賴 | eval 結果 |
   |------|:---:|:---:|---|:---:|
   | push | 0.038 | **0.197** | wrist（脆弱） | 失敗 |
   | barrier | **0.090** | 0.027 | overhead（穩健） | 成功 |

   塗黑 wrist 時，push policy 的末端目標退化到 **[0.64, 0.25]**（越過 box2 奔向桌角），
   與實際失效行為完全一致，直接證明「wrist 失效 ⇒ 觀察到的症狀」。

綜合：失效並非來自模型容量、資料品質或推論實作，而是 **policy 對脆弱的 egocentric 相機形成依賴捷徑**，
其上游成因為**過窄的初始狀態隨機化**。

### Potential Solutions（潛在解決方法）
1. **加大初始隨機化**：將 push 的 box 初始 DR 由 ±3 cm 提高至 ±10–13 cm（對齊 barrier），
   使 overhead 相機重獲區辨力、並擴大 wrist 視角覆蓋；由於 demo 由 RL expert 自動產生，重蒐集成本極低。
2. **強制使用穩健視角**：移除 wrist、僅保留 overhead 重訓作為快速驗證；或對 wrist 影像做資料增強。
3. **覆蓋離分佈狀態**：以 DAgger 或在蒐集時注入動作雜訊，讓 demo 涵蓋偏離軌跡的視角，直接緩解 covariate shift。

> 復現：`bash experiments/act_push_failure/run_all.sh`（詳見該資料夾 README）。
