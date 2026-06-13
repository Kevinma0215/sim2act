# Barrier × cuRobo 整合 — 設計與分析

> 狀態：**scaffold（接點已搭好，待在裝有 cuRobo 的機器上驗證）**
> 對應 Goal 4（越障 pick-and-place）的 collision-aware 路徑規劃。

---

## 1. 我在做什麼、為什麼

`FrankaBarrierEnvCfg`（Goal 4）目前用 scripted FSM + diff-IK 越障，靠「把抬升/接近
高度調高、在高處水平橫越」來避開屏障。這對 **EE（末端）路徑** 有效，但有兩個本質限制：

1. **diff-IK 不管障礙物** —— 它只追末端位姿，**手臂本體（前臂/手肘）** 是否擦到牆無法保證。
2. **方塊太靠牆時** 垂直抓取的手會擦到牆，純調高度救不了。

因此引入 **cuRobo**（NVIDIA GPU motion planner）做 **collision-aware 規劃**：把屏障與桌面
註冊成 collision world，規劃一段**整條手臂都無碰撞**的關節軌跡，取代 FSM 中風險最高的
「move（橫越）」階段。

設計目標：**最小侵入、依賴乾淨、不破壞既有可運作的資料管線。**

---

## 2. 架構：planning 接在哪裡（hybrid）

不是用 planner 取代整個 FSM，而是 **只換掉碰撞風險最高的 transfer 段**。pick / place
的細部動作是「垂直、遠離牆」的，本來就安全，留給 FSM；橫越屏障交給 planner。

```
   ┌──────────────────────────────────────────────────────────────┐
   │  PHASE 1  FSM_PICK     PickAndPlaceSm: approach→grasp→lift     │  垂直、-y 側、安全
   │              │  (sm_state 進入 MOVE_TO_PLACE 時交棒)           │
   │              ▼                                                  │
   │  PHASE 2  PLAN         cuRobo: 目前關節姿態 ──▶ 放置點上方       │  ← 無碰撞規劃
   │              │         (barrier + 桌面為 collision world)       │     越牆高度由 planner 決定
   │              ▼                                                  │
   │  PHASE 3  TRANSFER     逐點追蹤規劃軌跡（夾爪閉合維持抓取）      │  ← 取代 FSM 的 move
   │              │  (跑完把 sm_state 設回 PLACE 交回 FSM)           │
   │              ▼                                                  │
   │  PHASE 4  FSM_PLACE    PickAndPlaceSm: place→lift→retreat      │  垂直、+y 側、安全
   └──────────────────────────────────────────────────────────────┘
```

交棒點（seam）：
- **進入 PLAN**：FSM 的 `sm_state` 一進到 `MOVE_TO_PLACE(5)`，代表「已抓取並抬離桌面」。
- **交回 FSM**：transfer 走完後，把 `sm.sm_state` 直接設成 `PLACE(6)`、`sm_wait_time=0`，
  FSM 從垂直下放繼續。

---

## 3. 我建立/修改了哪些檔案（三個整合接點）

| 檔案 | 角色 | 重點 |
|------|------|------|
| `envs/franka_barrier_env.py` | **障礙物單一事實來源** | 新增 `barrier_collision_cuboids()`，回傳 **與 planner 無關** 的通用 cuboid 規格（barrier + 桌面）。**刻意不 import cuRobo**，避免 env 反向依賴規劃器。 |
| `experimental/curobo_planner.py` | **規劃器薄包裝** | `BarrierMotionPlanner`：用通用 cuboid 建 `WorldConfig` → 載入 Franka `MotionGen` → `plan()` 回傳關節軌跡 **與** FK 換算的 EE pose。**受保護 import**：未裝 cuRobo 時給安裝指引而非崩潰。 |
| `experimental/run_barrier_curobo.py` | **hybrid rollout demo** | 把上面四個 PHASE 串起來的單環境示範，清楚標出交棒點。未動 `collect_demos.py`（保持資料管線乾淨）。 |

依賴方向（無循環）：

```
run_barrier_curobo.py ──▶ franka_barrier_env.barrier_collision_cuboids()  (通用規格)
                      └─▶ curobo_planner.BarrierMotionPlanner ──▶ cuRobo
                      └─▶ pick_place_cube_sm.PickAndPlaceSm
```

---

## 4. 關鍵設計決策與理由

1. **沿用既有 FSM，不另寫狀態機。**
   pick/place 的垂直動作可行且安全，重寫只會製造冗餘。planner 只補 FSM 最弱的一段。

2. **障礙物幾何放在 env，單一事實來源。**
   牆的尺寸/位置只有 `BARRIER_SIZE`/`BARRIER_POS` 一處定義；planner 透過通用 dict 取用，
   env 完全不認識 cuRobo。改牆只改一個地方，模擬與規劃自動同步。

3. **planner 同時輸出「關節軌跡」與「EE pose」。**
   - 現有 env 是 **IK-Abs（動作=EE 位姿）** → demo 走 **EE pose** 路線（FK 換算後逐點餵入），
     不必改 env。
   - 更嚴謹的做法是改用 **joint-position action** 直接執行關節軌跡（碰撞保證最強）；
     兩個輸出都備好，之後要升級不用改 planner。

4. **受保護 import + scaffold 標註。**
   cuRobo 不一定裝、且 API 隨版本變動。未裝時給明確指引；版本敏感處用 `[VERIFY]` 標出。

---

## 5. 必須在實機驗證的點（`[VERIFY]`）

| 項目 | 風險 | 怎麼確認 |
|------|------|----------|
| **座標框架** | cuRobo 在「機械臂 base frame」規劃；本專案座標是 env-local（world − env_origins）。 | 量 `robot.data.root_pos_w − env_origins`；若非 (0,0,0)，填入 planner 的 `base_frame_offset`。 |
| **關節順序** | IsaacLab `joint_pos`(9, 含夾爪) 與 cuRobo 規劃關節順序(7) **不保證一致**。 | 已用 **名稱對應**（`_reorder_to_planner`）；確認 `motion_gen.kinematics.joint_names` 屬性名在你的版本正確。 |
| **EE link 一致** | IK-Abs action 控制的 EE body 必須等於 cuRobo `franka.yml` 的 EE link（多為 `panda_hand`）。 | 對照 env 的 IK action 設定與 franka.yml；不一致則覆寫 ee_link。 |
| **cuRobo API 簽名** | `plan_single` / `get_interpolated_plan` / `kinematics.get_state` 細節隨版本變。 | 對照安裝版本的 example 收尾。 |
| **quaternion 慣例** | 全程用 **wxyz**（IsaacLab 與 cuRobo Pose 一致）。 | 確認沒有 xyzw 混用。 |

---

## 6. 已知限制 / 尚未驗證

- **本機無 GPU / Isaac app**，cuRobo 也未安裝 → 我只做到 **結構正確 + 語法層級**，
  **未做執行驗證**。
- transfer 與 FSM 的交棒是手動設 `sm_state`，屬於 demo 取巧；正式整合（例如併進
  `collect_demos.py` 做批量收集）需要把這段封裝得更穩。
- 規劃是 **單次（plan-once）**：抓取後規劃一條 transfer。若要動態重規劃（障礙會動），
  需改用 cuRobo 的 reactive/MPC 介面。

---

## 7. 實機驗證步驟（建議順序）

1. 裝 cuRobo（Isaac python）：`./isaaclab.sh -p -m pip install <curobo>`。
2. 語法/import：`./isaaclab.sh -p -c "import controllers.curobo_planner as m; print(m.CUROBO_AVAILABLE)"`。
3. 開窗跑 demo：`./isaaclab.sh -p scripts/run_barrier_curobo.py`，肉眼確認手臂與屏障無碰撞。
4. 對照 `[VERIFY]` 表逐項檢查（先確認 base frame 與關節順序）。
5. 穩定後再決定是否升級成 joint-action 執行、或併進 `collect_demos.py --planner curobo`。

---

## 8. 後續可做

- 把 hybrid 流程封裝成可選 `--planner curobo`，併回 `collect_demos.py` 做批量無碰撞收集。
- 換成 joint-position action env，直接執行 cuRobo 關節軌跡（最強碰撞保證）。
- 把方塊 spawn 範圍放寬到「貼牆」，驗證 planner 在更難場景的成功率（並處理抓取本身的幾何可行性）。
