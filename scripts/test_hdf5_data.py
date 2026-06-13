import sys
import h5py
import numpy as np

# 可由命令列指定 HDF5 路徑：python scripts/test_hdf5_data.py <path>
PATH = sys.argv[1] if len(sys.argv) > 1 else "datasets/franka_pick_demos/dataset.hdf5"
print(f"[test_hdf5_data] 檢查：{PATH}")

with h5py.File(PATH, "r") as f:
    n_demos = len(f["data"])
    print(f"Total demos: {n_demos}")

    for i in range(n_demos):
        key = f"data/demo_{i}"
        demo = f[key]
        print(f"\n  demo_{i}:")
        print(f"    num_samples       : {demo.attrs.get('num_samples', 'N/A')}")
        print(f"    success           : {demo.attrs.get('success', 'N/A')}")
        print(f"    actions           : {demo['actions'].shape}")
        print(f"    processed_actions : {demo['processed_actions'].shape}")
        print(f"    has initial_state : {'initial_state' in demo}")

        # ── structured obs ────────────────────────────────────────────
        if "obs" in demo:
            obs = demo["obs"]
            print(f"    obs/")
            for obs_key in sorted(obs.keys()):
                item = obs[obs_key]
                print(f"      {obs_key:<16}: {item.shape}  {item.dtype}")

            # 相機品質檢查
            if "rgb_overhead" in obs:
                mean_val = obs["rgb_overhead"][0].mean()
                status = "✅" if mean_val > 10 else "❌ 可能全黑"
                print(f"    rgb_overhead mean : {mean_val:.1f}  {status}")
            if "rgb_wrist" in obs:
                mean_val = obs["rgb_wrist"][0].mean()
                status = "✅" if mean_val > 10 else "❌ 可能全黑"
                print(f"    rgb_wrist mean    : {mean_val:.1f}  {status}")

            # ── Goal 5 多模態感測品質檢查 ──────────────────────────────
            if "depth_overhead" in obs:
                d = np.asarray(obs["depth_overhead"][:])
                finite = np.isfinite(d)
                med = float(np.median(d[finite])) if finite.any() else float("nan")
                status = "✅" if 0.3 < med < 2.0 else "⚠️ 深度範圍異常"
                print(f"    depth_overhead    : median={med:.3f}m finite={finite.mean()*100:.0f}%  {status}")
            for ck in ("contact_lfinger", "contact_rfinger"):
                if ck in obs:
                    f_norm = np.linalg.norm(np.asarray(obs[ck][:]), axis=-1)  # (T,)
                    peak = float(f_norm.max())
                    status = "✅ 有接觸尖峰" if peak > 1e-3 else "⚠️ 全程無接觸力"
                    print(f"    {ck:<16}: peak={peak:.3f}N  {status}")
            if "imu_lin_acc" in obs:
                a = np.asarray(obs["imu_lin_acc"][:])
                print(f"    imu_lin_acc       : |a| mean={np.linalg.norm(a,axis=-1).mean():.2f} m/s² (含重力偏置)")
            if "joint_torque" in obs:
                tq = np.asarray(obs["joint_torque"][:])
                status = "✅" if np.abs(tq).max() > 1e-3 else "⚠️ 全零"
                print(f"    joint_torque      : |τ|max={np.abs(tq).max():.3f}  {status}")
        else:
            print(f"    obs: ❌ 缺少")

        # ── states ────────────────────────────────────────────────────
        if "states" in demo:
            jp = demo["states/articulation/robot/joint_position"]
            op = demo["states/rigid_object/object/root_pose"]
            print(f"    states/robot/joint_position : {jp.shape}")
            print(f"    states/object/root_pose     : {op.shape}")
