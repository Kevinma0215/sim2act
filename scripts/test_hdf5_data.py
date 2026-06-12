import h5py
import numpy as np

PATH = "datasets/franka_pick_demos/dataset.hdf5"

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
        else:
            print(f"    obs: ❌ 缺少")

        # ── states ────────────────────────────────────────────────────
        if "states" in demo:
            jp = demo["states/articulation/robot/joint_position"]
            op = demo["states/rigid_object/object/root_pose"]
            print(f"    states/robot/joint_position : {jp.shape}")
            print(f"    states/object/root_pose     : {op.shape}")
