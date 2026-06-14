# envs/tasks/push/__init__.py
#
# push 任務的共用常數。
# PUSH_CORNER = 推擠目標桌角（env-local frame）。push 走 RL oracle（見 rl/），此常數被
# RL reward(rl/mdp)、RL train env、push ACT eval env、eval_policy 共用——單一事實來源。
# （SM push 路線已移除：原 collect_env.py 的 FrankaPushEnvCfg 與 controllers/push_cube_sm.py 一併刪除。）

PUSH_CORNER = (0.65, 0.30, 0.02)
