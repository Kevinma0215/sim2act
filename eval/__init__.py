"""
eval/ — VLA Policy Evaluation Harness for IsaacLab Franka Pick-and-Place.

Modules:
    vla_wrapper  : VLAWrapper ABC + DummyVLAWrapper (random baseline)
    obs_adapter  : Isaac Lab scene state → VLA input dict
    eval_runner  : Multi-env rollout loop + success tracking
"""
from eval.vla_wrapper import VLAWrapper, DummyVLAWrapper
from eval.obs_adapter import build_obs_dict
from eval.eval_runner import EvalRunner

__all__ = ["VLAWrapper", "DummyVLAWrapper", "build_obs_dict", "EvalRunner"]
