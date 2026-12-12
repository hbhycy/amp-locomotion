"""Open the trained F3 policy in the native MuJoCo viewer."""
from dataclasses import asdict
from paths import OUT, external
import sys
import json

sys.path.insert(0, str(external("AMP_UPSTREAM")))
from mjlab.viewer import NativeMujocoViewer  # noqa: E402
from training_check import (  # noqa: E402
    AmpOnPolicyRunner, ManagerBasedRlEnv, RslRlVecEnvWrapper, MOTION,
    environment, g1_amp_ppo_runner_cfg,
)

CHECKPOINT = external("AMP_RUN") / "pilot-final.pt"


def main():
    import os
    if os.environ.get("AMP_TRUST_LOCAL_RUN") != "1":
        raise SystemExit("Only enable AMP_TRUST_LOCAL_RUN=1 for your own trusted checkpoint")
    OUT.mkdir(exist_ok=True)
    agent = g1_amp_ppo_runner_cfg()
    agent.amp_motion_files = str(MOTION)
    agent.min_normalized_std = [0.05] * 28
    report = json.loads((CHECKPOINT.parent / "result.json").read_text())
    agent.num_steps_per_env = report["steps_per_env"]
    agent.actor.hidden_dims = tuple(report["actor_hidden"])
    agent.critic.hidden_dims = tuple(report["critic_hidden"])
    agent.amp_discr_hidden_dims = report["discr_hidden"]
    agent.algorithm.num_mini_batches = report["mini_batches"]
    cfg = environment(play=True)
    cfg.scene.num_envs, cfg.seed = 1, 42
    raw = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
    runner = AmpOnPolicyRunner(env, asdict(agent), str(OUT / "play"), device="cuda:0")
    runner.load(str(CHECKPOINT), load_optimizer=False)
    policy = runner.get_inference_policy(device="cuda:0")
    print(f"Loaded: {CHECKPOINT}")
    print("Close the viewer window to stop playback.")
    try:
        NativeMujocoViewer(env, policy).run()
    finally:
        raw.close()


if __name__ == "__main__":
    main()
