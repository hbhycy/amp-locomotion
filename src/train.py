"""Benchmark a short F3 AMP run before choosing the cloud training scale."""
import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp

from paths import OUT
from training_check import (
    AmpOnPolicyRunner, ManagerBasedRlEnv, MOTION, RslRlVecEnvWrapper,
    TASK, environment, g1_amp_ppo_runner_cfg, np, torch,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument("--updates", type=int, default=5)
    parser.add_argument("--steps-per-env", type=int, default=None)
    parser.add_argument("--actor-hidden", type=int, nargs="+", default=None)
    parser.add_argument("--critic-hidden", type=int, nargs="+", default=None)
    parser.add_argument("--amp-discr-hidden", type=int, nargs="+", default=None)
    parser.add_argument("--mini-batches", type=int, default=None)
    args = parser.parse_args()
    if args.envs < 2 or args.updates < 1:
        parser.error("Use at least two environments and one update")
    torch.manual_seed(42)
    agent = g1_amp_ppo_runner_cfg()
    if args.steps_per_env is not None:
        agent.num_steps_per_env = args.steps_per_env
    if args.actor_hidden is not None:
        agent.actor.hidden_dims = tuple(args.actor_hidden)
    if args.critic_hidden is not None:
        agent.critic.hidden_dims = tuple(args.critic_hidden)
    if args.amp_discr_hidden is not None:
        agent.amp_discr_hidden_dims = list(args.amp_discr_hidden)
    if args.mini_batches is not None:
        agent.algorithm.num_mini_batches = args.mini_batches
    batch = args.envs * agent.num_steps_per_env
    if agent.num_steps_per_env < 1 or not 1 <= agent.algorithm.num_mini_batches <= batch:
        parser.error("Invalid rollout length or mini-batch count")
    if min(*agent.actor.hidden_dims, *agent.critic.hidden_dims, *agent.amp_discr_hidden_dims) < 1:
        parser.error("Network widths must be positive")
    settings = dict(steps_per_env=agent.num_steps_per_env, actor_hidden=agent.actor.hidden_dims,
                    critic_hidden=agent.critic.hidden_dims, discr_hidden=agent.amp_discr_hidden_dims,
                    mini_batches=agent.algorithm.num_mini_batches)
    agent.amp_motion_files = str(MOTION)
    agent.min_normalized_std = [0.05] * 28
    cfg = environment()
    cfg.scene.num_envs, cfg.seed = args.envs, 42
    OUT.mkdir(exist_ok=True)
    run = Path(mkdtemp(prefix="pilot-", dir=OUT))
    raw = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
        with np.load(next(MOTION.glob("*.npz"))) as clip:
            for names in ("joint_names", "body_names"):
                if list(getattr(raw.scene["robot"], names)) != clip[names].tolist():
                    raise ValueError(f"F3 {names} order mismatch")
        runner = AmpOnPolicyRunner(env, asdict(agent), str(run), device="cuda:0")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.monotonic()
        runner.learn(args.updates)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        steps = args.envs * agent.num_steps_per_env * args.updates
        checkpoint = run / "pilot-final.pt"
        runner.save(str(checkpoint))
        result = dict(task=TASK, gpu=torch.cuda.get_device_name(), envs=args.envs,
                      updates=args.updates, samples=steps, seconds=elapsed,
                      samples_per_second=steps / elapsed,
                      torch_peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
                      checkpoint=checkpoint.name, **settings)
        (run / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(run, result)
    finally:
        raw.close()


if __name__ == "__main__":
    main()
