"""Register the F3 flat AMP task and check upstream PPO training and checkpoint resume."""
import json
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp

from paths import OUT, external, expert_file

sys.path.insert(0, str(external("AMP_UPSTREAM")))

import mujoco
import numpy as np
import torch
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityCfg, EntityArticulationInfoCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import register_mjlab_task, load_env_cfg
from rsl_rl.runners.amp_on_policy_runner import AmpOnPolicyRunner
from src.tasks.amp_loco.config.g1.env_cfgs import g1_amp_flat_env_cfg
from src.tasks.amp_loco.config.g1.rl_cfg import g1_amp_ppo_runner_cfg

TASK = "Humanoid-AMP-Flat"
MOTION = expert_file().parent


def robot_spec():
    return mujoco.MjSpec.from_file(str(external("AMP_ROBOT")))


def environment(play=False):
    cfg = g1_amp_flat_env_cfg(play=play)
    scene = mujoco.MjModel.from_xml_path(str(external("AMP_SCENE")))
    actuators = []
    for i, j in enumerate(scene.actuator_trnid[:, 0]):
        name = scene.joint(j).name
        leg = "hip" in name or "knee" in name or "waist" in name
        actuators.append(BuiltinPositionActuatorCfg(target_names_expr=(name,),
            stiffness=150 if leg else 30, damping=2, effort_limit=float(scene.actuator_ctrlrange[i, 1])))
    cfg.scene.entities = {"robot": EntityCfg(spec_fn=robot_spec,
        articulation=EntityArticulationInfoCfg(actuators=tuple(actuators)),
        init_state=EntityCfg.InitialStateCfg(pos=tuple(scene.qpos0[:3]), joint_pos={".*": 0.0}))}
    cfg.actions["joint_pos"].scale = 0.15
    cfg.events["init_motion_loader"].params.update(motion_dir=str(MOTION), recovery_dir=None, delay_reset_env_ratio=0.)
    cfg.events["reset_from_motion"].params["motion_dir"] = str(MOTION)
    for group in ("amp", "critic"):
        for term in cfg.observations[group].terms.values():
            if "body_cfg" in term.params:
                term.params["body_cfg"].preserve_order = True
    return cfg


def check_observation_alignment(raw, loader):
    """Replay two reference frames, comparing FK and finite-difference velocities."""
    robot = raw.scene["robot"]
    frames = [50, 210]
    with np.load(expert_file()) as clip:
        def values(key):
            return torch.as_tensor(clip[key][frames], device=raw.device)
        root_pose = torch.cat((values("body_pos_w")[:, 0] + raw.scene.env_origins,
                               values("body_quat_w")[:, 0]), dim=1)
        robot.write_root_link_pose_to_sim(root_pose)
        robot.write_root_link_velocity_to_sim(torch.cat((values("body_lin_vel_w")[:, 0],
                                                         values("body_ang_vel_w")[:, 0]), dim=1))
        robot.write_joint_state_to_sim(values("joint_pos"), values("joint_vel"))
    raw.sim.forward()
    live = raw.observation_manager.compute_group("amp", update_history=True)
    expected = torch.cat([block[frames].flatten(1) for block in (
        loader._body_pos_b, loader._body_ori_b, loader._body_lin_vel_b, loader._body_ang_vel_b)], dim=1)
    diff = (expected - live).abs()
    assert diff.shape == (2, 195) and torch.isfinite(diff).all()
    pose_error = diff[:, :117].max().item()
    lin_error = diff[:, 117:156].max().item()
    ang_error = diff[:, 156:].max().item()
    assert pose_error < 1e-4 and lin_error < 0.1 and ang_error < 0.2, (pose_error, lin_error, ang_error)
    raw.reset(seed=42)
    return [pose_error, lin_error, ang_error]


def main():
    torch.manual_seed(42)
    agent = g1_amp_ppo_runner_cfg()
    agent.amp_motion_files = str(MOTION)
    agent.min_normalized_std = [0.05] * 28
    agent.amp_discr_hidden_dims = [64, 32]
    agent.actor.hidden_dims = agent.critic.hidden_dims = (64, 32)
    agent.algorithm.num_learning_epochs = 1
    agent.algorithm.num_mini_batches = 2
    agent.num_steps_per_env = 16
    register_mjlab_task(TASK, environment(), environment(play=True), agent, runner_cls=AmpOnPolicyRunner)
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs, cfg.seed = 2, 42
    output = OUT
    output.mkdir(exist_ok=True)
    run = Path(mkdtemp(prefix="mjlab-smoke-", dir=output))
    raw = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
        robot = raw.scene["robot"]
        with np.load(expert_file()) as expert:
            assert list(robot.joint_names) == expert["joint_names"].tolist()
            assert list(robot.body_names) == expert["body_names"].tolist()
        assert abs(raw.step_dt - 0.02) < 1e-6
        def runner(folder):
            return AmpOnPolicyRunner(env, asdict(agent), str(run / folder), device="cuda:0")
        first = runner("initial")
        alignment = check_observation_alignment(raw, first.alg.amp_data)
        first.learn(1)
        checkpoint = run / "first.pt"
        first.save(str(checkpoint))
        resumed = runner("resumed")
        resumed.load(str(checkpoint))
        nets = lambda r: (r.alg.policy.actor, r.alg.discriminator)
        for old, new in zip(nets(first), nets(resumed)):
            for a, b in zip(old.parameters(), new.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        resumed.learn(1)
        changes = [sum((a-b).detach().square().sum().item() for a,b in zip(x.parameters(),y.parameters()))**0.5
                   for x,y in zip(nets(first),nets(resumed))]
        assert all(np.isfinite(changes)) and min(changes) > 0
        report = dict(task=TASK, num_envs=2, steps_per_env=16, control_dt=raw.step_dt,
                      alignment_max_errors=alignment, actor_resume_delta=changes[0], discriminator_resume_delta=changes[1])
        (run / "result.json").write_text(json.dumps(report, indent=2))
        print(run, report)
    finally:
        raw.close()


if __name__ == "__main__":
    main()
