"""Evaluate the trained AMP actor with the native MuJoCo torque scene."""
import argparse
import json
import sys
from collections import deque
from pathlib import Path

import mujoco
import numpy as np
import torch

from paths import OUT, external, expert_file
from speed import SpeedCommand

sys.path.insert(0, str(external("AMP_UPSTREAM")))
from rsl_rl.modules.normalizer import EmpiricalNormalization

RUN = external("AMP_RUN")


def load_policy():
    report = json.loads((RUN / "result.json").read_text())
    # Original runner checkpoints include serialized Python objects.
    import os
    if os.environ.get("AMP_TRUST_LOCAL_RUN") != "1":
        raise SystemExit("Only enable AMP_TRUST_LOCAL_RUN=1 for your own trusted checkpoint")
    checkpoint = (RUN / report["checkpoint"]).resolve(strict=True)
    if not checkpoint.is_relative_to(RUN):
        raise ValueError("Checkpoint outside the selected run")
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    layers = []
    width = 372
    for size in report["actor_hidden"]:
        layers.extend([torch.nn.Linear(width, size), torch.nn.ELU()])
        width = size
    layers.append(torch.nn.Linear(width, 28))
    actor = torch.nn.Sequential(*layers)
    actor.load_state_dict({k[6:]: v for k, v in ckpt["model_state_dict"].items() if k.startswith("actor.")})
    norm = EmpiricalNormalization([372])
    norm.load_state_dict(ckpt["obs_norm_state_dict"])
    return torch.nn.Sequential(norm, actor).eval()


def rollout(model, policy, names, speed, initial, gain, poses=None, stop_test=False, feedback=False, release=None,
            integral_gain=1.0, imu_trace=None, force_trace=None, approach_trace=None, slow_target=0.3,
            fast_target=0.6):
    if not np.isclose(model.opt.timestep, 0.005):
        raise ValueError("This evaluation requires a 200 Hz physics scene")
    data = mujoco.MjData(model)
    joint = [model.joint(name).id for name in names]
    q, v = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
    motor = [list(model.actuator_trnid[:, 0]).index(j) for j in joint]
    kp = np.array([150 if any(s in name for s in ("hip", "knee", "waist")) else 30 for name in names])
    if initial is not None:
        data.qpos[:7], data.qpos[q], data.qvel[:6], data.qvel[v] = initial
    mujoco.mj_forward(model, data)
    if poses is not None:
        poses.append(np.r_[data.qpos[:7], data.qpos[q]])
    pelvis = model.body("pelvis").id
    feet = {model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")}
    foot_index = {model.body(f"{side}_ankle_roll_link").id: i for i, side in enumerate(("left", "right"))}
    floor = model.geom("floor").id
    history = deque(maxlen=4)
    action = np.zeros(28)
    velocities, slips, tilt_rates = [], [], []
    minimum_z = data.qpos[2]
    targets, positions, planar = [], [data.qpos[:2].copy()], []
    command = SpeedCommand(gain, feedback, release, integral_gain)
    for step in range(1000):
        target = (fast_target if step < 300 else slow_target if step < 600 else 0.) if stop_test else speed
        vx_input = command.apply(target)
        targets.append(target)
        rot = data.xmat[pelvis].reshape(3, 3)
        frame = np.r_[data.sensor("imu_ang_vel").data, -rot[2], vx_input, 0, 0,
                      data.qpos[q], data.qvel[v], action].astype("float32")
        history.append(frame)
        while len(history) < 4:
            history.append(frame)
        action = policy(torch.from_numpy(np.concatenate(history))[None])[0].numpy()
        for _ in range(4):
            torque = kp * (0.15 * action - data.qpos[q]) - 2 * data.qvel[v]
            data.ctrl[motor] = np.clip(torque, *model.actuator_ctrlrange[motor].T)
            mujoco.mj_step(model, data)
            if imu_trace is not None:
                imu_trace.append(data.sensor("imu_ang_vel").data[:2].copy())
            if force_trace is not None:
                forces = np.zeros(2)
                wrench = np.empty(6)
                for idx, contact in enumerate(data.contact):
                    if floor not in contact.geom:
                        continue
                    other = contact.geom[1] if contact.geom[0] == floor else contact.geom[0]
                    side = foot_index.get(model.geom_bodyid[other])
                    if side is not None:
                        mujoco.mj_contactForce(model, data, idx, wrench)
                        forces[side] += max(0., wrench[0])
                force_trace.append(forces)
                if approach_trace is not None:
                    approach_trace.append([data.xpos[b, 2] for b in foot_index] +
                                          [data.xpos[pelvis, 0], data.xpos[pelvis, 1],
                                           np.arctan2(data.xmat[pelvis, 3], data.xmat[pelvis, 0])])
            if poses is not None:
                poses.append(np.r_[data.qpos[:7], data.qpos[q]])
        mujoco.mj_forward(model, data)
        rot = data.xmat[pelvis].reshape(3, 3)
        velocities.append(float((rot.T @ data.qvel[:3])[0]))
        command.observe(velocities[-1])
        positions.append(data.qpos[:2].copy())
        planar.append(np.linalg.norm(data.qvel[:2]))
        tilt_rates.append(np.linalg.norm(data.sensor("imu_ang_vel").data[:2]))
        minimum_z = min(minimum_z, data.qpos[2])
        for c in data.contact:
            if floor not in c.geom:
                continue
            body = model.geom_bodyid[c.geom[1] if c.geom[0] == floor else c.geom[0]]
            if body in feet:
                jac = np.empty((3, model.nv))
                mujoco.mj_jac(model, data, jac, None, c.pos, body)
                slips.append(np.linalg.norm(jac[:2] @ data.qvel))
        fallen = data.qpos[2] < 0.55 or rot[2, 2] < np.cos(np.pi / 4)
        if fallen:
            break
    result = dict(command=speed, duration=round(data.time, 2), fell=bool(fallen),
                min_height=minimum_z, mean_vx=np.mean(velocities),
                vx_rmse=np.sqrt(np.mean((np.array(velocities)-targets)**2)),
                tilt_rate_rms=np.sqrt(np.mean(np.square(tilt_rates))),
                mean_contact_slip=np.mean(slips) if slips else None)

    if stop_test:
        result.pop("command")
        result["phase_mean_vx"] = [float(np.mean(velocities[a:b])) if len(velocities)>a else None
                                   for a,b in [(0,300),(300,600),(600,1000)]]
        if len(positions) > 601:
            distance = np.linalg.norm(np.asarray(positions[600:]) - positions[600], axis=1)
            result["max_excursion_after_stop_m"] = float(distance.max())
            result["final_offset_after_stop_m"] = float(distance[-1])
            result["late_stop_planar_rms_mps"] = float(np.sqrt(np.mean(np.square(planar[-100:]))))
            result["backward_travel_m"] = float(np.maximum(-np.asarray(velocities[600:]), 0).sum() * 0.02)
            # First full second continuously under the horizontal speed threshold.
            slow = np.asarray(planar[600:]) < 0.1
            result["settle_1s_below_0p1_s"] = next(
                (i * 0.02 for i in range(len(slow)-49) if slow[i:i+50].all()), None)
    return result


def phase_spectrum(trace, rate):
    """Hann periodograms of steady 4-second windows, summed over gyro x/y."""
    from scipy.signal import periodogram
    phases = {}
    for phase, end in (("walk", 6), ("slow", 12), ("stop", 20)):
        if len(trace) < round(end * rate):
            continue
        window = np.asarray(trace[round((end - 4) * rate):round(end * rate)])
        freq, density = periodogram(window, fs=rate, window="hann", axis=0)
        power = density.sum(axis=1) * (freq[1] - freq[0])
        high = freq >= 8
        phases[phase] = dict(
            peak_hz=float(freq[1 + np.argmax(power[1:])]),
            high_rms_rad_s=float(np.sqrt(power[high].sum())),
            high_power_pct=float(100 * power[high].sum() / max(power.sum(), 1e-30)),
            high_peak_hz=float(freq[high][np.argmax(power[high])]))
    return phases


def touchdown_analysis(gyro, forces, rate):
    from scipy.signal import butter, sosfiltfilt
    high = sosfiltfilt(butter(4, 8, fs=rate, btype="highpass", output="sos"),
                       np.asarray(gyro), axis=0)
    power = np.sum(high**2, axis=1)
    stance = np.asarray(forces) >= 10
    time = np.arange(len(power)) / rate
    window = (time >= 8) & (time < 12)
    near = np.zeros_like(window)
    events = []
    for side in (0, 1):
        contact = stance[:, side]
        for idx in np.flatnonzero(np.diff(contact.astype(int)) == 1) + 1:
            if idx < 10 or contact[idx-10:idx].any() or not contact[idx:idx+5].all():
                continue
            near |= (time >= time[idx] - .025) & (time < time[idx] + .075)
            if window[idx]:
                events.append(dict(side=("left", "right")[side], time_s=time[idx]))
    support = window & ~near & stance.any(axis=1)
    impact = window & near
    def rms(mask):
        return float(np.sqrt(power[mask].mean())) if mask.any() else None
    return dict(events=events, impact_rms=rms(impact), other_support_rms=rms(support),
                impact_seconds=impact.sum()/rate, support_seconds=support.sum()/rate,
                impact_power_fraction=power[impact].sum()/power[window].sum())


def initial_state(frame=50):
    with np.load(expert_file()) as clip:
        names = clip["joint_names"].tolist()
        root = clip["body_names"].tolist().index("pelvis")
        pose = np.r_[clip["body_pos_w"][frame, root], clip["body_quat_w"][frame, root]]
        r = np.empty(9)
        mujoco.mju_quat2Mat(r, pose[3:].astype(float))
        vel = np.r_[clip["body_lin_vel_w"][frame, root], r.reshape(3,3).T @ clip["body_ang_vel_w"][frame, root]]
        reference = (pose, clip["joint_pos"][frame], vel, clip["joint_vel"][frame])
    return names, reference


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--command-gain", type=float, default=1.0)
    parser.add_argument("--stop-test", action="store_true")
    parser.add_argument("--fast-target", type=float, default=0.6, help="Initial speed command in the walk-stop test")
    parser.add_argument("--compare-release", action="store_true")
    parser.add_argument("--integral-gain", type=float, default=1.0)
    parser.add_argument("--out", type=Path, help="Write the run report to this path")
    parser.add_argument("--spectrum", action="store_true", help="Compare fixed gain and immediate release in walk-stop trials")
    parser.add_argument("--touchdown", action="store_true")
    args = parser.parse_args()
    if args.touchdown:
        args.spectrum = True
    if args.spectrum:
        args.stop_test = True
    if args.compare_release and not args.stop_test:
        parser.error("--compare-release requires --stop-test")
    if not np.isfinite(args.fast_target) or args.fast_target <= 0 or (args.fast_target != 0.6 and not args.stop_test):
        parser.error("--fast-target requires a positive finite speed and applies to stop tests")
    torch.set_num_threads(1)
    model = mujoco.MjModel.from_xml_path(str(external("AMP_SCENE")))
    OUT.mkdir(exist_ok=True)
    policy = load_policy()
    names, reference = initial_state()
    results = [dict(start=start, gain=args.command_gain, **rollout(model, policy, names, speed, initial, args.command_gain))
               for start, initial in [("neutral", None), ("reference_50", reference)]
               for speed in (0.0, 0.3, 0.45, 0.6)] if not args.stop_test else []
    label = f"sim2sim-gain-{args.command_gain:g}"
    if args.stop_test:
        label += "-walk-stop"
        if args.fast_target != 0.6:
            label += f"-from-{args.fast_target:g}"
        if args.compare_release:
            label += "-release"
        if args.integral_gain != 1.0:
            label += f"-ki{args.integral_gain:g}"
        results = []
        for start, initial in [("neutral", None), ("reference_50", reference)]:
            modes = [(False, None), (True, None)]
            if args.compare_release:
                modes.extend([(True, "immediate"), (True, "near_rest")])
            if args.spectrum:
                modes = [(False, None), (True, "immediate")]
            for feedback, release in modes:
                trace = [] if args.spectrum else None
                forces = [] if args.touchdown else None
                metrics = rollout(model, policy, names, None, initial, args.command_gain,
                                  stop_test=True, feedback=feedback, release=release,
                                  integral_gain=args.integral_gain, imu_trace=trace, force_trace=forces,
                                  fast_target=args.fast_target)
                if trace is not None:
                    metrics["pelvis_spectrum"] = phase_spectrum(trace, 1 / model.opt.timestep)
                if forces is not None:
                    metrics["low_speed_touchdown"] = touchdown_analysis(trace, forces, 1 / model.opt.timestep)
                results.append(dict(start=start, feedback=feedback, release=release, integral_gain=args.integral_gain, **metrics))
    if args.spectrum:
        label += "-spectrum"
    if args.touchdown:
        label += "-touchdown"
    report = json.dumps(results, indent=2, allow_nan=False)
    report_path = args.out if args.out is not None else OUT / f"{label}.json"
    report_path.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
