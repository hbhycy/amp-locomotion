"""Match touchdown events by start pose, foot and pre-contact forward speed."""
import json

import mujoco
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, sosfiltfilt

from paths import external, expert_file, OUT
from sim2sim import load_policy, rollout, touchdown_analysis


def event_metrics(model, policy, names, initial, feedback, target):
    imu, forces, approach = [], [], []
    result = rollout(model, policy, names, None, initial, .68, stop_test=True,
                     feedback=feedback, release="immediate" if feedback else None,
                     imu_trace=imu, force_trace=forces, approach_trace=approach,
                     slow_target=target)
    assert not result["fell"] and result["duration"] == 20
    rate = 1 / model.opt.timestep
    events = touchdown_analysis(imu, forces, rate)["events"]
    high = sosfiltfilt(butter(4, 8, fs=rate, btype="highpass", output="sos"), imu, axis=0)
    state = np.asarray(approach)
    forces = np.asarray(forces)
    for event in events:
        i = round(event["time_s"] * rate)
        side = ("left", "right").index(event["side"])
        pre = state[i-100:i+1]
        heading = np.column_stack((np.cos(pre[:-1,4]), np.sin(pre[:-1,4])))
        event.update(target=target,
                     vx=float(np.sum(np.diff(pre[:,2:4], axis=0)*heading)/.5),
                     ankle_down_mps=float((state[i-6,side]-state[i-1,side])/.025),
                     force_rise_N_s=float(max(np.diff(forces[i-1:i+11,side]))*rate),
                     gyro_rms=float(np.sqrt(np.mean(np.sum(high[i-5:i+15]**2, axis=1)))))
    return events


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    model = mujoco.MjModel.from_xml_path(str(external("AMP_SCENE")))
    policy = load_policy()
    with np.load(expert_file()) as clip:
        names = clip["joint_names"].tolist()
        root = clip["body_names"].tolist().index("pelvis")
        quat = clip["body_quat_w"][50,root].astype(float)
        rot = np.empty(9)
        mujoco.mju_quat2Mat(rot, quat)
        reference = (np.r_[clip["body_pos_w"][50,root], quat], clip["joint_pos"][50],
                     np.r_[clip["body_lin_vel_w"][50,root], rot.reshape(3,3).T @ clip["body_ang_vel_w"][50,root]],
                     clip["joint_vel"][50])
    report = {}
    for start, initial in [("neutral", None), ("reference_50", reference)]:
        test = event_metrics(model,policy,names,initial,True,.3)
        baseline = []
        for target in np.arange(0.05, 0.551, 0.025):
            baseline.extend(event_metrics(model,policy,names,initial,False,target))
        cost = np.array([[abs(a["vx"]-b["vx"]) if a["side"] == b["side"] else 100
                          for b in baseline] for a in test])
        rows, cols = linear_sum_assignment(np.where(cost <= .03, cost, 100))
        pairs = [dict(feedback=test[i], baseline=baseline[j], mismatch_mps=cost[i,j])
                 for i,j in zip(rows,cols) if cost[i,j] <= .03]
        report[start] = dict(n_feedback=len(test), n_baseline=len(baseline), pairs=pairs)
    OUT.mkdir(exist_ok=True)
    (OUT/"matched-impact.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    for start, group in report.items():
        pairs = group["pairs"]
        print(start,len(pairs),group["n_feedback"])
        for key in ("vx","ankle_down_mps","force_rise_N_s","gyro_rms"):
            print(key, [round(np.mean([p[mode][key] for p in pairs]),4)
                        for mode in ("baseline","feedback")])


if __name__ == "__main__":
    main()
