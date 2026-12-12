"""Build a 50 Hz AMP_mjlab expert clip from a local 120 Hz joint CSV."""
import csv

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from paths import external

SCENE = external("AMP_SCENE")
SOURCE = external("AMP_CSV")
DEST = external("AMP_MOTIONS")


def main():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    joints = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
    names = [model.joint(i).name for i in joints]
    with SOURCE.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(names) == 28 and [int(r["Frame"]) for r in rows] == list(range(len(rows)))
    src = np.arange(len(rows)) / 120
    dst = np.arange(0, src[-1], 1 / 50)

    def columns(keys):
        return np.array([[float(row[k]) for k in keys] for row in rows])

    def resample(values):
        return np.stack([np.interp(dst, src, col) for col in values.T], axis=1)

    angles = resample(np.deg2rad(columns(names)))
    position = resample(columns(["root_translate" + a for a in "XYZ"]) / 100)
    rotation = Rotation.from_euler("xyz", columns(["root_rotate" + a for a in "XYZ"]), degrees=True)
    quaternion = Slerp(src, rotation)(dst).as_quat()[:, [3, 0, 1, 2]]
    positions, orientations = [], []
    for xyz, quat, q in zip(position, quaternion, angles, strict=True):
        data.qpos[:3], data.qpos[3:7], data.qpos[model.jnt_qposadr[joints]] = xyz, quat, q
        mujoco.mj_kinematics(model, data)
        positions.append(data.xpos[1:].copy())
        orientations.append(data.xquat[1:].copy())
    positions, orientations = np.array(positions), np.array(orientations)
    # World angular velocity from successive relative rotations, centered in time.
    omega = np.empty_like(positions)
    for i in range(positions.shape[1]):
        rotations = Rotation.from_quat(orientations[:, i, [1, 2, 3, 0]])
        diff = (rotations[1:] * rotations[:-1].inv()).as_rotvec() * 50
        omega[:, i] = np.vstack([diff[0], (diff[:-1] + diff[1:]) / 2, diff[-1]])
    arrays = dict(joint_pos=angles, joint_vel=np.gradient(angles, 1/50, axis=0),
                  body_pos_w=positions, body_quat_w=orientations,
                  body_lin_vel_w=np.gradient(positions, 1/50, axis=0), body_ang_vel_w=omega)
    assert all(np.isfinite(a).all() for a in arrays.values())
    np.testing.assert_allclose(positions[:, 0], position, atol=1e-6)
    if any(DEST.glob("*.npz")):
        raise FileExistsError("Use an empty output directory")
    np.savez_compressed(DEST / (SOURCE.stem + ".npz"), fps=[50], joint_names=names,
                        body_names=[model.body(i).name for i in range(1, model.nbody)],
                        **{k: v.astype(np.float32) for k, v in arrays.items()})


if __name__ == "__main__":
    main()
