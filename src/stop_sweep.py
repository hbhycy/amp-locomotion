"""Reproduce the two-start comparison and the wider stopping test."""
import json

import mujoco
import torch

from paths import OUT, external
from sim2sim import initial_state, load_policy, rollout


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    model = mujoco.MjModel.from_xml_path(str(external("AMP_SCENE")))
    policy = load_policy()
    names, reference = initial_state()
    starts = {"neutral": None, "reference_50": reference}
    for frame in (25, 75, 100, 150):
        starts[f"reference_{frame}"] = initial_state(frame)[1]

    rows = []
    for speed in (0.6, 0.75, 0.9, 1.05, 1.2):
        for start, state in starts.items():
            standard = start in ("neutral", "reference_50")
            if speed < 0.9 and not standard:
                continue
            modes = [(True, "immediate"), (True, "near_rest")]
            if standard:
                modes = [(False, None), (True, None)] + modes
            for feedback, release in modes:
                stats = rollout(model, policy, names, None, state, 0.68, stop_test=True,
                                feedback=feedback, release=release, fast_target=speed)
                mode = release or ("integral" if feedback else "fixed")
                rows.append(dict(start=start, speed=speed, mode=mode,
                                 duration=stats["duration"], fell=stats["fell"],
                                 slow_mps=stats["phase_mean_vx"][1],
                                 peak_m=stats.get("max_excursion_after_stop_m"),
                                 offset_m=stats.get("final_offset_after_stop_m"),
                                 reverse_m=stats.get("backward_travel_m"),
                                 settle_s=stats.get("settle_1s_below_0p1_s")))
    OUT.mkdir(exist_ok=True)
    path = OUT / "stop-summary.json"
    path.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    print(f"{len(rows)} trials saved to {path}")


if __name__ == "__main__":
    main()
