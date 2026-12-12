"""Keep runtime files separate from the public source tree."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]



def external(key):
    if not os.environ.get(key):
        raise SystemExit(f"Set {key} as described in docs/reproduction.md")
    path = Path(os.environ[key]).expanduser().resolve(strict=True)
    if path.is_relative_to(ROOT):
        raise ValueError(f"{key} must point outside this repository")
    return path


OUT = external("AMP_OUTPUT") if os.getenv("AMP_OUTPUT") else ROOT / "runs"


def expert_file():
    files = sorted(external("AMP_MOTIONS").glob("*.npz"))
    if len(files) != 1:
        raise ValueError("Expected one expert clip for the single-clip baseline")
    return files[0]
