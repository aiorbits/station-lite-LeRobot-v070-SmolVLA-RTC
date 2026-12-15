#!/usr/bin/env python3
"""GPU-only training for the TWO-ARM container dataset (9 Dec): one model, both arms, 3 cameras.

Copy of train_left_duplo.py (itself the teacher's train_right_only_woodblock.py) with:
  - state and action 14 numbers (left arm 0-6, right arm 7-13), not 7
  - 3 cameras: cam_high -> camera1, cam_left_wrist -> camera2, cam_right_wrist -> camera3
    (exactly what rtc/duplo_server_dual.py expects; it refuses anything else)
  - the dataset must come from convert_dual14_dataset.py (station_lite_duplo_dual14_v1)
  - default start = the plain SmolVLA base: the one-arm DUPLO models were trained for 7 numbers and 2 cameras, so
    they are not a fitting start (--base to try another two-arm checkpoint later)
Same as before: GPU only, no --wandb.enable, num_workers 4, opt-in --unfreeze-vision, ext4 check, --dry-run.

    export SMOLVLA_PROJECT_ROOT=~/smolvla SMOLVLA_DATASET_ROOT=~/smolvla/data/container_dual/train
    python train_dual_duplo.py --episodes 17 --steps 20000 --batch-size 8 --save-freq 5000 \
        --output-dir ~/smolvla/outputs/container_dual_20k --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

PROJECT = Path(os.environ.get("SMOLVLA_PROJECT_ROOT", ".")).resolve()
DATASET = Path(os.environ.get("SMOLVLA_DATASET_ROOT", str(PROJECT / "data/container_dual/train")))
BASE = Path(os.environ.get("SMOLVLA_BASE_SNAPSHOT", str(PROJECT / "models/smolvla_base")))
TRAIN_BIN = Path(os.environ.get("LEROBOT_TRAIN_BIN", "lerobot-train"))
RENAME = {"observation.images.cam_high": "observation.images.camera1",
          "observation.images.cam_left_wrist": "observation.images.camera2",
          "observation.images.cam_right_wrist": "observation.images.camera3"}


def check_dataset(dataset: Path, episodes: int) -> str | None:
    """None = fine, else why not (plain words)."""
    try:
        info = json.loads((dataset / "meta/info.json").read_text())
    except (OSError, ValueError) as exc:
        return f"no dataset at {dataset} ({exc})"
    feats = info.get("features", {})
    if info.get("total_episodes") != episodes:
        return f"the dataset has {info.get('total_episodes')} episodes, --episodes says {episodes}"
    if feats.get("observation.state", {}).get("shape") != [14] or feats.get("action", {}).get("shape") != [14]:
        return (f"not a two-arm dataset: state {feats.get('observation.state', {}).get('shape')}, action "
                f"{feats.get('action', {}).get('shape')} (need [14] and [14]; use convert_dual14_dataset.py)")
    missing = [k for k in RENAME if k not in feats]
    if missing:
        return f"cameras missing in the dataset: {missing}"
    try:
        view = json.loads((dataset / "station_lite_provenance.json").read_text()).get("view_version")
    except (OSError, ValueError):
        view = None
    if view != "station_lite_duplo_dual14_v1":
        return f"dataset view is {view!r}, expected station_lite_duplo_dual14_v1 (convert_dual14_dataset.py)"
    return None


def build_command(args, output: Path) -> list[str]:
    input_features = {"observation.state": {"type": "STATE", "shape": [14]}}
    input_features.update({v: {"type": "VISUAL", "shape": [3, 480, 640]} for v in RENAME.values()})
    command = [
        str(TRAIN_BIN), "--policy.path=" + str(args.base),
        "--policy.input_features=" + json.dumps(input_features, separators=(",", ":")),
        "--policy.output_features=" + json.dumps({"action": {"type": "ACTION", "shape": [14]}}, separators=(",", ":")),
        "--policy.device=cuda", "--policy.push_to_hub=false",
        f"--dataset.repo_id=local/station_lite_container_dual14_train{args.episodes}_v1",
        "--dataset.root=" + str(DATASET),
        "--rename_map=" + json.dumps(RENAME, separators=(",", ":")),
        "--batch_size=" + str(args.batch_size), "--num_workers=4", "--steps=" + str(args.steps),
        "--save_checkpoint=" + ("false" if args.steps == 1 else "true"),
        "--seed=" + str(args.seed), "--output_dir=" + str(output),
    ]
    if args.unfreeze_vision:
        command += ["--policy.freeze_vision_encoder=false", "--policy.train_expert_only=false"]
    if args.steps > 1:
        command.append("--save_freq=" + str(args.save_freq))
    return command


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--save-freq", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", type=Path, default=Path("./outputs/container_dual_smoke"))
    ap.add_argument("--episodes", type=int, required=True, help="episodes the dataset must hold")
    ap.add_argument("--base", type=Path, default=BASE, help="start model (default: the plain SmolVLA base)")
    ap.add_argument("--unfreeze-vision", action="store_true", help="also train the vision-language part")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if min(args.steps, args.batch_size, args.save_freq) < 1:
        ap.error("steps, batch-size and save-freq must be positive")
    why = check_dataset(DATASET, args.episodes)
    if why:
        ap.error(why)
    output = args.output_dir.resolve()
    if output.exists() and not args.dry_run:
        ap.error(f"{output} already exists (resume with lerobot-train --config_path=.../train_config.json --resume=true)")
    if args.steps > 1 and not args.dry_run:
        probe = output
        while not probe.exists():
            probe = probe.parent
        fs = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", str(probe)], text=True).strip()
        if fs.lower() == "exfat":
            ap.error("Checkpoint output must be on ext4, not Bridge exFAT")
    command = build_command(args, output)
    if args.dry_run:
        print(json.dumps({"command": command, "dataset": str(DATASET), "GPU_REQUIRED": True}, indent=2))
        return 0
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required; training was not started.")
    print(f"GPU: {torch.cuda.get_device_name(0)}; torch={torch.__version__}", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT / ".deps") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["HF_HOME"] = str(PROJECT / ".hf_cache")
    return subprocess.call(command, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
