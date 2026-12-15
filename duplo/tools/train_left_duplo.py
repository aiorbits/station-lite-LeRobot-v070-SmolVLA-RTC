#!/usr/bin/env python3
"""GPU-only training for the DUPLO LEFT-arm dataset (64 episodes).

Copy of the teacher's train_right_only_woodblock.py with: left wrist camera renamed to
camera2 (the same slot the right wrist camera uses, so a right-arm checkpoint can be the
starting point), the 64-episode check, the left repo id, no --wandb.enable (LeRobot 0.7.0
has no such option), num_workers 4, and an opt-in --unfreeze-vision (same two flags as
the right-arm v2 run).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

PROJECT = Path(os.environ.get("SMOLVLA_PROJECT_ROOT", ".")).resolve()
SMOLVLA = PROJECT
DATASET = Path(os.environ.get("SMOLVLA_DATASET_ROOT", str(PROJECT / "data/duplo_left7_v1/train")))
BASE = Path(os.environ.get("SMOLVLA_BASE_SNAPSHOT", str(PROJECT / "models/smolvla_base")))
TRAIN_BIN = Path(os.environ.get("LEROBOT_TRAIN_BIN", "lerobot-train"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--save-freq", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", type=Path, default=Path("./outputs/smolvla_right7_smoke"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--episodes", type=int, default=64,
                    help="episodes the dataset must hold (30 Nov: 84 = 64 left grid + 20 middle strip)")
    ap.add_argument("--unfreeze-vision", action="store_true",
                    help="also train the vision-language part (right-arm v2 setting)")
    ap.add_argument("--arm", choices=("left", "right"), default="left",
                    help="5 Dec: right = the right-arm dataset (cam_right_wrist -> camera2, as the teacher's "
                         "train_right_only_woodblock.py did for duplo_right7_10k); default left, as before")
    args = ap.parse_args()
    if min(args.steps, args.batch_size, args.save_freq) < 1:
        ap.error("steps, batch-size and save-freq must be positive")
    info = json.loads((DATASET / "meta/info.json").read_text())
    if info.get("total_episodes") != args.episodes or info["features"]["observation.state"]["shape"] != [7] or info["features"]["action"]["shape"] != [7]:
        ap.error(f"Expected the DUPLO {args.arm}7 train{args.episodes} dataset")

    input_features = {
        "observation.state": {"type": "STATE", "shape": [7]},
        "observation.images.camera1": {"type": "VISUAL", "shape": [3, 480, 640]},
        "observation.images.camera2": {"type": "VISUAL", "shape": [3, 480, 640]},
    }
    rename_map = {
        "observation.images.cam_high": "observation.images.camera1",
        f"observation.images.cam_{args.arm}_wrist": "observation.images.camera2",
    }
    output = args.output_dir.resolve()
    if args.steps > 1 and not args.dry_run:
        probe = output
        while not probe.exists():
            probe = probe.parent
        fs = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", str(probe)], text=True).strip()
        if fs.lower() == "exfat":
            ap.error("Checkpoint output must be on ext4, not Bridge exFAT")
    command = [
        str(TRAIN_BIN), "--policy.path=" + str(BASE),
        "--policy.input_features=" + json.dumps(input_features, separators=(",", ":")),
        "--policy.output_features=" + json.dumps({"action": {"type": "ACTION", "shape": [7]}}, separators=(",", ":")),
        "--policy.device=cuda", "--policy.push_to_hub=false",
        f"--dataset.repo_id=local/station_lite_duplo_{args.arm}7_train{args.episodes}_v1",
        "--dataset.root=" + str(DATASET),
        "--rename_map=" + json.dumps(rename_map, separators=(",", ":")),
        "--batch_size=" + str(args.batch_size), "--num_workers=4", "--steps=" + str(args.steps),
        "--save_checkpoint=" + ("false" if args.steps == 1 else "true"),
        "--seed=" + str(args.seed), "--output_dir=" + str(output),
    ]
    if args.unfreeze_vision:
        command += ["--policy.freeze_vision_encoder=false", "--policy.train_expert_only=false"]
    if args.steps > 1:
        command.append("--save_freq=" + str(args.save_freq))
    if args.dry_run:
        print(json.dumps({"command": command, "dataset": str(DATASET), "GPU_REQUIRED": True}, indent=2))
        return 0
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required; training was not started.")
    print(f"GPU: {torch.cuda.get_device_name(0)}; torch={torch.__version__}", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SMOLVLA / ".deps") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["HF_HOME"] = str(SMOLVLA / ".hf_cache")
    return subprocess.call(command, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
