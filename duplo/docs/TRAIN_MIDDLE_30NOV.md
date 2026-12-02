# Train the left model with the middle strip (30 Nov)

New left model `duplo_left84_10k` = the same recipe as `duplo_left_10k` (teacher's `010000` checkpoint,
10,000 steps, batch 8, frozen vision), only the data grows: 64 left-grid demos + the 20 middle-strip demos (M1-M3,
task 14) = 84. The old model stays on the VM: switching back is one command (step 9).

**Status 30 Nov evening: steps 0-4 DONE on the VM, step 5 (training) not started yet.** What was actually done:
- `middle_20261127.tar` (84-row manifest + 20 middle takes) uploaded to the bucket, unpacked to `~/mid`, copied to
  `~/smolvla/data/raw_left/` (the VM's real layout: raw demos + manifest there; old manifest kept as
  `duplo_left_manifest_64rows.csv`).
- The VM's own scripts in `~/smolvla/src/training/` edited in place with `sed` (64 -> 84, `train84_v1`; originals
  `*.bak64`). So on the VM there is **no** `--expect` / `--episodes` option: the 84 is written in. (The laptop/repo
  copies have the options with default 64; same result.)
- Converted: `~/smolvla/data/duplo_left7_84/train` ("Converted 84 train episodes").
- `~/start_models.sh` on the VM is still the OLD one (no `DUPLO_LEFT_MODEL`): upload `scripts\start_models.sh` again
  before step 7, or use the manual line in step 7.

The VM is a **Spot VM with a 4-hour limit** (it stops itself): run the training in tmux and resume after a stop (5b).

---

## 5. VM: train (in tmux, so closing the browser does not stop it)
```bash
tmux new -A -s train
```
Inside tmux, first a dry run (prints the command, no training), then the real run:
```bash
source ~/miniforge3/bin/activate smolvla && cd ~/smolvla && export SMOLVLA_PROJECT_ROOT=~/smolvla SMOLVLA_DATASET_ROOT=~/smolvla/data/duplo_left7_84/train SMOLVLA_BASE_SNAPSHOT=~/smolvla/checkpoints/010000/pretrained_model && python src/training/train_left_duplo.py --steps 10000 --batch-size 8 --save-freq 1000 --output-dir ~/smolvla/outputs/duplo_left84_10k --dry-run
```
```bash
python src/training/train_left_duplo.py --steps 10000 --batch-size 8 --save-freq 1000 --output-dir ~/smolvla/outputs/duplo_left84_10k
```
Leave tmux running: **Ctrl+B then D**. Look again later: `tmux attach -t train`.

**5b. If the VM stopped (Spot / 4 h limit)** (start the VM again, then):
```bash
source ~/miniforge3/bin/activate smolvla && cd ~/smolvla && export HF_HOME=~/smolvla/.hf_cache && ls ~/smolvla/outputs/duplo_left84_10k/checkpoints/ && lerobot-train --config_path=$(ls -d ~/smolvla/outputs/duplo_left84_10k/checkpoints/0* | tail -1)/pretrained_model/train_config.json --resume=true
```

## 6. VM: check it finished (+ backup)
```bash
ls ~/smolvla/outputs/duplo_left84_10k/checkpoints/010000/pretrained_model
```
Backup (needs your account: `gcloud auth login --no-launch-browser` once):
```bash
gcloud storage cp -r ~/smolvla/outputs/duplo_left84_10k gs://vla-duplo-data/models/
```

## 7. Serve the new left model (VM)
```bash
DUPLO_LEFT_MODEL=duplo_left84_10k bash ~/start_models.sh
```
It should end with `left ready: ... duplo_left84_10k ...`. With the old `start_models.sh` on the VM, start it by hand instead:
```bash
tmux kill-session -t left; tmux new -d -s left "bash -lc 'source ~/miniforge3/bin/activate smolvla && cd ~/smolvla && export HF_HOME=~/smolvla/.hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && python src/station_lite_smolvla_right7_server.py --checkpoint ~/smolvla/outputs/duplo_left84_10k/checkpoints/010000/pretrained_model --host 0.0.0.0 --port 8012 --seed 42 --seed-mode fixed --offline --no-verify-env 2>&1 | tee ~/server_left.log'"
```

## 8. Robot test
Laptop (copies the new `start_duplo.sh` too):
```powershell
powershell -ExecutionPolicy Bypass -File "C:\intern\Lego Sorting\scripts\duplo.ps1" open
```
Robot:
```bash
DUPLO_LEFT_MODEL=duplo_left84_10k bash ~/smolvla/src/start_duplo.sh both
```
- **Middle:** one brick at a time in M1, M2, M3 (yellow 2x4, teal 1x2, red), nothing touching: Clear the table,
  10 tries per piece. Pass = 8/10. Count who closed (`close_by` in picks.csv: model / code).
- **Left grid (did it get worse?):** 5 picks in L1-L9 (mixed pieces/angles). Should still be ~all placed.
- Copy the logs as usual; I compare with the old model's runs.

## 9. Switch back to the old model (any time)
VM:
```bash
tmux kill-session -t left; bash ~/start_models.sh
```
Robot: `bash ~/smolvla/src/start_duplo.sh both` (without `DUPLO_LEFT_MODEL`).
