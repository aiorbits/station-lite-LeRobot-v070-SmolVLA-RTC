# Train the left model with the middle strip (30 Nov)

New left model `duplo_left84_10k` = the same recipe as `duplo_left_10k` (teacher's `010000` checkpoint,
10,000 steps, batch 8, frozen vision), only the data grows: 64 left-grid demos + the 20 middle-strip demos (M1-M3,
task 14) = 84. The old model stays on the VM: switching back is one command (step 9).

Prepared on the laptop:
- `upload\middle_20261127.tar` (1.1 GB): the 84-row `duplo_left_manifest.csv` + `20261127/task_duplo_middle_left/` (20 takes)
- `tools\convert_left_only_dataset.py` + `tools\train_left_duplo.py`: new `--expect 84` / `--episodes 84` (default still 64)
- `scripts\start_models.sh` (VM) + `scripts\start_duplo.sh` (robot): `DUPLO_LEFT_MODEL=duplo_left84_10k` picks the new
  model; without it, the old one as before

Time: upload ~10-20 min, convert ~10 min, training 2-4 h on the L4 (the VM stops runs after 4 h: resume, step 5b).

---

## 0. Uploads (laptop, browser)
1. Google Cloud page -> **Cloud Storage** -> **Buckets** -> `vla-duplo-data` -> **Upload files** ->
   `C:\intern\Lego Sorting\upload\middle_20261127.tar`. Wait until it says done.
2. Start the VM, open its browser SSH window, **Upload file** (top right) three times:
   `C:\intern\Lego Sorting\tools\convert_left_only_dataset.py`, `C:\intern\Lego Sorting\tools\train_left_duplo.py`,
   `C:\intern\Lego Sorting\scripts\start_models.sh`. They land in `~`.

## 1. VM: free the GPU (nothing may serve while training)
```bash
tmux kill-session -t right; tmux kill-session -t left; tmux kill-session -t server; nvidia-smi
```
`nvidia-smi` should list no python process.

## 2. VM: check where the old data is (real VM layout, found 30 Nov: raw demos + manifest in
`~/smolvla/data/raw_left`, scripts in `~/smolvla/src/training`)
```bash
ls ~/smolvla/data/raw_left; wc -l ~/smolvla/data/raw_left/duplo_left_manifest.csv; ls ~/smolvla/src/training/*left*
```
Expected: `20261123 20261124` (and more), `65` lines (64 rows + header), the two left scripts in `src`.
If anything is somewhere else, stop and send me what it printed.

## 3. VM: put the new data and scripts in place (old ones backed up)
```bash
cd ~/smolvla && gcloud storage cp gs://vla-duplo-data/middle_20261127.tar ~/ && mkdir -p ~/mid && tar -xf ~/middle_20261127.tar -C ~/mid
```
```bash
cd ~/smolvla && cp data/raw_left/duplo_left_manifest.csv data/raw_left/duplo_left_manifest_64rows.csv && cp ~/mid/duplo_left_manifest.csv data/ && mkdir -p data/raw_left/20261127 && cp -r ~/mid/20261127/task_duplo_middle_left data/raw_left/20261127/ && cp src/training/convert_left_only_dataset.py src/training/convert_left_only_dataset.py.bak64 && cp src/training/train_left_duplo.py src/training/train_left_duplo.py.bak64 && cp ~/convert_left_only_dataset.py ~/train_left_duplo.py src/training/; wc -l data/raw_left/duplo_left_manifest.csv; ls data/raw_left/20261127/task_duplo_middle_left | wc -l; grep -c DUPLO_LEFT_MODEL ~/start_models.sh
```
Expected: `85` lines, `20` takes, `2` (the new start_models.sh; `0` = the upload did not replace the old one: `ls ~/start_models*`). (`gcloud ... 403 storage.objects.get`: README section 9, give the VM's service
account Storage Object Viewer on the bucket.)

## 4. VM: convert the 84 demos
```bash
source ~/miniforge3/bin/activate smolvla && cd ~/smolvla && export HF_HOME=~/smolvla/.hf_cache HF_HUB_OFFLINE=1 && python src/training/convert_left_only_dataset.py --manifest data/raw_left/duplo_left_manifest.csv --raw data/raw_left --split train --expect 84 --out data/duplo_left7_84/train --repo-id local/station_lite_duplo_left7_train84_v1
```
Done when it prints `Converted 84 train episodes / ... frames`.

## 5. VM: train (in tmux, so closing the browser does not stop it)
```bash
tmux new -A -s train
```
Inside tmux, first a dry run (prints the command, no training), then the real run:
```bash
source ~/miniforge3/bin/activate smolvla && cd ~/smolvla && export SMOLVLA_PROJECT_ROOT=~/smolvla SMOLVLA_DATASET_ROOT=~/smolvla/data/duplo_left7_84/train SMOLVLA_BASE_SNAPSHOT=~/smolvla/checkpoints/010000/pretrained_model && python src/training/train_left_duplo.py --episodes 84 --steps 10000 --batch-size 8 --save-freq 1000 --output-dir ~/smolvla/outputs/duplo_left84_10k --dry-run
```
```bash
python src/training/train_left_duplo.py --episodes 84 --steps 10000 --batch-size 8 --save-freq 1000 --output-dir ~/smolvla/outputs/duplo_left84_10k
```
Leave tmux running: **Ctrl+B then D**. Look again later: `tmux attach -t train`.

**5b. If the VM stopped it after 4 h** (start the VM again, then):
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
It should end with `left ready: ... duplo_left84_10k ...`.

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
