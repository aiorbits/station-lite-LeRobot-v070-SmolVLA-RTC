# Train the left yellow slice (1 Dec 2026)

New left model `yellow_left_30k` = the current left model `duplo_left_10k` trained further on **only the 30 new
slice demos** (task 15, yellow -> middle box on the pad). User's choice 1 Dec: new 30 only, so the model never sees the
old "set down on the bare pad" ending. Recipe: batch 8, frozen vision (same as before), 30,000 steps, a checkpoint
every 5,000 so an earlier one can be tested if the last one over-fits.

Nothing on the VM is overwritten: the scripts go to `~/slice/`, the data to `~/smolvla/data/yellow_left7_30`, the
model to `~/smolvla/outputs/yellow_left_30k`. The old models and the VM's own edited scripts stay as they are.

Laptop file: `upload\yellow_slice_20261201.tar` (2.0 GB) = the 30 takes + `yellow_slice_left_manifest.csv`
(built by `tools\build_yellow_slice_manifest.py`, all 30 checked) + `convert_left_only_dataset.py` +
`train_left_duplo.py` (the laptop copies, which have the `--expect` / `--episodes` options).

---

## 1. Laptop: upload the tar to the bucket
Google Cloud page -> Cloud Storage -> bucket `vla-duplo-data` -> **Upload files** ->
`C:\intern\Lego Sorting\upload\yellow_slice_20261201.tar`. Wait until it says done (2 GB).

## 2. VM: start it, open the SSH window (`vla-instance`), copy and unpack
```bash
mkdir -p ~/slice && gcloud storage cp gs://vla-duplo-data/yellow_slice_20261201.tar ~/slice/ && tar -xf ~/slice/yellow_slice_20261201.tar -C ~/slice && ls ~/slice && ls ~/slice/20261201/task_duplo_yellow_middle_left | wc -l
```
Should list the manifest + 2 scripts and end with **30**.

## 3. VM: convert (about 10 min)
```bash
source ~/miniforge3/bin/activate smolvla && cd ~/smolvla && python ~/slice/convert_left_only_dataset.py --manifest ~/slice/yellow_slice_left_manifest.csv --raw ~/slice --split train --out ~/smolvla/data/yellow_left7_30/train --repo-id local/yellow_left7_30 --expect 30
```
Should end with `Converted 30 train episodes / ... frames`.

## 4. VM: train (in tmux)
```bash
tmux new -A -s train
```
Inside tmux, the dry run first (prints the command, no training), then the real run:
```bash
source ~/miniforge3/bin/activate smolvla && cd ~/smolvla && export SMOLVLA_PROJECT_ROOT=~/smolvla SMOLVLA_DATASET_ROOT=~/smolvla/data/yellow_left7_30/train SMOLVLA_BASE_SNAPSHOT=~/smolvla/outputs/duplo_left_10k/checkpoints/010000/pretrained_model && python ~/slice/train_left_duplo.py --episodes 30 --steps 30000 --batch-size 8 --save-freq 5000 --output-dir ~/smolvla/outputs/yellow_left_30k --dry-run
```
```bash
python ~/slice/train_left_duplo.py --episodes 30 --steps 30000 --batch-size 8 --save-freq 5000 --output-dir ~/smolvla/outputs/yellow_left_30k
```
Leave tmux: **Ctrl+B then D**. Look again: `tmux attach -t train`.

**4b. If the VM stopped (Spot / 4 h limit)**, start it again, then:
```bash
source ~/miniforge3/bin/activate smolvla && cd ~/smolvla && export HF_HOME=~/smolvla/.hf_cache && ls ~/smolvla/outputs/yellow_left_30k/checkpoints/ && lerobot-train --config_path=$(ls -d ~/smolvla/outputs/yellow_left_30k/checkpoints/0* | tail -1)/pretrained_model/train_config.json --resume=true
```

## 5. VM: check it finished (+ backup)
```bash
ls ~/smolvla/outputs/yellow_left_30k/checkpoints/
```
Should show `005000 ... 030000`. Backup (your account, `gcloud auth login --no-launch-browser` once):
```bash
gcloud storage cp -r ~/smolvla/outputs/yellow_left_30k gs://vla-duplo-data/models/
```

## 6. VM: serve it on the left port 8012
```bash
tmux kill-session -t left; tmux new -d -s left "bash -lc 'source ~/miniforge3/bin/activate smolvla && cd ~/smolvla && export HF_HOME=~/smolvla/.hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && python src/station_lite_smolvla_right7_server.py --checkpoint ~/smolvla/outputs/yellow_left_30k/checkpoints/030000/pretrained_model --host 0.0.0.0 --port 8012 --seed 42 --seed-mode fixed --offline --no-verify-env 2>&1 | tee ~/server_left.log'"
```
Back to the old left model any time: `tmux kill-session -t left; bash ~/start_models.sh`.

## 7. Robot test, full VLA (2 Dec: tools\pure_vla_client.py)
A separate runner: the model does everything, code only guards (slice demos' box, midline, IK/joint limits,
chunk start gap) and STOPS on a problem, never corrects. duplo_client.py / the dashboard are unchanged.
Offline test: `python tests\test_pure_vla.py` (from tools\; replays takes 1, 14, 29 + a forced stop): ALL OK.

Laptop, copy only the new file (no other code reaches the robot):
```powershell
scp "C:/intern/Lego Sorting/tools/pure_vla_client.py" lumos@192.168.0.101:~/smolvla/src/
```
Robot: dashboard stopped (`pgrep -af duplo_panel` empty), cameras running, both arms clear, then:
```bash
cd ~/smolvla && export PYTHONPATH="$HOME/startouch_sdk/interface_py:/home/lumos/lumosteleop/.app/runtime:$PYTHONPATH"
```
```bash
python3 -B src/pure_vla_client.py --server http://<VM_IP>:8012 --expected-checkpoint "/home/<VM_USER>/smolvla/outputs/yellow_left_30k/checkpoints/030000/pretrained_model" --arm left --speed 0.25 --confirm-clear --confirm-exit-home --log-dir ./logs/pure_$(date +%m%d_%H%M%S) 2>&1 | tee -a ~/run_pure.log
```
10 runs, one yellow brick each, cells and angles mixed. Score = brick ends up IN the middle box.
Logs: `scp -r "lumos@192.168.0.101:~/smolvla/logs/pure_*" "C:/intern/Lego Sorting/logs/"` + `~/run_pure.log`.
Pass = 8/10. Under 8: try checkpoint 015000 / 020000 (serve it, change the path), then DAgger round 1.
