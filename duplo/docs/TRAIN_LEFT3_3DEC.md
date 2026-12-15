# Train the 3-colour LEFT model (3 Dec 2026)

One left-arm model for all three colours: 30 yellow (middle box, 1 Dec) + 30 teal (right box) + 30 red (left box),
**each demo with its own sentence** (`convert_left_only_dataset.py --own-sentence`). Start from `yellow_left_30k`
(030000), 45k steps (~9-10 passes over the 90 demos), checkpoint every 5k. New model: `left3_45k`.

Training GPU: **NVIDIA L4 x1** on `vla-instance` (Spot, 4-hour limit: expect one resume). An A100 40GB was tried
first but the project's A100 quota in asia-southeast1 is 0 ("Quota 'NVIDIA_A100_GPUS' exceeded. Limit: 0.0"); the VM was
switched back to the L4. The commands are the same on any GPU VM.

Uploads (laptop `C:\intern\Lego Sorting\upload\`): `teal_left_20261203.tar` (2.0 GB), `red_left_20261203.tar`
(2.0 GB), `left3_tools.tar` (converter + trainer + 90-row manifest `left_colour_manifest.csv`). The yellow takes are
already on the VM in `~/slice/20261201/` (from 1 Dec; also in the snapshot).

## 1. Laptop: upload to the bucket
Google Cloud page -> Cloud Storage -> `vla-duplo-data` -> Upload files: the two tars + `left3_tools.tar`
(skip any already uploaded).

## 2. VM: copy in, unpack, link the raw folders
```bash
mkdir -p ~/leftc/colour ~/leftc/raw && cd ~/leftc && for f in teal_left_20261203.tar red_left_20261203.tar left3_tools.tar; do [ -f $f ] || gcloud storage cp gs://vla-duplo-data/$f .; done && tar -xf teal_left_20261203.tar -C colour && tar -xf red_left_20261203.tar -C colour && tar -xf left3_tools.tar && ln -sfn ~/slice raw/yellow && ln -sfn ~/leftc/colour raw/colour && ls raw/yellow/20261201/task_duplo_yellow_middle_left | wc -l && ls raw/colour/20261203/*/ | grep -c zc0
```
Should print **30** and **60**. If the first is not 30, the yellow takes are missing: `gcloud storage cp gs://vla-duplo-data/yellow_slice_20261201.tar ~/slice/ && tar -xf ~/slice/yellow_slice_20261201.tar -C ~/slice`.

## 3. VM: disk space (about 45 GB needed: ~21 GB dataset + ~21 GB cache)
```bash
df -h ~
```
Under ~50 GB free: clear the rebuildable cache first (it only holds unpacked copies of old datasets):
```bash
rm -rf ~/smolvla/.hf_cache/datasets && df -h ~
```

## 4. VM: convert (about 20-30 min, run inside tmux)
```bash
tmux new -A -s train
```
```bash
source ~/miniforge3/bin/activate smolvla && cd ~/smolvla && python ~/leftc/left3_tools/convert_left_only_dataset.py --manifest ~/leftc/left3_tools/left_colour_manifest.csv --raw ~/leftc/raw --split train --out ~/smolvla/data/left3_90/train --repo-id local/left3_90 --expect 90 --own-sentence
```
Ends with `Converted 90 train episodes / ... frames`. Check the 3 sentences are in:
```bash
python -c "import json; print(json.load(open('$HOME/smolvla/data/left3_90/train/station_lite_provenance.json'))['task_text'])"
```
Should list the 3 sentences (yellow middle, teal right, red left).

## 5. VM: train (inside the same tmux)
Dry run first (prints the command only):
```bash
export SMOLVLA_PROJECT_ROOT=~/smolvla SMOLVLA_DATASET_ROOT=~/smolvla/data/left3_90/train SMOLVLA_BASE_SNAPSHOT=~/smolvla/outputs/yellow_left_30k/checkpoints/030000/pretrained_model && python ~/leftc/left3_tools/train_left_duplo.py --episodes 90 --steps 45000 --batch-size 8 --save-freq 5000 --output-dir ~/smolvla/outputs/left3_45k --dry-run
```
Then the real run:
```bash
python ~/leftc/left3_tools/train_left_duplo.py --episodes 90 --steps 45000 --batch-size 8 --save-freq 5000 --output-dir ~/smolvla/outputs/left3_45k 2>&1 | tee ~/train_left3.log
```
Leave tmux: Ctrl+B then D. **Write down the time of the first checkpoints** (training speed):
```bash
ls -la --time-style=+%H:%M ~/smolvla/outputs/left3_45k/checkpoints/
```

**If the VM stopped** (Spot), start it and resume:
```bash
source ~/miniforge3/bin/activate smolvla && cd ~/smolvla && export HF_HOME=~/smolvla/.hf_cache && lerobot-train --config_path=$(ls -d ~/smolvla/outputs/left3_45k/checkpoints/0* | tail -1)/pretrained_model/train_config.json --resume=true
```

## 6. Done: back up the model, then stop the VM when you no longer need it
```bash
ls ~/smolvla/outputs/left3_45k/checkpoints/ && gcloud storage cp -r ~/smolvla/outputs/left3_45k gs://vla-duplo-data/models/
```
(Only needed when training ran on another VM: fetch it on `vla-instance` with
`gcloud storage cp -r gs://vla-duplo-data/models/left3_45k ~/smolvla/outputs/`.)

## 7. Serve + test (next day)
VM (normal one):
```bash
tmux kill-session -t left 2>/dev/null; tmux new -d -s left "bash -lc 'source ~/miniforge3/bin/activate smolvla && cd ~/smolvla && export HF_HOME=~/smolvla/.hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && python src/station_lite_smolvla_right7_server.py --checkpoint ~/smolvla/outputs/left3_45k/checkpoints/045000/pretrained_model --host 0.0.0.0 --port 8012 --seed 42 --seed-mode fixed --offline --no-verify-env 2>&1 | tee ~/server_left.log'"
```
Robot (copy the new `duplo_client.py` first), the standard command + `--colour-sentence`; `--target-color` is
`yellow`, `blue` (= teal) or `red`:
```bash
python3 -B src/duplo_client.py --server http://<VM_IP>:8012 --expected-checkpoint "/home/<VM_USER>/smolvla/outputs/left3_45k/checkpoints/045000/pretrained_model" --arm left --target-color red --colour-sentence --vla-led --model-drop --no-code-takeoff --max-approach-chunks 14 --model-close --no-finger-check --confirm-clear --confirm-exit-home --speed 0.3 --blend-overlap 12 --exec-steps 25 --log-dir ./logs/left3_$(date +%m%d_%H%M%S) 2>&1 | tee -a ~/run_combo.log
```
The robot prints `[WARN] --task differs from the server's training task`: expected (the server's health check names
its old fixed sentence; the request's sentence is what the model gets). `--colour-sentence` also moves the left
midline guard to y = -0.395 so the left arm may reach the right box (teal demos go to y -0.385).
About 10 runs per colour; compare yellow with the 13/13 of 3 Dec.
