# Train the first TWO-ARM container model (recovery: shifted container -> back on the mark), 9 Dec 2026

One model drives both arms (14 numbers in and out) and sees all 3 cameras (head, left wrist, right wrist). It is the
first trial of the whole chain: convert -> train -> serve -> robot. Takes: the 5 recoveries from the 9 Dec morning
(111720, 112150, 112510, 112943, 113105) + the 12 new ones (`container_demos\recovery_1209pm`) = **17** if all pass.
Left out on purpose: 113334 (carry-away) and 113439 (turn-back) - transitions with the same sentence - and the 2
tryouts. Recording rules: the Claude doc "Container Recovery Recording Rules".

New files (ours, the teacher's are untouched):
- `tools/convert_dual14_dataset.py`: checks every take, then makes the two-arm dataset (`--check-only` on the laptop).
- `tools/train_dual_duplo.py`: the training command (14 numbers, camera1-3, starts from the plain SmolVLA base).
- `rtc/duplo_server_dual.py`: serves the model on port 8015 (14 numbers, 3 cameras).
Laptop tests: `tests/test_convert_dual14.py`, `tests/test_train_dual.py`, `tests/test_server_dual.py`.

## 1. Laptop: check the new takes, then pack (PowerShell)
```powershell
cd "C:\intern\Lego Sorting\tools"; python convert_dual14_dataset.py --raw "C:\intern\Lego Sorting\container_demos\recovery_1209pm" --check-only
```
FAIL takes are left out by the converter anyway. Then pack the takes and the tools:
```powershell
cd "C:\intern\Lego Sorting"; $m = "task_container_to_mark_left"; tar -cf upload\container_dual_20261209.tar -C container_demos "$m/zc0_touch_20261209_111720_suzhou2_001" "$m/zc0_touch_20261209_112150_suzhou2_001" "$m/zc0_touch_20261209_112510_suzhou2_001" "$m/zc0_touch_20261209_112943_suzhou2_001" "$m/zc0_touch_20261209_113105_suzhou2_001" recovery_1209pm; tar -cf upload\dual_tools.tar -C tools convert_dual14_dataset.py train_dual_duplo.py -C ..\rtc duplo_server_dual.py; dir upload\container_dual_20261209.tar, upload\dual_tools.tar
```

## 2. Upload
Google Cloud page -> Cloud Storage -> `vla-duplo-data` -> Upload files: `container_dual_20261209.tar` and `dual_tools.tar`.

## 3. VM: copy in, unpack, count the takes (VM browser SSH window)
```bash
mkdir -p ~/dual/raw && cd ~/dual && for f in container_dual_20261209.tar dual_tools.tar; do gcloud storage cp gs://vla-duplo-data/$f .; done && tar -xf container_dual_20261209.tar -C raw && tar -xf dual_tools.tar && cp duplo_server_dual.py ~/ && find raw -name data.json | wc -l && ls -d ~/smolvla/models/smolvla_base
```
It prints the number of takes (17 if all came) and the base model's folder. "No such file" for the base: tell Claude
(`ls ~/smolvla/models/`).

**10 Dec, what really happened:** 17 takes came. There was NO base on the VM (every earlier model started from our
own checkpoints), so it was downloaded once (915 MB):
```bash
source ~/miniforge3/bin/activate smolvla && hf download lerobot/smolvla_base --local-dir ~/smolvla/models/smolvla_base
```
The disk was 99% full (3.3 GB free): `duplo_v2_10k` and `right3_rtc_15k_b` were copied to `gs://vla-duplo-data/models/`
(sizes checked) and deleted on the VM, plus the unpacked tar -> 24 GB free. Convert: 17 kept (17 WARN "not still"),
11 509 frames. Training started 10 Dec: 20 000 steps, batch 8, save every 5 000.

## 4. VM: disk space (17 takes ~ 11 000 frames x 3 photos: a few GB)
```bash
df -h ~
```

## 5. VM: convert (inside tmux)
```bash
tmux new -A -s train
```
```bash
source ~/miniforge3/bin/activate smolvla && cd ~/smolvla && python ~/dual/convert_dual14_dataset.py --raw ~/dual/raw --out ~/smolvla/data/container_dual/train --repo-id local/container_dual --report ~/dual/checks.json
```
It lists every take (OK / WARN / FAIL), then ends with `Converted N episodes / ... frames`. **N** goes into step 6.

## 6. VM: train (same tmux)
Dry run first (prints the command: 14 numbers, camera1-3, `smolvla_base`):
```bash
export SMOLVLA_PROJECT_ROOT=~/smolvla SMOLVLA_DATASET_ROOT=~/smolvla/data/container_dual/train && python ~/dual/train_dual_duplo.py --episodes N --steps 20000 --batch-size 8 --save-freq 5000 --output-dir ~/smolvla/outputs/container_dual_20k --dry-run
```
Real run:
```bash
python ~/dual/train_dual_duplo.py --episodes N --steps 20000 --batch-size 8 --save-freq 5000 --output-dir ~/smolvla/outputs/container_dual_20k 2>&1 | tee ~/train_container_dual.log
```
Ctrl+B then D leaves tmux. Time of the first checkpoint (gives the total time):
```bash
ls -la --time-style=+%H:%M ~/smolvla/outputs/container_dual_20k/checkpoints/
```
If the VM stopped (Spot), resume:
```bash
source ~/miniforge3/bin/activate smolvla && cd ~/smolvla && export HF_HOME=~/smolvla/.hf_cache && lerobot-train --config_path=$(ls -d ~/smolvla/outputs/container_dual_20k/checkpoints/0* | tail -1)/pretrained_model/train_config.json --resume=true
```

## 7. VM: back up, then serve on 8015
```bash
gcloud storage cp -r ~/smolvla/outputs/container_dual_20k gs://vla-duplo-data/models/
```
```bash
source ~/miniforge3/bin/activate smolvla && cd ~/smolvla && python ~/duplo_server_dual.py --checkpoint ~/smolvla/outputs/container_dual_20k/checkpoints/020000/pretrained_model --host 0.0.0.0 --port 8015 --seed-mode fixed --offline --calm
```
Once, in the Google Cloud page: firewall rule `allow-robot-8011` -> add `tcp:8015`. Then from the robot:
```bash
curl -s --max-time 5 http://<VM_IP>:8015/health | head -c 300; echo
```
It should say `"schema": "station_lite_smolvla_dual14_v1"` and `"action_dim": 14`.

## 8. Robot test (10 Dec: the two-arm client is built: `tools/duplo_dual_client.py`)
What it does: reads both arms + the 3 cameras, asks the model on 8015, checks every target for BOTH arms (recordings'
box, start gap, teacher's IK + joint limits, hands follow within 3 cm, fingertips' distance while holding within 60 mm),
moves both together; one arm refused = neither moves. Done = held, let go, both hands up -> straight up -> Home.
Stopped while holding = it asks you before Home. Logs: `~/smolvla/logs/dual/dual_<time>/`.
Laptop test: `python tests/test_dual_client.py` (fake robot + model; also replays the 17 recordings: 17/17 pass).

1. Laptop: copy the code (the dashboard can stay off): `& "C:\intern\Lego Sorting\scripts\duplo.ps1" copy`
2. Robot: nothing else on the arms (must print nothing): `pgrep -af "duplo_panel|duplo_client|duplo_container_move"`
3. Robot: both arms Home, the container shifted like in the recordings (max 4 cm right), nothing else on the table.
   Check only (one look, one model reply, every check; NOTHING moves):
```bash
source ~/miniforge3/bin/activate lumosteleop && cd ~/smolvla && export PYTHONPATH="$HOME/startouch_sdk/interface_py:/home/lumos/lumosteleop/.app/runtime:${PYTHONPATH:-}" && python -B src/duplo_dual_client.py --server http://<VM_IP>:8015 --check
```
4. Real run, slow (0.3 = 30 % of recording speed), hand on the e-stop; it asks `go`:
```bash
python -B src/duplo_dual_client.py --server http://<VM_IP>:8015 --speed 0.3
```
5. Laptop: copy the logs: `scp -r lumos@192.168.0.101:~/smolvla/logs/dual "C:\intern\Lego Sorting\logs\dual"`, then tell Claude "check".
Not yet: the dashboard's Container button calling it (after it works alone).

(before 10 Dec this section said: "Not built yet: the robot-side two-arm client")

## 9. Model grips, code carries (10 Dec pm: `tools/duplo_container_hybrid.py`, add-on)

Why: runs 2-5 the model's hands let go within 2-11 mm of the recordings' spot, but the box ended 2-4 cm off (run 5:
the fingers slid along the walls). Now the model only reaches + grips (its chunk is cut a few steps after both
grippers close, hands held still); the code carries both hands as one rigid piece by the box's shift + turn (head
camera before the grip -> the mark): lift 4.5 cm, one flowing glide, slow landing, open, up 10 cm (8 / 6 if 10 is not
possible), Home; then the camera check fixes it once if > 8 mm / 2.5 deg off. Where the box can start: tools/reach/
reach_map.png (up to ~20 cm left at any angle up to +-30 deg; ~30 cm left only nearly straight).

Laptop test `tools/tests/test_hybrid.py`: 17/17 recordings gripped (replayed) + carried rigidly on the URDF arms.

Robot (VM server on 8015 as in section 8; laptop `duplo.ps1 copy`; nothing else on the arms):

    python -B src/duplo_container_hybrid.py --server http://<VM_IP>:8015

Defaults: model part `--speed 0.5 --exec-steps 40`, carry `--carry-slow 1.0` (2.0 = slower). `--no-code-fix` skips the
check. Logs: `~/smolvla/logs/dual/hybrid_<time>/` (chunks, grip.json, carry.json).

### 9b. Check with the hands up (10 Dec ~15:30, add-on)
After letting go the hands stay 10 cm up and the head camera looks right there (recordings: it sees the outline
normally then). Within `--fix-mm 15` / `--fix-deg 2.5` = done, Home. Further = the code mover's move straight from the
hands-up pose (no Home), look again (`--fixes 1`), then Home. At Home one more look is printed for comparison.
Not seen with the hands up = Home and the old check. `--look-at-home` = the old way; `--fix-mm 8` = the old limit.
Also: `--near-mm 10 --near-deg 3` (our IK rule: a pose the arm can only nearly reach is accepted if it misses by
<= 10 mm / 3 deg; limits + steps still checked; 0 = exact only).

### 9c. Code grip on the wall middles + no stops (10 Dec ~16:00, add-ons)
* Code grip (default; `--model-closes` = before): the model only brings the hands near. The moment its plan starts
  closing (both gripper targets < 60 mm) it is cut; the head camera looks again (the hands are open + still); the code
  puts both fingertips on the exact MIDDLE of each end wall (via 3 cm above), closes (quick + slow squeeze), checks
  both hold, then the rigid carry. 15:34 run: the model's fingertips were 19 / 54 mm off the middle. Replay of the 17
  takes: model left them 1-54 mm off, code put them at 0, all 17 carried.
* No stops (default; `--no-prefetch` = before): 0.8 s before each model plan ends, the next is asked for; the passed
  steps are dropped, the first 8 cross-faded from the old plan; arms go straight on. Late / > 20 mm from the hands =
  stop and look again (prints `[PREFETCH n] miss`).

### 9d. End of 10 Dec - WORKING (user: "pretty damn good")
16:38 run: model near -> code grip on wall middles -> carry -> placed, check in place. Snapshot of every file that
works: `_archive/2026-12-10/WORKING_end_of_day_1640/`. Defaults now: speed 0.5, exec 40 (prefetch: ~30 real steps),
near-mm 10, near-max-cm 15, fix-mm 15, fix-deg 1.5, code grip on, prefetch on, pieces joined.
Open for 11 Dec: (1) still a little jerky; (2) the model always takes the LEFT hand ~8 cm too far from the robot
(16:38: +79 mm, right +19 mm) before the code pulls it to the wall middle - its habit from the recordings.

### 9e. 11 Dec: fewer jerks, no dip into the box (add-ons)
User (video 11:04): three big jerks on the way to the box; the hands overshoot the wall middle then re-fix.
* Ease jumps (default; `--no-ease-jumps` = before): the model's first plan stands still 7 steps then jumps 41 mm in one
  step (16:38 log). On the CHECKED joint waypoints that jump is spread over the still steps (cosine), same timing.
* Early takeover (default; `--no-early-takeover` = before): as soon as BOTH fingertips are within 6 cm (top view) of
  their wall middles, the code takes over and goes straight onto them (via 3 cm above). 16:38 plans: that point came at
  plan 1 instead of plan 6. Replay of 17 takes: model part 2-5 plans (was 5-8), all 17 gripped on the middles + carried.

### 9f. 14 Dec: high takeover + clean second look (add-on, default; `--no-high-look` = before)
User (run 143331): "grip not centred", "arms reach too far, code take over faster". That run: the second look was
"not seen clearly" (hands low over the box) so the grip used the first look; box ended 9 mm off; the model's left hand
was 109 mm from its wall when it started closing (the 6 cm early takeover never came).
* The code takes over once BOTH fingertips are within 15 cm (top view) of the wall middles (17 takes: steps 46-87 of
  183-319, hands still 24-32 cm up) -> `[TAKEOVER HIGH]`.
* Both hands go 10 cm over the first look's wall middles (8 / 6 cm if 10 is not reachable) -> `[BOX MOVE] up over the
  walls to look`, the head camera looks again from there (`[CODE GRIP] second look ...`), then via 3 cm above down onto
  the middles of THAT look, close, carry as before.
* Tests: `tests/test_hybrid.py` 17/17 placed (wall middle +-0 mm), `tests/test_high_look.py` (grip follows the second
  look; not seen = first look; switch off = before). Snapshot `_archive/2026-12-14/WORKING_high_look/`. NOT robot-run.
Robot: `python -B src/duplo_container_hybrid.py --server http://<VM_IP>:8015 --no-ease-jumps --no-early-takeover`
