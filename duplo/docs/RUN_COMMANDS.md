# DUPLO Sorter: run commands (cheat sheet)

Last updated 15 Dec 2026 (`duplo-v0.3`). Three machines: the **laptop** (PowerShell), the **VM** (browser SSH from the
Google Cloud page; prompt `<VM_USER>@vla-instance`), the **robot** (prompt `lumos@ido`).
Only one program may hold the arms at a time: stop any running panel (Ctrl+C) before starting another
or before a standalone pick (`pgrep -af "duplo_panel|duplo_client"`).

## ONE COMMAND (10 Dec): after the VM models are up
1. **VM** (Google Cloud page: start `vla-instance`, wait ~2 min, browser SSH):
   `DUPLO_CALM=boxright,boxleft bash ~/start_models.sh all`  (or let the VM do it at boot, see below)
2. **Laptop** PowerShell, that is all:
   `& "C:\intern\Lego Sorting\scripts\duplo.ps1" go`
   It copies the code, opens ONE robot window (tunnel + `start_duplo.sh all` with HOLD_STILL, BOX_SPEED 0.3, RISE,
   SKIP_HOME, inside tmux `duplo` so a dropped connection does not stop a moving arm), then opens the dashboard.
   Answer the questions in the robot window (password, `yes` to stop an old panel, Home). Ctrl+C there stops it.
   Arm Home after every brick instead: `& "C:\intern\Lego Sorting\scripts\duplo.ps1" go -GoHome`
3. **After:** `& "C:\intern\Lego Sorting\scripts\duplo.ps1" logs`, Ctrl+C in the robot window, stop the VM.

**VM step by itself at boot (optional, once):** Google Cloud page, vla-instance, Edit, Metadata, `startup-script`:
```
#!/bin/bash
sudo -u <VM_USER> -i env DUPLO_CALM=boxright,boxleft bash /home/<VM_USER>/start_models.sh all > /home/<VM_USER>/start_models_boot.log 2>&1
```
Then starting the VM is enough (check `tail ~/start_models_boot.log`). Not tried yet.
`go` is new on 10 Dec and not yet run on the robot; if it acts up, the by-hand start below is the one that works.
Old `go`-less scripts: `_archive/2026-12-10/before_go/`.

## 14 Dec: what changed (robot-tested 11:36, user: "working well")
Done one at a time on top of the morning code (a bigger set of changes made it worse and was undone).
Snapshot of every working file: `_archive/2026-12-14/WORKING_1145/`.
1. **Camera zoom is live** (dashboard page only): click a camera, the big view keeps moving.
2. **No Home trip when you add a brick** (`tools/duplo_bridge.py`, container mode with skip-Home):
   - `[SKIP HOME] fresh look at the drop: N brick(s)`: the head camera looks again when the gripper opens, so a
     brick put down during the pick counts (`DROP_FRESH_LOOK`).
   - Only when the table is EMPTY: `[SKIP HOME] table empty: ... waits ... up to 5 s`. A brick on that arm's side
     (2 looks) -> straight there; other side / Pause / nothing -> Home (`EMPTY_WAIT_S = 5`, 0 = off; 15 tried).
3. **Shifted brick leaves its old spot on the map** (`MAP_SHIFT_REPLACE`): `[MAP] red_L9 -> red_L8: the brick was
   moved`. Works while the map updates; during a pick the map is frozen as before. Built after the 11:36 run:
   NOT yet seen on the robot.
3b. **Map follows the arm's look-again** (`MAP_FOLLOW_MOVED`, built after the robot showed 3 was not enough): when a
   pick ends with "brick moved", the arm goes up and the head camera looks again; the map takes the new spot from
   that look and drops the old one at once: `[MAP] brick moved: red_L9 -> red_L8 (from the look after the arm went
   up)`. Only within ~3 cells of where it was (`MAP_FOLLOW_PX = 48`). NOT yet seen on the robot.
   Snapshot: `_archive/2026-12-14/WORKING_map_follow/`; before it: `_archive/2026-12-14/before_map_follow_moved/`.
3c. **Arm found nothing -> dashboard drops that brick** (`MAP_DROP_CHECKED`, user's idea 14 Dec pm): a pick that ends
   with "brick moved" (the arm checked, the brick was not there) takes that brick off the map at once:
   `[MAP] the arm found nothing at teal_L7: off the map`. The next look shows where it is now (3b, now with no tile
   limit). Two shifts in a row = still one brick. Dashboard map only; the arm's moves are unchanged.
   NOT yet seen on the robot. Snapshot `_archive/2026-12-14/WORKING_map_drop/`.
   Logs: run `duplo.ps1 logs` BEFORE starting again (a new start wipes run_panel.log).
3d. **ARM change (user OK'd): follow a brick the wrist sees** (`tools/duplo_client.py`, `AIM_FOLLOW_MAX_M = 0.15`,
   `--no-aim-follow` = before). Shifted while the hand centres over it: the wrist sees it 6-15 cm away -> once per
   pick the hand moves over it at hover height and lines up (`[AIM FOLLOW] the wrist sees the brick 92 mm away`)
   instead of `too large to trust` -> up, Home, look again. Not seen / > 15 cm / shifted again = as before.
   NOT yet seen on the robot. Snapshot `_archive/2026-12-14/WORKING_aim_follow/`, before: `before_aim_follow/`.
3e. **Map: old spot dropped the moment the arm finds nothing** (user 14 Dec pm). The arm tells the bridge `moved` as it
   gives up, the bridge drops the old map spot right then (before the Home trip). Display only. Snapshot
   `_archive/2026-12-14/WORKING_drop_at_once/`, before: `before_drop_at_once/`.
   Run 132540 also showed: (a) the wrist only looks for the brick within 150 px of the grip point
   (WRIST_MAX_DIST_PX), so a brick 174/249 px away counts as "not seen" and AIM FOLLOW never starts;
   (b) yellow L7 retried 3x because the finger check took the red SP logo beside L7 for a red brick. NOT changed.
3f. **ARM: AIM FOLLOW also finds a brick at the edge of the wrist picture** (user: "if the wrist sees it, can't it
   just go pick it"). Small search finds nothing -> `duplo_aim.detect_pieces_wide` looks at the whole picture, keeps
   the nearest brick of the colour ON THE GRID (`on_grid`: logo, container left out) within 15 cm, follows it once.
   Real photos of run 132540: teal 99 mm, yellow 144 mm -> both followed; red logo -> ignored. `--no-aim-follow` =
   before. Snapshot `WORKING_wide_follow/`, before: `before_wide_follow/`. NOT robot-run.
3g. **Map follows the arm's AIM FOLLOW** (user video 13:48: L1 -> M3 shift, L1 stayed green beside M3, M3 stayed ~20 s
   after the place). When the hand follows a shifted brick, the client calls `ON_AIM_FOLLOW(xy)` (display only, arm does
   not wait); the bridge drops the old spot at once, shows the brick (green) in the cell the hand is over, and drops
   that spot when the brick is placed. Log: `[MAP] the hand followed the brick to M3: shown there`.
   Snapshot `WORKING_follow_map/`, before: `before_follow_map/`. NOT robot-run.
3h. **Map: hand up empty -> every spot of that pick goes** (user 14 Dec 14:09: "once you lift your hand or it doesn't
   grip anything, just remove the original position"; run 140624: head camera added M1, the follow made M2 -> two
   yellows, neither dropped after the aim was lost). Now: the follow uses the spot the head camera already added
   (within 8 cm) instead of a second one; when the hand goes up empty (moved / aim lost / closed on nothing) the
   start spot, the followed spot and same-colour bricks added during that pick all leave the map; the next look
   shows where it really is. Start-up line: `[MAP] code of 14 Dec 14:20+`. Snapshot `WORKING_drop_on_lift/`.
   Start by hand on the robot? Run `duplo.ps1 copy` first, or the robot keeps the old code.
4. The `.sh` scripts had Windows line endings (`syntax error near unexpected token newline`); `duplo.ps1 copy`/`go`
   now fixes that before every copy.
Tests (from tools): `python tests/test_drop_look.py`, `python tests/test_map_shift.py`, `python tests/test_skip_home.py`.

## THE WAY TO START (9 Dec): by hand, 3 machines - works well on the robot
The double-click start (`Start DUPLO.cmd` etc.) did not set every switch, so it is moved to
`_archive/2026-12-09/one_click_start/`. Do not use it.

1. **VM** (Google Cloud page: start `vla-instance`, wait ~2 min, browser SSH):
   `DUPLO_CALM=boxright,boxleft bash ~/start_models.sh all`  (models not starting: `nvidia-smi`, `uname -r` = kernel pin)
2. **Robot** (`lumos@ido`): nothing may hold the arms, this must print nothing:
   `pgrep -af "duplo_panel|duplo_client|duplo_container_move"`
   then: `DUPLO_HOLD_STILL=1 DUPLO_BOX_SPEED=0.3 DUPLO_RISE=1 DUPLO_SKIP_HOME=1 bash ~/smolvla/src/start_duplo.sh all`
   (leave out `DUPLO_SKIP_HOME=1` = the arm goes Home after every brick instead of straight to its next one)
3. **Laptop** PowerShell: `& "C:\intern\Lego Sorting\scripts\duplo.ps1" open`  (copies the code, tunnel, opens the page)
4. **After:** `& "C:\intern\Lego Sorting\scripts\duplo.ps1" logs`, Ctrl+C on the robot, stop the VM.

### One dashboard (7 Dec): what the Cork pad | Container button does
- Setup, once: upload the new `start_models.sh` to the VM; firewall rule `allow-robot-8011` -> `tcp:8011,8012,8013,8014`.
- Starts in cork-pad mode (speed 0.25). Container mode: right3_45k on 8013, left3_45k on 8014, speed 0.3 (`DUPLO_BOX_SPEED`).
- Only between batches, both arms at Home, from the browser in control. Start and Home are refused during a switch.
- To Container: checks the models, then the head camera looks for the container (`tools/duplo_container.py`; on its mark =
  within 15 mm and 5 deg of where it was in the 150 box recordings, first values). Off or missing: the page says how far
  and waits for a person. The arms do NOT move it yet (`duplo_bridge._shift_container`, still to be built / trained).
- Back to Cork pad: only waits until the container is off the mark and the grids.
- One colour = every brick of that colour; Colour order = all of the first colour, then the next (7 Dec; before: one of each). Both modes.
- Queue (7 Dec): the brick being picked stays #1 until it is placed; a brick dropped meanwhile waits behind it. The colour
  buttons still switch before the grip. Back to the old way: `_archive/2026-12-07/before_queue_lock/`.
- Typing: `pick teal M1` = only that brick; `pick teal M1 then clear the table` = that one first, then the rest.
- 8 Dec, off unless set: `DUPLO_HOLD_STILL=1` = the hand stays on the centred spot until the fingers are shut. Full command (robot):
  `DUPLO_HOLD_STILL=1 DUPLO_BOX_SPEED=0.3 DUPLO_RISE=1 DUPLO_SKIP_HOME=1 bash ~/smolvla/src/start_duplo.sh all`
- Try it without a robot: `python tools/dev/run_panel_mock_local.py 28 --switch`, then http://127.0.0.1:8197.
- Tests: `tests/test_container.py`, `tests/test_switch_mode.py`. The old one-mode commands still work as before.

## The short way: 3 commands (scripts in `C:\intern\Lego Sorting\scripts`)

**One-time setup:** put `start_models.sh` on the VM: in the VM's browser SSH window click
**Upload file** (top right) and choose `C:\intern\Lego Sorting\scripts\start_models.sh`.
(The robot script is copied by `duplo.ps1` every time, nothing to set up there.)

Every session (start the VM in the Google Cloud page first, wait ~2 min):

| # | Where | Command |
|---|---|---|
| 1 | VM | `bash ~/start_models.sh` (both models; or `right` / `left`) |
| 2 | Laptop | `& "C:\intern\Lego Sorting\scripts\duplo.ps1" open` (copies code, tunnel, opens the browser when ready) |
| 3 | Robot | `bash ~/smolvla/src/start_duplo.sh both` (or `right` / `left` / `mock`) |

After the run: `& "C:\intern\Lego Sorting\scripts\duplo.ps1" logs`. Then Ctrl+C on the robot, stop the VM.
If Windows blocks the script: `powershell -ExecutionPolicy Bypass -File "C:\intern\Lego Sorting\scripts\duplo.ps1" open`.

**Optional: the VM starts our models by itself at boot.** In the Google Cloud page: VM instances, vla-instance,
Edit, Metadata, `startup-script`, replace its text with:
```
#!/bin/bash
sudo -u <VM_USER> -i bash /home/<VM_USER>/start_models.sh all > /home/<VM_USER>/start_models_boot.log 2>&1
```
Then step 1 is not needed any more (check with `tail ~/start_models_boot.log` on the VM).

---
# The long way (what the scripts do), for when something needs checking by hand

## 0. Laptop: copy the latest code to the robot
```powershell
scp "C:/intern/Lego Sorting/tools/duplo_dashboard.html" "C:/intern/Lego Sorting/tools/duplo_panel.py" "C:/intern/Lego Sorting/tools/duplo_bridge.py" "C:/intern/Lego Sorting/tools/duplo_client.py" "C:/intern/Lego Sorting/tools/duplo_aim.py" "C:/intern/Lego Sorting/tools/duplo_recognize.py" "C:/intern/Lego Sorting/tools/duplo_detect.py" lumos@192.168.0.101:~/smolvla/src/
```

## 1. VM: start the models (start the VM in the Google Cloud page first, wait ~2 min)
```bash
tmux kill-session -t server
tmux new -A -s right
source ~/miniforge3/bin/activate smolvla && cd ~/smolvla && export HF_HOME=~/smolvla/.hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && python src/station_lite_smolvla_right7_server.py --checkpoint ~/smolvla/outputs/duplo_right7_10k/checkpoints/010000/pretrained_model --host 0.0.0.0 --port 8011 --seed 42 --seed-mode fixed --offline --no-verify-env
```
Ctrl+B then D to leave it running. Left model (needs firewall rule `allow-robot-8011` = `tcp:8011,8012`):
```bash
tmux new -A -s left
source ~/miniforge3/bin/activate smolvla && cd ~/smolvla && export HF_HOME=~/smolvla/.hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && python src/station_lite_smolvla_right7_server.py --checkpoint ~/smolvla/outputs/duplo_left_10k/checkpoints/010000/pretrained_model --host 0.0.0.0 --port 8012 --seed 42 --seed-mode fixed --offline --no-verify-env
```

## 2. Robot: cameras (only if `pgrep -fc start_xr_img_server` prints 0)
```bash
conda activate lumosteleop && cd ~/lumosteleop && ./lumosteleop image-server
```

## 3. Robot: the dashboard (pick ONE)
```bash
cd ~/smolvla && export PYTHONPATH="$HOME/startouch_sdk/interface_py:/home/lumos/lumosteleop/.app/runtime:$PYTHONPATH"
```
Mock (no motion):
```bash
python3 -B src/duplo_panel.py --mode mock --port 8096 2>&1 | tee ~/run_panel.log
```
Right arm:
```bash
python3 -B src/duplo_panel.py --mode live --port 8096 --right-server http://<VM_IP>:8011 --right-checkpoint "/home/<VM_USER>/smolvla/outputs/duplo_right7_10k/checkpoints/010000/pretrained_model" --confirm-startup-home --confirm-exit-home 2>&1 | tee ~/run_panel.log
```
Left arm:
```bash
python3 -B src/duplo_panel.py --mode live --port 8096 --left-server http://<VM_IP>:8012 --left-checkpoint "/home/<VM_USER>/smolvla/outputs/duplo_left_10k/checkpoints/010000/pretrained_model" --confirm-startup-home --confirm-exit-home 2>&1 | tee ~/run_panel.log
```
Both arms:
```bash
python3 -B src/duplo_panel.py --mode live --port 8096 --right-server http://<VM_IP>:8011 --right-checkpoint "/home/<VM_USER>/smolvla/outputs/duplo_right7_10k/checkpoints/010000/pretrained_model" --left-server http://<VM_IP>:8012 --left-checkpoint "/home/<VM_USER>/smolvla/outputs/duplo_left_10k/checkpoints/010000/pretrained_model" --confirm-startup-home --confirm-exit-home 2>&1 | tee ~/run_panel.log
```

## 4. Laptop: open it
```powershell
ssh -N -L 8096:127.0.0.1:8096 lumos@192.168.0.101
```
(prints nothing = working). Browser: **http://127.0.0.1:8096** (our page) or http://127.0.0.1:8096/classic (teacher's page).
Start session, choose what to do, Start. Keep the tab in front.

## 5. Laptop: copy the logs
```powershell
$d = ssh lumos@192.168.0.101 "ls -td ~/smolvla/logs/duplo_panel_* | head -1"; scp -r "lumos@192.168.0.101:$d" "C:/intern/Lego Sorting/logs"
scp "lumos@192.168.0.101:~/run_panel.log" "C:/intern/Lego Sorting/logs"
```

## 6. One pick without the dashboard (dashboard stopped first)
Left safety check, no motion: `python3 src/duplo_client.py --server http://<VM_IP>:8012 --expected-checkpoint "/home/<VM_USER>/smolvla/outputs/duplo_left_10k/checkpoints/010000/pretrained_model" --arm left --target-color yellow --vla-led --check`
Real pick: same with `--confirm-clear --confirm-exit-home --speed 0.25 --log-dir ./logs/left_$(date +%H%M%S) 2>&1 | tee ~/run_left.log` instead of `--check`.
Right: `--server http://<VM_IP>:8011`, the right checkpoint, no `--arm`.

## 7. When done
Ctrl+C the panel (the arm finishes its brick, then both go Home). Stop the VM in the Google Cloud page.

## Troubleshooting
| Message | Fix |
|---|---|
| `can't open file '/home/lumos/src/...'` | `cd ~/smolvla` first |
| `Address already in use` (8096) | an old panel runs: `pgrep -af duplo_panel`, `kill -INT <pid>` |
| `INVALID PARAM DATA` flood | two programs on the arms: stop the panel |
| `EnvironmentNameNotFound: smolvla` | that command is for the VM, not the robot |
| `/health` hangs | VM stopped, or firewall / robot public IP (`curl ifconfig.me`) |
| Models never come up, log says `CUDA GPU is required`, `nvidia-smi` fails | The VM booted a kernel without the NVIDIA driver (7 Dec: 1077). Pinned to 6.8.0-1074-gcp in `/etc/default/grub.d/99-duplo-kernel.cfg`; check `uname -r`. Do not run `apt upgrade` on the VM |
| Batch pauses, `controller_disconnect_timeout` | browser tab fell behind: keep it in front, Claim control |

---
# Added 27-30 Nov

## After every code change (laptop -> robot)
1. Laptop: `& "C:\intern\Lego Sorting\scripts\duplo.ps1" open` (copies all of `tools\` to `~/smolvla/src`)
2. Robot: Ctrl+C the running dashboard, then `bash ~/smolvla/src/start_duplo.sh both` (the old one keeps the old code)
3. Browser: F5 on http://127.0.0.1:8096

## Copy the logs (use these; `duplo.ps1 logs` fails)
```powershell
$d = ssh lumos@192.168.0.101 "ls -td ~/smolvla/logs/duplo_panel_* | head -1"; scp -r "lumos@192.168.0.101:$d" "C:/intern/Lego Sorting/logs"
```
```powershell
scp "lumos@192.168.0.101:~/run_panel.log" "C:/intern/Lego Sorting/logs"
```
The first line copies only the NEWEST run: copy after each run if you restart the dashboard in between.
What a run folder holds: `picks.csv` (who closed: `close_by`), `look_*_head.jpg`, `pick_NN_<arm>_<colour>/vla_grip_wrist.jpg`,
`map_debug/` (photo each time a brick left the map). Robot terminal lines worth reading: `[DUPLO OBSERVE ...] (room NN mm)`,
`[FINGER CHECK]`, `[DUPLO CROWDED]`, `[DUPLO SWITCH]`, `[DUPLO RELEASE CHECK]`.

## Is anything on the arms? (robot)
```bash
pgrep -af "duplo_panel|duplo_client|lumosteleop"; ~/lumosteleop/lumosteleop status; pgrep -fc start_xr_img_server
```
`collect state=FAILED` = the recording program crashed (arms fault). `device-http`, `camera_dashboard.py`, `image-server` are fine.

## Arms blinking red = fault (runbook 9.1, Lumos Stationlite\docs\station_lite_operation.md)
1. Hold both arms, e-stop in reach, Ctrl+C every program (check with the line above).
2. `sudo shutdown now`, wait ~30 s, controller power OFF, lights off, wait 10+ s, power ON.
3. Green flash then SOLID red = cleared. Still flashing = vendor fault: stop, send a video + `ip -details -statistics link show can0; ip -details -statistics link show can1; dmesg | tail -40`.

## Smoother motion switch (VM only, 7 Dec; robot: right arm, 2 bricks, smoother)
- Setup once: upload `rtc/duplo_server_calm.py` and `scripts/start_models.sh` to the VM home folder.
- On (container right model): `DUPLO_CALM=boxright bash ~/start_models.sh all`. Off: `bash ~/start_models.sh all`. Dashboard idle while switching.
- What and why: `rtc/README.md`.

## Less waiting in container mode (robot, 7 Dec, not robot-tested yet, off unless set)
- `DUPLO_RISE=1` hand leaves the box as soon as it let go; `DUPLO_SKIP_HOME=1` next brick for the same arm: straight to it; `DUPLO_BOX_SPEED=0.4` faster.
- Robot: `DUPLO_RISE=1 DUPLO_SKIP_HOME=1 bash ~/smolvla/src/start_duplo.sh all`. Old way: leave them out.
- Brick not seen from over the container: the hand moves aside, looks again, then goes Home and looks again. Other arm next, or last brick: Home.
- Test: `python tests/test_skip_home.py` (from tools). Backup: `_archive/2026-12-07/before_skip_home`.

## Teleop recording (robot; dashboard stopped first)
- Tasks: 12 = right arm, 13 = left grid, **14 = middle strip (`duplo_middle_left`, left arm)**, **15 = `duplo_yellow_middle_left`** (1 Dec: LEFT arm, yellow -> middle box on the pad, full-VLA slice; sentence "Put the yellow brick in the middle box.").
- Show only task lines (the file has vendor tokens): `grep -n -A3 "task_id: 1[2345]" ~/lumosteleop/configs/tasks.yml`
- Add a task (back up first, run once): `cp ~/lumosteleop/configs/tasks.yml ~/tasks.yml.bak_$(date +%Y%m%d_%H%M)` then
  `printf '\n- task_id: 15\n  task_str_id: <name>\n  task_prompt: <sentence>\n  description: <text>\n' >> ~/lumosteleop/configs/tasks.yml`
  and check `~/miniforge3/envs/lumosteleop/bin/python -c "import yaml; yaml.safe_load(open('/home/lumos/lumosteleop/configs/tasks.yml')); print('YAML OK')"`
- tmux: `tmux new -A -s rec`; cameras only if `pgrep -fc start_xr_img_server` = 0: `cd ~/lumosteleop && ./lumosteleop image-server`;
  Ctrl+B C: `cd ~/lumosteleop && ./lumosteleop collect <task>`
- Wrist camera LIVE: http://192.168.0.101:8080. Headset: `https://192.168.0.101:8012/?ws=wss://192.168.0.101:8012` -> Enter VR.
- After the first take: `ls ~/lumosteleop/data/$(date +%Y%m%d)/` shows the task's folder.
- Check each take: `~/miniforge3/envs/lumosteleop/bin/python ~/replay_work/6_tools/episode_tools.py check` (bad -> move to `~/lumosteleop/data_reject/`, redo the row); at the end `... episode_tools.py audit`.
- Copy a day's task folder: `scp -r lumos@192.168.0.101:~/lumosteleop/data/<YYYYMMDD>/<task folder> "C:/intern/Lumos Stationlite/duplo_demos/<YYYYMMDD>/<task folder>"`

## Choosing models (30 Nov)
- Left model with the middle strip (after training): VM `DUPLO_LEFT_MODEL=duplo_left84_10k bash ~/start_models.sh`,
  robot `DUPLO_LEFT_MODEL=duplo_left84_10k bash ~/smolvla/src/start_duplo.sh both`. Without the variable: the old model.
- Models on Modal (Victor's account): robot `DUPLO_RIGHT_URL=https://... DUPLO_LEFT_URL=https://... bash ~/smolvla/src/start_duplo.sh both` (docs/old/MODAL_30NOV.md; never deployed).
- VM keeps stopping (Spot + 4 h limit): docs/old/VM_UPGRADE_30NOV.md (Standard copy, same IP).

## Switches (start_duplo.sh passes the defaults; for a standalone `duplo_client.py` run)
`--no-finger-check` (finger-path check off), `--no-empty-retry` (closed on nothing: stop, as before 30 Nov), `--no-teacher-approach`, `--no-code-transport`, `--pick-mode aim`.

## Offline tests (laptop, from `C:\intern\Lego Sorting\tools`)
`python tests\test_exact_brick.py`, `python tests\test_pause.py`, `python tests\test_switch_midpick.py`,
`python tests\test_finger_check.py`, `python tests\test_empty_retry.py`, `python test_recognize.py` (needs `C:\intern\station-lite\src`; scores: recordings 176/183, photos 104/116),
`python dev\run_panel_mock_local.py 28` then http://127.0.0.1:8197 (mock dashboard with a saved scene photo).

## Sorting into the 3 boxes (4 Dec, left arm, left3_45k)
VM: serve left3_45k on 8012 (TRAIN_LEFT3_3DEC.md step 7). Laptop: `.\duplo.ps1 open`. Robot:
`bash ~/smolvla/src/start_duplo.sh sort` (`DUPLO_SPEED=0.3` in front for the tested speed).
Its own page (toolsduplo_boxes.html, "DUPLO Sorter: boxes"); the cork-pad site is unchanged.
Each pick = the tested combined command + lift-first (code lifts the held brick to z 0.29 before the carry;
`--no-lift-first` on the standalone client = before). Right-grid bricks show as not pickable until a right
colour model exists. Release check = gripper open + brick gone from its cell.
