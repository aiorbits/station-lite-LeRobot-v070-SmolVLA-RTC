# DUPLO Sorter: run commands (cheat sheet)

Last updated 30 Nov 2026 (evening). Three machines: the **laptop** (PowerShell), the **VM** (browser SSH from the
Google Cloud page; prompt `<VM_USER>@vla-instance`), the **robot** (prompt `lumos@ido`).
Only one program may hold the arms at a time: stop any running panel (Ctrl+C) before starting another
or before a standalone pick (`pgrep -af "duplo_panel|duplo_client"`).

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
sudo -u <VM_USER> -i bash /home/<VM_USER>/start_models.sh both > /home/<VM_USER>/start_models_boot.log 2>&1
```
Then step 1 is not needed any more (check with `tail ~/start_models_boot.log` on the VM).

---
# The long way (what the scripts do), for when something needs checking by hand

## 0. Laptop: copy the latest code to the robot
```powershell
scp "C:/intern/Lego Sorting/tools/duplo_dashboard.html" "C:/intern/Lego Sorting/tools/duplo_panel.py" "C:/intern/Lego Sorting/tools/duplo_bridge.py" "C:/intern/Lego Sorting/tools/duplo_client.py" "C:/intern/Lego Sorting/tools/duplo_aim.py" "C:/intern/Lego Sorting/tools/duplo_recognize.py" "C:/intern/Lego Sorting/tools/duplo_detect.py" lumos@<ROBOT_IP>:~/smolvla/src/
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
ssh -N -L 8096:127.0.0.1:8096 lumos@<ROBOT_IP>
```
(prints nothing = working). Browser: **http://127.0.0.1:8096** (our page) or http://127.0.0.1:8096/classic (teacher's page).
Start session, choose what to do, Start. Keep the tab in front.

## 5. Laptop: copy the logs
```powershell
$d = ssh lumos@<ROBOT_IP> "ls -td ~/smolvla/logs/duplo_panel_* | head -1"; scp -r "lumos@<ROBOT_IP>:$d" "C:/intern/Lego Sorting/logs"
scp "lumos@<ROBOT_IP>:~/run_panel.log" "C:/intern/Lego Sorting/logs"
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
| Batch pauses, `controller_disconnect_timeout` | browser tab fell behind: keep it in front, Claim control |

---
# Added 27-30 Nov

## After every code change (laptop -> robot)
1. Laptop: `& "C:\intern\Lego Sorting\scripts\duplo.ps1" open` (copies all of `tools\` to `~/smolvla/src`)
2. Robot: Ctrl+C the running dashboard, then `bash ~/smolvla/src/start_duplo.sh both` (the old one keeps the old code)
3. Browser: F5 on http://127.0.0.1:8096

## Copy the logs (use these; `duplo.ps1 logs` fails)
```powershell
$d = ssh lumos@<ROBOT_IP> "ls -td ~/smolvla/logs/duplo_panel_* | head -1"; scp -r "lumos@<ROBOT_IP>:$d" "C:/intern/Lego Sorting/logs"
```
```powershell
scp "lumos@<ROBOT_IP>:~/run_panel.log" "C:/intern/Lego Sorting/logs"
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

## Teleop recording (robot; dashboard stopped first)
- Tasks: 12 = right arm, 13 = left grid, **14 = middle strip (`duplo_middle_left`, left arm)**, **15 = `duplo_yellow_middle_left`** (1 Dec: LEFT arm, yellow -> middle box on the pad, full-VLA slice; sentence "Put the yellow brick in the middle box.").
- Show only task lines (the file has vendor tokens): `grep -n -A3 "task_id: 1[2345]" ~/lumosteleop/configs/tasks.yml`
- Add a task (back up first, run once): `cp ~/lumosteleop/configs/tasks.yml ~/tasks.yml.bak_$(date +%Y%m%d_%H%M)` then
  `printf '\n- task_id: 15\n  task_str_id: <name>\n  task_prompt: <sentence>\n  description: <text>\n' >> ~/lumosteleop/configs/tasks.yml`
  and check `~/miniforge3/envs/lumosteleop/bin/python -c "import yaml; yaml.safe_load(open('/home/lumos/lumosteleop/configs/tasks.yml')); print('YAML OK')"`
- tmux: `tmux new -A -s rec`; cameras only if `pgrep -fc start_xr_img_server` = 0: `cd ~/lumosteleop && ./lumosteleop image-server`;
  Ctrl+B C: `cd ~/lumosteleop && ./lumosteleop collect <task>`
- Wrist camera LIVE: http://<ROBOT_IP>:8080. Headset: `https://<ROBOT_IP>:8012/?ws=wss://<ROBOT_IP>:8012` -> Enter VR.
- After the first take: `ls ~/lumosteleop/data/$(date +%Y%m%d)/` shows the task's folder.
- Check each take: `~/miniforge3/envs/lumosteleop/bin/python ~/replay_work/6_tools/episode_tools.py check` (bad -> move to `~/lumosteleop/data_reject/`, redo the row); at the end `... episode_tools.py audit`.
- Copy a day's task folder: `scp -r lumos@<ROBOT_IP>:~/lumosteleop/data/<YYYYMMDD>/<task folder> "C:/intern/Lumos Stationlite/duplo_demos/<YYYYMMDD>/<task folder>"`

## Choosing models (30 Nov)
- Left model with the middle strip (after training): VM `DUPLO_LEFT_MODEL=duplo_left84_10k bash ~/start_models.sh`,
  robot `DUPLO_LEFT_MODEL=duplo_left84_10k bash ~/smolvla/src/start_duplo.sh both`. Without the variable: the old model.
- Models on Modal (Victor's account): robot `DUPLO_RIGHT_URL=https://... DUPLO_LEFT_URL=https://... bash ~/smolvla/src/start_duplo.sh both` (MODAL_30NOV.md).
- VM keeps stopping (Spot + 4 h limit): VM_UPGRADE_30NOV.md (Standard copy, same IP).

## Switches (start_duplo.sh passes the defaults; for a standalone `duplo_client.py` run)
`--no-finger-check` (finger-path check off), `--no-empty-retry` (closed on nothing: stop, as before 30 Nov), `--no-teacher-approach`, `--no-code-transport`, `--pick-mode aim`.

## Offline tests (laptop, from `C:\intern\Lego Sorting\tools`)
`python tests\test_exact_brick.py`, `python tests\test_pause.py`, `python tests\test_switch_midpick.py`,
`python tests\test_finger_check.py`, `python tests\test_empty_retry.py`, `python test_recognize.py` (needs `C:\intern\station-lite\src`; scores: recordings 176/183, photos 104/116),
`python tests\run_panel_mock_local.py 28` then http://127.0.0.1:8197 (mock dashboard with a saved scene photo).
