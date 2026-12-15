# DUPLO sorting on Station Lite: handover

Two-arm Station Lite picks DUPLO bricks off a white grid and puts them on the cork pad, using a SmolVLA model per arm
plus code for recognition and safety, on top of the teacher's dashboard (`src/v070_demo/`). Written 30 Nov 2026 by
Yi Jun (with Claude), **updated 15 Dec 2026** (section 0 = what is new; sections 1-12 = the 30 Nov handover, still valid
unless section 0 says otherwise). Everything here is in `duplo/`; **nothing in the teacher's files was changed** (our code imports his).

Placeholders: `<VM_IP>` cloud VM, `<VM_USER>` VM login name, `<ROBOT_IP>` robot (LAN), `<LAPTOP_IP>`. The real
values are kept out of git on purpose (also: never commit `~/lumosteleop/configs/tasks.yml`, it holds vendor tokens).

---

## 0. Where it stands (15 Dec) - the current version

**Version: `duplo-v0.3`** (15 Dec; v0.1 = 30 Nov, v0.2 = 2 Dec). `duplo/` = the code as run on the robot on 14 Dec (commit "DUPLO update (14 Dec)").
The trained models are in `models/` at the top of the repo (Git LFS, see 0.4).

### 0.1 What works on the robot

| Part | State (15 Dec) |
|---|---|
| Cork pad, both arms, one dashboard | works; full table 6/6 with both arms (9 Dec) |
| Sorting into 3 boxes (container mode) | works: `right3_45k` + `left3_45k`, one dashboard with a **Cork pad / Container** button (7 Dec) |
| Start-up | by hand on 3 machines works well (`docs/RUN_COMMANDS.md`, "THE WAY TO START"); one command `duplo.ps1 go` built 10 Dec |
| Smoother motion (`DUPLO_CALM=boxright,boxleft` on the VM) | on the robot; left arm still a little shaky |
| Container moved back onto its mark by both arms | works (10 Dec: "pretty damn good", placed 2 mm from the mark); being made more exact (0.3) |
| Dashboard fixes 14 Dec | live camera zoom, no Home trip when a brick is added, **AIM FOLLOW** (robot OK: a shifted brick is followed, no trip back); map fixes built (0.2) |

### 0.2 Changed since 30 Nov (most recent first)
- **14 Dec, dashboard + pick** (`duplo_bridge.py`, `duplo_client.py`, `duplo_aim.py`), each with a switch back:
  - AIM FOLLOW: the wrist sees the brick 6-15 cm from where it should be -> the hand follows it once
    (`--no-aim-follow` = before). Also finds a brick at the edge of the wrist picture (only on the grid). Robot OK.
  - Map: a shifted brick leaves its old spot; the map follows the arm's follow; when the hand goes up empty every spot of
    that pick leaves the map. Built + offline-tested; **not yet confirmed on the robot**.
  - No Home trip when a brick is added (`EMPTY_WAIT_S = 5`); live camera zoom.
- **10-11 Dec, container move** (`duplo_container_hybrid.py`): the two-arm model (`container_dual_20k`, 17 takes) reaches
  and grips, the code carries the container rigidly to the mark, lets go, looks with the hands up and fixes once if
  > 15 mm off. Add-ons: prefetch (no stop between model plans), code grip on the end-wall middles, `--no-ease-jumps`,
  `--no-early-takeover` (11 Dec), **high look** (14 Dec, `--no-high-look`).
- **10 Dec:** one-command start `duplo.ps1 go` (tmux on the robot, so a dropped connection does not stop a moving arm).
- **7-9 Dec:** one dashboard for both modes (Cork pad | Container), queue lock, colour order, `DUPLO_HOLD_STILL`,
  `DUPLO_RISE`, `DUPLO_SKIP_HOME`, `DUPLO_BOX_SPEED`; smoother-motion server (`DUPLO_CALM`); VM GPU driver: kernel pinned
  (models not starting = check `nvidia-smi` / `uname -r`, no `apt upgrade`).
- **3-5 Dec:** 3-box sorting models trained (45k steps each, red/teal/yellow per arm) and run with their own page
  (`tools/duplo_boxes.html`, `start_duplo.sh sort`).

### 0.3 Open (in order)
1. Container move: grip centred and the box exact on the mark from any start (high look, 14 Dec: offline 17/17, robot
   test next; `--no-ease-jumps --no-early-takeover --no-high-look` = the 10 Dec version).
2. Confirm the 14 Dec map fixes on the robot (start-up line `[MAP] code of 14 Dec 14:20+`).
3. Finger check sometimes takes the red logo beside L7 for a brick (not changed yet).
4. Container mark -> side -> mark (one recording exists); hook the container move to the dashboard button.

### 0.4 Models (SmolVLA, `pretrained_model` of each, packed as `.tar`)

| File in `models/` | Use | Served on |
|---|---|---|
| `duplo_right7_10k_010000.tar` | cork pad, right arm (99 demos) | 8011 |
| `duplo_left_10k_010000.tar` | cork pad, left arm (64 demos) | 8012 |
| `right3_45k_045000.tar` | 3 boxes, right arm | 8013 |
| `left3_45k_045000.tar` | 3 boxes, left arm | 8014 |
| `container_dual_20k_020000.tar` | container back to the mark, both arms (14 numbers) | 8015 |

- Each `.tar` holds `<model>/checkpoints/<step>/pretrained_model/` (config + `model.safetensors`, ~870 MB).
- Copies: the project bucket `backup_14dec/` (14 Dec) and this repo (Git LFS: clone with `git lfs install` first).
- Put one back on a VM: `tar -xf <file>.tar -C ~/smolvla/outputs` (same paths as `scripts/start_models.sh` expects).
- `duplo_left84_10k` (middle strip, section 8) was never finished and is not on the VM.

### 0.5 New files since 30 Nov

| Path | What |
|---|---|
| `tools/duplo_container.py` | head camera: where the container is vs its mark |
| `tools/duplo_container_move.py` | code-only container move (grip geometry, carry, `--to mark`) |
| `tools/duplo_dual_client.py` | two-arm (14-number) model client with safety checks for both arms |
| `tools/duplo_container_hybrid.py` | **the container move**: model grips, code carries, check + fix |
| `tools/convert_dual14_dataset.py`, `train_dual_duplo.py` | two-arm training data + training |
| `tools/build_left_colour_manifest.py`, `build_right_colour_manifest.py` | 3-box training manifests |
| `tools/duplo_boxes.html` | the 3-box page |
| `tools/reach/` | arms' reach map for the container |
| `docs/TRAIN_LEFT3_3DEC.md`, `TRAIN_RIGHT3_4DEC.md`, `TRAIN_CONTAINER_DUAL_9DEC.md` | training + robot steps (container: sections 9-9f) |
| `scripts/duplo_up.sh`, `scripts/copy_recordings.ps1` | robot tmux start; copy recordings |

---

## 1. Where it stood (30 Nov)

| Part | State |
|---|---|
| Right arm, model `duplo_right7_10k` (99 demos) | picks + places from the dashboard |
| Left arm, model `duplo_left_10k` (64 demos, L1-L9) | picks + places from the dashboard |
| Middle strip M1-M3 (left arm) | works with the left model (code steers, the model closes): 3/3 on the robot; 20 middle demos recorded; **retrain on 84 demos started, not finished** (section 8) |
| Both arms in one batch, our dashboard, 3 start scripts | work on the robot |
| Head-camera recognition (colour, shape, cell, angle) | 176/183 recordings, 104/116 photos; red plate vs 2x2 decided by the wrist camera |
| Close bricks: "roomiest first" + wrist finger-path check | works on the robot (skips a crowded brick, picks the neighbour first) |
| Recovery: gripper closed on nothing -> look again, retry | added 30 Nov, offline tests pass, **robot test pending** |
| Recovery: brick moved before the descent -> look again, retry | worked on the robot 30 Nov morning (R6->R4, L8->L3); re-added 30 Nov afternoon, **robot test pending** |
| Models on Modal instead of the VM | prepared (`modal/`), **not deployed** (for Victor, his account) |
| Sorting into 3 boxes | not started |
| VLA doing more of the pick (off-centre bricks, DAgger) | December |

**Teacher's direction (25 Nov):** recognition first, optimise the action part in December. Agreed steps: 1 bridge into
his dashboard (done) -> 2 right arm (done) -> 3 left arm (done) -> 4 show the teacher -> 5 sorting.

---

## 2. The setup

- **Robot:** Station Lite, two 6-axis arms + grippers, head camera, one wrist camera per arm. Robot PC `<ROBOT_IP>`.
- **Bricks:** red 2x2 + red plate, yellow 2x2 + 2x4, teal 2x2 + 2x4 + 1x2. Upright or upside down; **not on their side**.
- **Table** (head camera view): `L1 L2 L3 | M1 | R1 R2 R3` (far), `L4-L6 | M2 | R4-R6`, `L7-L9 | M3 | R7-R9` (near).
  R cells -> right arm, L cells and **M1-M3 -> left arm**. Cork pad above the middle.
- **Models:** SmolVLA (LeRobot 0.7.0), one per arm, 50-step chunks at 30 Hz, served by the teacher's
  `src/station_lite_smolvla_right7_server.py` on a GPU (Google Cloud L4 VM now; Modal prepared). Right on port 8011,
  left on 8012.
- **Three machines:** laptop (PowerShell, browser), robot (`lumos@...`, arms + cameras + dashboard), GPU VM (models,
  training).

---

## 3. Folder map

| Path | What |
|---|---|
| `tools/duplo_panel.py` | starts the teacher's `SessionService` + web API with our bridge; serves our page at `/`, his at `/classic` |
| `tools/duplo_bridge.py` | `DuploBridge` (his `ExecutionBridge`): our recognition -> his objects, his phases -> our pick, map, retries |
| `tools/duplo_client.py` | one pick (`--vla-led`, main; `--pick-mode aim`, backup). Also runs alone without the dashboard |
| `tools/duplo_aim.py` | wrist-camera aiming, finger-path check, per-arm numbers (cell positions, grip pixel, pad) |
| `tools/duplo_recognize.py`, `duplo_detect.py` | head-camera recognition (colour masks + shapes, splits touching bricks) |
| `tools/duplo_dashboard.html` | our dashboard page (map, drag queue, 3 cameras, results; opened as a file = mockup) |
| `tools/build_duplo_*manifest.py`, `convert_left_only_dataset.py`, `train_left_duplo.py` | training data + left training |
| `tools/recognize_now.py`, `capture_scene.py`, `test_recognize.py` | look once / save a test photo / score recognition |
| `tools/tests/` | offline tests (section 10) |
| `scripts/start_models.sh` (VM), `scripts/start_duplo.sh` (robot), `scripts/duplo.ps1` (laptop) | the 3 start scripts |
| `modal/modal_duplo_server.py` | both models on Modal (teacher's `docs/MODAL_DEPLOYMENT_GUIDE.md` pattern) |
| `docs/RUN_COMMANDS.md` | **daily cheat sheet** (all commands, troubleshooting, teleop recording) |
| `docs/TRAIN_MIDDLE_30NOV.md`, `docs/MODAL_30NOV.md`, `docs/VM_UPGRADE_30NOV.md` | middle-strip training steps; Modal steps; Spot VM -> Standard VM (same IP) |
| `docs/WORKLOG.md` | the full running log 23-30 Nov (every change, every robot run, decisions) |
| `docs/recording_plan_right.md`, `docs/recording_plan_left.md`, `docs/recognition_test_photos.md` | recording checklists (the manifests' `checklist_row` refers to them), recognition test set |
| `parked_30nov/` | 30 Nov add-ons **not running** (blocker memory, live map during picks, an older "moved" version) + their tests: kept for later, see section 9 |

On the robot, `duplo.ps1 open` copies `tools/` + `scripts/start_duplo.sh` to `~/smolvla/src` (next to the
teacher's `src/`, which our code imports).

---

## 4. One pick (`duplo_client.py --vla-led`)

| Step | Who |
|---|---|
| Find the brick (colour, shape, cell, angle, room to its neighbours) | code: head camera |
| Takeoff from Home to the cell's hover (later picks start from where the arm is) | teacher's takeoff arc / straight line |
| Line up over the brick and go down (corrects up to **60 mm**, turns up to 60 deg) | wrist camera + teacher's curved descent |
| Finger-path check at the hover: another brick where a finger would land? square brick -> grip turned 90; otherwise skip, neighbour first | code |
| **When to close** (if the model has not closed after 2 chunks at grip height, the code closes) | **VLA** |
| Small centring slide, close, straight lift, lift check (width + wrist sees the brick) | code |
| Carry above the pad | teacher's carry arc |
| **Where to let go** over the pad | **VLA** (right: through his placement shaping; left: the model's own release) |
| Check the brick is on the pad (head camera, wrist camera, or "gripper open + gone from its cell") | code |

VLA share ~25-30%, same as the teacher's runner. Every helper has a switch (section 7). The models were trained on
bricks placed **in the middle of cells**; a brick far off a cell centre (> 6 cm from where the wrist expects it) is
not gripped blindly: see recovery below.

### Recovery and limits
- **Brick moved before the descent** (wrist sees it > 60 mm from where the head camera put it): straight up, the head
  camera looks again, the arm goes to the new cell (`[MOVED]`). Small moves (< 6 cm) are simply followed by the wrist.
- **Gripper closed on nothing** (brick moved during the last descent / missed): open, up, look again, retry
  (`[EMPTY GRIP]`, `[DUPLO EMPTY]`).
- Both use the teacher's empty-grasp path: **2 tries per brick** (`max_attempts_per_object = 2`, his limit, max 2).
  After 2 failed tries the brick is FAILED; in "Clear the table" the batch carries on with the others, and the brick
  may come back as a new one later; if it is the last one the batch ends "no progress" (press Home, start again).
- **Crowded brick** (finger path blocked): skipped, retried after a neighbour is placed (same 2 tries).
- Bricks on a grid line / cell corner: the arm flies to the **cell centre**, so a brick at the edge can be > 6 cm
  off and the pick stops safely (`aim: shift .. mm is too large to trust`). The teacher's code has the same rule (it
  only offers blocks near a cell centre). Fix options in section 9.

---

## 5. The dashboard (`duplo_panel.py` + `duplo_bridge.py` + `duplo_dashboard.html`)
- Every button sends the **teacher's real command** to his session (his safety rules unchanged): Claim control,
  Start session, Start (`START_BATCH`), next colour (`UPDATE_PRIORITY`), Pause, Resume, Cancel, Home
  (`RETURN_HOME`), Close session.
- Ours on top: map of every recognised brick, drag-and-drop pick queue (exact brick, not just colour), all three
  cameras, results per pick (arm, who closed, how far off), events.
- Between bricks the arm stays up; Home only before switching arm, at the end, or with the Home button.
- Changing the next brick mid-pick works until the gripper starts to close (teacher's pre-grasp switch).
- Browser heartbeat: keep the tab in front; 60 s without it pauses the session.
- **Only one program may hold the arms**: stop the dashboard (`kill -INT`) before any standalone `duplo_client.py` or
  `lumosteleop collect`. `start_duplo.sh` checks and asks.

---

## 6. How to run
Full details + troubleshooting: `docs/RUN_COMMANDS.md`.

| # | Where | Command |
|---|---|---|
| 1 | VM | start the VM in the Google Cloud page, then `bash ~/start_models.sh` (both models; `right` / `left`) |
| 2 | laptop | `powershell -ExecutionPolicy Bypass -File <path>\scripts\duplo.ps1 open` (copies code, tunnel, opens the page) |
| 3 | robot | `bash ~/smolvla/src/start_duplo.sh both` (or `right` / `left` / `mock`; restart after every copy) |
| 4 | browser | `http://127.0.0.1:8096` -> Start session -> Clear the table -> Start |

Logs (laptop): `$d = ssh lumos@<ROBOT_IP> "ls -td ~/smolvla/logs/duplo_panel_* | head -1"; scp -r "lumos@<ROBOT_IP>:$d" <logs folder>`
and `scp "lumos@<ROBOT_IP>:~/run_panel.log" <logs folder>`. A run folder has `picks.csv`, head photos, per pick
`approach_NN_wrist.jpg` / `aim_N_wrist.jpg` / `vla_grip_wrist.jpg` / `result.json`, and `map_debug/`.
End: Ctrl+C on the robot (arm finishes its brick, both go Home), stop the VM.

---

## 7. Switches

| Where | Switch | Default / meaning |
|---|---|---|
| `duplo_client.py` | `--no-finger-check` | finger-path check off |
| | `--no-repick-moved` | brick > 60 mm off at the hover: go on with the model (no re-look) |
| | `--no-empty-retry` | closed on nothing: stop and wait for the operator (before 30 Nov) |
| | `--no-teacher-approach`, `--no-code-transport`, `--pick-mode aim` | model's own approach / model carries / code-only backup pick |
| robot `start_duplo.sh` | `DUPLO_LEFT_MODEL=duplo_left84_10k` | use the middle-strip left model (default `duplo_left_10k`) |
| | `DUPLO_RIGHT_URL=https://...`, `DUPLO_LEFT_URL=https://...` | models on Modal instead of the VM (checkpoint read from `/health`) |
| VM `start_models.sh` | `DUPLO_LEFT_MODEL=...` | which left model to serve |
| training | `convert_left_only_dataset.py --expect N`, `train_left_duplo.py --episodes N` | demo count (default 64) |

---

## 8. Data, models, training

- **Demos** (teleop, `lumosteleop collect`): task 12 right (99), task 13 left grid (64), task 14 `duplo_middle_left`
  (20, M1-M3). One fixed sentence, one brick per demo, dropped on the pad. Planned: task 15 (December, yellow into a
  middle box). Raw data is kept off git (laptop `Lumos Stationlite\duplo_demos`, VM, bucket).
- **Recipe** (both models): from the teacher's `010000` checkpoint, 10,000 steps, batch 8, frozen vision, 2-4 h on an L4.
  Use `actions.pose` (the demo `states.qpos` Euler order differs).
- **VM layout:** left raw demos + manifest `~/smolvla/data/raw_left/`, scripts `~/smolvla/src/training/`, datasets
  `~/smolvla/data/duplo_left7_v1`, `duplo_left7_84`, models `~/smolvla/outputs/duplo_right7_10k`, `duplo_left_10k`;
  backups in the project's bucket (`models/`).
- **Middle-strip model (in progress):** 84 demos converted on the VM (`data/duplo_left7_84/train`, the VM's two
  scripts edited 64 -> 84, originals `.bak64`); training `duplo_left84_10k` = step 5 of `docs/TRAIN_MIDDLE_30NOV.md`
  (run it in tmux; resume command there). Then serve with `DUPLO_LEFT_MODEL=duplo_left84_10k`, test 8/10 per piece in
  M1-M3 + 5 picks on L1-L9 (did it get worse?). Old model stays; switch back = start without the variable.
- **The VM is a Spot VM with a 4-hour time limit** (found 30 Nov: `preemptible: TRUE`, "Set a time limit: 4 hours",
  provisioning model "permanent"): it stops itself and can be taken back by Google any time; that is the "kicked
  out". Untick the time limit on the Edit page; for no stops at all, make a Standard copy (machine image -> new VM,
  same IP kept: `docs/VM_UPGRADE_30NOV.md`; the teacher agreed to Standard). Always run training in tmux and resume after a stop.
- **Modal** (`modal/`, `docs/MODAL_30NOV.md`): for Victor to deploy on his account; GPU only while the robot asks.

---

## 9. Open list (in order)

1. **Robot-test the two recoveries** (moved before descent; closed on nothing), both arms. Move a brick once per try.
2. **Finish the middle-strip training**, serve, test (section 8).
3. **Bricks on grid lines / corners:** either the teacher's rule (only offer bricks near a cell centre, "move it" on the
   page; small) or fly to the brick's real head-camera position (learn head pixel -> arm xy from the 163 demos; ~1 h).
4. **VM:** untick the 4 h limit or move to a Standard VM (section 8); or Victor deploys Modal.
5. **Parked add-ons** (`parked_30nov/`, re-add one at a time with a robot test each): blocker memory (a blocked brick
   remembers WHICH brick is in its way, that one goes first; run `094532` retried a blocked 2x4 four times), live map
   during picks (only cells near the hand frozen), honest log line when the teacher's session re-points a record to
   another brick of the same colour. **Do not** re-add the old code-aim fallback change in `parked_30nov/duplo_client.py`
   (it replaced the fly-to-cell step and broke Friday's re-pick).
6. Show the teacher; compare with his runner (`live_robot_runner.py`, `executor_bridge.py`, `perception_adapter.py`),
   adopt useful bits, remove unused code (tests after each removal).
7. Sorting into 3 boxes (drop pose per arm per box, colour -> box).
8. December: VLA does more (off-centre demos, longer training, DAgger, RTC); "yellow slice" task 15.
9. Smaller: hand on the grid can read as a red brick (ignore looks with a big skin patch); yellow on the cork pad
   sometimes missed on the map; `duplo.ps1 logs` fails (manual scp works); faster Pause (long moves in ~1 s pieces).

---

## 10. Tests (offline, laptop, from `tools/`; need the teacher's `src/` on the path and the demo folder)
`python tests/test_exact_brick.py`, `tests/test_pause.py`, `tests/test_switch_midpick.py`, `tests/test_finger_check.py`,
`tests/test_moved.py`, `tests/test_empty_retry.py` (fake arm replaying a recorded demo through the real dashboard + pick
code); `python test_recognize.py` (recognition score); `python tests/run_panel_mock_local.py 28` -> `http://127.0.0.1:8197`
(mock dashboard with a saved scene). The fake arm's wrist picture does not follow small moves, so "aim from here"
behaviour can only be checked on the robot.

---

## 11. Results worth knowing
- 25 Nov: right arm cleared the table 3/3 through the dashboard. 26 Nov: both arms, mid-pick switches work.
- 27 Nov: run `110638` 13 placed; finger check skipped a crowded 2x4 and picked the neighbour first (`130613`);
  middle strip 2/2 (`104706`).
- 30 Nov: left wrist camera blank until an image-server restart; "moved" recovery worked (`105417`); misses traced to
  bricks moved during the pick and to bricks far off their cell centre.
- Model quality (for December): steady ~2 cm grip bias, 4-6 mm/step wobble; it never saw off-centre bricks.

---

## 12. Rules we kept
- Follow the teacher's code; import it, never edit his files. Code helps the model, never replaces it; every helper
  behind a switch. **Add on top of what works; don't rewrite it** (old tests must give the same results).
- One new thing at a time, tested on the robot before the next.
- One program on the arms. Bricks upright. Hand near the e-stop. Arms blinking red = fault: stop all programs,
  `sudo shutdown now`, controller power off 10+ s, on.
- No secrets in git (`tasks.yml`, VM IP, account names, project ID). Stop the VM when idle.
