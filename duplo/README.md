# DUPLO sorting on Station Lite (`duplo-v0.3`, 15 Dec 2026)

The two-arm Station Lite robot clears DUPLO bricks off a white grid: onto the cork pad, or sorted by colour into the
3 boxes of a container. It can also put the container back on its mark with both hands. Each task has its own SmolVLA
model for the grasp. Code does the rest: head-camera recognition, wrist-camera aiming, safety and recovery. Everything
runs from one web dashboard on top of the teacher's (`src/v070_demo/`). By Yi Jun (with Claude). Everything here is in
`duplo/`; **nothing in the teacher's files was changed** (our code imports his).

Placeholders: `<VM_IP>` cloud VM, `<VM_USER>` VM login name, `<ROBOT_IP>` robot (LAN). The real values are kept out of
git on purpose (also never commit `~/lumosteleop/configs/tasks.yml`: it holds vendor tokens).

---

## 1. Where it stands (15 Dec)

| Part | State |
|---|---|
| Both arms clear the table onto the cork pad | works; full table 6/6 in one batch (9 Dec) |
| Sorting into 3 boxes (container mode) | works; the dashboard's **Cork pad / Container** button switches mode (7 Dec) |
| Start-up | by hand on 3 machines (section 6) works well; one command `duplo.ps1 go` (10 Dec) |
| Head-camera recognition (colour, shape, cell, angle) | 176/183 recordings, 104/116 photos |
| Recovery: brick moved, gripper closed on nothing, crowded brick | looks again and retries; a crowded brick is skipped and its neighbour picked first |
| Brick shifted during a pick (**AIM FOLLOW**, 14 Dec) | robot OK: the wrist camera follows it, no trip back Home |
| Dashboard map after a shifted brick (14 Dec) | built + offline-tested; **not yet confirmed on the robot** |
| Smoother motion (`DUPLO_CALM` on the VM) | on; left arm still a little shaky |
| Container back onto its mark (two-arm model grips, code carries) | works (10 Dec: 2 mm from the mark); grip being centred from any start (section 9) |

### Changes, newest first
- **14 Dec:** AIM FOLLOW (`--no-aim-follow` = before); map fixes (old spot dropped, map follows the arm, hand up empty
  = every spot of that pick dropped); no Home trip when a brick is added (`EMPTY_WAIT_S = 5`); live camera zoom;
  container **high look** (`--no-high-look`).
- **10-11 Dec:** container move (`duplo_container_hybrid.py`) with prefetch, code grip on the end-wall middles, check +
  one fix with the hands up; `--no-ease-jumps`, `--no-early-takeover`; one-command start `duplo.ps1 go`.
- **7-9 Dec:** one dashboard for both modes, queue lock, colour order, `DUPLO_HOLD_STILL`, `DUPLO_RISE`,
  `DUPLO_SKIP_HOME`, `DUPLO_BOX_SPEED`; `DUPLO_CALM`; VM kernel pinned for the GPU driver.
- **3-5 Dec:** 3-box models (`right3_45k`, `left3_45k`) and the box-sorting page.
- **30 Nov - 2 Dec:** first handover (`duplo-v0.1`, `v0.2`): both arms on the cork pad, recognition, recovery.

---

## 2. The setup

- **Robot:** Station Lite, two 6-axis arms + grippers, head camera, one wrist camera per arm. Robot PC `<ROBOT_IP>`.
- **Bricks:** red 2x2 + red plate, yellow 2x2 + 2x4, teal 2x2 + 2x4 + 1x2. Upright or upside down; **not on their side**.
- **Table** (head camera view): `L1 L2 L3 | M1 | R1 R2 R3` (far), `L4-L6 | M2 | R4-R6`, `L7-L9 | M3 | R7-R9` (near).
  R cells -> right arm, L cells and M1-M3 -> left arm. Cork pad above the middle; the container sits on its mark there
  in container mode (red / teal / yellow box).
- **Models:** SmolVLA (LeRobot 0.7.0), 50-step chunks at 30 Hz, on a Google Cloud L4 VM (section 8).
- **Three machines:** laptop (PowerShell, browser), robot (`lumos@...`, arms + cameras + dashboard), GPU VM (models,
  training).

---

## 3. Folder map

| Path | What |
|---|---|
| `tools/duplo_panel.py` | starts the teacher's `SessionService` + web API with our bridge; serves our page at `/`, his at `/classic` |
| `tools/duplo_bridge.py` | `DuploBridge` (his `ExecutionBridge`): our recognition -> his objects, his phases -> our pick, map, retries, mode switch |
| `tools/duplo_client.py` | one pick (`--vla-led`, main; `--pick-mode aim`, backup). Also runs alone without the dashboard |
| `tools/duplo_aim.py` | wrist-camera aiming, AIM FOLLOW search, finger-path check, per-arm numbers (cells, grip pixel, pad) |
| `tools/duplo_recognize.py`, `duplo_detect.py` | head-camera recognition (colour masks + shapes, splits touching bricks) |
| `tools/duplo_dashboard.html`, `duplo_boxes.html` | our dashboard page; the 3-box page |
| `tools/box_drop_poses.py` | where each arm lets go over each box |
| `tools/duplo_container.py` | head camera: where the container is vs its mark |
| `tools/duplo_container_move.py` | code-only container move (grip geometry, carry, `--to mark`) |
| `tools/duplo_dual_client.py` | two-arm (14-number) model client, safety checks for both arms |
| `tools/duplo_container_hybrid.py` | **the container move**: model grips, code carries, check + fix |
| `tools/reach/` | the arms' reach map for the container |
| `tools/build_*manifest.py`, `convert_*_dataset.py`, `train_*_duplo.py` | training data + training (cork pad, 3 boxes, two-arm) |
| `tools/recognize_now.py`, `capture_scene.py`, `test_recognize.py` | look once / save a test photo / score recognition |
| `tools/pure_vla_client.py` | the model alone, no code help (for comparison) |
| `tools/tests/` | offline tests (section 10); `tools/dev/` = mock dashboard + one-off checks |
| `scripts/start_models.sh` (VM), `start_duplo.sh` + `duplo_up.sh` (robot), `duplo.ps1` + `copy_recordings.ps1` (laptop) | start scripts |
| `docs/RUN_COMMANDS.md` | **daily cheat sheet**: every command, troubleshooting, teleop recording |
| `docs/TRAIN_LEFT3_3DEC.md`, `TRAIN_RIGHT3_4DEC.md`, `TRAIN_CONTAINER_DUAL_9DEC.md` | training + robot steps (container: sections 9-9f) |
| `docs/recording_plan_*.md`, `recognition_test_photos.md` | recording checklists (the manifests' `checklist_row`), recognition test set |
| `docs/old/` | finished run sheets kept for reference (middle-strip training, full-VLA slice, Modal, VM upgrade) |
| `modal/modal_duplo_server.py` | both cork-pad models on Modal; prepared, never deployed |

The trained models are in `../models/` (Git LFS, section 8). On the robot, `duplo.ps1 copy` / `open` / `go` copies
`tools/` + `scripts/start_duplo.sh` to `~/smolvla/src`, next to the teacher's `src/`.

---

## 4. One pick (`duplo_client.py --vla-led`)

| Step | Who |
|---|---|
| Find the brick (colour, shape, cell, angle, room to its neighbours) | code: head camera |
| Takeoff to the cell's hover (later picks start from where the arm is) | teacher's takeoff arc / straight line |
| Line up over the brick and go down (corrects up to **60 mm**, turns up to 60 deg) | wrist camera + teacher's curved descent |
| Brick 6-15 cm off (shifted): follow it once at hover height (**AIM FOLLOW**) | wrist camera |
| Finger-path check at the hover: another brick where a finger would land -> turn the grip 90 or skip, neighbour first | code |
| **When to close** (if the model has not closed after 2 chunks at grip height, the code closes) | **VLA** |
| Hold still, close, straight lift, lift check (width + wrist sees the brick) | code |
| Carry above the pad / box | teacher's carry arc |
| **Where to let go** | **VLA** (cork pad); box drop pose (container mode) |
| Check the brick is placed (head camera, wrist camera, or "gripper open + gone from its cell") | code |

Every helper has a switch (section 7).

### Recovery and limits
- **Brick moved before the descent** (> 15 cm, or not seen by the wrist): straight up, the head camera looks again, the
  arm goes to the new cell (`[MOVED]`). 6-15 cm: AIM FOLLOW. < 6 cm: the wrist simply follows it.
- **Gripper closed on nothing:** open, up, look again, retry (`[EMPTY GRIP]`, `[DUPLO EMPTY]`).
- **2 tries per brick** (the teacher's `max_attempts_per_object`). After 2 the brick is FAILED; the batch carries on.
- **Crowded brick:** skipped, retried after a neighbour is placed.
- Known: the finger check sometimes takes the red logo beside L7 for a brick.

---

## 5. The dashboard (`duplo_panel.py` + `duplo_bridge.py` + `duplo_dashboard.html`)
- Every button sends the **teacher's real command** to his session (his safety rules unchanged): Claim control,
  Start session, Start, next colour, Pause, Resume, Cancel, Home, Close session.
- Ours on top: map of every brick, drag-and-drop queue (exact brick), three cameras (click = live zoom), results per
  pick, events; **Cork pad / Container** mode button (between batches, both arms Home).
- Queue: the brick being picked stays #1 until placed. Typing: `pick teal M1`, `pick teal M1 then clear the table`.
- Map: frozen during a pick near the hand; a shifted brick moves on the map; the arm's follow is shown; a pick that
  comes up empty drops its spots.
- Between bricks the arm goes straight to its next brick (`DUPLO_SKIP_HOME=1`), Home only when needed.
- Browser heartbeat: keep the tab in front; 60 s without it pauses the session.
- **Only one program may hold the arms**: stop the dashboard (`pkill -INT -f duplo_panel`) before any standalone run
  (`duplo_client.py`, `duplo_container_hybrid.py`, `lumosteleop collect`). `start_duplo.sh` checks and asks.

---

## 6. How to run
Full details + troubleshooting: `docs/RUN_COMMANDS.md`.

| # | Where | Command |
|---|---|---|
| 1 | VM | start the VM in the Google Cloud page, then `DUPLO_CALM=boxright,boxleft bash ~/start_models.sh all` |
| 2 | robot | `pgrep -af "duplo_panel\|duplo_client\|duplo_container"` must print nothing, then `DUPLO_HOLD_STILL=1 DUPLO_BOX_SPEED=0.3 DUPLO_RISE=1 DUPLO_SKIP_HOME=1 bash ~/smolvla/src/start_duplo.sh all` |
| 3 | laptop | `duplo/scripts/duplo.ps1 open` (copies code, tunnel, opens `http://127.0.0.1:8096`) |
| - | laptop, instead of 2+3 | `duplo.ps1 go` (one command, after step 1) |
| after | laptop | `duplo.ps1 logs`, Ctrl+C on the robot, stop the VM |

`start_duplo.sh` modes: `all` (one dashboard, both modes), `both` / `right` / `left` (cork pad), `sort` / `sortboth`
(3 boxes, own page), `mock` (no robot).

**Container move by itself** (dashboard stopped; model on 8015, see section 8):
```
python -B src/duplo_container_hybrid.py --server http://<VM_IP>:8015
```
`--no-high-look --no-early-takeover --no-ease-jumps` = the 10 Dec version.

---

## 7. Switches

| Where | Switch | Meaning |
|---|---|---|
| `duplo_client.py` | `--no-aim-follow` | shifted 6-15 cm: up, Home, look again (before 14 Dec) |
| | `--no-finger-check`, `--no-repick-moved`, `--no-empty-retry`, `--no-aim-lost-retry` | recovery helpers off |
| | `--no-teacher-approach`, `--no-code-takeoff`, `--no-code-transport`, `--no-lift-first`, `--pick-mode aim` | model's own approach / carry; code-only backup pick |
| robot `start_duplo.sh` | `DUPLO_HOLD_STILL=1`, `DUPLO_RISE=1`, `DUPLO_SKIP_HOME=1`, `DUPLO_BOX_SPEED=0.3` | hand still while closing; leave the box at once; straight to the next brick; container-mode speed |
| | `DUPLO_LEFT_MODEL=...`, `DUPLO_RIGHT_URL=...`, `DUPLO_LEFT_URL=...` | another left model; models elsewhere (checkpoint read from `/health`) |
| VM `start_models.sh` | `all` / `both` / `sort`, `DUPLO_CALM=boxright,boxleft` | which models; smoother container models |
| `duplo_container_hybrid.py` | `--no-high-look`, `--no-early-takeover`, `--no-ease-jumps`, `--no-prefetch`, `--model-closes`, `--no-code-fix` | each container add-on off |
| | `--near-max-cm 15`, `--fix-mm 15`, `--fix-deg 1.5` | how far the model may leave a hand; when the check fixes |

---

## 8. Data, models, training

| Model (`../models/*.tar`) | Task, demos | Steps | Port |
|---|---|---|---|
| `duplo_right7_10k` | cork pad, right arm, 99 | 10k | 8011 |
| `duplo_left_10k` | cork pad, left arm, 64 | 10k | 8012 |
| `right3_45k` | 3 boxes, right arm | 45k | 8013 |
| `left3_45k` | 3 boxes, left arm | 45k | 8014 |
| `container_dual_20k` | container back to the mark, both arms (14 numbers), 17 takes | 20k | 8015 |

- Each `.tar` = `<model>/checkpoints/<step>/pretrained_model/` (~870 MB). Copies: this repo (Git LFS), the project
  bucket `backup_14dec/`, the VM (`~/smolvla/outputs`). Put one back: `tar -xf <file>.tar -C ~/smolvla/outputs`.
- `start_models.sh all` serves 8011-8014. The container model runs on its own (in tmux):
  `python ~/duplo_server_dual.py --checkpoint ~/smolvla/outputs/container_dual_20k/checkpoints/020000/pretrained_model --host 0.0.0.0 --port 8015 --seed-mode fixed --offline --calm`.
  Firewall: tcp:8011-8015 from the robot's network.
- **Demos** (teleop, `lumosteleop collect`): task 12 right, 13 left grid, 14 middle strip, 15 full-VLA slice, plus the
  3-box and container takes. Raw data stays off git (laptop, VM, bucket).
- **Recipe:** from the teacher's `010000` checkpoint (two-arm: from the plain SmolVLA base), batch 8, frozen vision,
  `actions.pose`. Steps per model: the training sheets in `docs/`.
- **VM:** Google Cloud L4. Models not starting -> `nvidia-smi`, `uname -r` (kernel pinned to match the driver; no
  `apt upgrade`). Run training in tmux. Stop the VM when idle.
- Middle-strip model `duplo_left84_10k` was never finished (`docs/old/TRAIN_MIDDLE_30NOV.md`); the 64-demo left model
  picks M1-M3 well enough.

---

## 9. Open list (in order)

1. **Container move:** grip centred and the box exact on the mark from any start. High look (14 Dec) passes offline
   17/17; robot test next, compared with the 10 Dec version.
2. Confirm the 14 Dec map fixes on the robot (start-up line `[MAP] code of 14 Dec 14:20+`).
3. Finger check: ignore the red logo beside L7.
4. Container: hook the move to the dashboard button; then mark -> side -> mark (one recording exists).
5. Left arm smoother (more demos or RTC).

---

## 10. Tests (offline, laptop, from `tools/`; need the teacher's `src/` on the path and the demo folders)
- Pick + dashboard: `tests/test_aim_follow.py`, `test_map_aim_follow.py`, `test_map_shift.py`, `test_map_sync.py`,
  `test_moved.py`, `test_empty_retry.py`, `test_finger_check.py`, `test_skip_home.py`, `test_sort_both.py`,
  `test_drop_look.py` (fake arm replaying recorded demos through the real dashboard + pick code).
- Container: `tests/test_hybrid.py` (the 17 recordings on the URDF arms), `test_high_look.py`, `test_container_move.py`,
  `test_dual_client.py`.
- Recognition: `python test_recognize.py`. Mock dashboard: `python dev/run_panel_mock_local.py 28 --switch` ->
  `http://127.0.0.1:8197`.
- The fake arm's wrist picture does not follow small moves: "aim from here" behaviour can only be checked on the robot.

---

## 11. Results worth knowing
- 25-27 Nov: right arm 3/3 through the dashboard; both arms, mid-pick switches; 13 placed in one run.
- 30 Nov: "moved" recovery worked; misses traced to bricks moved during the pick and bricks far off their cell centre.
- 9 Dec: full table 6/6 with both arms. 10 Dec: container placed 2 mm from the mark ("pretty damn good").
- 14 Dec: AIM FOLLOW on the robot: a shifted brick followed, no trip back.
- Model habits: steady ~2 cm grip bias; the container model's left hand reaches ~8-10 cm past the wall before the code
  lines it up.

---

## 12. Rules we kept
- Follow the teacher's code; import it, never edit his files. Code helps the model, never replaces it; every helper
  behind a switch. **Add on top of what works; don't rewrite it** (old tests must give the same results).
- One new thing at a time, tested on the robot before the next.
- One program on the arms. Bricks upright. Hand near the e-stop. Arms blinking red = fault: stop all programs,
  `sudo shutdown now`, controller power off 10+ s, on.
- No secrets in git (`tasks.yml`, VM IP, account names, project ID). Stop the VM when idle.
