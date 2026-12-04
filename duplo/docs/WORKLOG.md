# DUPLO Sorter on Station Lite: README for Victor

What we have built, how to run it, and what is next. Last updated **26 Nov 2026**.
Daily commands: `RUN_COMMANDS.md` (cheat sheet) and `TEST_PLAN_26NOV.md` (step-by-step test plan).
Replace `<VM_IP>` / `<ROBOT_IP>` with the real values (in `my_smolvla_setup_notes.md`).

---

## 0. Where we are (26 Nov)

| Part | State |
|---|---|
| Cloud GPU (Google Cloud, 1 x L4): right model on 8011, left model on 8012 | works |
| Right arm: 99 demos, model `duplo_right7_10k` | picks + places from the dashboard |
| Left arm: 64 demos, model `duplo_left_10k` | picks + places from the dashboard ("very smooth") |
| Both arms in one batch | works; arms go Home before switching arm |
| Recognition (head camera: every brick, colour, shape, cell, angle) | done; red plate vs red 2x2 is checked by the wrist camera; lying / upside down NOT visible from the head camera |
| **Our dashboard** (our page on top of the teacher's session) | done, runs on the robot |
| **3 start scripts** (VM, laptop, robot) | done, run on the robot 26 Nov |
| Changing the next brick mid-pick (teacher's pre-grasp switch) | works (26 Nov robot run: 2 switches) |
| Middle strip M1-M3 | goes to the **left** arm; pickable since 27 Nov (20 demos measured), not yet tested on the robot |
| Sorting into 3 boxes | to do |
| Pure VLA ("yellow slice", retrain) | December |

**Teacher (25 Nov):** "complete the recognition component first; optimise the action part in December."
**Agreed steps:** 1 bridge into his dashboard (done), 2 right arm (done), 3 left arm (done), 4 show the teacher,
5 sorting; VLA-only work in December. **End goal:** a VLA like ABC (amazon-far/abc) with code only for safety and
choosing the brick. For now we follow the teacher's style: code corrects the model, never replaces it.

---

## 1. The system

- **Robot:** Station Lite, two 6-axis arms, grippers, head camera, one wrist camera per arm.
- **Bricks (DUPLO):** red 2x2 + red plate; yellow 2x2 + 2x4; teal 2x2 + 2x4 + 1x2.
- **Table** (as the head camera sees it): rows `L1 L2 L3 | M1 | R1 R2 R3` (far), `L4-L6 | M2 | R4-R6`,
  `L7-L9 | M3 | R7-R9` (near the robot); the cork pad above the middle.
- **Which arm:** R cells -> right arm, L cells -> left arm, **M1-M3 -> left arm** (decided 25 Nov, the left was smoother).
- **Model:** SmolVLA (LeRobot 0.7.0), one per arm, served on the cloud GPU. 50-step chunks, 20 run, 30 Hz.
- **Teacher's repo:** github.com/aiorbits/station-lite-LeRobot-v070-SmolVLA-RTC (local `C:\intern\station-lite`).
  We import his code; we never edit his files.

---

## 2. Our code (`tools/`, copied to `~/smolvla/src` on the robot)

| File | What it does |
|---|---|
| `duplo_dashboard.html` | **our dashboard page** (served by `duplo_panel.py`; opened as a plain file it is a clickable mockup) |
| `duplo_panel.py` | starts the teacher's session + web API with our bridge, serves our page at `/` and his page at `/classic` |
| `duplo_bridge.py` | `DuploBridge`: our recognition + our pick behind his session |
| `duplo_client.py` | one pick (`--vla-led` main, `--aim` backup); also runs on its own without the dashboard |
| `duplo_aim.py` | wrist-camera aiming + per-arm numbers (cells, grip pixel, release spot) |
| `duplo_recognize.py`, `duplo_detect.py` | head-camera recognition |
| `recognize_now.py`, `capture_scene.py`, `test_recognize.py` | look once / save a test photo / score recognition |
| `build_duplo_manifest.py`, `build_duplo_left_manifest.py`, `convert_left_only_dataset.py`, `train_left_duplo.py` | training data + left-arm training |
| `tests/` | offline tests (section 7) |
| `scripts/start_models.sh` (VM), `scripts/start_duplo.sh` (robot), `scripts/duplo.ps1` (laptop) | the 3 start scripts |

### 2.1 One pick (`duplo_client.py --vla-led`, the teacher's runner style)
| Step | Who |
|---|---|
| Head camera finds the brick (colour, shape, cell, angle) | our recognition |
| Takeoff from Home (first pick only; later picks start from where the arm is) | his takeoff arc |
| To the cell's hover: straight line | his `condition_approach_actions` |
| Line up + turn + descend in one curved move (corrects up to 60 mm, turns up to 60 deg) | his `_plan_aligned_hover_descent` shape, DUPLO numbers |
| **When to close** (if the model has not closed after 2 chunks, the code closes: his fallback) | **VLA** |
| Small centring slide (> 3 mm), then close | our grip fix |
| Straight lift to 23 cm | code |
| Carry to above the pad | **his carry arc** (`code_transport`, since 26 Nov; before, the model carried) |
| **Where over the pad to let go** | **VLA** (his `condition_placement_actions` straightens the path; left arm: the model's own release, his placement is right-arm only) |
| Lift up, check the brick is on the pad | code (head camera, or the wrist camera over the pad) |

VLA share is now the same as the teacher's runner (~25-30%): the model decides when to close and where to let go.
Every helper is behind a switch (`--no-teacher-approach`, `--no-code-transport`, `--pick-mode aim`).
Smoothness: his smoothing + joint-step refine, prefetch (0.6 s early) + 8-step chunk blending.
Red bricks: the wrist camera says plate or 2x2 at the grip (`[RED CHECK]`); the head camera is ~50/50 on the left.

### 2.2 The dashboard (`duplo_panel.py` + `duplo_bridge.py` + `duplo_dashboard.html`)
- Every button sends the **teacher's real command** to his `SessionService` (his safety rules unchanged):
  Claim control, Start session, Start (`START_BATCH`), Next colour (`UPDATE_PRIORITY`), Pause, Resume, Cancel,
  Home (`RETURN_HOME`), Close session. Test scenes and quick presets as on his page.
- **Our extras:** table map of every recognised brick (refreshed every 1.5 s when idle), drag-and-drop pick queue
  (the front brick sets his next colour), all three cameras (his page had no left wrist), results per pick
  (arm, who closed, how far off, wrist plate/2x2), commands and events tabs, red notification for refused commands.
- **Between bricks** the arm stays up and goes straight to the next one; Home only before switching arm, at the end
  of a clean batch, or with the Home button. After a place, a missing brick or an empty-looking table is
  looked at again for 3 s.
- **Changing the next brick mid-pick** (his rule): works until the gripper starts to close, even when already lined
  up: the pick stops, lifts straight up with the gripper open, and the new brick is picked. After the close the
  change waits for the next pick (red notification). His bridge hooks `request_pregrasp_preempt` /
  `preempt_to_safe_hover` are implemented in ours.
- **Heartbeat:** the browser tells the robot "still here" every 0.9 s; if it stops for **60 s** (his default 3 s) the
  session pauses the robot. Keep the tab in front.
- A pick stopped from the dashboard never waits in the robot terminal; use the page's Home button (empty gripper).
- His session shows one brick per colour at a time (his "ambiguous" rule); the next one of a colour appears after the
  first is placed (Clear the table mode). Typed colour orders pick one brick per colour (his rule).

---

## 3. Results

- **Recognition:** 92/94 test photos, right demos 93/99, left 63/64. Red plate vs red 2x2 from the head camera:
  left 6/12, right 4/4 -> the wrist camera decides at the grip.
- **25 Nov:** right arm cleared the table 3/3 through the dashboard, no Home between bricks.
- **26 Nov (robot):** right alone and left alone "perfect"; both arms: 3 placed + 2 mid-pick switches
  (`duplo_panel_112928`). A teal 2x4 at 135 deg ~4-5 cm off its cell stopped safely -> line-up limits raised to 60 mm.
- **Known limits:** bricks lying on their side are not handled (keep them off their side; upside down is fine, same footprint); 135 deg and diamond angles were
  never recorded (the code does more of the turning there); a brick taken away during its own pick stops the batch.
- **Model quality** (for December): steady ~2 cm grip bias and 4-6 mm/step wobble -> centred demos + longer training.

---

## 4. Recording (short version)
- Task 12 `duplo_pick_place_right` (99 demos), task 13 `duplo_pick_place_left` (64 demos). One fixed sentence, one
  brick per demo, drop on the pad, R/L grids only.
- `~/lumosteleop/configs/tasks.yml` holds the vendor's login tokens: **never print, copy or commit it**. Show only your
  task: `grep -n -A3 "task_id: 12" ~/lumosteleop/configs/tasks.yml`.
- Robot tmux: `./lumosteleop image-server`, `./lumosteleop collect <TASK_ID>`. Stop the dashboard first (one program on the arms).
- Grip rule: long bricks at 0/45/135 deg on the long sides; at 90 deg the two short ends; squares on two flat sides.
  Wrist straight down, slow descent.
- **Next recording:** left arm, M1-M3, every piece (20 demos + 1 pilot), then retrain the left model so the VLA picks the middle like L1-L9.

## 5. Training (short version)
On the VM (stop the servers first): teacher's `convert_right_only_dataset.py` (left: our `convert_left_only_dataset.py`),
10,000 steps, batch 8, from the teacher's `010000` checkpoint, 2-4 h on the L4. Models in `~/smolvla/outputs/`
(`duplo_right7_10k`, `duplo_left_10k`), backup `gs://vla-duplo-data/models/`. Resume after the 4 h limit:
`lerobot-train --config_path=<ckpt>/pretrained_model/train_config.json --resume=true`.
Demo `states.qpos` uses a different Euler order: use `actions.pose`.

---

## 6. How to run (3 commands)

Once: upload `scripts/start_models.sh` to the VM (browser SSH window, Upload file).
Start the VM in the Google Cloud page, wait ~2 min, then:

| # | Where | Command |
|---|---|---|
| 1 | VM | `bash ~/start_models.sh` (both models; or `right` / `left`) |
| 2 | Laptop PowerShell | `& "C:\intern\Lego Sorting\scripts\duplo.ps1" open` (copies code, tunnel, opens the browser) |
| 3 | Robot | `bash ~/smolvla/src/start_duplo.sh both` (or `right` / `left` / `mock`) |

The page: **http://127.0.0.1:8096** (teacher's page: `/classic`). Start session, choose what to do, Start.
After a run: `& "C:\intern\Lego Sorting\scripts\duplo.ps1" logs` (or `scp -r "lumos@<ROBOT_IP>:~/smolvla/logs/duplo_panel_*" "C:/intern/Lego Sorting/logs"`).
Finish: Ctrl+C on the robot, stop the VM. Optional: the VM can start the models at boot (`startup-script`, text in `RUN_COMMANDS.md`).
Only copy code: `duplo.ps1 copy`. One pick without the dashboard and the long manual commands: `RUN_COMMANDS.md`.

---

## 7. Offline tests (laptop, from `tools\`, need `C:\intern\station-lite\src`)
| Command | Checks |
|---|---|
| `python test_recognize.py` | recognition on all labelled photos |
| `python tests\test_duplo_panel.py 28` | his session + our bridge in mock on scene photo 28 |
| `python tests\test_duplo_panel_live.py 4` | dashboard + real pick code on a fake arm replaying demo 4 |
| `python tests\test_switch_midpick.py 4` | a next-colour change while descending: stops before closing, re-picks |
| `python tests\test_vla_flow.py 4` | one `--vla-led` pick on a fake arm |
| `python tests\run_panel_mock_local.py 28` | the whole dashboard on the laptop (mock): open http://127.0.0.1:8197 |

---

## 8. Still to do
**Tested on the robot:** queue in drag order (drag again = off the queue), Pause anytime + Resume; 27 Nov: map rule
(snap + stay), no grey fade, queue/map no blinking, button lock, faster camera pictures: all OK (user).
**Done on the laptop, not yet tested on the robot** (copy with `duplo.ps1 open`):
- Pause button turns grey ("Paused") once pressed, until Resume; pressing it again says "press Resume".
- Safety lock: while running only Pause works; other buttons greyed, red "Press Pause first" toast.
- The red "brick in its gripper" toast only when the gripper really holds one.
- Map: own head look every 0.5 s also during picks; a brick on a grid line keeps one spot; a brick cut in two by a
  black line is joined again; yellow minimum 120 -> 70 px; map_debug photos only when a brick leaves the map.
- Cameras on the page: ~5-8 pictures a second (was 1).
- 27 Nov: map keeps each brick where it was first snapped (nearest cell, nearest 0/45/90/135); it changes only when 6 of
  the last 7 looks (~3 s) agree on something else; no grey fade; queue and map redraw only on a real change (no blinking).
- 27 Nov: middle strip M1-M3 robot-tested: 2 left picks, both closed by the model, both placed.
- 27 Nov (laptop): **bricks close together, step 1**: the bridge sends his selector each brick's real distance to the
  nearest brick (head camera, centre to centre, ~2.8 mm/px) instead of a fixed 80 mm; most room first within a colour;
  his 30 mm 'not yet' rule, except the roomiest brick on the table is always allowed (scene 30: no deadlock, cleared).
- 27 Nov (laptop): **finger-path check** (step 2 of close bricks; not in the teacher's code): at the hover the wrist
  photo is checked for ANOTHER brick in either finger's strip (face + 1.5 mm out to 46 mm, 20 mm wide, >= 30 mm2 of it).
  Square piece with free other faces -> grip turned 90 deg; otherwise no descent, the brick goes back on his list
  (his empty-grasp retry, 2 attempts) and waits until a brick is placed, so the neighbour goes first. A second check
  at grip height lifts away if something was missed. 100 robot grip photos: 5 flagged, all real (incl. pick 7 of
  run 124003), max 17 mm2 on the clean 95. Switch: --no-finger-check. VLA share unchanged. tests/test_finger_check.py.
- 27 Nov (laptop, run 130613): finger check worked on the robot (yellow 2x4 R1 skipped, teal R5 first). Fixed: the lift
  check goes by the wrist's grip mode (short ends = long brick, up to 65 mm), not the head shape (a half-hidden teal 2x4
  read as 2x2 -> his 'uncertain' pause); a queue change during the arm-switch Home no longer starts the old arm's pick
  (one Home trip instead of two).
- 27 Nov (laptop): a teal 2x2 and a teal 1x2 touching (R5 + R2) read as one teal 2x4 at 90 deg: teal blobs of 2x4 size
  are now split when their width steps (wide 2x2 part, narrow 1x2 part) AND the wide part is 2x2-sized; all real teal
  2x4s stay whole (10/10 recordings, 14/14 photos, no new false alarms). Map also frozen while an arm hovers over the
  grid (not over the pad).
- 27 Nov (laptop): three touching same-colour pieces (teal 2x4 + 2x2 + 1x2, run 130613 looks 20-21) were cut into only
  two: a big blob may now be cut into three when three parts fit the piece sizes better (THREE_WAY_GAIN). The count is
  right in both looks, shapes of the cut parts still approximate; of 374 photos only those two change.
- 27 Nov (laptop): place check also counts "gripper open + brick gone from its cell" (teal on cork was missed).
- 27 Nov (laptop): the brick being picked has a pulsing green outline on the map.
- 27 Nov (laptop): the map is frozen while a pick runs (the arm hid bricks, so they vanished or turned); the brick
  being picked is drawn grey and leaves the map when placed.
- 27 Nov (laptop): yellow 2x4 read as 2x2 when partly hidden or at 90 deg in the middle strip (186-231 px): from 150 px
  up, 1.55x longer than wide = 2x4 (recordings 176/183, photos 104/116, 4 robot photos fixed). Map: a shape change
  shows after 4 of 5 looks (~2 s), the angle stays sticky (6 of 7). The arm goes Home after a 3 s empty table.
- 30 Nov robot (runs 093912, 094532): the 27 Nov list above was copied and run. Left wrist camera gave no pictures at
  first (image server restart fixed it). Finger check worked, but the right arm went to a yellow 2x4 R1 four times
  (teal 1x2 R4 touching it never picked) and the batch ended 'no progress'; a yellow 2x4 moved ~12 cm mid-pick
  stopped the pick (wrist aim limit 60 mm).
- 30 Nov (laptop, added on; old behaviour kept): **blocker memory**: a blocked brick remembers WHICH brick is in its
  fingers' way (nearest brick of the colour the wrist saw, from the head look), that brick goes first (most room for
  his selector), and the blocked one is retried only once it is gone (an arm hiding it does not count as gone).
  Unknown blocker = the 27 Nov rule (retry after any place). **Moved brick**: the wrist sees the brick > 60 mm from
  where the head camera put it -> no descent, up, his retry looks again and picks it at its new cell; a spot that says
  "moved" twice goes down the old way (`--no-repick-moved` = always the old way). **Live map**: during picks the map
  keeps updating except the cells within 90 mm of a hand (and the pad when a hand is near it); arm position unknown =
  frozen as before. **Log**: "his record now points at X in L3 (he matched it by colour)" instead of the wrong
  "same cell"; "[END] not picked (...)" instead of "placed" after a skip. Tests: tests/test_blocker_map.py (run
  094532 positions), tests/test_moved.py; finger/exact/pause/switch tests unchanged.
- 30 Nov robot run 104506: teal R2 placed; the yellow 2x4 R6 was moved AFTER the hand lined up over it -> at grip height
  the wrist saw nothing -> the old code-aim fallback flew back to the head camera's cell R6, saw nothing, stopped.
  Added (teacher's rule from live_robot_runner: a wrist-aligned hand is never pulled back to the grid cell; no close when
  the block is far off): after the fallback's straight-up, the wrist looks from where the hand is; brick within 60 mm ->
  code aim from HERE; not seen / further -> PICK_MOVED (head camera looks again, re-pick). `--no-repick-moved` = old
  fly-to-cell. tests/test_moved_after_align.py 4 gone = OK; "near" cannot be checked offline (the fake wrist picture
  does not follow the arm; the old path fails the same way there) -> robot test.
- 30 Nov (user): **back to Friday's code.** duplo_bridge.py + duplo_client.py restored to their end-of-27-Nov state
  (all other files were unchanged); today's add-ons (blocker memory, moved-brick re-pick, live map, log lines) are kept,
  NOT running, in `_archive/2026-11-30/today_addons/` (with their 3 tests). Reason: replacing the code-aim fallback's
  fly-to-cell step stopped Friday's re-pick of shifted bricks. Any add-on comes back one at a time, around Friday's
  steps, after a robot test.
- 30 Nov robot run 111214 (Friday's code): user moved the teal during the last descent (testing recovery) -> wrist
  followed 59 mm, lined up, closed on nothing -> the pick STOPPED (Friday's code never retried an empty close; Friday's
  re-picks were finger-check retries + the wrist following shifts <= 60 mm). Added on top of Friday's code: **empty
  close -> his empty-grasp retry** (arm already open + up; his session looks again and retries, 2 tries per brick,
  then the operator); `--no-empty-retry` = stop as before. Logging only: wrist photo at every hover look
  (`approach_NN_wrist.jpg`) and code-aim step (`aim_N_wrist.jpg`); a retry gets its own folder (`..._try2`).
  tests/test_empty_retry.py OK; Friday's 4 tests unchanged.
- 30 Nov afternoon (run 141050): the user moved the teal R2 -> R8 while the arm flew there; Friday's code stopped
  (82 mm, too far to trust). Re-added ONLY the hover check from the morning add-on: wrist sees the brick > 60 mm
  from its cell at the hover -> straight up, his empty-grasp retry looks again, the arm goes to the new cell
  (`--no-repick-moved` = off). The code-aim fallback (fly to cell) stays Friday's. Tests: test_moved.py,
  test_empty_retry.py + Friday's 4.

**Done 27 Nov:** middle strip recorded: 20 left demos on task 14 `duplo_middle_left` (no pilot). The left arm
already picks all angles, so its extra round (rows 65-84 of the left plan) is dropped.

**Next:**
0. **Middle strip pickable (laptop, 27 Nov):** the 20 takes are in `duplo_demos61127	ask_duplo_middle_left`, all good;
   M1 (0.365, -0.306), M2 (0.318, -0.302), M3 (0.264, -0.299) added to the left cell table in `duplo_aim.py`; left manifest
   now 84 rows. NEXT: copy code, test the CURRENT left model in M1-M3 (8/10 per piece); top-up training only if it fails.
1. ~~Touching 2x2s~~ DROPPED 27 Nov (user): rare when bricks are thrown; the wrist sees the gap only when the pair lies
   across the gripper (picks 8, 12 of run 110638 were fine), not along it. NEW instead: **bricks close to each other**:
   step 1 = give his selector the real gap to the nearest brick (we send a fixed 80 mm, so his 30 mm rule + 'roomiest
   first' never run); step 2 only if needed = turn a square's grip / open the gripper less; step 3 = robot test.
2. Test the rest of the list above on the robot (lock, grey Pause, map with a brick on a line, camera speed).
3. Orientation on the map (#4): angle text on the brick, click for details, warning for untrained angles.
4. Pad: a yellow on the cork reads only ~55 px (strict pad mask), so the map misses placed yellows there.

**After the close-bricks test (user, 27 Nov):** go through the teacher's bridge (`v070_demo/live_robot_runner.py`,
`executor_bridge.py`, `perception_adapter.py`) for anything useful we don't use yet; then tidy our code: take out
what is no longer used (old switches, dead fallbacks, unused helpers), keep every helper that is still behind a switch,
re-run all tests after each removal.

**Do later:**
1. ~~Red 2x2 vs red plate picks~~ DROPPED 27 Nov: both are picked the same way (square grip, same height) and sorting goes
   by colour, so only the dashboard's label is a guess.
2. **Middle strip** (27 Nov plan, Claude doc "DUPLO Middle Strip Recording"): 20 left demos + 1 pilot on task 14
   `duplo_middle_left` (same sentence as 13; the December right-arm yellow task becomes 15)
   (yellow 2x4 and teal 1x2 at 0/90 deg in M1-M3 + 45 deg in M2, red plate and 2x2 in M1-M3), then measure the cells,
   retrain the left model on all 84 from `duplo_left_10k`, serve on 8012, test 8/10 per piece in the middle.
3. **Show the teacher** (dashboard, both arms, mid-pick switch, exact-brick queue, Pause), compare with his runner,
   then improve smoothness (25 Nov: "show the results first, then we improve it").
4. Sorting: 3 boxes in the middle (positions being decided), drop pose per arm per box, colour -> box.
5. December: yellow slice (30 demos, no code help), colour sentences, retrain longer, DAgger.
6. Find out why `duplo.ps1 logs` failed (send the error); the two manual `scp` lines work.
7. Delete old photos? (25 Nov: "after today help me delete all the pics"): never confirmed which; the `logs\`
   photos are what lets us check runs, and `recog_scenes\` is the recognition test set, so say which to remove.
8. Optional: Pause bites only after the move already running (up to ~7 s); long moves could be cut into ~1 s
   pieces so it stops sooner. The hardware e-stop is for emergencies.

Decided (not to do): wrist photos to check "not upright" (removed 26 Nov); upside-down bricks are fine to pick;
two 2x2s are not put close together for now (until the wrist seam check works).

Known limits: the head camera (~12 px a brick) cannot tell a 2x2 on its side from a 2x2 at 45 deg, nor two touching
2x2s from a 2x4 (the wrist check above is the fix for picking). A hand on the grid can show as a red brick.

## 9. Troubleshooting
| Message | Fix |
|---|---|
| `start_duplo.sh` asks about programs on the arms | arms at Home? type `yes` |
| `no answer on ...:8011/8012` | VM stopped, `start_models.sh` not run, or firewall `allow-robot-8011` needs `tcp:8011,8012` |
| `INVALID PARAM DATA` flood | two programs on the arms: stop the dashboard first |
| `EnvironmentNameNotFound: smolvla` | that command is for the VM, not the robot |
| batch pauses, `controller_disconnect_timeout` | bring the tab to the front, Claim control, Resume |
| `aim: shift .. mm is too large to trust` | brick far off its cell centre (> 6 cm) or at an untrained angle: centre it |
| a brick picked twice / named `_c2` | normal: his session renames a brick it sees again |
| `ImportError 'datasets' is required` (convert) | `pip install "lerobot[dataset]==0.7.0"` in the smolvla env |
| `lerobot-train: unrecognized arguments: --wandb.enable=false` | LeRobot 0.7.0 has no wandb option: `sed -i 's/"--wandb.enable=false", //'` in the trainer |
| `SafetensorError: No space left on device` while saving a checkpoint | disk full (dataset cache ~23 GB + data + env): resize the VM disk to 200 GB, reboot, resume from the last good checkpoint |
| VM `gcloud storage cp` to the bucket: `403 ... storage.objects.create` | the VM's own account is read-only: `gcloud auth login --no-launch-browser` (your account), then copy |
| VM `gcloud storage cp` from the bucket: `403 ... storage.objects.get` | give the VM's service account Storage Object Viewer on the bucket |
| `scp ... mkdir ...": Invalid argument` | no `\` right before the closing `"` of a Windows path |

## 10. Rules we keep
- One new thing at a time; test before adding the next. Code helps the model, never replaces it; every helper behind a switch.
- Only one program on the arms. Bricks upright. Hand on the e-stop.
- Never commit secrets (`tasks.yml`, VM IP, project ID, account names). Stop the VM when idle.
- All DUPLO files in `C:\intern\Lego Sorting`.
