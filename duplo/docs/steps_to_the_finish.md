# DUPLO Sorting: Steps to the Finish

Nov 23, 2026 · @yjthecoder

## What we're building

Both Station Lite arms sort upright DUPLO pieces from the white grid into boxes by colour. The camera code finds each piece and its colour; a SmolVLA model per arm does the grab; our code decides which arm, which box and where to drop.

The parts go in this order, because each one needs the one before it to work:

1. **Right arm model:** train on the 99 new demos and pass the pick test.
2. **Left arm model:** record, train from the new right-arm model, pass the same test.
3. **Sorting logic:** colour → box → drop pose. Code only, built in mock mode while 1 and 2 train.
4. **Both arms together:** first taking turns, then moving at the same time.
5. **Sideways and upside-down pieces:** after everything above works.

## Part 1: Right arm, trained on the 99 demos

Train the teacher's `010000` model further on the 99 new demos only, then check it picks every piece 8 times out of 10. The teacher's old 35 are left out because their wrist is tilted.

| # | Step | Where | Who | Done when |
| --- | --- | --- | --- | --- |
| 1 | Copy all takes from the robot to `C:\intern\Lumos Stationlite\duplo_demos` (`scp -r lumos@<ROBOT_IP>:~/lumosteleop/data/202611* ...`) | laptop | you | both date folders are there |
| 2 | Build the manifest: the first 3 takes (pilots) left out, 99 rows matched to the checklist, 87 train / 12 holdout | laptop | Claude | `build_duplo_manifest.py` says 99 rows, no problems |
| 3 | Upgrade the VM to `g2-standard-8` (STOP → Edit → machine type → Save → START) | Google Cloud | you | `free -h` shows about 31 Gi |
| 4 | Upload the demos and the manifest to the VM | laptop → VM | you | `ls` on the VM shows 102 take folders |
| 5 | Edit the teacher's scripts: drop the fixed 35/10 count, set the DUPLO task text, new dataset name | VM | Claude gives the edits | the converter accepts the manifest |
| 6 | Convert the train and holdout splits | VM | you | "Converted 87 train episodes" and "12 holdout" |
| 7 | Train in tmux from `010000` (`SMOLVLA_BASE_SNAPSHOT=~/smolvla/checkpoints/010000/pretrained_model`), about 10,000 steps, 2–4 h | VM | you | a new checkpoint folder appears |
| 8 | Serve the new checkpoint: same server command, new `--checkpoint` | VM | you | robot `curl /health` shows the new checkpoint |
| 9 | Test each of the 7 pieces 10 times | robot | you + Victor | 8/10 or better per piece |

If a piece scores under 8/10: record 5–10 more demos of that piece where it failed, and train again from the new checkpoint. Keep `010000` so you can always switch back.

## Part 2: Left arm

The left arm needs its own model, because the teacher's code only knows the right wrist camera and the right arm's 7 numbers. Recording and scripts can start while Part 1 trains; training waits for the new right-arm model.

1. **New task 13** `duplo_pick_place_left`: a copy of task 12 in `tasks.yml`, same way as before. Show it only with `grep -n -A3 "task_id: 13"`.
2. **Record 60 demos** with the left controller, on the left arm's own grid (L1–L9, the mirror of R1–R9), same grip rules (straight down; long sides at 0° and 45°, short ends at 90°). One colour per shape is enough, because colour comes from the camera code:

| Piece | Demos | Cells and direction |
| --- | --- | --- |
| yellow 2x4 | 23 | L1–L9 at 0° and 90°, L1, L3, L5, L7, L9 at 45° |
| teal 1x2 | 19 | L1–L9 at 0°, L1, L3, L5, L7, L9 at 90° and 45° |
| red plate | 9 | L1–L9 |
| one 2x2 | 9 | L1–L9 |

3. **Left copies of 3 scripts** (Claude makes them): converter, trainer and robot client, with `right_wrist_camera` → `left_wrist_camera` and the right arm's 7 numbers → the left's.
4. **Manifest, upload, convert:** same as Part 1 steps 2, 4 and 6.
5. **Train from the new right-arm checkpoint** (not `smolvla_base`): it already knows the table and the pieces, so \~50 demos can be enough.
6. **Serve on a second port** (8012) next to the right arm's 8011, on the same L4.
7. **Test** each piece 10 times on the left half: 8/10 passes.

The full 60-row checklist is in the DUPLO Grasp Recording Plan doc, section "Left arm: task 13". Write L1–L9 on the left grid's cells before recording.

## Part 3: Sorting logic

Sorting is plain code around the models: the models only pick up; the code decides what, with which arm and where it goes. It is built and tested in `--mode mock` (no robot, no GPU) while the models train.

1. **Find:** the head camera code gives each piece's colour, shape and grid cell (works today).
2. **Choose the arm:** pieces on the right grid → right arm, left grid → left arm (each arm has its own 3 × 3 grid; the brown target sits between them). Until Part 2 passes, the right arm takes everything it can reach.
3. **Choose the box:** one box per colour (red, yellow, teal). Decide where each box sits; each box gets a fixed drop pose per arm.
4. **Pick:** send the piece to that arm's model (its server) and wait until the gripper has closed and lifted.
5. **Drop:** move to the box's drop pose with code (no model), open, go Home.
6. **Repeat** until the camera sees no piece left; stop on any failed pick after 2 tries and report it.
7. **Mock test**, then a real run with the right arm only, then with both arms (Part 4).

To decide: where the 3 boxes go, and their drop poses (taught once with teleop and saved).

## Part 4: Both arms together

Start with the arms taking turns, because it cannot collide; move to true simultaneous only once turns work.

**Stage A: taking turns**

1. Two servers on the same L4: right arm on 8011, left arm on 8012 (24 GB holds both).
2. One runner script: it picks the next piece, sends it to the arm for that half, waits for that arm to drop and go Home, then starts the other arm.
3. Test: 6 pieces mixed over both halves, all sorted, no arm moves while the other is out.

**Stage B: at the same time** (only after A passes)

1. Each arm works only on its own grid and its own boxes, so their paths never cross.
2. A shared middle zone: only one arm may be in it at a time (the runner holds a lock).
3. Expect slower answers: two models share one GPU, about 360 ms each alone, more when both ask at once. If it gets stop-go, try `--async-prefetch` first, then a bigger GPU.
4. Test with the E-stop ready: start slow, 2 pieces per side, then the full set.

## Part 5: Sideways and upside-down pieces

This comes last, because it needs new grasps and new demos, and rushing it can break the upright picks. Pieces do not need turning upright: they go into the boxes as they are.

1. Measure each piece lying sideways and upside down with `measure_pieces.py`, and check the camera code still finds it.
2. Decide one grasp per pose (e.g. sideways 2x4: fingers on the top and bottom faces).
3. Record a small set per pose (about 10 per piece and pose) for one arm.
4. Train from that arm's latest checkpoint with all its old demos plus the new ones, so the upright picks are not forgotten.
5. Test upright and new poses together: upright must still pass 8/10.

Open question for the teacher: is this needed for the final demo, or is upright with both arms enough?

## Time savers and rules for every step

- **Never wait on the GPU.** While a model trains (2–4 h), record, test or write code for the next part. Start long training runs before leaving for the day.
- **Stop the VM when idle.** It bills while running. For an overnight run, add `sudo shutdown -h +300` so it switches itself off after about 5 h.
- **Fewer demos where code does the work.** Colour and position come from the camera code, so the model only needs each shape, not each colour.
- **Build on the last model.** Train each new model from the latest checkpoint, never from zero. Keep every old checkpoint folder.
- **One new thing at a time.** If a test fails, only one part changed, so the cause is clear.
- **Same rules in every demo:** straight down; long sides at 0° and 45°; short ends at 90°; close, wait 1 s, lift straight up; a bad take goes to `data_reject` and is redone.
- **Keep secrets out:** never share `tasks.yml`; keep the VM IP, project ID and account name out of GitHub.
