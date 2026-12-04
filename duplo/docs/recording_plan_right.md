# DUPLO Grasp Recording Plan

Nov 20, 2026 · @yjthecoder

## Why we record

We record 110 new demos because the camera now finds every DUPLO piece, but the model still grabs like it was taught: one wooden cube, arm slightly tilted.

- **Arm comes down sideways:** the teacher's 35 demos were tilted, so the model copies the tilt.
- **Red plate fails:** it is about 10 mm tall, so a tilted hand hits the table with one finger before it closes.
- **2x4s and 1x2 fail:** the model has never grabbed a long or thin piece, so it uses the cube's width and angle.

The fix is new demos done one consistent way: wrist straight down, fingers across the short side.

## Before you start

Set the table up exactly as it will be at test time, because the model learns the scene as well as the grab.

- Same table, lighting and camera positions as the test runs.
- Brown target area in its usual place.
- One piece on the table per demo, nothing else in view.
- Use the grid labels R1–R9 exactly as marked on the table.
- Check with Victor that the teleop can hold the wrist straight down. If it cannot, fix the setup first, or the new demos will be tilted too.

**Directions for long pieces** (2x4s and the 1x2):

| Direction | Long side points |
| --- | --- |
| 0° | left–right, parallel to the robot's front edge |
| 90° | toward and away from the robot |
| 45° | diagonal |

&#91;embedded content: where the 2x4 and 1x2 sit in a cell · 3 directions\]

Put the piece's centre on the cell's centre, every time. A 2x4 (64 mm) is longer than a cell (about 45 mm), so its ends reach into the neighbouring cells; that is fine with one piece on the table. The 1x2 fits inside any cell in every direction.

## The plan: 99 demos

Record 20 demos for each piece that fails and 10 for each 2x2, covering all 9 cells; do one piece at a time, all its demos in a row.

| Piece | Demos | Cells and direction |
| --- | --- | --- |
| yellow 2x4 | 30 | R1–R9 at 0° (9) · R1–R9 at 90° (9) · R1–R9 at 45° (9) · R5 at 0°, 90° and 45° (3) |
| teal 2x4 | 10 | R1, R3, R5, R7, R9 at 0° (5) · R1, R3, R5, R7, R9 at 90° (5) |
| teal 1x2 | 23 | R1–R9 at 0° (9) · R1–R9 at 90° (9) · R1, R3, R5, R7, R9 at 45° (5) |
| red plate | 9 | R1–R9 centred (9) |
| red, yellow, teal 2x2 | 9 each (27) | R1–R9, one each |
| Total | 99 | all kept and ticked |

The 2x2s already work. They are re-recorded so the model learns one grab style for every piece instead of two. At about 1 minute per demo including reset, the whole plan takes 2–3 hours; split it with Victor by piece.

## Recording steps

Record a 2–3 demo pilot first, then everything, then hand over for the manifest; you never fill the manifest by hand.

**The task: 12, `duplo_pick_place_right`.** Added on the robot on 20 Nov at the teacher's request, as a copy of task 11 (`block_pick_place`). Each day's demos land in `~/lumosteleop/data/<YYYYMMDD>/task_duplo_pick_place_right/`, apart from the wooden-block ones. The left arm will get its own task later (`duplo_pick_place_left`). The task list is `~/lumosteleop/configs/tasks.yml`; a backup is at `~/tasks.yml.bak_<date>`. That file holds the vendor's login tokens: never copy, share or commit it, and only show it with `grep -n -A3 "task_id: 12" ~/lumosteleop/configs/tasks.yml`.

**A. Before you start**

1. Laptop on the robot by Ethernet, headset charged and on dblink, E-stop person ready, homing path clear.
2. Table: one piece and the brown target area only, same lights as the test runs.
3. On the robot, check nothing is already running: `~/lumosteleop/lumosteleop status; pgrep -fc start_xr_img_server`

**B. Start teleop with task 12** (pick ONE way, never both)

- Toolkit: go to the folder that holds `teleop.sh` (find it with `find / -name teleop.sh 2>/dev/null`), then `./teleop.sh start 12`. The arms go Home by themselves. Check with `./teleop.sh status` (collect = RUNNING).
- Or manual, in tmux: window 0 `cd ~/lumosteleop && ./lumosteleop image-server`, window 1 `cd ~/lumosteleop && ./lumosteleop collect 12`.
- Check the right folder appears after the first take: `ls ~/lumosteleop/data/$(date +%Y%m%d)/` shows `task_duplo_pick_place_right`.

**C. Connect the headset**

1. Headset browser, new private tab: `https://<ROBOT_IP>:8012/?ws=wss://<ROBOT_IP>:8012`, then Enter VR. Both controllers tracked.
2. **Right A**: the arms follow. Move slowly.
3. Press the trigger and check the **real gripper closes**. On 20 Oct, 14 demos were lost because the trigger sent nothing.

**D. Pilot (2–3 demos)**

1. Right B, wave a hand at the cameras for 5 s, right B, then run the check below: `RESULT: OK` and all 3 cameras `moving OK`. Move that test take to `~/lumosteleop/data_reject/`.
2. Record 2–3 real demos (yellow 2x4, R1 0° first).
3. Replay one with Victor: wrist straight down? Send Claude one demo folder to test-convert before going on.

**E. Each demo** (follow the checklist order)

1. Put the piece on its cell and direction. Arms at Home.
2. **Right A** (follow), then **right B** (start recording).
3. Do the 8 moves in "How each demo goes".
4. **Right B** (stop and save), then **right A** (arms go Home). Wait for `successfully saved` before the next right B.
5. Check it: `~/miniforge3/envs/lumosteleop/bin/python ~/replay_work/6_tools/episode_tools.py check`
   - `VERDICT: KEEP` → tick the checklist row, next row.
   - BAD or a take you didn't like → left A, or move the folder to `~/lumosteleop/data_reject/`; redo the same row. Never rename folders inside the task folder.
6. Write down the time you start each new piece (e.g. "yellow 2x4 started 14:03").

**F. End of the session**

1. Right A (arms Home), headset off, someone supports the arms, then `./teleop.sh stop`.
2. Audit: `~/miniforge3/envs/lumosteleop/bin/python ~/replay_work/6_tools/episode_tools.py audit`. The OK count should match your ticks.
3. Copy the day's data folder to the laptop and tell Claude: the manifest is built from the folder times, the ticked checklist and your start times.

## How each demo goes

Every demo follows the same 8 moves at a steady speed, because the model copies habits as well as the grab.

1. **Start at Home.** Arm out of the head camera's view, no hands in the picture when recording starts.
2. **Move above the piece**, about 20 cm high (the run's hover height).
3. **Turn the wrist to match the piece.**
   - Long pieces at **0° and 45°**: fingers land on the two long sides, closing across the short side.
   - Long pieces at **90°**: **don't turn the wrist.** Keep it the same as at 0° and grip the **two short ends**. Open the gripper fully first: the 2x4 is about 64 mm long and the gripper opens to about 80 mm, so only about 8 mm is left each side. Centre carefully. Do this for **every** 90° demo, every cell.
   - Square pieces: any side.
4. **Point the wrist straight down, then go straight down slowly.** No tilt, no sideways approach.
5. **Grab height.**
   - Bricks: close about halfway up the brick.
   - Plate: fingertips 2–3 mm above the table, then close.
6. **Close, wait about 1 second, lift straight up.**
7. **Move to the brown area, release, go back to Home.**
8. **Anything went wrong** (slip, bump, re-grab): delete that demo and redo the same cell and direction. The model copies mistakes too.

Record 2–3 demos first and replay one with Victor: check the wrist really is straight down and the files save. Then record the rest.

## Checklist

Tick each demo once it is kept; a deleted demo stays unticked until its redo is kept. Add a comment on a row for anything odd.

**yellow 2x4 (30)**

- [x] 1\. R1 · 0°
- [x] 2\. R2 · 0°
- [x] 3\. R3 · 0°
- [x] 4\. R4 · 0°
- [x] 5\. R5 · 0°
- [x] 6\. R6 · 0°
- [x] 7\. R7 · 0°
- [x] 8\. R8 · 0°
- [x] 9\. R9 · 0°
- [x] 10\. R1 · 90°
- [x] 11\. R2 · 90°
- [x] 12\. R3 · 90°
- [x] 13\. R4 · 90°
- [x] 14\. R5 · 90°
- [x] 15\. R6 · 90°
- [x] 16\. R7 · 90°
- [x] 17\. R8 · 90°
- [x] 18\. R9 · 90°
- [x] 19\. R1 · 45°
- [x] 20\. R2 · 45°
- [x] 21\. R3 · 45°
- [x] 22\. R4 · 45°
- [x] 23\. R5 · 45°
- [x] 24\. R6 · 45°
- [x] 25\. R7 · 45°
- [x] 26\. R8 · 45°
- [x] 27\. R9 · 45°
- [x] 28\. R5 · 0°
- [x] 29\. R5 · 90°
- [x] 30\. R5 · 45°

**teal 2x4 (10)**

- [x] 31\. R1 · 0°
- [x] 32\. R3 · 0°
- [x] 33\. R5 · 0°
- [x] 34\. R7 · 0°
- [x] 35\. R9 · 0°
- [x] 36\. R1 · 90°
- [x] 37\. R3 · 90°
- [x] 38\. R5 · 90°
- [x] 39\. R7 · 90°
- [x] 40\. R9 · 90°

**teal 1x2 (23)**

- [x] 41\. R1 · 0°
- [x] 42\. R2 · 0°
- [x] 43\. R3 · 0°
- [x] 44\. R4 · 0°
- [x] 45\. R5 · 0°
- [x] 46\. R6 · 0°
- [x] 47\. R7 · 0°
- [x] 48\. R8 · 0°
- [x] 49\. R9 · 0°
- [x] 50\. R1 · 90°
- [x] 51\. R2 · 90°
- [x] 52\. R3 · 90°
- [x] 53\. R4 · 90°
- [x] 54\. R5 · 90°
- [x] 55\. R6 · 90°
- [x] 56\. R7 · 90°
- [x] 57\. R8 · 90°
- [x] 58\. R9 · 90°
- [x] 59\. R1 · 45°
- [x] 60\. R3 · 45°
- [x] 61\. R5 · 45°
- [x] 62\. R7 · 45°
- [x] 63\. R9 · 45°

**red plate (9)**

- [x] 64\. R1
- [x] 65\. R2
- [x] 66\. R3
- [x] 67\. R4
- [x] 68\. R5
- [x] 69\. R6
- [x] 70\. R7
- [x] 71\. R8
- [x] 72\. R9

**red 2x2 (9)**

- [x] 73\. R1
- [x] 74\. R2
- [x] 75\. R3
- [x] 76\. R4
- [x] 77\. R5
- [x] 78\. R6
- [x] 79\. R7
- [x] 80\. R8
- [x] 81\. R9

**yellow 2x2 (****9)**

- [x] 82\. R1
- [x] 83\. R2
- [x] 84\. R3
- [x] 85\. R4
- [x] 86\. R5
- [x] 87\. R6
- [x] 88\. R7
- [x] 89\. R8
- [x] 90\. R9

**teal 2x2 (9****)**

- [x] 91\. R1
- [x] 92\. R2
- [x] 93\. R3
- [x] 94\. R4
- [x] 95\. R5
- [x] 96\. R6
- [x] 97\. R7
- [x] 98\. R8
- [x] 99\. R9

## Left arm: task 13, 60 demos

The left arm (task 13, 60 demos on grid L1–L9) has its own plan and checklist: [DUPLO Left Arm Recording Plan](https://claude.ai/artifact/MXTXYhcR1FK7GF2y8H9whc).

## After recording

Train on the 99 kept demos, then test each piece 10 times; 8 out of 10 passes.

1. **Train on the cloud VM:** the new 99 demos only, not the teacher's old 35 (those have the tilted wrist). Start from the teacher's `010000` checkpoint so the model keeps what it knows. The converter and training scripts are hard-coded to 35 demos and need a small edit first. Expect 2–4 hours on the L4 (`g2-standard-8`).
2. **Serve the new checkpoint** with the same server command and a new `--checkpoint`.
3. **Test** each of the 7 pieces 10 times in the single-block run.

**Lego sorting dashboard:** build it alongside recording and training, not after. Its parts (find the piece, pick the arm, pick the box, drop poses) do not depend on the model and can be tried in `--mode mock`. Plug the new model in once the test passes.
