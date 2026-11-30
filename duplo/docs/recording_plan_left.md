# DUPLO Left Arm Recording Plan

Nov 23, 2026 · @yjthecoder

84 left-arm demos on the left arm's own grid (L1–L9), task 13, recorded in checklist order so the manifest can match each take to its row.

## Setup

Task 13 `duplo_pick_place_left` exists on the robot (added 23 Nov, lines 158–161 of `tasks.yml`). Check these before the first take of every session.

1. **Grid labels:** write L1–L9 on the left arm's grid as the mirror of R1–R9, so L5 and R5 are both centre cells.
2. **Collect on task 13:** in tmux, Ctrl+B then 1, Ctrl+C, then `cd ~/lumosteleop && ./lumosteleop collect 13`. Never 12: those takes would land in the right arm's folder.
3. **Left camera LIVE:** the Left wrist box at http://<ROBOT_IP>:8080 shows LIVE. The left model needs this camera, so a take without it is useless.
4. **Controllers:** left controller drives the left arm; right arm stays at Home. Press the left trigger once and check the real left gripper closes.
5. **First take lands right:** `ls ~/lumosteleop/data/$(date +%Y%m%d)/` shows `task_duplo_pick_place_left`.
6. **Pilot (optional):** 1–2 takes, checked with `episode_tools.py check` and Replay. Note how many you made; they are left out of the manifest.

## How each demo goes

Same rules as the right arm, because the left model starts from the right arm's model and should copy one style.

1. **Start at Home**, piece placed and centred on its cell, nothing else on the table.
2. **Left A** (follow) then **B** (start recording), or the same buttons as for the right arm.
3. **Move above the piece**, about 20 cm high.
4. **Turn the wrist:** 0° and 45° → fingers on the **long sides**. 90° → **don't turn the wrist**, grip the **short ends** with the gripper fully open. Square pieces: any side.
5. **Straight down, slowly.** No tilt.
6. **Grip height:** bricks on the upper part; plate with fingertips about 5 mm above the table.
7. **Close, wait 1 s, lift straight up**, move to the brown area, release, back to Home.
8. **Stop and save**, wait for `successfully saved`, then check: `~/miniforge3/envs/lumosteleop/bin/python ~/replay_work/6_tools/episode_tools.py check`. KEEP → tick the row. BAD or a slip → move the folder to `~/lumosteleop/data_reject/` and redo the same row.

## The plan: 84 demos

One colour per shape is enough, because the camera code finds the colour. Do one piece at a time, all its rows in a row.

| Piece | Demos | Cells and direction |
| --- | --- | --- |
| yellow 2x4 | 23 | L1–L9 at 0° (9) · L1–L9 at 90° (9) · L1, L3, L5, L7, L9 at 45° (5) |
| teal 1x2 | 23 | L1–L9 at 0° (9) · L1–L9 at 90° (9) · L1, L3, L5, L7, L9 at 45° (5) |
| red plate | 9 | L1–L9, centred |
| one 2x2 | 9 | L1–L9 |
| extra: turned pieces | 20 | 2x2 and plate at 45° (5 each) · yellow 2x4 and teal 1x2 at 135° (5 each), cells L1, L3, L5, L7, L9 |
| **Total** | **64 + 20 = 84** | pilot takes are extra |

If a piece later tests under 8/10, add 5–10 demos of that piece at the cells where it failed.

## Checklist

Tick a row once its take is kept; a redo keeps the same row. Record strictly in this order.

**yellow 2x4 (23)**

- [x] 1\. L1 · 0°
- [x] 2\. L2 · 0°
- [x] 3\. L3 · 0°
- [x] 4\. L4 · 0°
- [x] 5\. L5 · 0°
- [x] 6\. L6 · 0°
- [x] 7\. L7 · 0°
- [x] 8\. L8 · 0°
- [x] 9\. L9 · 0°
- [x] 10\. L1 · 90°
- [x] 11\. L2 · 90°
- [x] 12\. L3 · 90°
- [x] 13\. L4 · 90°
- [x] 14\. L5 · 90°
- [x] 15\. L6 · 90°
- [x] 16\. L7 · 90°
- [x] 17\. L8 · 90°
- [x] 18\. L9 · 90°
- [x] 19\. L1 · 45°
- [x] 20\. L3 · 45°
- [x] 21\. L5 · 45°
- [x] 22\. L7 · 45°
- [x] 23\. L9 · 45°

**teal 1x2 (23)**

- [x] 24\. L1 · 0°
- [x] 25\. L2 · 0°
- [x] 26\. L3 · 0°
- [x] 27\. L4 · 0°
- [x] 28\. L5 · 0°
- [x] 29\. L6 · 0°
- [x] 30\. L7 · 0°
- [x] 31\. L8 · 0°
- [x] 32\. L9 · 0°
- [x] 33\. L1 · 90°
- [x] 34\. L2 · 90°
- [x] 35\. L3 · 90°
- [x] 36\. L4 · 90°
- [x] 37\. L5 · 90°
- [x] 38\. L6 · 90°
- [x] 39\. L7 · 90°
- [x] 40\. L8 · 90°
- [x] 41\. L9 · 90°
- [x] 42\. L1 · 45°
- [x] 43\. L3 · 45°
- [x] 44\. L5 · 45°
- [x] 45\. L7 · 45°
- [x] 46\. L9 · 45°

**red plate (9)**

- [x] 47\. L1
- [x] 48\. L2
- [x] 49\. L3
- [x] 50\. L4
- [x] 51\. L5
- [x] 52\. L6
- [x] 53\. L7
- [x] 54\. L8
- [x] 55\. L9

**2x2, one colour (9)**

- [x] 56\. L1
- [x] 57\. L2
- [x] 58\. L3
- [x] 59\. L4
- [x] 60\. L5
- [x] 61\. L6
- [x] 62\. L7
- [x] 63\. L8
- [x] 64\. L9

**Extra round: turned pieces (20)**

Square pieces placed turned 45° (like a diamond): turn the wrist 45° so the fingers land on two flat sides, never the corners. Squares need no 135°, because turned either way they look the same. Long pieces at 135° (the other diagonal): long sides, wrist turned the other way from 45°.

- [ ] 65\. 2x2 · L1 · 45°
- [ ] 66\. 2x2 · L3 · 45°
- [ ] 67\. 2x2 · L5 · 45°
- [ ] 68\. 2x2 · L7 · 45°
- [ ] 69\. 2x2 · L9 · 45°
- [ ] 70\. red plate · L1 · 45°
- [ ] 71\. red plate · L3 · 45°
- [ ] 72\. red plate · L5 · 45°
- [ ] 73\. red plate · L7 · 45°
- [ ] 74\. red plate · L9 · 45°
- [ ] 75\. yellow 2x4 · L1 · 135°
- [ ] 76\. yellow 2x4 · L3 · 135°
- [ ] 77\. yellow 2x4 · L5 · 135°
- [ ] 78\. yellow 2x4 · L7 · 135°
- [ ] 79\. yellow 2x4 · L9 · 135°
- [ ] 80\. teal 1x2 · L1 · 135°
- [ ] 81\. teal 1x2 · L3 · 135°
- [ ] 82\. teal 1x2 · L5 · 135°
- [ ] 83\. teal 1x2 · L7 · 135°
- [ ] 84\. teal 1x2 · L9 · 135°

## After recording

1. **Audit** on the robot: `~/miniforge3/envs/lumosteleop/bin/python ~/replay_work/6_tools/episode_tools.py audit`. The KEEP count should equal 84 + your pilots.
2. **Pull only the left folder** to the laptop (cmd; change the date if you recorded on another day):

```
scp -r lumos@<ROBOT_IP>:~/lumosteleop/data/20261123/task_duplo_pick_place_left "C:\intern\Lumos Stationlite\duplo_demos\20261123"
```

3. **Tell Claude "left copied"** and how many pilot takes there were. Claude builds the left manifest (84 rows, about 1 in 8 held out) and the left copies of the converter, trainer and robot client.
4. **Train** on the VM from the new right-arm checkpoint, then serve it on port 8012 and test each piece 10 times (8/10 passes).
