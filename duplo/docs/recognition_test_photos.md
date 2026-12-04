# DUPLO Recognition Test Photos

Nov 25, 2026 · @yjthecoder

37 head-camera photos with 2–6 upright pieces each (plus 5 lying on a side or upside down) test the recognizer on both grids, the middle grid and the brown pad. These are a test set: the recognizer is camera code and learns nothing from them. No VM and no arm motion are needed.

## How to take each photo

1. Copy the tools to the robot (laptop PowerShell): `scp "C:\intern\Lego Sorting\tools\capture_scene.py" "C:\intern\Lego Sorting\tools\duplo_detect.py" lumos@<ROBOT_IP>:~/smolvla/src/`
2. On the robot: `source ~/duplo_env.sh && pgrep -fc start_xr_img_server` must print 1 (cameras on). Both arms at Home, out of the head camera's view.
3. Place the scene's pieces, centred in their cells. On a square, 45° means a diamond.
4. Take the photo: `python3 src/capture_scene.py 1` (the scene number at the end). It saves `~/recog_scenes/scene_01_head.jpg` and prints what it sees on the right grid; nothing printed on a left-grid scene is normal.
5. Tick the scene. If anything differed from the plan (missing piece, other cell or angle), write it in a comment on that scene.

## Right grid (R1–R9), scenes 1–15

- [x] **1.** yellow 2x4 R1 0° · teal 1x2 R5 90° · red 2x2 R9
- [x] **2.** teal 2x4 R3 45° · yellow 2x2 R5 · red plate R7
- [x] **3.** teal 2x2 R1 · yellow 2x4 R5 135° · red plate R9 diamond
- [x] **4.** teal 1x2 R2 45° · red 2x2 R4 · yellow 2x2 R8 diamond
- [x] **5.** yellow 2x4 R4 0° · teal 2x4 R6 90°
- [x] **6.** red 2x2 R1 · red plate R5 · teal 1x2 R9 135°
- [x] **7.** yellow 2x4 R2 90° · red 2x2 R4 diamond · teal 1x2 R6 0° · teal 2x4 R8 0°
- [x] **8.** teal 1x2 R3 0° · teal 2x2 R5 diamond · yellow 2x2 R7
- [x] **9.** red plate R3 · yellow 2x4 R7 45°
- [x] **10.** teal 2x4 R1 135° · red 2x2 R6 · yellow 2x2 R9
- [x] **11.** teal 2x4 R2 0° · teal 1x2 R5 0° · teal 2x2 R8
- [x] **12.** yellow 2x2 R1 · red plate R5 diamond · yellow 2x4 R9 90°
- [x] **13.** teal 1x2 R1 0° · yellow 2x4 R5 **on its side**
- [x] **14.** red 2x2 R3 **upside down** · teal 2x4 R7 0°
- [x] **15.** yellow 2x4 R5 0° · teal 2x2 R9 **on its side**

## Left grid (L1–L9), scenes 16–25

- [x] **16.** yellow 2x4 L1 0° · teal 1x2 L5 90° · red plate L9
- [x] **17.** yellow 2x2 L3 · red 2x2 L5 · teal 2x4 L7 45°
- [x] **18.** teal 2x2 L1 · yellow 2x4 L5 135°
- [x] **19.** teal 1x2 L2 45° · yellow 2x2 L4 · red plate L8 diamond
- [x] **20.** yellow 2x4 L4 0° · teal 2x4 L6 90°
- [x] **21.** teal 1x2 L1 135° · red plate L5 · red 2x2 L9
- [x] **22.** yellow 2x4 L2 90° · teal 2x2 L8 diamond
- [x] **23.** teal 2x2 L1 · teal 1x2 L5 0° · teal 2x4 L9 0°
- [x] **24.** red 2x2 L1 · yellow 2x4 L5 **on its side**
- [x] **25.** teal 2x4 L3 **upside down** · yellow 2x2 L7

## Neighbours on purpose, scenes 26–28

A 2x4 (64 mm) is longer than a cell (\~45 mm), so pieces in neighbouring cells can touch and look like one blob from above. These scenes test that.

- [x] **26.** teal 2x4 R4 0° · teal 1x2 R5 0° (same colour, side by side)
- [x] **27.** yellow 2x4 R5 90° · yellow 2x2 R8 · red 2x2 R6
- [x] **28.** yellow 2x4 R1 45° · teal 1x2 R2 90° · red plate R3 · teal 2x2 R5 · red 2x2 R7 · yellow 2x2 R9

Left-grid neighbours (Victor's point: the left grid sits elsewhere in the camera picture, so it gets its own neighbour scenes):

- [x] **29.** teal 2x4 L4 0° · teal 1x2 L5 0° (same colour, nearly touching)
- [x] **30.** yellow 2x4 L5 90° · yellow 2x2 L8 · red 2x2 L6 (touching neighbours)

## Brown target pad (middle), scenes 31–33

A piece on the pad must not be counted as a grid piece, and the robot can later use the pad view to confirm a place worked.

- [x] **31.** yellow 2x4 **on the pad** 0° · teal 1x2 R5 0°
- [x] **32.** red 2x2 **on the pad** · yellow 2x2 R1 (right next to the pad side of the grid)
- [x] **33.** teal 2x4 **on the pad** 45° · yellow 2x4 L5 0° · red plate R9

## Middle grid (the strip where the two grids meet), scenes 34–37

Assumed one row of 3 cells, M1–M3, in the same column order as R1–R3 and L1–L3 (M1 at the same end as R1). Correct this line if the strip has other cells.

- [x] **34.** yellow 2x4 M1 0° · teal 2x2 M3
- [x] **35.** teal 1x2 M2 90° · red 2x2 R2 · yellow 2x2 L2
- [x] **36.** red plate M1 diamond · teal 2x4 M3 45°
- [x] **37.** yellow 2x4 M2 0° · yellow 2x2 R5 · teal 1x2 L5 135°

## After the photos

Copy all photos to the laptop (laptop PowerShell): `scp -r lumos@<ROBOT_IP>:~/recog_scenes "C:\intern\Lego Sorting"`

Then tell Claude "photos copied" and any scene that differed from this plan. The full plan is also in `C:\intern\Lego Sorting\recog_scenes\recog_plan.csv` (99 pieces).
