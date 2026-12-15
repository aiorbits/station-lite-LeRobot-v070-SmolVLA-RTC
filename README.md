# DUPLO Sorter on Station Lite (`duplo-v0.3`, 15 Dec 2026)

**Version:** `duplo-v0.3` (15 Dec 2026), built on the teacher's `v1.2`. **Branch:** `yj-patch-1` of <https://github.com/aiorbits/station-lite-LeRobot-v070-SmolVLA-RTC>
**By:** Yi Jun (intern), with Claude. **Built on:** the teacher's `v1.2` repo (18 Nov 2026), whose README is now
[`TEACHER_README.md`](TEACHER_README.md). His files are not changed; our code imports them.

The two-arm Station Lite robot clears DUPLO bricks off a white 3x9 grid: onto a cork pad, or sorted by colour into
3 boxes in a container. It can also put the container back on its mark with both hands. Each arm has its own SmolVLA
model for the grasp. Code does the rest: head-camera recognition, wrist-camera aiming, safety checks and recovery. It
all runs from one web dashboard that sits on top of the teacher's dashboard (`src/v070_demo/`).

> [!IMPORTANT]
> **Different from the teacher's `main`:** his repo is a right-arm wooden-block sorter (`right7`). This branch adds a
> **both-arm DUPLO** system, **3-box sorting**, a **two-arm container move**, and the trained **models** (`models/`,
> Git LFS). VM IPs, account names and vendor tokens are replaced by placeholders (`<VM_IP>`, `<VM_USER>`).

## What works (robot-tested)

| Part | State |
|---|---|
| Both arms clear the table onto the cork pad | 6/6 bricks, one batch (9 Dec) |
| Sorting into 3 boxes by colour (container mode) | works; **Cork pad / Container** button switches mode (7 Dec) |
| Head-camera recognition (colour, shape, cell, angle) | 176/183 recordings, 104/116 photos |
| Recovery: brick moved, gripper closed on nothing, crowded brick | looks again and retries; skips a crowded brick and picks the neighbour first |
| Brick shifted during a pick (AIM FOLLOW, 14 Dec) | the wrist camera follows it, no trip back Home |
| Container back onto its mark (two-arm model grips, code carries) | 2 mm from the mark on 10 Dec; being made exact from any start |

Open list and full details: [`duplo/README.md`](duplo/README.md), sections 1 and 9.

## Versions

| Version | Date | Commit on this branch | What it added |
|---|---|---|---|
| `duplo-v0.1` | 30 Nov 2026 | "Add DUPLO sorting handover" | both arms on the cork pad from one dashboard, recognition, recovery, start scripts |
| `duplo-v0.2` | 2 Dec 2026 | "DUPLO handover update (2 Dec)" | dashboard fixes, full-VLA sorting slice |
| **`duplo-v0.3`** (now) | 15 Dec 2026 | "DUPLO update (14 Dec)" + the models + this README | 3-box sorting, Cork pad / Container dashboard, two-arm container move, AIM FOLLOW, map fixes, the 5 trained models |

Next version (`duplo-v0.4`): container move exact from any start, map fixes confirmed on the robot.

## Where things are

| Path | What |
|---|---|
| [`duplo/`](duplo/) | **our project:** code (`tools/`), start scripts (`scripts/`), docs (`docs/`), tests (`tools/tests/`) |
| [`duplo/README.md`](duplo/README.md) | the full guide: status (section 1), how a pick works, dashboard, switches, training, results |
| [`duplo/docs/RUN_COMMANDS.md`](duplo/docs/RUN_COMMANDS.md) | daily cheat sheet: every command for the VM, laptop and robot, plus troubleshooting |
| [`models/`](models/) | the 5 trained SmolVLA models (`.tar`, Git LFS) |
| `src/`, `docs/`, `tests/`, ... | the teacher's repo, unchanged ([`TEACHER_README.md`](TEACHER_README.md)) |

## Models (`models/`, SmolVLA on LeRobot 0.7.0)

| File | Task | Port |
|---|---|---|
| `duplo_right7_10k_010000.tar` | cork pad, right arm (99 demos) | 8011 |
| `duplo_left_10k_010000.tar` | cork pad, left arm (64 demos) | 8012 |
| `right3_45k_045000.tar` | 3 boxes, right arm | 8013 |
| `left3_45k_045000.tar` | 3 boxes, left arm | 8014 |
| `container_dual_20k_020000.tar` | container back to the mark, both arms | 8015 |

Get them: `git lfs install` before cloning (or `git lfs pull` after). On the GPU VM:
`tar -xf <file>.tar -C ~/smolvla/outputs`, then `duplo/scripts/start_models.sh` finds them.

## Run it (3 machines)

1. **GPU VM:** `DUPLO_CALM=boxright,boxleft bash ~/start_models.sh all`
2. **Robot:** `DUPLO_HOLD_STILL=1 DUPLO_BOX_SPEED=0.3 DUPLO_RISE=1 DUPLO_SKIP_HOME=1 bash ~/smolvla/src/start_duplo.sh all`
3. **Laptop:** `duplo/scripts/duplo.ps1 open` (copies the code, opens the dashboard)

Only one program may hold the arms at a time. Full steps: [`duplo/docs/RUN_COMMANDS.md`](duplo/docs/RUN_COMMANDS.md).

## Rules we kept
- Import the teacher's code; never edit his files. Every helper has a switch back to the version before it.
- Add on top of what works, one change at a time, tested on the robot before the next.
- No secrets in git (vendor `tasks.yml`, VM IP, account names, project ID).
