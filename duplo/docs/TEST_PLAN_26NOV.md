# Test plan, 26 Nov: the new dashboard on the real robot

Rules for every test: bricks **upright** (2x4 / 1x2 at 0°, 45° or 90°, squares straight), hand on the
**e-stop**, keep the **browser tab in front**, and only one program on the arms (the scripts check this).

## Before you start (once)
1. Google Cloud page: **start the VM** (`vla-instance`), wait about 2 minutes.
2. Only the first time: in the VM's browser SSH window click **Upload file** and choose
   `C:\intern\Lego Sorting\scripts\start_models.sh`.

## Start everything (3 commands, in this order)
| # | Where | Command | You should see |
|---|---|---|---|
| 1 | VM | `bash ~/start_models.sh` | `right ready`, `left ready`, `all ready` |
| 2 | Laptop PowerShell | `& "C:\intern\Lego Sorting\scripts\duplo.ps1" open` | `Code copied`, a tunnel window opens, then it waits |
| 3 | Robot | `bash ~/smolvla/src/start_duplo.sh mock` | `cameras: on`, then the dashboard starts; the laptop browser opens by itself |

(If Windows blocks step 2: `powershell -ExecutionPolicy Bypass -File "C:\intern\Lego Sorting\scripts\duplo.ps1" open`.)
To switch tests: **Ctrl+C** in the robot terminal, then run step 3 again with another word (`right`, `left`, `both`).
The browser page reloads by itself when the new dashboard is up; if not, press F5.

## Test 1: mock (nothing moves)
1. Robot: `bash ~/smolvla/src/start_duplo.sh mock`
2. Put 3 bricks on the right grid. Check the page: the **table map shows them** in the right cells, the top chip says
   **"Mock: no motion"**, and the **Head** camera shows the real table (wrists may say "No picture" while the arms are at Home).
3. **Start session**, choose **Clear the table**, **Start**. Bricks disappear from the map one by one, score goes up,
   confetti at the end. Nothing moves.
4. Try: drag a brick into the queue, type "pick up the red then the yellow", the Next colour buttons, Pause/Resume.

## Test 2: right arm, live
1. Ctrl+C, then `bash ~/smolvla/src/start_duplo.sh right`
2. 3 bricks on the right grid (for example yellow 2x4 at 0°, teal 2x2, red 2x2).
3. Start session, Clear the table, Start.
4. Check: it picks all 3, **no Home between bricks**, **Home at the end** by itself, the Results tab fills in
   (arm, closed by model/code, off-centre mm).

## Test 3: left arm, live
1. Ctrl+C, then `bash ~/smolvla/src/start_duplo.sh left`
2. 3 bricks on the **left grid** (L cells, not M1-M3).
3. Same as test 2. The **Left wrist** camera lights up while it works.

## Test 4: both arms
1. Ctrl+C, then `bash ~/smolvla/src/start_duplo.sh both`
2. 2 bricks on the left grid + 2 on the right grid.
3. Clear the table. Check: both arms go Home before switching arm, everything ends on the pad.

## Test 5: red plate vs red 2x2
1. Use test 2 or 3 with the **red plate and the red 2x2** on the same grid. Write down which is in which cell.
2. After the run: the Results tab shows the **wrist camera's answer** (plate or 2x2). Tell me where each really was.

## After each test: copy the logs
```powershell
& "C:\intern\Lego Sorting\scripts\duplo.ps1" logs
```
Then say **check** in this chat.

## Finish
Ctrl+C in the robot terminal (the arm finishes its brick, then both go Home). **Stop the VM** in the Google Cloud page.

## If something goes wrong
| What you see | Do this |
|---|---|
| step 3 says "these programs already use the arms" | arms at Home? type `yes` |
| step 3 says "no answer on ...:8011/8012" | VM not started, or step 1 not run, or firewall `allow-robot-8011` needs `tcp:8011,8012` |
| step 2 says "Copy failed" | robot off or cable out: `ping <ROBOT_IP>` |
| browser never opens | start step 3 first; or open http://127.0.0.1:8096 yourself |
| batch pauses with "Lost control" | tab was in the background: bring it to the front, Claim control, Resume |
| the page looks wrong | the teacher's original page is at http://127.0.0.1:8096/classic |
| anything else | copy the last 20 lines of the robot terminal into this chat |

The long manual commands (what the scripts do) are in `RUN_COMMANDS.md`.
