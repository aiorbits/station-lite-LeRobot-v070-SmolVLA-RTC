r"""8 Dec, run 105451: (1) the left model plans its close 40 steps ahead in every plan: the code must not wait for it;
(2) after the grip a plan that opens the fingers down on the grid is kept closed; if it keeps wanting to, the pick ends as
'try again' (never as a drop).     python tests/test_close_now.py <take 1-90> late|reopen|stuck     (run from tools)"""
import sys
mode = sys.argv[2]; take = sys.argv[1]
src = open("tests/test_model_drop_right.py", encoding="utf8").read()
cut = src.index('builtins.input = ')
sys.argv = ["x", take]
exec(compile(src[:cut], "head", "exec"))
base, n_after, sent = dc.predict, [0], []
def predict(server, payload, health, seed_mode="fixed"):
    out = base(server, payload, health)
    if not GRASPED[0] and mode == "late":          # always "I close in 40 steps"
        c = np.flatnonzero(out[:, 6] < 0.04)
        if arm.pose[2] < 0.2:
            out[:, 6] = 0.08; out[40:, 6] = 0.0; out[:, :6] = out[0, :6]
    if GRASPED[0] and mode in ("reopen", "stuck"):
        n_after[0] += 1
        if n_after[0] == 1 or mode == "stuck":     # a plan that opens on the spot
            out[:] = out[0]; out[:, 2] = min(0.182, arm.pose[2]); out[:, 6] = 0.0; out[6:, 6] = 0.08
    return out
dc.predict = predict
builtins.input = lambda prompt: "home"
_log = arm.update_joint_waypoint_chunk_with_gripper
def log(wps, grips, time_sec, switch_delay_sec):
    sent.append((float(arm.pose[2]), time_sec)); _log(wps, grips, time_sec, switch_delay_sec)
arm.update_joint_waypoint_chunk_with_gripper = log
res = {}
_run = dc.run_motion
dc.run_motion = lambda *a, **k: res.setdefault("rc", _run(*a, **k))
dc.main(["--server", "http://x:8011", "--expected-checkpoint", "ck", "--target-color", color, "--confirm-clear", "--confirm-exit-home",
         "--speed", "0.3", "--vla-led", "--smooth-passes", "0", "--arm", "right", "--model-drop", "--colour-sentence",
         "--model-close", "--no-code-takeoff", "--max-approach-chunks", "14", "--blend-overlap", "12", "--exec-steps", "25",
         "--no-lift-first", "--rise-after-drop"] + ([] if "--old" in sys.argv else ["--hold-still"]))
r = dc.RUN_RESULT
print("rc", res.get("rc"), "close_by", r.get("close_by"), "drop", r.get("model_drop_xyz"), "empty", r.get("empty_grip"))
ok = {"late": res["rc"] == 0 and r.get("close_by") == "model" and r["model_drop_xyz"][0] > 0.36,
      "reopen": res["rc"] == 0 and r.get("model_drop_xyz", [0])[0] > 0.36,
      "stuck": res["rc"] == dc.PICK_EMPTY and not r.get("drop_done")}[mode]
print(mode, "OK" if ok else "FAILED"); sys.exit(0 if ok else 1)
