r"""Where can the container be for BOTH hands to grip it and carry it to the mark? (10 Dec 2026, laptop only)

    python tools/reach/container_reach_map.py [--quick]     (needs mujoco; writes tools/reach/reach_map.json + .png)

For each start spot (cm left of the mark, cm closer to the robot, turn in degrees anticlockwise from above) it runs the
real container planner (duplo_container_move.find_plan: Ready -> over the end walls -> down -> close -> lift -> carry
to the mark -> land -> open -> up, every grip variant it knows) on the robot's URDF arms with a plain IK, and the
teacher's check (check_right_targets: IK, joint band, joint steps) on every point of both arms. Then the two arms must
stay >= 6 cm apart (meshes) over the whole move.

The robot checks again with its own IK before anything moves, so this map is a guide, not a promise: a spot that is
NOT possible here is very unlikely to work on the robot; a spot that is possible here should, but check on the robot.
"""
import json
import math
import re
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, r"C:\intern\station-lite\src")
sys.path.insert(0, str(HERE.parent))
import duplo_client as dc            # noqa: E402
import duplo_container_move as mv    # noqa: E402

URDF = "C:/intern/Lumos Stationlite/stationlite/"


def load_model():
    t = open(URDF + "urdf/stationlite.urdf", encoding="utf-8").read()
    t = re.sub(r'package://[^"]*?/meshes/', "", t)
    t = re.sub(r"(<robot[^>]*>)", r'\1<mujoco><compiler meshdir="%smeshes" balanceinertia="true" discardvisual="false" '
               r'fusestatic="false" strippath="true"/></mujoco>' % URDF, t, count=1)
    return mujoco.MjModel.from_xml_string(t)


M = load_model()
LOW, UP = np.asarray(dc.JOINT_LOW) + 0.02, np.asarray(dc.JOINT_UP) - 0.02


class Arm:
    """Same laptop arm as tests/test_container_move.py."""
    def __init__(self, name):
        self.name, self.d = name, mujoco.MjData(M)
        self.b = M.body(name + "_linkgripper").id
        self.adr = [M.jnt_qposadr[M.joint(f"{name}_joint{i}").id] for i in range(1, 7)]
        self.dof = [M.jnt_dofadr[M.joint(f"{name}_joint{i}").id] for i in range(1, 7)]
        self.q, self.grip = np.zeros(6), 0.069

    def fk(self, q):
        self.d.qpos[self.adr] = q
        mujoco.mj_kinematics(M, self.d)
        return self.d.xpos[self.b] - [0, mv.BASE_Y_M[self.name], 0], self.d.xmat[self.b].reshape(3, 3).copy()

    def solve_ik_euler(self, pos, eul, seed):
        q, R = np.array(seed, float), dc._rot(eul)
        jp, jr = np.zeros((3, M.nv)), np.zeros((3, M.nv))
        for _ in range(60):
            p, Rm = self.fk(q)
            dR = R @ Rm.T
            w = 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
            e = np.r_[np.asarray(pos) - p, w]
            if np.linalg.norm(e[:3]) < 2e-4 and np.linalg.norm(w) < 2e-3 and np.trace(dR) > 0:
                return q.tolist(), True
            mujoco.mj_kinematics(M, self.d)
            mujoco.mj_comPos(M, self.d)
            mujoco.mj_jacBody(M, self.d, jp, jr, self.b)
            J = np.vstack([jp, jr])[:, self.dof]
            q = np.clip(q + np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(6), e), -0.25, 0.25), LOW, UP)
        return q.tolist(), False

    def get_joint_positions(self):
        return self.q.tolist()

    def get_gripper_distance(self):
        return self.grip

    def get_ee_pose_euler(self):
        p, R = self.fk(self.q)
        return p.tolist(), [math.atan2(R[2, 1], R[2, 2]), -math.asin(np.clip(R[2, 0], -1, 1)), math.atan2(R[1, 0], R[0, 0])]

    def update_joint_waypoint_chunk_with_gripper(self, wps, grips, time_sec=0, switch_delay_sec=0):
        self.q, self.grip = np.asarray(wps[-1], float), float(grips[-1]) * dc.GRIPPER_MAX_M


class Robot:
    def __init__(self):
        self.left_arm, self.right_arm = Arm("left"), Arm("right")


GEOMS = {a: [g for g in range(M.ngeom) if M.body(M.geom_bodyid[g]).name.startswith(a + "_")
             and "armbase" not in M.body(M.geom_bodyid[g]).name and M.geom_dataid[g] >= 0] for a in ("left", "right")}
VERTS = {}
for _g in sum(GEOMS.values(), []):
    _i = M.geom_dataid[_g]
    _v = M.mesh_vert[M.mesh_vertadr[_i]:M.mesh_vertadr[_i] + M.mesh_vertnum[_i]]
    VERTS[_g] = _v[::max(1, len(_v) // 60)]


def points(arm, q):
    arm.fk(q)
    return np.vstack([VERTS[g] @ arm.d.geom_xmat[g].reshape(3, 3).T + arm.d.geom_xpos[g] for g in GEOMS[arm.name]])


def arms_gap(plan) -> float:
    """Smallest distance between the two arms' meshes over the plan (every 4th point), m."""
    gap, rl, rr = 9.0, Arm("left"), Arm("right")
    for (_label, _secs, _per_arm, sent) in plan:
        L, R = np.asarray(sent["left"][0]), np.asarray(sent["right"][0])
        for i in range(0, len(L), 4):
            pl, pr = points(rl, L[i]), points(rr, R[i])
            gap = min(gap, float(np.min(np.linalg.norm(pl[::3, None, :] - pr[None, ::3, :], axis=2))))
    return gap


def spot_to_start(left_cm, closer_cm, turn_deg, goal):
    """Start pose in the same frame as the mark: (x, y, heading)."""
    return goal[0] - closer_cm / 100.0, goal[1] + left_cm / 100.0, goal[2] + math.radians(turn_deg)


def check_spot(left_cm, closer_cm, turn_deg, goal):
    robot = Robot()
    mv.unfold_both(robot)
    plan, why = mv.find_plan(robot, spot_to_start(left_cm, closer_cm, turn_deg, goal), goal, slow=1.0, smooth=True)
    if plan is None:
        return {"ok": False, "why": str(why)[:160]}
    gap = arms_gap(plan)
    return {"ok": gap > 0.06, "variant": list(why), "arms_gap_cm": round(100 * gap, 1),
            "secs": round(sum(p[1] for p in plan), 1), "why": "" if gap > 0.06 else f"arms {100 * gap:.0f} cm apart"}


def main():
    dc.time.sleep = mv.time.sleep = lambda s: None
    quick = "--quick" in sys.argv
    goal = mv.goal_pose("mark")
    lefts = [-10, 0, 10, 20, 30] if quick else list(range(-15, 36, 5))
    closers = [0, 5, 10] if quick else [0, 4, 8, 12]
    turns = [-20, 0, 20] if quick else [-30, -20, -10, 0, 10, 20, 30]
    if "--turn" in sys.argv:                       # one angle per process (run 7 at once)
        turns = [int(sys.argv[sys.argv.index("--turn") + 1])]
    rows, t0 = [], time.time()
    for t in turns:
        for c in closers:
            for lft in lefts:
                r = check_spot(lft, c, t, goal)
                r.update(left_cm=lft, closer_cm=c, turn_deg=t)
                rows.append(r)
                print(f"turn {t:+3d}  closer {c:2d}  left {lft:+3d}: {'OK ' if r['ok'] else 'no '} {r.get('why', '')[:90]}",
                      flush=True)
    out = HERE / ("reach_map_quick.json" if quick else
                  f"reach_map_turn{turns[0]:+d}.json" if "--turn" in sys.argv else "reach_map.json")
    out.write_text(json.dumps({"goal": goal, "rows": rows, "secs": round(time.time() - t0)}, indent=1))
    print(f"{sum(r['ok'] for r in rows)}/{len(rows)} spots possible, {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
