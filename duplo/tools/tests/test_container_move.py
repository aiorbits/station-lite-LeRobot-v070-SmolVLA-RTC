r"""Laptop test of duplo_container_move (9 Dec 2026), on the 7 container takes + tryout 110707. No robot.

    python tests/test_container_move.py [--no-smooth]   (run from tools; needs mujoco for the laptop copy of the arms)

The arms are the robot's URDF (Lumos Stationlite\stationlite) with a plain IK, so this checks the plan, not the robot's
own IK (that one checks again on the robot before anything moves). Per take:
  * the head picture at the start -> plan to the mark: the teacher's check passes for both arms
  * where the plan grips vs where the operator's hands closed, across the wall (fingertips, mm; along the wall is free)
  * the two arms never come within 6 cm of each other, the fingertips never go below the grip height
  * while holding, the gap between the fingertips stays the same (+-2 mm)
  * open fingers never move sideways while lower than the wall top; touchdown speed in the last cm (printed)
"""
import glob
import json
import math
import os
import re
import sys

import cv2
import mujoco
import numpy as np

sys.path.insert(0, r"C:\intern\station-lite\src")
sys.path.insert(0, r"C:\intern\Lego Sorting\tools")
import duplo_client as dc            # noqa: E402
import duplo_container               # noqa: E402
import duplo_container_move as mv    # noqa: E402

URDF = "C:/intern/Lumos Stationlite/stationlite/"
TAKES = "C:/intern/Lego Sorting/container_demos/"


def load_model():
    t = open(URDF + "urdf/stationlite.urdf", encoding="utf-8").read()
    t = re.sub(r'package://[^"]*?/meshes/', "", t)
    t = re.sub(r"(<robot[^>]*>)", r'\1<mujoco><compiler meshdir="%smeshes" balanceinertia="true" discardvisual="false" '
               r'fusestatic="false" strippath="true"/></mujoco>' % URDF, t, count=1)
    return mujoco.MjModel.from_xml_string(t)


M = load_model()
LOW, UP = np.asarray(dc.JOINT_LOW) + 0.02, np.asarray(dc.JOINT_UP) - 0.02


class Arm:
    def __init__(self, name):
        self.name, self.d = name, mujoco.MjData(M)
        self.b = M.body(name + "_linkgripper").id
        self.adr = [M.jnt_qposadr[M.joint(f"{name}_joint{i}").id] for i in range(1, 7)]
        self.dof = [M.jnt_dofadr[M.joint(f"{name}_joint{i}").id] for i in range(1, 7)]
        self.q, self.grip, self.sent = np.zeros(6), 0.069, []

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
        self.sent.append(np.asarray(wps))
        self.q, self.grip = np.asarray(wps[-1], float), float(grips[-1]) * dc.GRIPPER_MAX_M


class Robot:
    def __init__(self):
        self.left_arm, self.right_arm = Arm("left"), Arm("right")

    def go_home(self):
        self.left_arm.q, self.right_arm.q = np.zeros(6), np.zeros(6)


GEOMS = {a: [g for g in range(M.ngeom) if M.body(M.geom_bodyid[g]).name.startswith(a + "_")
             and "armbase" not in M.body(M.geom_bodyid[g]).name and M.geom_dataid[g] >= 0] for a in ("left", "right")}
VERTS = {}
for _g in sum(GEOMS.values(), []):
    _i = M.geom_dataid[_g]
    _v = M.mesh_vert[M.mesh_vertadr[_i]:M.mesh_vertadr[_i] + M.mesh_vertnum[_i]]
    VERTS[_g] = _v[::max(1, len(_v) // 120)]


def points(arm, q):
    arm.fk(q)
    return np.vstack([VERTS[g] @ arm.d.geom_xmat[g].reshape(3, 3).T + arm.d.geom_xpos[g] for g in GEOMS[arm.name]])


def tip(pose6):
    return np.asarray(pose6[:3]) + dc._rot(pose6[3:6]) @ np.array([mv.TIP_FROM_WRIST_M, 0, 0])


def first_look(d, frames, start=0):
    for i in range(start, len(frames)):
        o = duplo_container.outline(cv2.imread(os.path.join(d, frames[i]["colors"]["head_camera"])))
        if o and 120 <= o["long"] <= 132:
            return duplo_container.judge([o])


dc.time.sleep = mv.time.sleep = lambda s: None
SMOOTH = "--no-smooth" not in sys.argv
if "--first-grip" in sys.argv:          # the first robot run's grip (no along / deeper change)
    mv.GRIP_ALONG_M = mv.GRIP_DEEPER_M = 0.0
WALL_CLEAR_M = 0.050         # fingertips this far above the grip height = above the wall top: only then sideways
ok = True
cases = sorted(glob.glob(TAKES + "task*/*/data.json")) + glob.glob(TAKES + "tryouts_1209/*110707*/data.json")
for f in cases:
    d = os.path.dirname(f)
    name = os.path.basename(d).split("_")[3]
    frames = json.load(open(f, encoding="utf-8"))["data"]
    look = first_look(d, frames, 480 if "113439" in name else 0)    # 113439: the left hand turns it first, alone
    goal = "handoff" if "113334" in name else "mark"
    robot = Robot()
    mv.unfold_both(robot)
    plan, variant = mv.find_plan(robot, mv.look_to_pose(look), mv.goal_pose(goal), slow=1.0, smooth=SMOOTH)
    if plan is None:
        print(f"{name} -> {goal}: NOT POSSIBLE ({variant})  look {look['text']}")
        ok = False
        continue
    mv.run(robot, plan, log=lambda s: None)
    # where the plan grips vs the operator
    C = {a: np.array([x["actions"][a + "_arm"]["pose"] for x in frames]) for a in ("left", "right")}
    shut = np.where((C["left"][:, 6] < 0.02) & (C["right"][:, 6] < 0.02))[0][0]
    if "113439" in name:
        shut = 503
    low = next(p for p in plan if p[0] == "close")[2]
    box = mv.look_to_pose(look)
    across = np.array([-math.sin(box[2]), math.cos(box[2])])     # the direction the fingers close
    grip_err = {a: 1000 * abs(float(across @ (tip(low[a][-1])[:2] - tip(np.array(
        frames[min(shut + 12, len(frames) - 1)]["states"][a + "_arm"]["qpos"][:3] + list(C[a][shut + 12, 3:6])))[:2])))
        for a in ("left", "right")}
    # 9 Dec 15:00 (info only): ALONG the wall, where the operator's fingertips closed vs the middle of the container
    # (camera), mm, + = towards the wall. The operator's carries stayed level; ours hang tilted.
    along_dir = np.array([math.cos(box[2]), math.sin(box[2])])
    k = min(shut + 12, len(frames) - 1)
    op_along = {a: 1000 * float(along_dir @ (tip(np.array(frames[k]["states"][a + "_arm"]["qpos"][:3] + list(C[a][k, 3:6])))[:2]
                                             + np.array([0, mv.BASE_Y_M[a]]) - np.array(box[:2]))) for a in ("left", "right")}
    print(f"     {name}: operator's grip along the wall L {op_along['left']:+.0f} R {op_along['right']:+.0f} mm "
          f"(ours {1000 * (mv.GRIP_ALONG_M + variant[2]):+.0f})")
    # arms apart, gap between the hands while holding, lowest fingertip
    gap_min, spread, low_tip = 9.0, 0.0, 9.0
    held = {"lift", "carry", "set down", "lift, carry, most of the way down", "land (slow)"}
    land_speed, side_low = 0.0, 0.0
    tips_all = {a: np.vstack([[tip(p) + [0, mv.BASE_Y_M[a], 0] for p in step[2][a]] for step in plan])
                for a in ("left", "right")}
    labels = sum([[step[0]] * len(step[2]["left"]) for step in plan], [])
    dt = {i: step[1] / len(step[2]["left"]) for i, step in enumerate(plan)}
    for a, T in tips_all.items():
        z = T[:, 2] - mv.TIP_Z_M[a] + mv.GRIP_DEEPER_M
        open_ = [lab in ("over the end walls and down", "over the end walls", "down beside the walls", "open",
                         "straight up and back", "straight up", "back to the start pose") for lab in labels]
        for i in range(1, len(T)):
            if labels[i] in held and z[i] < 0.010 and z[i] < z[i - 1]:     # last cm down, holding: how fast
                secs = next(s for s in plan if s[0] == labels[i])
                land_speed = max(land_speed, (z[i - 1] - z[i]) / (secs[1] / len(secs[2]["left"])))
            if open_[i] and z[i] < WALL_CLEAR_M and z[i - 1] < WALL_CLEAR_M:  # fingers beside the wall: no sideways
                side_low = max(side_low, float(np.linalg.norm(T[i, :2] - T[i - 1, :2])))
    for (label, secs, per_arm, sent) in plan:
        L, R = np.asarray(sent["left"][0]), np.asarray(sent["right"][0])
        for i in range(0, len(L), 3):
            pl, pr = points(robot.left_arm, L[i]), points(robot.right_arm, R[i])
            pl[:, 1] -= 0  # world frame already (fk of the joint model)
            gap_min = min(gap_min, float(np.min(np.linalg.norm(pl[::4, None, :] - pr[None, ::4, :], axis=2))))
        tl = np.array([tip(p) + [0, mv.BASE_Y_M["left"], 0] for p in per_arm["left"]])
        tr = np.array([tip(p) + [0, mv.BASE_Y_M["right"], 0] for p in per_arm["right"]])
        if label in held:
            dist = np.linalg.norm(tl - tr, axis=1)
            spread = max(spread, float(dist.max() - dist.min()))
        low_tip = min(low_tip, float(tl[:, 2].min() - mv.TIP_Z_M["left"] + mv.GRIP_DEEPER_M),
                      float(tr[:, 2].min() - mv.TIP_Z_M["right"] + mv.GRIP_DEEPER_M))
    good = (gap_min > 0.06 and spread < 0.002 and low_tip > -0.001 and max(grip_err.values()) < 25
            and side_low < 0.0015)
    ok &= good
    total = sum(p[1] for p in plan)
    print(f"{name} -> {goal:7s} {'OK ' if good else 'BAD'} grip variant {variant} | {look['text'][:60]:60s} | "
          f"grip vs operator across the wall L {grip_err['left']:.0f} R {grip_err['right']:.0f} mm | arms >= {100 * gap_min:.0f} cm apart | "
          f"hand gap change {1000 * spread:.1f} mm | lowest tip {1000 * low_tip:+.0f} mm | {len(plan)} pieces {total:.0f} s at 1x | "
          f"touchdown {100 * land_speed:.1f} cm/s | sideways beside wall {1000 * side_low:.1f} mm/pt")
print("CONTAINER MOVE OK" if ok else "CONTAINER MOVE FAILED")
sys.exit(0 if ok else 1)
