"""Our DUPLO code inside the teacher's v070 dashboard. His files stay untouched.

His dashboard (src/v070_demo: web_panel + session_service) talks to a robot only through an
ExecutionBridge (executor_bridge.py). His two bridges are a mock and LiveRight7HardwareBridge
(wooden cubes, right arm). DuploBridge is a third one:

    observe_scene   OUR head-camera recognition (duplo_recognize): every DUPLO piece, colour,
                    shape, cell, angle, on the right grid, left grid and middle strip.
    run_phase_step  OUR pick (duplo_client.run_motion, --vla-led or --aim) on the arm the cell
                    belongs to (R -> right, L -> left, M -> left), from Home and back to Home.
    evidence        honest checks his session judges: gripper width + the wrist camera seeing the
                    piece between the fingers (lift check); gripper open, nothing between the
                    fingers, head camera sees the piece on the brown pad (release check).

Two things his session needs that DUPLO tables break, handled here without changing his code:
  * he allows ONE object per colour on the table (two reds = "ambiguous"); we have 2 red, 2 yellow,
    3 teal pieces, so observe_scene shows him ONE piece per colour at a time (the next one); after
    it is placed, his clear-table loop observes again and gets the next.
  * his colour words are red / yellow / blue; our teal pieces are reported as "blue".

motion=False (dashboard "mock" with OUR recognition): live head camera, no arm; picks are
simulated and the picked piece is hidden from later looks, so the loop walks through the table.

Run it with duplo_panel.py.
"""
from __future__ import annotations

import base64
import math
import threading
import time
import types
from pathlib import Path
from typing import Any, Callable

import numpy as np

from v070_demo.contracts import ExecutionPhase, HardwareAdmissionState, ObjectRecord
from v070_demo.executor_bridge import ExecutionBridge, PhaseStepResult

import duplo_aim
import duplo_client as dc
import duplo_container
import duplo_recognize

TEACHER_COLOUR = {"red": "red", "yellow": "yellow", "teal": "blue"}
ARM_OF_GRID = {"right": "right", "middle": "left", "left": "left"}     # 25 Nov user + Victor: middle -> LEFT arm (smoother); was right
GRID_ORDER = {"right": 0, "middle": 1, "left": 2}
CONFIDENCE = {"high": 0.95, "check": 0.75}     # recogniser's own words -> his 0..1 (his minimum 0.70)
HELD_MIN_M, HELD_MAX_M = 0.010, 0.045          # gripper width that means a piece is held
HELD_MAX_SHORT_ENDS_2X4_M = 0.065              # 2x4 gripped on its short ends (63.5 mm long): 25 Nov robot read 0.054
# 7 Dec, sorting with both arms: both reach past the middle line, so a pick only starts with BOTH hands at Home
# (hand position there, each arm's own frame: 0.127, 0.000, 0.178 in the 4 and 7 Dec logs).
HOME_XYZ_M = (0.127, 0.0, 0.178)
HOME_NEAR_M = 0.050
OPEN_MIN_M = 0.055                             # his release check: gripper open
WRIST_HELD_MIN_AREA_PX = 1500                  # wrist outline this big next to the grasp pixel = between the fingers
PHASE_TIMEOUT_S = 300.0
ORIG_MIDLINE = dict(dc.MIDLINE_LIMIT)      # 4 Dec: the arms' midline guards before any box mode widened one
EMPTY_RECHECK_S = 3.0            # table looks empty: keep looking this long before the batch may end


def base_id(object_id: str) -> str:
    """His session renames a piece it sees again as <id>_c<N> (session_service re-enqueue); ours is <id>."""
    import re
    return re.sub(r"_c\d+$", "", object_id)


def spots(pieces: list[dict]) -> set[str]:
    """Colour + cell of every piece on the grids (no shape: it can flicker between looks)."""
    return {f"{p['colour']}_{p['cell']}" for p in pieces if p["grid"] in ARM_OF_GRID}


# Bricks close together (27 Nov). His selector (v070_demo/selector.py + perception_adapter.py) takes, for each
# object, the distance to the NEAREST other object (centre to centre, metres): under min_clearance_m (30 mm) it is
# not picked yet, and more room ranks it earlier. We sent a fixed 80 mm, so his rule never ran. Now the head camera
# gives each brick's real centre; px -> mm with the grid's own size (a cell ~45 mm = ~16.2 px in the head image).
HEAD_MM_PER_PX = 45.0 / 16.2
ROOM_NONE_M = 0.120                 # his value for "no neighbour"
MIN_ROOM_M = 0.030                  # his SafetyBudgets.min_clearance_m


def clearances(pieces: list[dict]) -> dict[str, float]:
    """piece_id -> metres to the nearest other brick on the grids (his min_neighbor_m)."""
    out = {}
    for p in pieces:
        best = ROOM_NONE_M
        for q in pieces:
            if q is p:
                continue
            d = math.hypot(p["cx"] - q["cx"], p["cy"] - q["cy"]) * HEAD_MM_PER_PX / 1000.0
            best = min(best, d)
        out[piece_id(p)] = best
    # His 30 mm rule would hold back BOTH bricks of a tight pair (scene 30: a 2x4 and a 2x2 19 mm apart), and
    # then nothing is ever picked. The brick with the most room on the table is always allowed: once it is
    # gone, the next one has room.
    if out:
        top = max(out, key=out.get)
        out[top] = max(out[top], MIN_ROOM_M)
    return out


def piece_id(p: dict) -> str:
    """Stable id for the same piece in the same cell across looks."""
    return f"{p['colour']}_{p['shape']}_{p['cell']}"


class DuploBridge(ExecutionBridge):
    def __init__(self, *, motion: bool, arms: dict[str, tuple[str, str]], pick_mode: str = "vla-led",
                 speed: float = 0.25, img_host: str = "127.0.0.1", run_dir: Path | None = None,
                 confirm_startup_home: bool = False, confirm_exit_home: bool = False,
                 image_client_cls: Callable[..., Any] | None = None, robot_cls: Callable[[], Any] | None = None,
                 health_fn: Callable[[str, str], dict] | None = None, clock_fn: Callable[[], float] | None = None,
                 moved_first: bool = True, sort_boxes: bool = False,
                 sort_arms: tuple[str, ...] = ("left",),
                 box_arms: dict[str, tuple[str, str]] | None = None, box_speed: float = 0.3,
                 rise_after_drop: bool = False, skip_home: bool = False,
                 hold_still: bool = False):
        """arms: {"right": (server_url, checkpoint), "left": (...)}; an arm left out = its pieces
        are shown but marked not pickable."""
        if pick_mode not in ("vla-led", "aim"):
            raise ValueError("pick_mode must be 'vla-led' or 'aim'")
        self.motion = bool(motion)
        # 2 Dec (run 131523): after a brick moved mid-pick, the next pick goes for THAT brick at its new spot
        # (same colour, same shape if possible, nearest to where it was) instead of the roomiest brick, which
        # often meant switching arm. moved_first=False = before 2 Dec (his roomiest-first choice).
        self.moved_first = bool(moved_first)
        # 4 Dec: SORTING into the 3 boxes (red -> left, yellow -> middle, teal -> right) instead of the cork pad.
        # Each pick = the tested combined command (left3_45k, 4 Dec: 18/19): code flies + centres, the model rises,
        # closes, carries and drops into its colour's box with the colour's own sentence. Only arms with a
        # colour model (dc.MODEL_DROP_BOXES "<arm>_colours") pick; the release check = gripper open + brick gone
        # from its cell (the boxes hide it). sort_boxes=False = the cork-pad dashboard as before.
        self.sort_boxes = bool(sort_boxes)
        self.sort_arms = tuple(sort_arms)      # 7 Dec: right joins once right3_45k is tested on the robot
        if self.sort_boxes and pick_mode != "vla-led":
            raise ValueError("sorting needs pick_mode 'vla-led' (the model carries and drops)")
        # 7 Dec (user), container mode only, both off = as before:
        # rise_after_drop = the code lifts the open hand instead of waiting for the model to leave the box.
        # skip_home = after a clean drop the arm stays over the container when its next brick is for the same arm, and
        # goes straight there (like the cork pad). Brick not seen -> aside and look again -> still not -> Home and look.
        # The other arm's turn, or anything but a clean drop: both go Home first, as before.
        self.rise_after_drop = bool(rise_after_drop)
        self.skip_home = bool(skip_home)
        self.hold_still = bool(hold_still)       # 8 Dec: the hand stays put until the fingers are shut (container mode)
        self._up_args = None                     # the pick args of the arm that stayed up over the container
        self._moved_retry: dict | None = None
        # 2 Dec (run 141155: 10 "moved 69 mm" rounds on one red plate that never moved): the same brick reported
        # "moved" again and again. 2 wrist readings within MOVED_SAME_SPOT_M -> next pick goes where the WRIST
        # saw it; MOVED_SKIP_AFTER rounds -> that brick is skipped until it is seen in another cell.
        self._moved_track: dict | None = None
        self._skip: set[str] = set()
        self.arms = {a: (s.rstrip("/"), c) for a, (s, c) in arms.items()}
        self.pick_mode = pick_mode
        self.speed = float(speed)
        # 7 Dec: ONE dashboard for both: box_arms = the container models (right3_45k / left3_45k) next to the cork-pad
        # ones; switch_mode() swaps models, speed and pick command between batches. None = one mode only, as before.
        self._mode_setup = None
        if box_arms:
            if self.sort_boxes or pick_mode != "vla-led":
                raise ValueError("box_arms starts in cork-pad mode, with pick_mode 'vla-led'")
            self._mode_setup = {
                "pad": {"arms": self.arms, "speed": self.speed, "sort": False},
                "container": {"arms": {a: (u.rstrip("/"), c) for a, (u, c) in box_arms.items()},
                              "speed": float(box_speed), "sort": True}}
            self.sort_arms = tuple(box_arms)
        self._boxes: list[dict] = []               # 7 Dec: bricks sorted into the container, over all batches (page counter)
        self._switch = {"seq": 0, "stage": "idle", "to": None, "title": "", "text": ""}
        self._switch_cancel = threading.Event()
        self.img_host = img_host
        self.run_dir = Path(run_dir) if run_dir else None
        self.confirm_startup_home = bool(confirm_startup_home)
        self.confirm_exit_home = bool(confirm_exit_home)
        self._image_client_cls = image_client_cls
        self._robot_cls = robot_cls
        self._health_fn = health_fn or dc.validate_right7_health
        self._clock = clock_fn or time.monotonic
        self._lock = threading.RLock()
        self._image_client = None
        self._robot = None
        self._health: dict[str, dict] = {}
        self._obs_seq = 0
        self._placed: set[str] = set()          # mock: pieces already "picked"
        self._arm_up: str | None = None          # arm left up over the pad after its last clean pick
        self._preempt = threading.Event()         # his request_pregrasp_preempt: switch brick before the grip
        self._wanted: str | None = None            # brick at the front of our page's queue (piece_id)
        self._queue: list[str] = []                # our page's whole queue, in order (map ids)
        self._clear_mode = True                    # his batch mode; the wanted brick only applies there
        self._prev_ids: set[str] = set()         # pieces on the grids in the last look
        self._just_picked: str | None = None     # base id of the last piece picked
        self._last_pieces: dict[str, dict] = {}  # object_id -> recogniser entry of the last look
        self._last_head_jpeg: bytes | None = None
        self._last_wrist_jpeg: bytes | None = None
        self._table_all: list[dict] = []           # every piece of the last look (grids + pad), for our page
        self._table_look_t = 0.0
        self._display: dict[str, dict] = {}         # what the page's map shows: spot -> {"piece", "missed"}
        self._busy_add: dict[str, int] = {}          # 10 Dec: new bricks seen during a pick, looks in a row
        self._map_pending: set[str] = set()         # new map spots seen in one look so far
        self._map_thread: threading.Thread | None = None
        self._map_stop = threading.Event()
        self._map_jpeg: bytes | None = None
        self._crowded: list[dict] = []              # bricks skipped by the finger-path check (wait for a neighbour)
        # 2 Dec (run 145418: yellow 2x2 L6 and red plate L5 touching, each blocked the other's fingers, the arm went
        # L6, L5, L6, L5 ... for minutes): every brick on the table is waiting -> the next one goes down anyway,
        # finger check off for that one pick (the queued brick first). all_blocked_go=False = before 2 Dec.
        self.all_blocked_go = True
        self._all_blocked = False
        # 2 Dec (user): a queued brick the finger check cannot pick (neighbour too close) -> an alert on the page
        # and it comes off the queue; the robot carries on in its own order. Kept off the queue until a place.
        self._queue_blocked: set[str] = set()
        self._queue_alerts: list[dict] = []
        # 7 Dec (user): the brick being picked stays #1 on the page until it is placed. queue_lock=False = before.
        self.queue_lock = True
        self._locked: dict | None = None           # {id, colour, shape, cell}: id = the map id the page knows
        self._only: list[dict] | None = None       # 7 Dec: typed "pick teal M1" = only these bricks (None = all)
        self._queue_done: list[dict] = []          # placed bricks, so the page moves its queue up at once
        self._pick_rows: list[dict] = []           # one row per finished pick (same as picks.csv)
        self._frame_cache: dict[str, tuple[float, bytes]] = {}
        self._hold = threading.Event()
        self._paused = threading.Event()            # his PAUSE: our pick holds before its next move (not a stop)
        dc.PAUSE_WAIT = self._pause_wait
        dc.ON_AIM_FOLLOW = self._map_aim_follow     # 14 Dec: map follows the arm's AIM FOLLOW (display only)
        print("[MAP] code of 14 Dec 14:20+: map drops every spot of a pick when the hand goes up empty", flush=True)
        self._pick: dict[str, Any] | None = None  # the pick running in its worker thread
        self._picks_done = 0

    # ---- admission / status --------------------------------------------------------------
    @property
    def admission_state(self) -> HardwareAdmissionState:
        return HardwareAdmissionState.ADMITTED_SUPERVISED if self.motion else HardwareAdmissionState.SIMULATION_MOCK

    @property
    def publisher_count(self) -> int:
        return 1

    @property
    def hardware_attached(self) -> bool:
        return self._robot is not None

    def admit(self) -> dict[str, dict]:
        """Check every configured server answers with its checkpoint (motion mode). Like his admit_hardware."""
        if self.motion:
            if not self.confirm_startup_home:
                raise SystemExit("[DUPLO] real motion needs --confirm-startup-home (the robot homes BOTH arms)")
            for arm, (server, ckpt) in self.arms.items():
                self._health[arm] = self._health_fn(server, ckpt)
                print(f"[DUPLO ADMIT] {arm}: {self._health[arm].get('checkpoint')} at {server}", flush=True)
        return self._health

    def runtime_status(self) -> dict[str, Any]:
        with self._lock:
            return {"bridge": "DuploBridge (our recognition + duplo_client)", "motion": self.motion,
                    "pick_mode": self.pick_mode, "speed": self.speed, "arms": sorted(self.arms),
                    "hardware_attached": self.hardware_attached, "picks_done": self._picks_done,
                    "checkpoint": {a: h.get("checkpoint") for a, h in self._health.items()} or None}

    FRAME_GETTERS = {"cam_high": "get_head_frame", "cam_right_wrist": "get_right_wrist_frame",
                     "cam_left_wrist": "get_left_wrist_frame"}

    def latest_jpeg(self, cam_name: str) -> bytes | None:
        """A fresh camera picture for the web page (his /api/frame/<cam> + our cam_left_wrist).
        Cached 0.1 s so several browser tabs cannot flood the cameras; never raises."""
        name = self.FRAME_GETTERS.get(cam_name)
        if name is None:
            return None
        now = time.monotonic()
        hit = self._frame_cache.get(cam_name)
        if hit and now - hit[0] < 0.1:
            return hit[1]
        try:
            frame = getattr(self._images(), name)()
            frame = frame[0] if isinstance(frame, tuple) else frame
            jpeg = self._to_jpeg(frame) if frame is not None else None
        except Exception:
            jpeg = None
        if jpeg is None:
            jpeg = self._last_head_jpeg if cam_name == "cam_high" else self._last_wrist_jpeg
        if jpeg:
            self._frame_cache[cam_name] = (now, jpeg)
        return jpeg

    MAP_KEEP_LOOKS = 8     # the map keeps a brick until the head camera has missed it this many looks in a row
    MAP_LOOK_EVERY_S = 0.5 # the map's own looks (8 looks = 4 s: an arm covering a brick does not wipe it)

    def _map_loop(self) -> None:
        """26 Nov (user: "the table in the dashboard is uncertain"): the map takes its own head-camera look
        every 0.5 s, also DURING a pick (before: every 1.5 s and never while a pick ran, so the map froze).
        Display only: picking still uses his session's looks (observe_scene)."""
        while not self._map_stop.is_set():
            t0 = time.monotonic()
            try:
                frame = dc.wait_frame(self._images().get_head_frame, timeout=2.0)
                jpeg = self._to_jpeg(frame)
                img = frame
                if isinstance(frame, (bytes, bytearray, memoryview)):
                    import cv2
                    img = cv2.imdecode(np.frombuffer(bytes(frame), dtype=np.uint8), cv2.IMREAD_COLOR)
                look = duplo_recognize.recognize(img, grids_only=self.sort_boxes and self.GRIDS_ONLY_IN_BOXES)
                with self._lock:
                    self._map_jpeg = jpeg
                    # 27 Nov (user): while a pick runs the arm hides part of the table, so bricks "vanished" or
                    # turned on the map. The map is frozen during a pick; it updates again once the pick ends.
                    if not self._pick_running() and not self._arm_over_grid():
                        self._update_map(look)
                    elif self.MAP_ADD_WHILE_BUSY:
                        self._add_unhidden(look)       # 10 Dec: a brick put back far from the arm shows anyway
            except Exception:
                pass
            self._map_stop.wait(max(0.05, self.MAP_LOOK_EVERY_S - (time.monotonic() - t0)))

    MAP_ADD_WHILE_BUSY = True  # 10 Dec; False = the map stays fully frozen during a pick, as before
    MAP_ADD_FAR_M = 0.10       # a new brick this far (cell centre to the hand, in xy) from its arm is not hidden by it
    MAP_ADD_LOOKS = 3          # ... and is added once this many looks in a row see it (1.5 s; no ghosts from the arm)

    def _ee_xy(self, arm: str):
        try:
            pos = np.asarray(getattr(self._robot, f"{arm}_arm").get_ee_pose_euler()[0], dtype=float).reshape(3)
            return float(pos[0]), float(pos[1])
        except Exception:
            return None

    def _add_unhidden(self, look: list[dict]) -> None:
        """10 Dec (user: "if i place a brick back the dashboard should update it"). While a pick runs (or an arm is
        over a grid) the map is frozen, since the arm hides bricks. Now a NEW brick that is far from the arm working
        that grid is still added, once MAP_ADD_LOOKS looks in a row see it. Nothing is removed, moved or turned
        while frozen: that waits for the pick to end, as before. Display only, as the rest of the map."""
        if self._robot is None or not self.motion:
            return
        counts = {}
        for p in look:
            arm = ARM_OF_GRID.get(p.get("grid"))
            if arm is None or arm not in self.arms:
                continue                       # the cork pad / an arm not in use: wait for the pick to end
            spot = f"{p['colour']}_{p['cell']}"
            if spot in self._display or any(
                    d["piece"]["colour"] == p["colour"] and math.hypot(d["piece"].get("cx", 1e9) - p.get("cx", 0),
                                                                     d["piece"].get("cy", 1e9) - p.get("cy", 0)) <= self.SAME_BRICK_PX
                    for d in self._display.values()):
                continue                       # already on the map (maybe in the next cell, on a line)
            hand = self._ee_xy(arm)
            cell = self._cell_table(arm).get(p["cell"])
            if hand is None or cell is None or math.hypot(cell[0] - hand[0], cell[1] - hand[1]) < self.MAP_ADD_FAR_M:
                continue                       # near the hand: it may be the arm itself, wait
            counts[spot] = self._busy_add.get(spot, 0) + 1
            if counts[spot] >= self.MAP_ADD_LOOKS:
                self._display[spot] = {"piece": p, "missed": 0, "hist": [(p["shape"], p.get("angle_deg"))]}
                if getattr(self, "_pick", None) is not None:
                    self._pick.setdefault("map_added", []).append(spot)    # 14 Dec: dropped with the pick if it misses
                print(f"[MAP] {p['colour']} {p['shape']} in {p['cell']} added during a pick (far from the {arm} hand)",
                      flush=True)
                self._took_out_of_box(p)
        self._busy_add = {k: v for k, v in counts.items() if k not in self._display}

    def _took_out_of_box(self, p: dict) -> None:
        """10 Dec (user: a teal 1x2 taken out of the container and put back on the table; "when theres no brick in
        the container it should be cleared"). The head camera cannot see into the container, so the page's container
        list only knows what went in. A NEW brick on the table of the same colour + shape as one in the list most
        likely came out of it: take one off the list. Container mode only. Reset box count still clears it all."""
        if not self.sort_boxes:
            return
        for i, b in enumerate(self._boxes):
            if b.get("colour") == p.get("colour") and b.get("shape") == p.get("shape"):
                del self._boxes[i]
                print(f"[BOX] a {p['colour']} {p['shape']} is back on the table: taken off the container list "
                      f"({len(self._boxes)} left)", flush=True)
                return

    def _arm_over_grid(self) -> bool:
        """An arm hovering over the grid (e.g. after a skip, before the next pick) hides bricks from the head
        camera like a pick does (run 130613 looks 9 + 12: a teal 2x4 read as 2x2, a ghost 1x2)."""
        if self._robot is None or not self.motion:
            return False
        for arm in self.arms:
            try:
                pos = np.asarray(getattr(self._robot, f"{arm}_arm").get_ee_pose_euler()[0], dtype=float).reshape(3)
            except Exception:
                continue
            prof = duplo_aim.LEFT_PROFILE if arm == "left" else duplo_aim.RIGHT_PROFILE
            if math.hypot(pos[0] - prof["release_xy"][0], pos[1] - prof["release_xy"][1]) < 0.06:
                continue                       # waiting over the cork pad after a place: the grid is in view
            cells = np.array(list(self._cell_table(arm).values()), dtype=float)
            if len(cells) and (cells[:, 0].min() - 0.03 <= pos[0] <= cells[:, 0].max() + 0.03
                               and cells[:, 1].min() - 0.03 <= pos[1] <= cells[:, 1].max() + 0.03):
                return True
        return False

    def _pick_running(self) -> bool:
        return self._pick is not None and self._pick.get("rc") is None

    def _picking_spot(self) -> str | None:
        """The map entry of the brick being picked right now (its colour + where the pick went)."""
        if not self._pick_running():
            return None
        if self._pick.get("map_spot") in self._display:
            return self._pick["map_spot"]          # 14 Dec: the arm followed the brick to this spot
        q = self._pick.get("piece") or {}
        best, best_d = None, None
        for spot, d in self._display.items():
            p = d["piece"]
            if p["colour"] != q.get("colour") or "_PAD" in spot:
                continue
            dist = 0.0 if p["cell"] == q.get("cell") else math.hypot(p.get("cx", 1e9) - q.get("cx", 0), p.get("cy", 1e9) - q.get("cy", 0))
            if dist <= self.SAME_BRICK_PX and (best_d is None or dist < best_d):
                best, best_d = spot, dist
        return best

    # 14 Dec (user: "when i shift a brick L9 -> L8, the old one still has the block, the new one is also there"). A new
    # brick was added after 2 looks, but the old spot only went after 8 missed looks (4 s); a pick starting in between
    # froze the map with both. Now, the moment a new brick is added, the nearest map brick of the same colour within
    # MAP_SHIFT_PX (~2 cells) that this look does NOT see is the same brick moved: its old spot goes at once.
    # Only when the map updates (not during a pick: that freeze is unchanged). False = before.
    MAP_SHIFT_REPLACE = True
    MAP_SHIFT_PX = 32.0        # a cell is ~16 px

    def _drop_shifted_from(self, spot: str, p: dict, seen: dict) -> None:
        old = [(math.hypot(d["piece"].get("cx", 1e9) - p.get("cx", 0), d["piece"].get("cy", 1e9) - p.get("cy", 0)), s)
               for s, d in self._display.items()
               if s != spot and s not in seen and "_PAD" not in s and d["piece"]["colour"] == p["colour"]]
        old = [o for o in old if o[0] <= self.MAP_SHIFT_PX]
        if old:
            _, gone = min(old)
            del self._display[gone]
            print(f"[MAP] {gone} -> {spot}: the brick was moved, old spot off the map", flush=True)

    def _update_map(self, look: list[dict]) -> None:
        """Display only (picking always uses the fresh look): the head camera sometimes misses a brick
        for a look (the arm in the way, a blurry frame), which made bricks blink on the map (26 Nov).
        Keyed by colour + cell (+ index on the pad), so a shape flicker does not blink either."""
        seen = {}
        pad_n: dict[str, int] = {}
        for p in look:
            if p["grid"] == "pad":
                k = pad_n.get(p["colour"], 0); pad_n[p["colour"]] = k + 1
                spot = f"{p['colour']}_PAD{k}"
            else:
                spot = f"{p['colour']}_{p['cell']}"
            seen[spot] = p
        # A brick lying on a grid line is found in one cell, then the next (26 Nov, user: "when i put the brick
        # in the middle of the line the dashboard glitches"). Same colour, centre moved less than a cell: the
        # same brick, so it keeps its first map entry (its cell, shape and id: the page queue holds that id).
        for spot in [k for k in seen if k not in self._display and "_PAD" not in k]:
            p = seen[spot]
            for old, d in self._display.items():
                q = d["piece"]
                if (old in seen or "_PAD" in old or q["colour"] != p["colour"]
                        or math.hypot(q.get("cx", 1e9) - p.get("cx", 0), q.get("cy", 1e9) - p.get("cy", 0)) > self.SAME_BRICK_PX):
                    continue
                seen[old] = dict(p, cell=q["cell"], grid=q["grid"])
                del seen[spot]
                break
        # shape + angle: the map shows the most common reading of the last MAP_VOTE_LOOKS looks (27 Nov, user:
        # a 2x2 at 45 deg lying on a grid line flipped 0 <-> 45 on the map; "two looks in a row agree" still let
        # it flip). A tie keeps what the map shows now. Display only: picking uses the fresh look + wrist camera.
        for spot, p in seen.items():
            d = self._display.get(spot)
            if not d:
                continue
            hist = d.setdefault("hist", [])
            hist.append((p["shape"], p.get("angle_deg")))
            del hist[:-self.MAP_VOTE_LOOKS]
            shown = (d["piece"]["shape"], d["piece"].get("angle_deg"))
            # 27 Nov, user: "just let it be there". The brick keeps the cell, shape and angle it was first
            # snapped to; it changes only when 6 of the last 7 looks (~3 s) agree on something else (you turned
            # or swapped it). Positions are snapped: nearest cell, nearest of 0/45/90/135 (squares 0/45).
            # shape first: a real swap (2x2 -> 2x4) shows within ~2 s (4 of the last 5 looks, user 27 Nov: "the
            # dashboard reads the 2x4 as 2x2"); then the angle of that shape, which stays sticky (6 of 7)
            recent = [h[0] for h in hist[-5:]]
            shape = shown[0]
            for cand in set(recent):
                if cand != shown[0] and recent.count(cand) >= self.MAP_SHAPE_LOOKS:
                    shape = cand
            angles = [h[1] for h in hist if h[0] == shape]
            if shape != shown[0]:
                angle = max(set(angles), key=angles.count)            # new shape: its most common angle
            else:
                counts = {a: angles.count(a) for a in set(angles)}
                angle = max(counts, key=lambda a: (counts[a], a == shown[1]))
                if angle != shown[1] and counts[angle] < self.MAP_CHANGE_LOOKS:
                    angle = shown[1]
            seen[spot] = dict(p, shape=shape, angle_deg=angle)
        # a NEW brick appears only once two looks in a row see it (a one-look ghost, e.g. the part of a brick
        # cut off by a grid line, never shows); the very first look of the table shows everything at once
        self._display_seen_once = bool(self._display) or getattr(self, "_display_seen_once", False)
        if self._display:
            fresh = {k for k in seen if k not in self._display}
            for k in fresh - self._map_pending:
                del seen[k]
            self._map_pending = fresh
        lost = []
        for spot in list(self._display):
            if spot in seen:
                continue
            self._display[spot]["missed"] += 1
            if self._display[spot]["missed"] >= self.MAP_KEEP_LOOKS:
                lost.append((spot, self._display[spot]["missed"], dict(self._display[spot]["piece"])))   # photo: it left the map
                del self._display[spot]
        if lost:
            self._save_map_debug(lost, look)
        for spot, p in seen.items():
            if spot not in self._display and self._display_seen_once:
                self._took_out_of_box(p)               # 10 Dec: a brick back on the table (not the first look)
                if self.MAP_SHIFT_REPLACE and "_PAD" not in spot:
                    self._drop_shifted_from(spot, p, seen)
            d = self._display.setdefault(spot, {})
            d["piece"], d["missed"] = p, 0
            d.setdefault("hist", [(p["shape"], p.get("angle_deg"))])

    MAP_VOTE_LOOKS = 7     # ~3.5 s of looks
    MAP_CHANGE_LOOKS = 6   # a brick on the map changes its angle only when this many of them agree
    MAP_SHAPE_LOOKS = 4    # ... and its shape when this many of the last 5 looks agree
    MOVED_SAME_SPOT_M = 0.020   # two wrist readings this close = the brick is really there, the head camera is off
    MOVED_SKIP_AFTER = 3        # this many "moved" rounds on one brick in a row -> skip it (no endless loop)
    SAME_BRICK_PX = 14.0   # head-camera px: a cell is ~16 px, so a centre that moved less is the same brick

    def _in_only(self, p: dict) -> bool:
        """7 Dec: the run was typed for these bricks only (or the person queued this one during the run)."""
        if not self._only or any((q.split("_")[0], q.split("_")[-1]) == (p["colour"], p["cell"]) for q in self._queue):
            return True
        return any(o["colour"] == p["colour"] and (o["cell"] == p["cell"] or math.hypot(
            o.get("cx", 1e9) - p.get("cx", 0), o.get("cy", 1e9) - p.get("cy", 0)) <= self.SAME_BRICK_PX) for o in self._only)

    def _resolve_wanted(self, table: list[dict]) -> dict | None:
        """The first brick of our page's queue that is on the table now. The page knows bricks by their map
        id; the fresh look may put a brick on a line in the next cell (another id), so match by colour +
        position too."""
        for qid in self._queue:
            for p in table:
                if piece_id(p) == qid:
                    return p
            entry = next((d["piece"] for d in self._display.values() if piece_id(d["piece"]) == qid), None)
            if entry is None:
                continue
            near = [p for p in table if p["colour"] == entry["colour"]
                    and math.hypot(p["cx"] - entry["cx"], p["cy"] - entry["cy"]) <= self.SAME_BRICK_PX]
            if near:
                return min(near, key=lambda p: math.hypot(p["cx"] - entry["cx"], p["cy"] - entry["cy"]))
        return None

    MAP_DEBUG_MAX = 60     # photos per run, so a long session cannot fill the disk

    def _save_map_debug(self, lost: list[tuple[str, int, dict]], look: list[dict]) -> None:
        """Debugging the map (26 Nov): every time a brick goes grey (missed) or disappears, save the head
        photo of that look + what the recogniser found, into <run_dir>/map_debug/. Copy the logs as usual."""
        photo = getattr(self, "_map_jpeg", None) or self._last_head_jpeg
        if not self.run_dir or not photo:
            return
        self._map_debug_n = getattr(self, "_map_debug_n", 0) + 1
        if self._map_debug_n > self.MAP_DEBUG_MAX:
            return
        try:
            import json as _json
            d = Path(self.run_dir) / "map_debug"
            d.mkdir(parents=True, exist_ok=True)
            name = f"{self._map_debug_n:03d}_{time.strftime('%H%M%S')}"
            (d / f"{name}_head.jpg").write_bytes(photo)
            (d / f"{name}.json").write_text(_json.dumps({
                "missing": [{"spot": sp, "missed_looks": n, "last_seen": {k: v for k, v in last.items()
                             if k in ("colour", "shape", "cell", "angle_deg", "px", "cx", "cy")}}
                            for sp, n, last in lost],
                "this_look_found": [{k: p.get(k) for k in ("colour", "shape", "cell", "angle_deg", "px", "cx", "cy", "grid")}
                                    for p in look],
                "arm_up": self._arm_up, "pick_running": not (self._pick is None or self._pick.get("rc") is not None),
            }, indent=1, default=float))
            print(f"[MAP DEBUG] {', '.join(f'{sp} missed {n}x' for sp, n, _ in lost)}: photo saved map_debug/{name}_head.jpg",
                  flush=True)
        except Exception as exc:
            print(f"[MAP DEBUG] could not save: {exc}", flush=True)

    def _drop_from_map(self, colour: str | None, cell: str | None, cx=None, cy=None) -> None:
        """A brick that was just picked leaves the map at once (not 3 looks later); also its entry in the
        neighbour cell if the map kept it there (a brick on a grid line)."""
        if colour and cell:
            with self._lock:
                self._display.pop(f"{colour}_{cell}", None)
                if cx is not None and cy is not None:
                    for spot in [k for k, d in self._display.items() if "_PAD" not in k and d["piece"]["colour"] == colour
                                 and math.hypot(d["piece"].get("cx", 1e9) - cx, d["piece"].get("cy", 1e9) - cy) <= self.SAME_BRICK_PX]:
                        del self._display[spot]

    def table_state(self) -> dict[str, Any]:
        """Everything our page draws that his snapshot does not carry: every recognised piece (his
        session only gets one per colour), which arm takes it, and the finished picks.
        While no pick runs, it takes its own look at most every 1.5 s (his session only looks when a
        batch starts), so the page shows the real table before Start; it never changes his state."""
        if self._map_thread is None:
            self._map_thread = threading.Thread(target=self._map_loop, name="duplo-map", daemon=True)
            self._map_thread.start()
        idle = self._pick is None or self._pick.get("rc") is not None
        if idle and time.monotonic() - self._table_look_t > 1.5:
            self._table_look_t = time.monotonic()
            try:
                self._table_all = list(self._head_pieces())    # for the queue's brick names before Start
            except Exception:
                pass
        with self._lock:
            pieces = []
            picking = self._picking_spot()
            for spot, d in self._display.items():
                p = d["piece"]
                if not self.motion and piece_id(p) in self._placed:
                    continue                    # mock: the fake photo never changes; hide what was "picked"
                arm = ARM_OF_GRID.get(p["grid"])
                ok = self._pickable(p)[0] if arm else False
                pieces.append({"id": piece_id(p), "colour": p["colour"], "shape": p["shape"], "cell": p["cell"],
                               "grid": p["grid"], "angle": float(p.get("angle_deg") or 0), "on_pad": p["grid"] == "pad",
                               "arm": arm, "pickable": ok, "missed": d["missed"], "picking": spot == picking})
            return {"pieces": pieces, "picks": list(self._pick_rows), "motion": self.motion, "arms": sorted(self.arms),
                    "wanted": self._wanted, "queue_alerts": list(self._queue_alerts[-10:]),
                    "locked": dict(self._locked) if self._locked else None, "queue_done": list(self._queue_done[-10:]),
                    "pick_mode": self.pick_mode, "arm_up": self._arm_up, "sort": self.sort_boxes,
                    "boxes": list(self._boxes), "can_switch": self._mode_setup is not None, "switch": dict(self._switch)}

    # ---- cameras -------------------------------------------------------------------------
    def _images(self):
        if self._image_client is None:
            if self._image_client_cls is None:
                from teleimager.image_client import ImageClient
                self._image_client_cls = ImageClient
            self._image_client = self._image_client_cls(host=self.img_host, auto_subscribe=False)
            self._image_client.start_subscriptions()
        return self._image_client

    @staticmethod
    def _to_jpeg(frame) -> bytes:
        if isinstance(frame, (bytes, bytearray, memoryview)):
            return bytes(frame)
        return base64.b64decode(dc.enc_jpeg_b64(frame))

    GRIDS_ONLY_IN_BOXES = True     # 8 Dec: container mode ignores everything past the grids. False = as before

    def _head_pieces(self) -> list[dict]:
        frame = dc.wait_frame(self._images().get_head_frame)
        self._last_head_jpeg = self._to_jpeg(frame)
        img = frame
        if isinstance(frame, (bytes, bytearray, memoryview)):
            import cv2
            img = cv2.imdecode(np.frombuffer(bytes(frame), dtype=np.uint8), cv2.IMREAD_COLOR)
        return duplo_recognize.recognize(img, grids_only=self.sort_boxes and self.GRIDS_ONLY_IN_BOXES)

    def _wrist_sees_piece(self, arm: str, colour: str) -> bool | None:
        """Is a piece of this colour right between the fingers? None = camera gave nothing."""
        ic = self._images()
        getter = ic.get_left_wrist_frame if arm == "left" else ic.get_right_wrist_frame
        try:
            frame = dc.wait_frame(getter)
        except RuntimeError:
            return None
        self._last_wrist_jpeg = self._to_jpeg(frame)
        duplo_aim.set_arm(arm)
        obb = duplo_aim.detect_piece(frame, "blue" if colour == "teal" else colour)
        return bool(obb is not None and float(obb["area"]) >= WRIST_HELD_MIN_AREA_PX
                    and float(obb.get("dist_to_grasp_px", 999)) <= 80.0)

    # ---- observe -------------------------------------------------------------------------
    def _save_head_photo(self, name: str) -> None:
        if self.run_dir and self._last_head_jpeg:
            try:
                Path(self.run_dir).mkdir(parents=True, exist_ok=True)
                (Path(self.run_dir) / f"{name}_head.jpg").write_bytes(self._last_head_jpeg)
            except OSError:
                pass

    def observe_scene(self, scene_id: str, now_mono: float) -> tuple[str, list[ObjectRecord]]:
        pieces = self._head_pieces()
        self._save_head_photo(f"look_{self._obs_seq + 1:04d}")
        # Pieces are compared by colour + cell only: the shape of a small piece flickers between looks
        # (red plate <-> 2x2, teal 1x2 <-> 2x2), which must not count as a piece going missing.
        on_grids = spots(pieces)
        idle = self._pick is None or self._pick.get("rc") is not None
        missing = self._prev_ids - on_grids - {self._just_picked}
        if self.motion and idle and self.sort_boxes and self._arm_up is not None and (missing or not on_grids):
            pieces = self._clear_the_view(missing)
            on_grids = spots(pieces)
            missing = self._prev_ids - on_grids - {self._just_picked}
        if self.motion and idle and missing:
            # after a place: something seen before is not seen now -> look again for a few seconds
            # from where the arm is (user 25 Nov: no Home trip between pieces)
            print(f"[DUPLO OBSERVE] {', '.join(sorted(missing))} not seen: looking again for "
                  f"{EMPTY_RECHECK_S:.0f} s (arm stays where it is)", flush=True)
            for _ in range(int(round(EMPTY_RECHECK_S / 0.5))):
                time.sleep(0.5)
                pieces = self._head_pieces()
                on_grids = spots(pieces)
                if not (self._prev_ids - on_grids - {self._just_picked}):
                    self._save_head_photo(f"look_{self._obs_seq + 1:04d}_recheck")
                    print("[DUPLO OBSERVE] seen again", flush=True)
                    break
            else:
                print("[DUPLO OBSERVE] still not seen: carrying on with what is visible", flush=True)
        if self.motion and idle and not on_grids:
            # the table looks empty: look again for EMPTY_RECHECK_S from where the arm is; still empty -> Home
            print(f"[DUPLO OBSERVE] table looks empty: checking again for {EMPTY_RECHECK_S:.0f} s", flush=True)
            for k in range(int(round(EMPTY_RECHECK_S / 0.5))):
                time.sleep(0.5)
                pieces = self._head_pieces()
                on_grids = spots(pieces)
                if on_grids:
                    self._save_head_photo(f"look_{self._obs_seq + 1:04d}_recheck")
                    print(f"[DUPLO OBSERVE] re-check {k + 1}: found {', '.join(sorted(on_grids))}", flush=True)
                    break
            else:
                print("[DUPLO OBSERVE] still empty: table clear", flush=True)
                # 27 Nov: the arm goes Home as soon as the table is really empty. Before, only his clean batch
                # end ("table_cleared") sent it Home, so a ghost brick he still listed (a hand read as a red
                # plate) ended the batch as "no progress" and the arm stayed up over the pad.
                if self._arm_up is not None and self._robot is not None:
                    print(f"[DUPLO] table clear: the {self._arm_up} arm goes Home", flush=True)
                    self._robot.go_home()
                    time.sleep(4.0)
                    self._arm_up = None
        if idle:                                 # only looks between picks count
            self._prev_ids = on_grids
            self._just_picked = None
        self._table_all = list(pieces)
        with self._lock:
            self._obs_seq += 1
            obs_id = f"duplo_obs_{self._obs_seq:04d}"
            obs_ts = self._clock()
            table = [p for p in pieces if p["grid"] in ARM_OF_GRID and piece_id(p) not in self._placed]
            table = [p for p in table if self._in_only(p)]
            if self.MAP_FOLLOW_MOVED and self._moved_retry is not None:
                self._map_follow_moved(table)
            self._skip &= {piece_id(p) for p in table}     # a skipped brick seen in another cell is tried again
            # his rule: one object per colour; show the next one of each colour
            chosen: dict[str, dict] = {}
            room = clearances(table)               # every brick on the grids, before the queue narrows the list
            waiting = [piece_id(p) for p in table if self._is_crowded(p)]
            if waiting and len(waiting) < len(table):
                for k in waiting:
                    room[k] = 0.0                      # under his 30 mm: not picked until a neighbour is placed
            # 2 or more bricks only: a lone brick "blocked" is blocked by something that is not a brick (the rack, a
            # hand), so it keeps the old behaviour (look again, never force the fingers down)
            all_blocked = len(table) >= 2 and len(waiting) == len(table) and self.all_blocked_go
            if all_blocked and not self._all_blocked:
                print("[DUPLO CROWDED] every brick on the table is waiting for another one: the next one goes "
                      "down anyway (finger check off for that one pick)", flush=True)
            self._all_blocked = all_blocked
            w = self._resolve_wanted(table) if self._clear_mode else None
            wanted = self._wanted = piece_id(w) if w else None     # nothing of the queue left: grid order
            queued_waits = (w is not None and self._is_crowded(w) and len(waiting) < len(table)
                            and self.all_blocked_go)
            if queued_waits:
                # 2 Dec: the queued brick is blocked by a neighbour that is free: the neighbour goes first (placing
                # it frees the queued one), then the queue again
                print(f"[DUPLO QUEUE] {piece_id(w)} waits for a touching neighbour: that one goes first", flush=True)
            if w is not None and self._pickable(w)[0] and not queued_waits:
                # our page's queue decides the order: his session is shown only the next queued brick, so
                # its colour choice cannot jump ahead (26 Nov: queue red R7, yellow R9 -> red plate came 2nd)
                table = [w]
            elif self.moved_first and self._moved_retry is not None:
                again = self._find_moved(table)
                tr = self._moved_track or {}
                if again is not None and tr.get("n", 0) >= self.MOVED_SKIP_AFTER:
                    self._skip.add(piece_id(again))
                    print(f"[DUPLO SKIP] {piece_id(again)}: 'moved' {tr['n']} times in a row, the cameras disagree "
                          f"about where it is; skipped. Nudge it into the middle of its cell and it is picked "
                          f"on a later look", flush=True)
                    self._moved_retry = self._moved_track = None
                    again = None
                if again is not None:
                    print(f"[DUPLO MOVED FIRST] the brick that moved is now {piece_id(again)}: trying it again "
                          f"first", flush=True)
                    table = [again]
            # within a colour: the queued brick, then pickable ones, then the one with the MOST room first (his
            # selector's rule, 27 Nov), then grid order
            for p in sorted(table, key=lambda p: (piece_id(p) != wanted, not self._pickable(p)[0],
                                                  -round(room[piece_id(p)], 3), GRID_ORDER[p["grid"]], p["cell"])):
                chosen.setdefault(TEACHER_COLOUR.get(p["colour"], p["colour"]), p)
            out, self._last_pieces = [], {}
            for colour, p in chosen.items():
                ok, why = self._pickable(p)
                arm = ARM_OF_GRID[p["grid"]]
                xy = self._cell_xy(arm, p["cell"])
                oid = piece_id(p)
                self._last_pieces[oid] = p
                n_same = sum(1 for q in table if TEACHER_COLOUR.get(q["colour"]) == colour)
                out.append(ObjectRecord(
                    object_id=oid, category=f"duplo_{p['colour']}_{p['shape']}", color=colour,
                    pose_estimate={"x": xy[0], "y": xy[1], "z": 0.03, "yaw_deg": float(p["angle_deg"])},
                    confidence=CONFIDENCE.get(p.get("confidence"), 0.75), observation_id=obs_id,
                    observation_ts_mono=obs_ts, destination_id="brown_target", occlusion_score=0.0,
                    clearance_m=round(room[oid], 4), grasp_pose_valid=ok, path_checked=ok, grid_cell=p["cell"],
                    estimated_duration_s=60.0,
                    selection_reason=f"{arm} arm; {n_same} {p['colour']} piece(s) left on the table",
                    rejection_reason="" if ok else why))
            print(f"[DUPLO OBSERVE {obs_id}] table: "
                  + (", ".join(f"{p['colour']} {p['shape']} {p['cell']} {p['angle_deg']}deg (room {1000 * room[piece_id(p)]:.0f} mm)"
                               for p in table) or "empty")
                  + f" -> shown: {', '.join(o.object_id for o in out) or 'none'}", flush=True)
            return obs_id, out

    def _clear_the_view(self, missing: set[str]) -> list[dict]:
        """7 Dec, skip_home: a brick is not seen while the hand waits over the container (it may hide it). Aside and
        look again; still not seen -> both Home and look again, so a hidden brick never ends the batch."""
        what = ", ".join(sorted(missing)) or "no brick"
        why = "not seen" if missing else "on the grid"
        try:
            print(f"[SKIP HOME] {what} {why}: the {self._arm_up} hand moves aside and looks again", flush=True)
            dc.apply_arm_config(self._arm_up)
            dc.apply_model_drop_box(self._arm_up, colours=True)
            dc.wait_beside(getattr(self._robot, f"{self._arm_up}_arm"), self._up_args)
            time.sleep(0.5)
            pieces = self._head_pieces()
            now = spots(pieces)
            if now and not (self._prev_ids - now - {self._just_picked}):
                print("[SKIP HOME] seen again", flush=True)
                return pieces
        except Exception as exc:
            print(f"[SKIP HOME] cannot move aside ({type(exc).__name__}: {exc})", flush=True)
        print("[SKIP HOME] still not seen: Home and look again", flush=True)
        self._robot.go_home()
        time.sleep(4.0)
        self._arm_up = None
        return self._head_pieces()

    # 14 Dec (user: "when theres nothing on the table and i add a block for the same arm, the arm goes Home and then
    # picks it - can it not go back home"). Asked once the gripper has opened over the container:
    #   DROP_FRESH_LOOK: the head camera looks at the table right then (the hand is over the container, the grid in
    #     view) instead of the look from before the pick, so a brick put down DURING the pick counts. False = before.
    #   EMPTY_WAIT_S: only when that look finds the table EMPTY: the hand waits over the container this long, looking
    #     every 0.5 s. A brick for this arm (2 looks in a row) -> stays up and goes straight to it; a brick for the
    #     other arm, Pause, or nothing -> Home, as before. Bricks still on the table: no waiting, as before. 0 = off.
    #     Robot 14 Dec: tried 15 s; user: 5 s is enough (bricks are just put on the table).
    DROP_FRESH_LOOK = True
    EMPTY_WAIT_S = 5.0

    def _grid_bricks(self, pieces: list[dict]) -> list[dict]:
        return [q for q in pieces if q.get("grid") in ARM_OF_GRID]

    def _stay_up_after_drop(self, arm: str, p: dict) -> bool:
        if self.DROP_FRESH_LOOK:
            try:
                fresh = self._head_pieces()
                with self._lock:
                    self._table_all = list(fresh)
                print(f"[SKIP HOME] fresh look at the drop: {len(self._grid_bricks(fresh))} brick(s) on the grids",
                      flush=True)
            except Exception as exc:
                print(f"[SKIP HOME] fresh look failed ({type(exc).__name__}: {exc}); using the last look", flush=True)
        with self._lock:
            empty = not [q for q in self._grid_bricks(self._table_all)
                         if (q["colour"], q["cell"]) != (p["colour"], p["cell"])]
        if not (empty and self.EMPTY_WAIT_S > 0):
            return self._next_is_same_arm(arm, p)
        print(f"[SKIP HOME] table empty: the {arm} hand waits over the container up to {self.EMPTY_WAIT_S:.0f} s "
              f"for a new brick", flush=True)
        last, deadline = None, time.monotonic() + self.EMPTY_WAIT_S
        while time.monotonic() < deadline:
            if self._hold.is_set() or self._paused.is_set() or self._preempt.is_set():
                print("[SKIP HOME] paused/stopped while waiting: Home", flush=True)
                return False
            time.sleep(0.5)
            try:
                look = self._grid_bricks(self._head_pieces())
            except Exception:
                continue
            now = {(q["colour"], q["cell"]) for q in look}
            both = now & (last or set())            # seen in 2 looks in a row: not a one-look ghost
            last = now
            if both:
                with self._lock:
                    self._table_all = list(look)
                mine = [q for q in look if (q["colour"], q["cell"]) in both and ARM_OF_GRID[q["grid"]] == arm
                        and self._in_only(q) and self._pickable(q)[0]]
                print(f"[SKIP HOME] new brick seen: {', '.join(c + ' ' + k for c, k in sorted(both))} -> "
                      f"{'staying up, straight there' if mine else 'not for the ' + arm + ' arm: Home'}", flush=True)
                return bool(mine)
        print(f"[SKIP HOME] nothing new in {self.EMPTY_WAIT_S:.0f} s: Home", flush=True)
        return False

    def _next_is_same_arm(self, arm: str, p: dict) -> bool:
        """7 Dec, skip_home: asked after the drop. The queue's next brick decides; no queue: any brick of this arm left."""
        with self._lock:
            rest = [q for q in self._table_all if q["grid"] in ARM_OF_GRID and self._in_only(q)
                    and (q["colour"], q["cell"]) != (p["colour"], p["cell"]) and self._pickable(q)[0]]
            for qid in self._queue:
                nxt = next((q for q in rest if (q["colour"], q["cell"]) == (qid.split("_")[0], qid.split("_")[-1])), None)
                if nxt is not None:
                    stay = ARM_OF_GRID[nxt["grid"]] == arm
                    break
            else:
                stay = any(ARM_OF_GRID[q["grid"]] == arm for q in rest)
        print(f"[SKIP HOME] {'the next brick is for the ' + arm + ' arm too: staying up' if stay else 'no next brick for this arm: Home'}",
              flush=True)
        return stay

    # 14 Dec (user: shifted a brick L9 -> L8, the arm went up and looked again, but the dashboard kept L9 and showed
    # L8 too). When a pick ends with "brick moved", the arm is up and this look (his session's look before the retry)
    # sees the table. The map takes the moved brick's new spot from THIS look and drops its old spot at once,
    # instead of waiting for the map's own looks (frozen while an arm is over the grid). Display only. False = before.
    MAP_FOLLOW_MOVED = True

    # 14 Dec pm (user: "when the arm goes up to check and there's nothing there, the dashboard should drop that brick,
    # then show the new position, then the arm picks it"). A pick that ends with "brick moved" = the arm checked and
    # the brick was not there: its map entry goes at once (it was kept because the map is frozen during a pick).
    # The new position comes from the next look (_map_follow_moved). Dashboard map only. False = before.
    MAP_DROP_CHECKED = True

    def _map_drop_checked(self, p: dict) -> None:
        with self._lock:
            olds = [(0.0 if d["piece"].get("cell") == p.get("cell") else math.hypot(
                        d["piece"].get("cx", 1e9) - p.get("cx", 0), d["piece"].get("cy", 1e9) - p.get("cy", 0)), s)
                    for s, d in self._display.items() if d["piece"]["colour"] == p.get("colour") and "_PAD" not in s]
            olds = [o for o in olds if o[0] <= self.SAME_BRICK_PX]
            if not olds:
                return
            gone = min(olds)[1]
            del self._display[gone]
        print(f"[MAP] the arm found nothing at {gone}: off the map (new spot comes from the next look)", flush=True)

    MAP_FOLLOW_SAME_M = 0.08      # 14 Dec: a cell is ~5-6 cm; the hand's spot and the head camera's cell can be 1 apart

    def _map_drop_pick(self, pick: dict, why: str) -> None:
        """14 Dec (user: "once you lift up your hand or it doesn't grip anything, just remove the original position").
        The hand went up empty: every map spot this pick was going for goes now: where it started, where the hand
        followed it, and same-colour bricks the head camera added during this pick. The next look (arm out of the way)
        puts the brick back where it really is."""
        p = pick.get("piece") or {}
        self._map_drop_checked(p)
        with self._lock:
            gone = [s for s in dict.fromkeys([pick.get("map_spot")] + list(pick.get("map_added", [])))
                    if s and s in self._display and self._display[s]["piece"].get("colour") == p.get("colour")]
            for s in gone:
                del self._display[s]
            pick["map_spot"] = None
            pick["map_added"] = []
        if gone:
            print(f"[MAP] {why}: {', '.join(gone)} off the map too (the next look shows where it is)", flush=True)

    def _map_aim_follow(self, xy) -> None:
        """14 Dec (user video 13:48: shifted L1 -> M3 while the left hand was over it; the hand followed and placed it,
        but the map kept L1 (green) next to M3, and M3 stayed ~20 s after the place). Called by the arm's AIM FOLLOW
        with where the hand went: the old spot leaves the map now, the brick shows (green) in the cell the hand is
        over, and that spot goes when the brick is placed. Display only."""
        pick = self._pick
        if pick is None or not self.MAP_DROP_CHECKED:
            return
        p = pick.get("piece") or {}
        cells = duplo_aim.CELL_GRASP_XY                # the picking arm's cells (set for this arm)
        cell = min(cells, key=lambda c: math.hypot(cells[c][0] - xy[0], cells[c][1] - xy[1]))
        self._map_drop_checked(p)
        spot = f"{p.get('colour')}_{cell}"
        with self._lock:
            # 14 Dec run 140624: the head camera had already added it in M1, the hand's spot said M2 -> two yellows.
            # A same-colour brick the head camera added during this pick, within ~1 cell of the hand, IS this brick.
            near = [(math.hypot(cells[d["piece"]["cell"]][0] - xy[0], cells[d["piece"]["cell"]][1] - xy[1]), s)
                    for s, d in self._display.items() if s in pick.get("map_added", [])
                    and d["piece"].get("colour") == p.get("colour") and d["piece"].get("cell") in cells]
            near = [n for n in near if n[0] <= self.MAP_FOLLOW_SAME_M]
            if near:
                spot, cell = min(near)[1], self._display[min(near)[1]]["piece"]["cell"]
            if spot not in self._display:
                new = {k: v for k, v in p.items() if k not in ("cx", "cy")}
                new["cell"] = cell
                new["grid"] = "middle" if cell.startswith("M") else ("left" if cell.startswith("L") else "right")
                self._display[spot] = {"piece": new, "missed": 0, "hist": [(new.get("shape"), new.get("angle_deg"))]}
            pick["map_spot"] = spot
        print(f"[MAP] the hand followed the brick to {cell}: shown there", flush=True)

    def _map_follow_moved(self, table: list[dict]) -> None:
        """Called with self._lock held."""
        m = self._moved_retry or {}
        if m.get("map_done"):
            return
        new = self._find_moved(table)
        if new is None:
            return                                 # 14 Dec pm (user): a shift can be any number of tiles: no limit
        m["map_done"] = True
        new_spot = f"{new['colour']}_{new['cell']}"
        olds = [(math.hypot(d["piece"].get("cx", 1e9) - m.get("cx", 0), d["piece"].get("cy", 1e9) - m.get("cy", 0)), s)
                for s, d in self._display.items() if d["piece"]["colour"] == m.get("colour") and "_PAD" not in s]
        olds = [o for o in olds if o[0] <= self.SAME_BRICK_PX]
        gone = min(olds)[1] if olds else None
        if gone and gone != new_spot:
            del self._display[gone]
        self._display[new_spot] = {"piece": dict(new), "missed": 0, "hist": [(new["shape"], new.get("angle_deg"))]}
        print(f"[MAP] brick moved: {gone or '(not on the map)'} -> {new_spot} (from the look after the arm went up)",
              flush=True)

    def _find_moved(self, table: list[dict]) -> dict | None:
        """The brick that moved mid-pick, in this look: same colour and pickable; same shape first (a small
        piece's shape can flicker), then nearest to where it was before (head-camera pixels)."""
        m = self._moved_retry or {}
        cands = [p for p in table if p["colour"] == m.get("colour") and self._pickable(p)[0]]
        if not cands:
            return None
        def dist(p):
            if None in (m.get("cx"), m.get("cy"), p.get("cx"), p.get("cy")):
                return 0.0
            return math.hypot(p["cx"] - m["cx"], p["cy"] - m["cy"])
        return min(cands, key=lambda p: (p["shape"] != m.get("shape"), dist(p)))

    def _pickable(self, p: dict) -> tuple[bool, str]:
        arm = ARM_OF_GRID[p["grid"]]
        if piece_id(p) in self._skip:
            return False, "moved_3_times_nudge_it_into_its_cell"
        if arm not in self.arms:
            return False, f"{arm}_arm_not_configured"
        if p["cell"] not in self._cell_table(arm):
            return False, f"no_hand_position_for_{p['cell']}_yet"      # e.g. middle strip M1-M3 not taught
        if self.sort_boxes and (arm not in self.sort_arms or f"{arm}_colours" not in dc.MODEL_DROP_BOXES):
            return False, f"no_sorting_model_for_the_{arm}_arm_yet"
        return True, ""

    @staticmethod
    def _cell_table(arm: str) -> dict:
        if arm == "left":
            return dict(duplo_aim.LEFT_PROFILE["cell_grasp_xy"])
        return dict(duplo_aim.RIGHT_PROFILE["cell_grasp_xy"])

    def _cell_xy(self, arm: str, cell: str) -> tuple[float, float]:
        xy = self._cell_table(arm).get(cell)
        return (float(xy[0]), float(xy[1])) if xy else (0.0, 0.0)

    # ---- picking -------------------------------------------------------------------------
    def _ensure_robot(self):
        if self._robot is None:
            if self._robot_cls is None:
                from xr_teleoperate2.robot_control.robot_dual_touch import DualTouchRobot
                self._robot_cls = DualTouchRobot
            print("[DUPLO ROBOT] DualTouchRobot starts and homes BOTH arms", flush=True)
            self._robot = self._robot_cls()
            time.sleep(2.0)
        return self._robot

    @staticmethod
    def _check_both_home(robot, but: str | None = None) -> None:
        """7 Dec: a stopped sort pick leaves its arm where it is; no arm sets off until both are back Home."""
        for a in ("left", "right"):
            if a == but:                          # 7 Dec, skip_home: this arm waits over the container on purpose
                continue
            xyz = [float(v) for v in list(getattr(robot, f"{a}_arm").get_ee_pose_euler()[0])[:3]]
            if sum((v - h) ** 2 for v, h in zip(xyz, HOME_XYZ_M)) ** 0.5 > HOME_NEAR_M:
                print(f"[DUPLO SORT] the {a} arm is not at Home (hand at {[round(v, 3) for v in xyz]}): no pick starts. "
                      f"Take out any brick it holds, then press Home on the dashboard.", flush=True)
                raise ValueError(f"{a}_arm_not_at_home_press_home")

    def _pick_args(self, arm: str, colour: str, finger_check: bool = True):
        server, ckpt = self.arms[arm]
        argv = ["--server", server, "--expected-checkpoint", ckpt, "--target-color", colour,
                "--arm", arm, "--speed", str(self.speed), "--confirm-clear",
                f"--{self.pick_mode}"]
        if not finger_check:
            argv.append("--no-finger-check")
        if self.sort_boxes:
            # the 4 Dec tested standalone command (TRAIN_LEFT3_3DEC.md step 7), finger check left to the dashboard
            argv += ["--colour-sentence", "--model-drop", "--no-code-takeoff", "--max-approach-chunks", "14",
                     "--model-close", "--blend-overlap", "12", "--exec-steps", "25"]
            if arm == "right":
                argv.append("--no-lift-first")        # 7 Dec: as in the right3 robot runs (lift-first can hang over the box)
            if self.rise_after_drop:
                argv.append("--rise-after-drop")
            if self.hold_still:
                argv.append("--hold-still")
        if self.confirm_exit_home:
            argv.append("--confirm-exit-home")
        if self.run_dir:
            d = self.run_dir / f"pick_{self._picks_done + 1:02d}_{arm}_{colour}"
            n = 2
            while d.exists():                     # 30 Nov: a retry gets its own folder (_try2, _try3)
                d = self.run_dir / f"pick_{self._picks_done + 1:02d}_{arm}_{colour}_try{n}"
                n += 1
            argv += ["--log-dir", str(d)]
        return dc.parse_args(argv)

    def _lock_brick(self, p: dict) -> None:
        """7 Dec: this brick is being picked now: #1 on the page until it is placed. The page knows bricks by their
        MAP id; the fresh look may read another shape or the next cell, so find the map entry by place."""
        if not self.queue_lock:
            return
        with self._lock:
            near = [(0.0 if d["piece"]["cell"] == p["cell"] else math.hypot(d["piece"].get("cx", 1e9) - p.get("cx", 0),
                                                                            d["piece"].get("cy", 1e9) - p.get("cy", 0)), spot)
                    for spot, d in self._display.items() if d["piece"]["colour"] == p["colour"] and "_PAD" not in spot]
            near = [n for n in near if n[0] <= self.SAME_BRICK_PX]
            q = self._display[min(near)[1]]["piece"] if near else p
            self._locked = {"id": piece_id(q), "colour": q["colour"], "shape": q["shape"], "cell": q["cell"]}
        print(f"[DUPLO QUEUE] {self._locked['id']} is being picked: stays #1 until it is placed", flush=True)

    def _unlock_brick(self, *, placed: bool = False) -> None:
        with self._lock:
            k, self._locked = self._locked, None
            if k is None or not placed:
                return
            self._queue = [q for q in self._queue if (q.split("_")[0], q.split("_")[-1]) != (k["colour"], k["cell"])]
            self._queue_done.append({"seq": len(self._queue_done) + 1, "id": k["id"]})
        print(f"[DUPLO QUEUE] {k['id']} placed: the queue moves up", flush=True)

    def _start_pick(self, obj: ObjectRecord) -> dict[str, Any]:
        p = self._last_pieces.get(base_id(obj.object_id))
        if p is None:
            # same colour in the same cell, shape read differently this look (25 Nov: a teal 1x2 lying
            # on its side read as 1x2 / 2x2 in turn, and the pick was rejected twice)
            want = base_id(obj.object_id).split("_")
            cells = {want[-1], obj.grid_cell or want[-1]}     # his refresh copies the new brick's cell into his record
            same = [q for q in self._last_pieces.values()
                    if TEACHER_COLOUR.get(q["colour"], q["colour"]) == obj.color and q["cell"] in cells]
            if len(same) == 1:
                p = same[0]
                print(f"[DUPLO] {obj.object_id}: now read as {piece_id(p)} (same colour, same cell)", flush=True)
        self._just_picked = f"{p['colour']}_{p['cell']}" if p is not None else None
        if p is None:
            raise ValueError(f"{obj.object_id} was not in the last look")
        arm = ARM_OF_GRID[p["grid"]]
        colour = "blue" if p["colour"] == "teal" else p["colour"]
        self._lock_brick(p)
        self._moved_retry = None                  # 2 Dec: used for this look only; a new move sets it again
        pick = {"obj": obj.object_id, "arm": arm, "piece": p, "events": {}, "cond": threading.Condition(),
                "rc": None, "error": None}
        if not self.motion:
            pick["rc"] = 0
            for ev in ("approach", "grasped", "lifted"):
                pick["events"][ev] = {"width": 0.030}
            return pick
        prev = self._pick
        if prev is not None and prev.get("thread") is not None and prev["thread"].is_alive():
            print("[DUPLO] waiting for the last pick to finish lifting before the next one", flush=True)
            prev["thread"].join(timeout=PHASE_TIMEOUT_S)
        robot = self._ensure_robot()
        if self._arm_up is not None and self._arm_up != arm:
            print(f"[DUPLO] {self._arm_up} arm is up; both arms go Home before the {arm} arm picks", flush=True)
            robot.go_home()
            time.sleep(4.0)
            self._arm_up = None
        if self._preempt.is_set():
            # 27 Nov (run 130613): the queue changed while the arms went Home for this arm switch; starting
            # this pick anyway made the left arm set off, get switched, and both arms go Home a second time.
            # This pick ends here, unmoved, as "switched": his session picks the new brick next.
            print(f"[DUPLO SWITCH] the queue changed before the {arm} arm set off: not starting {obj.object_id}",
                  flush=True)
            pick["rc"] = dc.PICK_PREEMPTED
            pick["thread"] = None
            return pick
        if self.sort_boxes:
            self._check_both_home(robot, but=self._arm_up)
        from_home = self._arm_up != arm
        force = self._all_blocked and self._is_crowded(p)
        if force:
            print(f"[DUPLO CROWDED] {piece_id(p)}: all bricks block each other, going down anyway", flush=True)
            self._all_blocked = False                 # only this one pick; a place clears the waiting list
        args = self._pick_args(arm, colour, finger_check=not force)
        dc.apply_arm_config(arm)
        dc.MIDLINE_LIMIT[arm] = ORIG_MIDLINE[arm]          # 4 Dec: undo a box mode's wider reach (mode may switch)
        if self.sort_boxes:
            dc.apply_model_drop_box(arm, colours=True)     # the colour demos' box + the left arm's reach to the right box
            # the model was taught from Home; every sort pick ends there, unless skip_home left this arm up
            from_home = not self.skip_home or self._arm_up != arm
            self._up_args = args
        dc.RUN_RESULT.clear()
        target = {"cell": p["cell"], "colour": p["colour"], "shape": p["shape"]}
        tr = self._moved_track
        if tr and (tr["colour"] != p["colour"] or tr["arm"] != arm):
            self._moved_track = tr = None             # another brick now: start counting again
        if tr and tr.get("wrist_xy") is not None:
            target["xy"] = tr["wrist_xy"]

        def hook(event, **info):
            if event == "moved" and self.MAP_DROP_CHECKED:
                # 14 Dec pm (user: "once it doesnt grip anything and it goes up, just drop the orig one"): the
                # arm found nothing -> the old spot leaves the map NOW, not after the Home trip
                self._map_drop_pick(pick, "the hand went up empty")
            if event == "lifted":
                # wrist photo NOW, while the hand is just above the grid (his LIFTING_CHECK may run later)
                info["wrist_sees"] = self._wrist_sees_piece(arm, p["colour"])
            with pick["cond"]:
                pick["events"][event] = info
                pick["cond"].notify_all()
            if event in ("approach", "tick", "pre_close") and self._preempt.is_set():
                return "preempt"
            if event == "pre_close" and not self._hold.is_set():
                # the gate before the close: wait until his session decides (GRASPING goes on,
                # preempt_to_safe_hover switches brick), so a colour change counts even when lined up
                deadline = time.monotonic() + PHASE_TIMEOUT_S
                while pick.get("gate") is None and not self._hold.is_set() and time.monotonic() < deadline:
                    if self._preempt.is_set():
                        return "preempt"
                    if self._paused.is_set():
                        deadline = time.monotonic() + PHASE_TIMEOUT_S
                    time.sleep(0.05)
                if pick.get("gate") == "preempt" or self._preempt.is_set():
                    return "preempt"
            return self._hold.is_set()

        sort, stayed = self.sort_boxes, []
        stay_up: Any = not sort
        if sort and self.skip_home:
            def stay_up():
                # the same gripper rule as run_motion's own stay-up check
                yes = (self._stay_up_after_drop(arm, p) and not self._hold.is_set()
                       and float(getattr(robot, f"{arm}_arm").get_gripper_distance()) >= 0.045)
                if yes:
                    stayed.append(True)
                    self._arm_up = arm            # known before the dashboard hears that the pick ended
                return yes

        def work():
            try:
                pick["rc"] = dc.run_motion(args, args.server.rstrip("/"), self._health[arm], robot=robot,
                                           image_client=self._images(), target=target, hook=hook,
                                           from_home=from_home, stay_up=stay_up, ask_terminal=False)
                if sort and self.skip_home:
                    self._arm_up = arm if stayed else None
                    with pick["cond"]:
                        pick["cond"].notify_all()         # 8 Dec: without it the dashboard noticed up to 1 s later
                    return
                up = not self.sort_boxes and (pick["rc"] in (0, dc.PICK_PREEMPTED, dc.PICK_CROWDED, dc.PICK_EMPTY, dc.PICK_MOVED)
                      and float(getattr(robot, f"{arm}_arm").get_gripper_distance()) >= 0.045)
                self._arm_up = arm if up else None
            except Exception as exc:          # never leave the dashboard waiting on a dead thread
                pick["rc"], pick["error"] = 1, f"{type(exc).__name__}: {exc}"
            with pick["cond"]:
                pick["cond"].notify_all()

        print(f"[DUPLO PICK] {obj.object_id}: {arm} arm, {self.pick_mode}, speed {self.speed}", flush=True)
        pick["thread"] = threading.Thread(target=work, name=f"duplo-pick-{obj.object_id}", daemon=True)
        pick["thread"].start()
        return pick

    def _wait(self, pick: dict, event: str | None) -> bool:
        """Wait for a progress event (or for the pick to end, event=None). False = the pick ended without it."""
        deadline = time.monotonic() + PHASE_TIMEOUT_S
        with pick["cond"]:
            while True:
                if event is not None and event in pick["events"]:
                    return True
                if pick["rc"] is not None:
                    return event is None
                if self._paused.is_set():
                    deadline = time.monotonic() + PHASE_TIMEOUT_S     # a pause can last as long as it likes
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"no '{event or 'finish'}' from the pick within {PHASE_TIMEOUT_S:.0f}s")
                pick["cond"].wait(timeout=min(left, 1.0))

    def _result(self, phase, gen, ok=True, *, width=None, code=None, detail="", **visual) -> PhaseStepResult:
        pose = (0.0,) * 6
        if self._robot is not None and self._pick is not None:
            arm = getattr(self._robot, f"{self._pick['arm']}_arm")
            pos, eul = arm.get_ee_pose_euler()
            pose = tuple(float(v) for v in np.r_[np.asarray(pos).reshape(3), np.asarray(eul).reshape(3)])
            if width is None:
                width = float(arm.get_gripper_distance())
        return PhaseStepResult(ok=ok, phase=phase, task_generation=gen, observation_id=f"duplo_step_{self._obs_seq}",
                               observation_ts_mono=self._clock(), gripper_width_m=float(width if width is not None else 0.072),
                               ee_pose=pose, error_code=code, error_detail=detail, **visual)

    def _log_pick(self, obj: ObjectRecord, pick: dict, *, placed: bool) -> None:
        """One line per pick in <run_dir>/picks.csv: what the head camera thought vs what the wrist
        camera saw at the grip (red plate vs red 2x2: the head camera is ~50/50 on the left grid,
        25 Nov scenes 41-49; the wrist check is close up). His dashboard keeps its own name."""
        p = pick["piece"]
        red = dc.RUN_RESULT.get("red_square") or {}
        grasp = dc.RUN_RESULT.get("vla_grasp") or {}
        wrist_shape = red.get("kind", "")
        if wrist_shape and wrist_shape != p.get("shape"):
            print(f"[DUPLO RED CHECK] {obj.object_id}: head camera said {p.get('shape')}, wrist camera says "
                  f"{wrist_shape}{' (close call)' if red.get('close_call') else ''} -> it was a red {wrist_shape}", flush=True)
        if placed:
            self._drop_from_map(p.get("colour"), p.get("cell"), p.get("cx"), p.get("cy"))
            if pick.get("map_spot"):               # 14 Dec: placed from the spot the arm followed it to
                with self._lock:
                    self._display.pop(pick["map_spot"], None)
        with self._lock:
            self._pick_rows.append({"pick": self._picks_done, "object_id": obj.object_id, "arm": pick["arm"],
                                    "colour": p.get("colour"), "shape": p.get("shape"), "cell": p.get("cell"),
                                    "wrist_shape": wrist_shape, "close_call": bool(red.get("close_call")),
                                    "offset_mm": grasp.get("offset_mm"), "close_by": dc.RUN_RESULT.get("teacher_close_by", ""),
                                    "placed": bool(placed), "note": ""})
        if not self.run_dir:
            return
        import csv as _csv
        path = Path(self.run_dir) / "picks.csv"
        new = not path.exists()
        try:
            Path(self.run_dir).mkdir(parents=True, exist_ok=True)
            with open(path, "a", newline="", encoding="utf-8") as f:
                w = _csv.writer(f)
                if new:
                    w.writerow(["pick", "object_id", "arm", "colour", "cell", "head_shape", "wrist_shape",
                                "wrist_close_call", "grip_mode", "grip_offset_mm", "close_by", "placed"])
                w.writerow([self._picks_done, obj.object_id, pick["arm"], p.get("colour"), p.get("cell"),
                            p.get("shape"), wrist_shape, red.get("close_call", ""), grasp.get("grip_mode", ""),
                            grasp.get("offset_mm", ""), dc.RUN_RESULT.get("teacher_close_by", ""), placed])
        except OSError as exc:
            print(f"[DUPLO] could not write picks.csv: {exc}", flush=True)

    def _crowded_result(self, phase, gen, pick) -> PhaseStepResult:
        """The finger-path check left this brick for later: his session puts it back on the list as if the
        gripper had closed on nothing (his 'recovered empty, retry' path), and it waits until a brick near it
        has been placed, so his selector picks the neighbour first."""
        p = pick.get("piece") or {}
        with self._lock:
            pid = piece_id(p) if p else None
            if pid and (pid in self._queue or pid == self._wanted):
                self._queue = [q for q in self._queue if q != pid]
                self._queue_blocked.add(pid)
                if self._wanted == pid:
                    self._wanted = None
                self._queue_alerts.append({"seq": len(self._queue_alerts) + 1, "id": pid,
                                           "text": f"Neighbour too close: the {p.get('colour')} {p.get('shape')} at "
                                                   f"{p.get('cell')} cannot be picked first (another brick is in the "
                                                   f"fingers' way). Taken off your queue; the robot carries on in its "
                                                   f"own order."})
                print(f"[DUPLO QUEUE] {pid}: neighbour too close, taken off the queue (alert on the page)", flush=True)
            self._crowded.append({"colour": p.get("colour"), "cell": p.get("cell"), "cx": p.get("cx"), "cy": p.get("cy")})
            self._pick_rows.append({"pick": self._picks_done + 1, "object_id": pick.get("obj"), "arm": pick.get("arm"),
                                    "colour": p.get("colour"), "shape": p.get("shape"), "cell": p.get("cell"),
                                    "wrist_shape": "", "close_call": False, "offset_mm": None, "close_by": "",
                                    "placed": False, "note": "not gripped: another brick is in a finger's path. It waits; "
                                            "once a neighbour is placed it is tried again."})
        print(f"[DUPLO CROWDED] {pick.get('obj')}: another brick in a finger's path; it waits until a neighbour is placed",
              flush=True)
        return self._result(phase, gen, ok=False, code="block_slipped_recovered_empty",
                            detail="finger path blocked by a neighbouring brick (not gripped)", width=0.075)

    def _empty_result(self, phase, gen, pick, why: str = "closed on nothing") -> PhaseStepResult:
        """30 Nov: the gripper closed on nothing (the brick moved or was missed). The arm is up and open; his
        session's empty-grasp path (the same as after a finger-check skip) looks again and retries, his 2
        attempts per brick, then it asks the operator."""
        p = pick.get("piece") or {}
        with self._lock:
            self._pick_rows.append({"pick": self._picks_done + 1, "object_id": pick.get("obj"), "arm": pick.get("arm"),
                                    "colour": p.get("colour"), "shape": p.get("shape"), "cell": p.get("cell"),
                                    "wrist_shape": "", "close_by": "", "close_call": False, "offset_mm": None,
                                    "placed": False, "note": self._miss_note(why, p)})
        if why == "brick moved" and p:
            self._moved_retry = {"colour": p.get("colour"), "shape": p.get("shape"),
                                 "cx": p.get("cx"), "cy": p.get("cy")}
            seen = (dc.RUN_RESULT.get("moved") or {}).get("seen_xy")
            tr = self._moved_track
            same = bool(tr) and tr["colour"] == p.get("colour") and tr["arm"] == pick.get("arm")
            n = tr["n"] + 1 if same else 1
            wrist_xy = None
            if same and seen and tr.get("last_seen") and math.hypot(
                    seen[0] - tr["last_seen"][0], seen[1] - tr["last_seen"][1]) <= self.MOVED_SAME_SPOT_M:
                wrist_xy = [(seen[0] + tr["last_seen"][0]) / 2, (seen[1] + tr["last_seen"][1]) / 2]
            self._moved_track = {"colour": p.get("colour"), "arm": pick.get("arm"), "n": n,
                                 "last_seen": seen or (tr or {}).get("last_seen"),
                                 "wrist_xy": wrist_xy or (tr or {}).get("wrist_xy") if same else wrist_xy}
            if wrist_xy is not None:
                print(f"[DUPLO MOVED] {pick.get('obj')}: the wrist saw it at the same spot twice "
                      f"{[round(v, 3) for v in wrist_xy]}: next try goes there, not to the head camera's cell", flush=True)
        if self.MAP_DROP_CHECKED and p:
            self._map_drop_pick(pick, why)          # 14 Dec: also when the gripper closed on nothing
        print(f"[DUPLO EMPTY] {pick.get('obj')}: {why}; looking again (his empty-grasp retry)", flush=True)
        return self._result(phase, gen, ok=False, code="block_slipped_recovered_empty",
                            detail=f"{why} (not gripped)", width=0.075)

    @staticmethod
    def _miss_note(why: str, p: dict) -> str:
        """10 Dec (user: "brick moved: looking again" needs more description). What the arm found, what it did,
        what comes next, from what duplo_client recorded for this pick."""
        cell = p.get("cell") or "its cell"
        moved = dc.RUN_RESULT.get("moved") or {}
        if why == "brick moved" and moved.get("shift_mm") is not None:
            return (f"brick moved: at the hover the wrist camera saw it {moved['shift_mm']:.0f} mm away from {cell}, "
                    f"so the hand did not go down. Arm went up; the head camera looks again and picks it at its new spot.")
        if why == "brick moved" and moved.get("aim_lost"):
            return (f"brick lost while aiming ({moved['aim_lost']}); the gripper is still empty. Arm went up; "
                    f"the head camera looks again and tries again.")
        if why == "brick moved":
            return ("brick not where the head camera saw it; gripper still empty. Arm went up; looking again, "
                    "then it tries again.")
        empty = str(dc.RUN_RESULT.get("empty_grip") or "").replace(": gripper closed on nothing", "")
        return (f"gripper closed on nothing{f' ({empty})' if empty else ''}: the brick slipped or was missed. "
                f"Fingers open, arm up; looking again, then it tries again.")

    def _is_crowded(self, p: dict) -> bool:
        return any(c["colour"] == p["colour"] and (c["cell"] == p["cell"] or math.hypot(
            (c.get("cx") or 1e9) - p["cx"], (c.get("cy") or 1e9) - p["cy"]) <= self.SAME_BRICK_PX) for c in self._crowded)

    def _failed(self, phase, gen, pick) -> PhaseStepResult:
        why = pick.get("error") or dc.RUN_RESULT.get("vla_fallback") or "pick stopped (see the robot terminal)"
        p = pick.get("piece") or {}
        with self._lock:
            self._pick_rows.append({"pick": self._picks_done + 1, "object_id": pick.get("obj"), "arm": pick.get("arm"),
                                    "colour": p.get("colour"), "shape": p.get("shape"), "cell": p.get("cell"),
                                    "wrist_shape": "", "close_call": False, "offset_mm": None, "close_by": "",
                                    "placed": False, "note": str(why)[:120]})
        return self._result(phase, gen, ok=False, code="duplo_pick_stopped", detail=str(why))

    def run_phase_step(self, *, obj: ObjectRecord, phase: ExecutionPhase, task_generation: int,
                       attempt_number: int, now_mono: float) -> PhaseStepResult:
        """One phase of his session (_phase_step), then the queue lock: placed = the queue moves up; stopped = free."""
        res = self._phase_step(obj=obj, phase=phase, task_generation=task_generation,
                               attempt_number=attempt_number, now_mono=now_mono)
        if phase == ExecutionPhase.RELEASING_CHECK:
            self._unlock_brick(placed=bool(res.ok and res.visual_block_in_brown_zone))
        elif not res.ok:
            k = self._locked
            # closed on nothing / brick moved: his session tries it again, so a queued brick keeps its place
            retry = (res.error_code == "block_slipped_recovered_empty" and k is not None
                     and any((q.split("_")[0], q.split("_")[-1]) == (k["colour"], k["cell"]) for q in self._queue))
            if not retry:
                self._unlock_brick()
        return res

    def _phase_step(self, *, obj: ObjectRecord, phase: ExecutionPhase, task_generation: int,
                       attempt_number: int, now_mono: float) -> PhaseStepResult:
        gen = task_generation
        try:
            if phase == ExecutionPhase.APPROACHING_EMPTY:
                self._hold.clear()
                self._pick = self._start_pick(obj)
                if self._wait(self._pick, "approach") or self._pick.get("rc") == dc.PICK_PREEMPTED:
                    return self._result(phase, gen)
                if self._pick.get("rc") == dc.PICK_MOVED:
                    return self._empty_result(phase, gen, self._pick, why="brick moved")
                return self._failed(phase, gen, self._pick)
            pick = self._pick
            if pick is None or pick["obj"] != obj.object_id:
                return self._result(phase, gen, ok=False, code="duplo_no_active_pick", detail=obj.object_id)
            if phase == ExecutionPhase.DESCENDING_CONTACT:
                # our pick is one continuous move: this phase lasts until the gripper is about to close
                # (or the pick ended early, e.g. switched to another brick), so his pre-grasp switch
                # check runs right before the close
                if not self.motion:
                    return self._result(phase, gen)
                if self._wait(pick, "pre_close") or pick.get("rc") == dc.PICK_PREEMPTED:
                    return self._result(phase, gen)
                if pick.get("rc") == dc.PICK_EMPTY:
                    return self._empty_result(phase, gen, pick)
                if pick.get("rc") == dc.PICK_MOVED:
                    return self._empty_result(phase, gen, pick, why="brick moved")
                if pick.get("rc") == dc.PICK_CROWDED:
                    return self._crowded_result(phase, gen, pick)
                return self._failed(phase, gen, pick)
            if phase == ExecutionPhase.GRASPING:
                pick["gate"] = "go"                    # his session went on to GRASPING: close now
                if self._wait(pick, "grasped") or self._dropped_anyway(pick):
                    return self._result(phase, gen)
                if pick.get("rc") == dc.PICK_EMPTY:        # 30 Nov: closed on nothing -> his retry
                    return self._empty_result(phase, gen, pick)
                if pick.get("rc") == dc.PICK_MOVED:        # 2 Dec: code aiming lost the brick, gripper empty
                    return self._empty_result(phase, gen, pick, why="brick moved")
                if pick.get("rc") == dc.PICK_CROWDED:      # the second finger check, at grip height
                    return self._crowded_result(phase, gen, pick)
                return self._failed(phase, gen, pick)
            if phase == ExecutionPhase.LIFTING_CHECK:
                if not self._wait(pick, "lifted"):
                    if self._dropped_anyway(pick):
                        return self._result(phase, gen, width=0.030, visual_block_on_table=False)
                    if pick.get("rc") == dc.PICK_EMPTY:
                        return self._empty_result(phase, gen, pick)
                    if pick.get("rc") == dc.PICK_MOVED:
                        return self._empty_result(phase, gen, pick, why="brick moved")
                    return self._failed(phase, gen, pick)
                width = float(pick["events"]["lifted"].get("width", 0.030))
                sees = pick["events"]["lifted"].get("wrist_sees", True) if self.motion else True
                # 2 Dec: a code-aim grip (fallback) is the grip that really happened, so its mode comes first
                grip_mode = (dc.RUN_RESULT.get("aim_grip_mode")
                             or (dc.RUN_RESULT.get("vla_grasp") or {}).get("grip_mode"))
                # 27 Nov: go by the WRIST's grip mode, not the head camera's shape. A teal 2x4 at 90 deg read as a
                # 2x2 while the arm half hid it; the 53 mm short-end hold then looked "too wide for a 2x2" and his
                # session paused (run 130613). Short ends = a long brick (2x4 / 1x2) between the fingers.
                top = HELD_MAX_SHORT_ENDS_2X4_M if grip_mode == "short_ends" else HELD_MAX_M
                held = HELD_MIN_M <= width <= top and sees is True
                print(f"[DUPLO LIFT CHECK] width {width:.3f} m, wrist sees the piece: {sees}", flush=True)
                # his evaluate_grasp_evidence expects a cube-size width (18-45 mm); a held DUPLO piece
                # is reported inside that range only when OUR two checks (width + wrist) both say held
                rep_w = min(max(width, 0.019), HELD_MAX_M) if held else width
                return self._result(phase, gen, width=rep_w, visual_block_on_table=(None if sees is None else not held))
            if phase == ExecutionPhase.TRANSPORTING:
                return self._result(phase, gen)        # our pick carries on by itself; PLACING waits for the end
            if phase == ExecutionPhase.PLACING:
                if not self._wait(pick, None) or pick["rc"] != 0:
                    return self._failed(phase, gen, pick)
                return self._result(phase, gen)
            if phase == ExecutionPhase.RELEASING_CHECK:
                self._picks_done += 1
                self._moved_track = None              # 2 Dec: a brick got placed, the "moved" count starts again
                if not self.motion:
                    with self._lock:
                        self._placed.add(base_id(obj.object_id))
                    self._log_pick(obj, pick, placed=True)
                    if self.sort_boxes:
                        with self._lock:
                            self._pick_rows[-1]["sorted"] = True     # mock: drawn in its box too
                            self._boxes.append({"colour": pick["piece"]["colour"], "shape": pick["piece"].get("shape")})
                    return self._result(phase, gen, width=0.075, visual_block_in_brown_zone=True,
                                        visual_block_at_gripper=False)
                # The pick ended at Home with the gripper open (his check also needs width >= 55 mm).
                # A wrist photo at Home sees the table, not the fingers, so "still at the gripper" is
                # judged from the head camera: on the pad = not in the hand.
                p = pick["piece"]
                if self.sort_boxes:
                    return self._sorted_check(phase, gen, obj, pick)
                on_pad = [q for q in self._head_pieces() if q["grid"] == "pad" and q["colour"] == p["colour"]]
                wrist_below = None
                if not on_pad and self._arm_up == pick["arm"]:
                    # the arm stays up over the pad and may hide it from the head camera: the wrist
                    # camera looks straight down at the pad from there
                    duplo_aim.set_arm(pick["arm"])
                    ic = self._images()
                    getter = ic.get_left_wrist_frame if pick["arm"] == "left" else ic.get_right_wrist_frame
                    try:
                        wrist_below = duplo_aim.detect_piece(
                            dc.wait_frame(getter), "blue" if p["colour"] == "teal" else p["colour"]) is not None
                    except RuntimeError:
                        wrist_below = None
                seen = bool(on_pad) or bool(wrist_below)
                extra = "" if wrist_below is None else f", wrist sees it below: {wrist_below}"
                if not seen:
                    # 27 Nov: a teal 2x2 on the cork was seen by neither camera (the arm parks over the pad, teal on
                    # cork is faint), so a good place paused the batch. Third evidence: the gripper is open and the
                    # brick is gone from where it was picked, so it left the hand.
                    try:
                        width = float(getattr(self._robot, f"{pick['arm']}_arm").get_gripper_distance())
                    except Exception:
                        width = 0.0
                    still_there = [q for q in self._head_pieces() if q["grid"] in ARM_OF_GRID and q["colour"] == p["colour"]
                                   and math.hypot(q["cx"] - p.get("cx", 1e9), q["cy"] - p.get("cy", 1e9)) <= self.SAME_BRICK_PX]
                    if width >= OPEN_MIN_M and not still_there:
                        seen = True
                        extra += f"; gripper open ({1000 * width:.0f} mm) and gone from {p.get('cell')}: counted as placed"
                print(f"[DUPLO RELEASE CHECK] {p['colour']} on the pad: head {len(on_pad)}{extra}", flush=True)
                self._log_pick(obj, pick, placed=seen)
                if seen and self._crowded:
                    print("[DUPLO CROWDED] a brick was placed: the waiting bricks may be tried again", flush=True)
                    self._crowded = []
                    self._queue_blocked = set()       # 2 Dec: may be queued again
                return self._result(phase, gen, visual_block_in_brown_zone=seen,
                                    visual_block_at_gripper=not seen)
            return self._result(phase, gen)
        except TimeoutError as exc:
            return self._result(phase, gen, ok=False, code="inference_timeout", detail=str(exc))
        except ValueError as exc:
            return self._result(phase, gen, ok=False, code="guard_rejected", detail=str(exc))

    def _dropped_anyway(self, pick) -> bool:
        """8 Dec, container mode: the pick ran to its end and let go over the container, but a progress message was missed.
        Carry on: _sorted_check still looks whether the brick is gone from its cell."""
        yes = bool(self.sort_boxes and self.motion and pick.get("rc") == 0 and dc.RUN_RESULT.get("drop_done")
                   and dc.opens_over_container(dc.RUN_RESULT.get("model_drop_xyz") or (0.0, 0.0, 0.0)))
        if yes:
            print("[DUPLO] the pick finished over the container without a 'lifted' message: checking the table", flush=True)
        return yes

    def _sorted_check(self, phase, gen, obj, pick) -> PhaseStepResult:
        """4 Dec, sorting: the brick went into a box, where the head camera cannot see it. Placed = the gripper is
        open and the brick is gone from the cell it was picked in (the cork pad's third evidence, here the only one)."""
        p = pick["piece"]
        try:
            width = float(getattr(self._robot, f"{pick['arm']}_arm").get_gripper_distance())
        except Exception:
            width = 0.0
        still_there = [q for q in self._head_pieces() if q["grid"] in ARM_OF_GRID and q["colour"] == p["colour"]
                       and math.hypot(q["cx"] - p.get("cx", 1e9), q["cy"] - p.get("cy", 1e9)) <= self.SAME_BRICK_PX]
        seen = width >= OPEN_MIN_M and not still_there
        drop = dc.RUN_RESULT.get("model_drop_xyz")
        print(f"[DUPLO SORT CHECK] {p['colour']} {p.get('cell')}: gripper {1000 * width:.0f} mm, still in its cell: "
              f"{bool(still_there)}, model let go at {drop} -> {'in a box' if seen else 'NOT placed'}", flush=True)
        self._log_pick(obj, pick, placed=seen)
        with self._lock:
            if self._pick_rows:
                self._pick_rows[-1]["sorted"] = True      # the page draws it in its colour's box
                if not seen:                              # 10 Dec: say why it was not counted
                    self._pick_rows[-1]["note"] = (
                        f"not counted as placed: a {p['colour']} brick is still seen in {p.get('cell')} (the same one, "
                        f"or another of that colour put there). Paused for you: check the container and the table."
                        if still_there else
                        f"not counted as placed: the gripper is only {1000 * width:.0f} mm open (it may still hold the "
                        f"brick). Paused for you: check the hand and the container.")
            if seen:
                self._boxes.append({"colour": p["colour"], "shape": p.get("shape")})
        if seen and self._crowded:
            print("[DUPLO CROWDED] a brick was sorted: the waiting bricks may be tried again", flush=True)
            self._crowded = []
            self._queue_blocked = set()
        return self._result(phase, gen, visual_block_in_brown_zone=seen, visual_block_at_gripper=not seen)

    def run_empty_grasp_recovery(self, *, obj: ObjectRecord, task_generation: int, now_mono: float) -> PhaseStepResult:
        # our pick already opens and lifts after an empty squeeze; the pick ends there
        if self._pick is not None:
            self._wait(self._pick, None)
        return self._result(ExecutionPhase.RECOVERING, task_generation, width=0.075)

    def _pause_wait(self) -> None:
        """Called by our pick before every arm move: while paused, the move is kept back (the arm holds)."""
        if not self._paused.is_set():
            return
        print("[DUPLO PAUSE] paused: the arm holds here (gripper unchanged) until Resume", flush=True)
        while self._paused.is_set() and not self._hold.is_set():
            time.sleep(0.05)
        print("[DUPLO PAUSE] " + ("stopping (cancel / close)" if self._hold.is_set() else "resumed: next move"), flush=True)

    def request_phase_hold(self, *, current_phase: ExecutionPhase, reason: str) -> bool:
        """Pause: our pick holds before its next move and goes on after Resume. Anything else (cancel, close,
        an error): the pick stops at its next safe point BEFORE the grip; a held piece is always finished."""
        if reason == "operator_pause":
            self._paused.set()
            print(f"[DUPLO PAUSE] pause during {current_phase.value}: the arm holds before its next move", flush=True)
            return True
        self._paused.clear()
        self._hold.set()
        self._unlock_brick()
        print(f"[DUPLO HOLD] {reason} during {current_phase.value}: stops before the next grip", flush=True)
        return True

    def cancel_future_queue(self, *, generation: int, reason: str) -> int:
        if reason == "resume_revalidate":        # his Resume (after its fresh look): the paused pick goes on
            self._paused.clear()
        return 0

    def begin_new_batch(self, *, allow_slot_recycling: bool = False) -> None:
        with self._lock:
            self._clear_mode = bool(allow_slot_recycling)   # his clear-table mode re-matches bricks by colour
            self._paused.clear()
            self._locked = None
            self._crowded = []
            # mock: the fake camera shows one photo forever, so "picked" pieces stay hidden for the whole
            # session (clearing them made a second batch see the first batch's pieces again)
            if self.motion:
                self._placed.clear()
            self._pick_rows = []

    def return_home_on_completion(self) -> tuple[bool, str | None, str | None]:
        """His session calls this when the batch ends cleanly: the arm that stayed up goes Home."""
        if self._robot is None or self._arm_up is None:
            return True, None, None
        print("[DUPLO] batch done: both arms go Home", flush=True)
        self._robot.go_home()
        time.sleep(4.0)
        self._arm_up = None
        return True, None, None

    # ---- our page's queue: pick THIS brick, not just this colour ---------------------------------
    def set_wanted(self, wanted: str | None, queue: list[str] | None = None, only: Any = "keep",
                   clear: bool | None = None) -> dict[str, Any]:
        """The brick at the front of our queue. His session picks by colour; from the next look this
        bridge offers this brick as 'the red one', so his normal next-colour command picks exactly it.
        Clear-the-table mode only (a typed colour order keeps its bound bricks). None = grid order."""
        with self._lock:
            if clear is not None:                  # sent before Start: his first look comes before begin_new_batch
                self._clear_mode = bool(clear)
            if only != "keep":                     # the page sends it before every Start; None = no limit
                self._only = [dict(next((d["piece"] for d in self._display.values() if piece_id(d["piece"]) == i),
                                        {"colour": i.split("_")[0], "cell": i.split("_")[-1]})) for i in only] if only else None
            self._queue = [q for q in (queue if queue is not None else ([wanted] if wanted else []))
                           if q and q not in self._queue_blocked]
            table = [p for p in self._table_all if p["grid"] in ARM_OF_GRID]
            w = self._resolve_wanted(table)
            self._wanted = piece_id(w) if w else None
        print(f"[DUPLO QUEUE] queue: {', '.join(self._queue) or 'empty (grid order)'}; next: {self._wanted or '-'}", flush=True)
        return {"wanted": self._wanted, "queue": list(self._queue), "clear_mode": self._clear_mode}

    # ---- his pre-grasp preemption (live_robot_runner has the same three) -------------------------
    def request_pregrasp_preempt(self) -> None:
        """His session: a new 'next colour' arrived before the grip. Our pick stops at its next gate."""
        self._preempt.set()
        print("[DUPLO SWITCH] new next colour before the grip: this pick stops before closing", flush=True)

    def clear_pregrasp_preempt(self) -> None:
        self._preempt.clear()

    def preempt_to_safe_hover(self) -> tuple[bool, str | None, str | None]:
        """His session switches target: our pick lifts the open gripper straight up and ends."""
        pick = self._pick
        self._unlock_brick()                      # a colour button switched the brick on purpose
        self._preempt.set()
        if pick is None or pick.get("rc") is not None and pick.get("rc") != dc.PICK_PREEMPTED and self.motion:
            self._preempt.clear()
            return True, None, None
        if not self.motion:
            self._preempt.clear()
            return True, None, None
        pick["gate"] = "preempt"
        if not self._wait(pick, None):
            pass
        self._preempt.clear()
        if pick.get("rc") == dc.PICK_PREEMPTED:
            print("[DUPLO SWITCH] arm is up with an empty gripper: picking the new brick", flush=True)
            return True, None, None
        return False, "preempt_retract_failed", pick.get("error") or "the pick did not stop cleanly"

    def manual_return_home(self) -> tuple[bool, str | None, str | None]:
        if self._robot is None:
            return True, None, "No hardware attached."
        if self._pick is not None and self._pick.get("rc") is None:
            return False, "pick_in_progress", "wait for the pick to finish"
        self._robot.go_home()
        time.sleep(4.0)
        self._arm_up = None
        return True, None, None

    # ---- 7 Dec: cork pad <-> container, between batches ------------------------------------------
    SWITCH_LOOKS = 5             # pictures per check (one bad one does not count)
    SWITCH_WAIT_S = 600.0        # how long the page waits for a person to move the container

    def _say(self, stage: str, title: str, text: str = "") -> None:
        if (stage, text) != (self._switch["stage"], self._switch["text"]):
            print(f"[DUPLO MODE] {title} {text}", flush=True)
        self._switch = {**self._switch, "stage": stage, "title": title, "text": text}

    def _look_at_container(self) -> list:
        """A few head pictures -> the container's outline in each (None = not seen)."""
        outlines = []
        for _ in range(self.SWITCH_LOOKS):
            frame = dc.wait_frame(self._images().get_head_frame)
            if isinstance(frame, (bytes, bytearray, memoryview)):
                import cv2
                frame = cv2.imdecode(np.frombuffer(bytes(frame), dtype=np.uint8), cv2.IMREAD_COLOR)
            outlines.append(duplo_container.outline(frame))
            time.sleep(0.12)
        return outlines

    def _table_ready(self, to: str) -> tuple[bool, dict]:
        outlines = self._look_at_container()
        if to == "container":
            look = duplo_container.judge(outlines)
            return look["state"] == "in_place", look
        if duplo_container.in_work_area(outlines):
            return False, {"state": "container_in_the_way", "text": "The container is still on the mark."}
        return True, {"state": "in_place", "text": "Done!"}          # 7 Dec (user): only the container has to be gone

    def _shift_container(self, look: dict) -> bool:
        """The arms put the container back on its mark. NOT BUILT yet (to be taught / trained): False = ask a person.
        Mock (no arm motion): only plays the screen, so the page can be tried."""
        if self.motion:
            return False
        self._say("shifting", "Shifting in progress...", "Mock: " + look["text"] + " No arm moves.")
        self._switch_cancel.wait(5.0)
        return not self._switch_cancel.is_set()

    def switch_mode(self, to: str) -> None:
        """Runs in its own thread (the panel starts it and keeps batches from starting meanwhile). The old mode stays
        on until the new one's models answer AND the camera sees the table ready; any problem = nothing changed."""
        name = {"container": "container", "pad": "cork pad"}[to]
        new = self._mode_setup[to]
        try:
            self._say("switching", "Switching in progress...", "Checking the arms")
            if self._robot is not None:
                self._check_both_home(self._robot)
            health = {}
            if self.motion:
                for arm, (server, ckpt) in new["arms"].items():
                    self._say("switching", "Switching in progress...", f"Checking the {arm} arm's {name} model")
                    try:
                        health[arm] = self._health_fn(server, ckpt)
                    except Exception as exc:
                        raise RuntimeError(f"The {arm} arm's {name} model does not answer at {server} "
                                           f"({type(exc).__name__}). On the VM: bash ~/start_models.sh all") from exc
            self._say("switching", "Switching in progress...", f"Looking for the {name}")
            ready, look = self._table_ready(to)
            title = look["text"]
            if not ready:
                if to == "container" and look["state"] == "off" and self._shift_container(look):
                    ready, title = True, "Done!"
                deadline = time.monotonic() + self.SWITCH_WAIT_S
                while not ready and not self._switch_cancel.is_set() and time.monotonic() < deadline:
                    todo = ("Put it on the black outline; I'm watching." if to == "container"
                            else "Take the container away; I'm watching.")
                    self._say("person", "Needs your hands", f"{look['text']} {todo}")
                    self._switch_cancel.wait(0.4)
                    ready, look = self._table_ready(to)
                    title = "Done!"
                if not ready:
                    raise RuntimeError("Switch cancelled." if self._switch_cancel.is_set() else "Nobody moved it in time.")
            if self._switch_cancel.is_set():               # also when Cancel was pressed during the checks
                raise RuntimeError("Switch cancelled.")
            with self._lock:
                self.arms, self.speed, self.sort_boxes = new["arms"], new["speed"], new["sort"]
                self._health = health
                dc.MIDLINE_LIMIT.update(ORIG_MIDLINE)          # container mode widened both arms' reach
                self._wanted, self._queue, self._queue_blocked, self._locked, self._only = None, [], set(), None, None
                self._crowded, self._skip, self._all_blocked = [], set(), False
                self._moved_retry = self._moved_track = None
                self._pick_rows, self._placed, self._boxes = [], set(), []
                self._prev_ids, self._just_picked, self._display = set(), None, {}
            self._say("done", title, f"{name.capitalize()} mode is on.")
        except Exception as exc:
            why = str(exc)
            if why.endswith("_arm_not_at_home_press_home"):
                why = f"The {why.split('_')[0]} arm is not at Home. Press Home, then switch again."
            stage = "cancelled" if self._switch_cancel.is_set() else "failed"
            self._say(stage, "Not switched", why)

    def shutdown(self) -> None:
        self._switch_cancel.set()
        self._map_stop.set()
        self._hold.set()
        if self._pick is not None and self._pick.get("thread") is not None:
            self._pick["thread"].join(timeout=PHASE_TIMEOUT_S)
        if self._robot is not None:
            dc.safe_finish(self._robot, finished_ok=True, confirm_exit_home=self.confirm_exit_home)
        if self._image_client is not None and hasattr(self._image_client, "close"):
            self._image_client.close()
