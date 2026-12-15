#!/usr/bin/env python3
"""Start the TEACHER's dashboard (v070_demo SessionService + DemoPanelServer, unchanged) with OUR
DuploBridge (duplo_bridge.py): our recognition + our DUPLO pick on the right and left arm.

Run on the robot from ~/smolvla (our files in src/, his v070_demo package in src/ too):

  mock (recognition live, NO arm motion):
    python3 -B src/duplo_panel.py --mode mock --port 8096

  live, right arm only:
    python3 -B src/duplo_panel.py --mode live --port 8096 \
        --right-server http://<VM_IP>:8011 --right-checkpoint "$SMOLVLA_CHECKPOINT" \
        --confirm-startup-home --confirm-exit-home

  live, both arms: add --left-server http://<VM_IP>:8012 --left-checkpoint "$LEFT_CKPT"

Then on the laptop: ssh -N -L 8096:127.0.0.1:8096 lumos@<robot>, browser http://127.0.0.1:8096.
In the page choose "Clear the table (Loop Until Empty)", or type colours in order (red, yellow, blue).
Teal pieces are "blue" in his page. Ctrl+C here stops; the arm finishes its piece first.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import threading
import time
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from v070_demo.contracts import SafetyBudgets          # noqa: E402  (teacher's code, unchanged)
from v070_demo.event_logger import DemoRunLogger       # noqa: E402
from v070_demo.session_service import SessionService   # noqa: E402
from v070_demo.web_panel import create_panel_handler   # noqa: E402

from duplo_bridge import DuploBridge                   # noqa: E402  (ours)

PAGE = SRC / "duplo_dashboard.html"     # our page; his page stays at /classic
BOXES_PAGE = SRC / "duplo_boxes.html"   # 4 Dec: the boxes site (--sort); 7 Dec: also the one-dashboard page (both modes)


def start_switch(service, bridge, body: dict) -> str | None:
    """7 Dec: cork pad <-> container. Returns why not, or None when the switch has started (its progress is in
    /api/duplo/table "switch"). Only between batches, only for the browser in control. While it runs, his own
    "returning home" flag is up, so his session refuses Start and Home: no arm command can overlap a switch."""
    if bridge._mode_setup is None:
        return "this dashboard was started for one mode only (start it with: start_duplo.sh all)"
    with service._lock:
        if service._owner_client_id is not None:
            epoch = body.get("lease_epoch")
            why = service._validate_owner_access(str(body.get("client_id") or ""), epoch)
            if why:
                return "press Claim control first"
        if body.get("cancel"):
            bridge._switch_cancel.set()
            return None
        to = body.get("to")
        if to not in bridge._mode_setup:
            return f"unknown mode {to!r}"
        if bridge._mode_setup[to]["sort"] == bridge.sort_boxes:
            return "that mode is already on"
        if service.session_state.value not in ("PREPARING", "READY"):
            return f"the session is {service.session_state.value.lower()}: finish or cancel the batch first"
        if (service._batch_starting or service._returning_home or bridge._pick_running()
                or (service._worker is not None and service._worker.is_alive())):
            return "the robot is still busy: wait until it is back at Home"
        service._returning_home = True
        bridge._switch_cancel.clear()
        bridge._switch = {"seq": bridge._switch["seq"] + 1, "stage": "switching", "to": to,
                          "title": "Switching in progress...", "text": ""}

    def work():
        try:
            bridge.switch_mode(to)
        finally:
            with service._lock:
                service._returning_home = False

    threading.Thread(target=work, name="duplo-switch", daemon=True).start()
    return None


class DuploPanelServer:
    """His web server (create_panel_handler: /api/session/*, /api/heartbeat, /api/command, /api/snapshot,
    /api/frame/*, /api/scenes, all unchanged) with three additions, his files untouched:
      /                      our page (duplo_dashboard.html, read on every load so edits show at once)
      /classic               his own page, as before
      /api/duplo/table       every recognised piece + finished picks (DuploBridge.table_state)
      /api/frame/cam_left_wrist   the left wrist camera (his page only knows the right one)
      POST /api/duplo/mode   7 Dec: {"to": "container" | "pad"} or {"cancel": true}: switch between batches
      POST /api/duplo/boxes_emptied   7 Dec: the page's count of bricks in the container starts at 0 again
      POST /api/duplo/want   the brick at the front of our queue (picked as 'the one' of its colour)"""

    def __init__(self, service, bridge, *, host: str = "127.0.0.1", port: int = 8096, page: Path = PAGE):
        from v070_demo import web_panel as wp
        base = create_panel_handler(service)

        class Handler(base):
            def do_GET(self) -> None:
                path = urlparse(self.path).path
                if path in ("/", "/index.html"):
                    try:
                        html = Path(page).read_text(encoding="utf-8")
                    except OSError as exc:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"page not found: {exc}"})
                        return
                    self._send_html(html.replace("<head>", "<head><script>window.DUPLO_LIVE = true;</script>", 1))
                    return
                if path == "/classic":
                    self._send_html(wp.PANEL_HTML)
                    return
                if path == "/api/duplo/table":
                    self._send_json(HTTPStatus.OK, bridge.table_state())
                    return
                if path == "/api/frame/cam_left_wrist":
                    jpeg = bridge.latest_jpeg("cam_left_wrist")
                    if not jpeg:
                        self.send_response(HTTPStatus.NO_CONTENT)
                        self.end_headers()
                        return
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(jpeg)))
                    self.end_headers()
                    self.wfile.write(jpeg)
                    return
                super().do_GET()

            def do_POST(self) -> None:
                if urlparse(self.path).path == "/api/duplo/mode":
                    try:
                        body = self._read_json_body()
                    except Exception as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                        return
                    err = start_switch(service, bridge, body)
                    self._send_json(HTTPStatus.CONFLICT if err else HTTPStatus.OK,
                                    {"error": err} if err else {"switch": dict(bridge._switch)})
                    return
                if urlparse(self.path).path == "/api/duplo/boxes_emptied":      # only the page's counter
                    bridge._boxes = []
                    self._send_json(HTTPStatus.OK, {"boxes": []})
                    return
                if urlparse(self.path).path == "/api/duplo/want":
                    try:
                        body = self._read_json_body()
                    except Exception as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                        return
                    self._send_json(HTTPStatus.OK, bridge.set_wanted(body.get("piece_id") or None, body.get("queue"),
                                                                         **({"only": body["only"]} if "only" in body else {}),
                                                                         clear=body.get("clear")))
                    return
                super().do_POST()

        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("the panel only listens on this computer (use the ssh tunnel)")
        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.host, self.port = self.httpd.server_address[:2]
        self._thread = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("mock", "live"), default="mock",
                    help="mock = our recognition live, no arm motion; live = real picks")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8096)
    ap.add_argument("--img-host", default="127.0.0.1")
    ap.add_argument("--right-server", default=None)
    ap.add_argument("--right-checkpoint", default=None)
    ap.add_argument("--left-server", default=None)
    ap.add_argument("--left-checkpoint", default=None)
    ap.add_argument("--pick-mode", choices=("vla-led", "aim"), default="vla-led",
                    help="vla-led = model leads, code corrects (default); aim = code does the pick (backup)")
    ap.add_argument("--speed", type=float, default=0.25)
    ap.add_argument("--confirm-startup-home", action="store_true",
                    help="live: both arm workspaces are clear (the robot homes BOTH arms at the first pick)")
    ap.add_argument("--confirm-exit-home", action="store_true",
                    help="live: go Home by itself after each clean pick (teacher's exit-Home rule)")
    ap.add_argument("--batch-deadline-s", type=float, default=1800.0,
                    help="whole-batch time budget (his default 180 s is too short for slow DUPLO picks)")
    ap.add_argument("--max-observation-age-ms", type=float, default=None,
                    help="how old a look may be when a piece is chosen; default = his contracts.py value "
                         "(800 ms in the repo, 6000 on the robot after Victor's cloud fix)")
    ap.add_argument("--lease-ttl-s", type=float, default=60.0,
                    help="pause the robot when the browser page has sent no heartbeat for this long; his "
                         "default 3 s, then our 10 s, paused runs: the Home move between arms took longer (26 Nov)")
    ap.add_argument("--no-moved-first", dest="moved_first", action="store_false",
                    help="after a brick moved mid-pick, his roomiest-first choice as before 2 Dec; default: that "
                         "brick is tried again first at its new spot")
    ap.add_argument("--max-attempts", type=int, default=2,
                    help="2 Dec: tries per brick before the dashboard gives up on it (a shifted / missed / blocked "
                         "brick is looked at again and retried). His contracts.py: 2, and his validate() allows "
                         "only 1-2 (Phase 1); set here after his check. 1-10; default 2 = his value")
    ap.add_argument("--sort", action="store_true",
                    help="4 Dec: SORT into the 3 boxes (red left, yellow middle, teal right) instead of the cork pad: "
                         "each pick is the tested combined command (colour sentence, model closes, carries and drops, "
                         "lift-first). Needs a colour model on that arm (left: left3_45k); the other arm's bricks show "
                         "as not pickable. Off = the cork-pad dashboard as before")
    ap.add_argument("--sort-arms", choices=("left", "both"), default="left",
                    help="7 Dec: with --sort: left = only the left arm sorts, as before; both = the right arm too "
                         "(right3_45k), one arm at a time, both at Home before every pick")
    for arm in ("right", "left"):
        ap.add_argument(f"--box-{arm}-server", default=None,
                        help=f"7 Dec: ONE dashboard with a Cork pad | Container button: the {arm} arm's container model "
                             f"next to its cork-pad one. Starts in cork-pad mode. Not with --sort")
        ap.add_argument(f"--box-{arm}-checkpoint", default=None)
    ap.add_argument("--box-speed", type=float, default=0.3, help="arm speed in container mode (cork pad: --speed)")
    ap.add_argument("--rise-after-drop", action="store_true",
                    help="7 Dec, container mode: once the gripper is open over the box the code lifts the hand straight up, "
                         "instead of waiting for the model to leave. Off = as before")
    ap.add_argument("--skip-home", action="store_true",
                    help="7 Dec, container mode: next brick for the same arm -> straight to it, no Home in between (like the "
                         "cork pad). Off = Home after every brick, as before")
    ap.add_argument("--hold-still", action="store_true",
                    help="8 Dec, container mode: the hand stays on the centred spot until the fingers are shut. Off = as before")
    ap.add_argument("--switch", action="store_true", help="mock only: show the Cork pad | Container button")
    ap.add_argument("--run-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    if not 1 <= args.max_attempts <= 10:
        ap.error("--max-attempts must be 1..10")
    arms = {}
    for arm in ("right", "left"):
        server, ckpt = getattr(args, f"{arm}_server"), getattr(args, f"{arm}_checkpoint")
        if bool(server) != bool(ckpt):
            ap.error(f"--{arm}-server and --{arm}-checkpoint go together")
        if server:
            arms[arm] = (server, ckpt)
    if args.sort and args.pick_mode != "vla-led":
        ap.error("--sort goes with --pick-mode vla-led (the model carries and drops)")
    if args.mode == "live" and not arms:
        ap.error("live mode needs at least --right-server/--right-checkpoint")
    if args.mode == "mock" and not arms:
        arms = {"right": ("mock", "mock"), "left": ("mock", "mock")}     # mock: every grid pickable
    args.box_arms = {}
    for arm in ("right", "left"):
        server, ckpt = getattr(args, f"box_{arm}_server"), getattr(args, f"box_{arm}_checkpoint")
        if bool(server) != bool(ckpt):
            ap.error(f"--box-{arm}-server and --box-{arm}-checkpoint go together")
        if server:
            args.box_arms[arm] = (server, ckpt)
    if args.switch:
        if args.mode != "mock":
            ap.error("--switch is for mock; live needs --box-right-server / --box-left-server and their checkpoints")
        args.box_arms = {"right": ("mock", "mock"), "left": ("mock", "mock")}
    if args.box_arms and (args.sort or args.pick_mode != "vla-led"):
        ap.error("--box-... (one dashboard) does not go with --sort or --pick-mode aim")
    args.arms = arms
    return args


def main(argv=None, *, image_client_cls=None, robot_cls=None, health_fn=None):
    args = parse_args(argv)
    run_dir = args.run_dir or Path("logs") / f"duplo_panel_{time.strftime('%H%M%S')}"
    bridge = DuploBridge(motion=(args.mode == "live"), arms=args.arms, pick_mode=args.pick_mode,
                         speed=args.speed, img_host=args.img_host, run_dir=run_dir,
                         confirm_startup_home=args.confirm_startup_home, confirm_exit_home=args.confirm_exit_home,
                         moved_first=args.moved_first, sort_boxes=args.sort, sort_arms=("left", "right") if args.sort_arms == "both" else ("left",),
                         box_arms=args.box_arms or None, box_speed=args.box_speed,
                         rise_after_drop=args.rise_after_drop, skip_home=args.skip_home,
                         hold_still=args.hold_still,
                         image_client_cls=image_client_cls, robot_cls=robot_cls, health_fn=health_fn)
    bridge.admit()
    extra = {} if args.max_observation_age_ms is None else {"max_observation_age_ms": float(args.max_observation_age_ms)}
    budgets = SafetyBudgets(batch_deadline_s=float(args.batch_deadline_s), lease_ttl_s=float(args.lease_ttl_s), **extra)
    budgets.validate()
    service = SessionService(bridge=bridge, budgets=budgets, logger=DemoRunLogger(run_dir))
    if args.max_attempts != budgets.max_attempts_per_object:
        # his SafetyBudgets is frozen and his validate() (also run inside SessionService) caps it at 2: after his
        # checks, the session gets a copy with only this one value changed; every other budget stays as he checked
        service.budgets = dataclasses.replace(budgets, max_attempts_per_object=int(args.max_attempts))
        print(f"[PANEL] tries per brick: {service.budgets.max_attempts_per_object} (his default 2)", flush=True)
    server = DuploPanelServer(service, bridge, host=args.host, port=args.port, page=BOXES_PAGE if args.sort or args.box_arms else PAGE)
    server.start()
    print(f"[DUPLO PANEL] {args.mode}: http://{server.host}:{server.port}  arms={sorted(args.arms)} "
          f"pick={args.pick_mode}{' SORT into boxes' if args.sort else ''}{' + container button' if args.box_arms else ''} speed={args.speed} lease={args.lease_ttl_s:.0f}s logs={run_dir}", flush=True)
    try:
        while not service.wait_closed(timeout=0.35):
            pass
        time.sleep(0.10)
    except KeyboardInterrupt:
        print("\n[DUPLO PANEL] Ctrl+C: finishing the current piece, then stopping", flush=True)
    finally:
        server.stop()
        bridge.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
