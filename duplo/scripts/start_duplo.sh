#!/usr/bin/env bash
# start_duplo.sh  (run on the ROBOT; copied to ~/smolvla/src by duplo.ps1 on the laptop)
#   bash ~/smolvla/src/start_duplo.sh mock     dashboard, no arm motion
#   bash ~/smolvla/src/start_duplo.sh right    right arm only
#   bash ~/smolvla/src/start_duplo.sh left     left arm only
#   bash ~/smolvla/src/start_duplo.sh both     both arms
#   bash ~/smolvla/src/start_duplo.sh sort     4 Dec: the BOXES site, sort into the 3 boxes, left arm (left3_45k on the VM's 8012)
#   bash ~/smolvla/src/start_duplo.sh sortboth 7 Dec: the BOXES site with BOTH arms, one at a time (right3_45k on 8011, left3_45k on 8012)
#   bash ~/smolvla/src/start_duplo.sh all      7 Dec: ONE dashboard, both arms, with a Cork pad | Container button (VM: start_models.sh all)
# 1. checks nothing else holds the arms (asks before stopping an old panel)  2. starts the cameras
# if they are not running  3. checks the VM models answer  4. starts the dashboard on port 8096
# (log ~/run_panel.log). Ctrl+C stops it: the arm finishes its brick, then both arms go Home.
set -u
MODE="${1:-}"
case "$MODE" in mock|right|left|both|sort|sortboth|all) ;; *) echo "usage: bash ~/smolvla/src/start_duplo.sh all|mock|right|left|both|sort|sortboth"; exit 1 ;; esac

VM="http://<VM_IP>"
RIGHT_CKPT="/home/<VM_USER>/smolvla/outputs/duplo_right7_10k/checkpoints/010000/pretrained_model"
# 30 Nov: which left model (default the 64-demo one); the middle-strip model: DUPLO_LEFT_MODEL=duplo_left84_10k
LEFT_MODEL="${DUPLO_LEFT_MODEL:-duplo_left_10k}"
LEFT_CKPT="/home/<VM_USER>/smolvla/outputs/$LEFT_MODEL/checkpoints/010000/pretrained_model"
# 4 Dec: sort = the 3-colour left model (serve it on 8012 first, TRAIN_LEFT3_3DEC.md step 7)
if [ "$MODE" = "sort" ] || [ "$MODE" = "sortboth" ]; then
  LEFT_MODEL=left3_45k
  LEFT_CKPT="/home/<VM_USER>/smolvla/outputs/left3_45k/checkpoints/045000/pretrained_model"
fi
RIGHT_MODEL=duplo_right7_10k
if [ "$MODE" = "sortboth" ]; then
  RIGHT_MODEL=right3_45k
  RIGHT_CKPT="/home/<VM_USER>/smolvla/outputs/right3_45k/checkpoints/045000/pretrained_model"
fi
# 30 Nov: models on Modal instead of the VM: DUPLO_RIGHT_URL / DUPLO_LEFT_URL = the https URLs `modal deploy`
# printed. Unset = the VM as before. With a URL, the checkpoint path is read from its /health (Modal reports
# /__modal/volumes/..., as the teacher's MODAL_DEPLOYMENT_GUIDE notes).
RIGHT_SERVER="${DUPLO_RIGHT_URL:-$VM:8011}"
LEFT_SERVER="${DUPLO_LEFT_URL:-$VM:8012}"
PORT=8096
ARM_PROGRAMS="src/duplo_panel.py|src/duplo_client.py|lumosteleop collect"

# shellcheck disable=SC1090
source ~/miniforge3/bin/activate lumosteleop 2>/dev/null || echo "[start] (could not activate conda env lumosteleop; using the current python)"
cd ~/smolvla || { echo "[start] ~/smolvla not found"; exit 1; }
export PYTHONPATH="$HOME/startouch_sdk/interface_py:/home/lumos/lumosteleop/.app/runtime:${PYTHONPATH:-}"

# ---- 1. only one program may hold the arms --------------------------------------------
OLD=$(pgrep -f "$ARM_PROGRAMS" | tr '\n' ' ')
if [ -n "${OLD// /}" ]; then
  echo "[start] these programs already use the arms:"
  pgrep -af "$ARM_PROGRAMS"
  read -r -p "[start] Arms at Home (or held)? Type yes to stop them: " answer
  [ "$answer" = "yes" ] || { echo "[start] nothing changed"; exit 1; }
  kill -INT $OLD 2>/dev/null
  for i in $(seq 1 15); do [ -z "$(pgrep -f "$ARM_PROGRAMS")" ] && break; sleep 1; done
  if [ -n "$(pgrep -f "$ARM_PROGRAMS")" ]; then
    echo "[start] still running (maybe waiting for 'home' in its terminal):"; pgrep -af "$ARM_PROGRAMS"
    echo "[start] answer it there, or support the arm and run: kill $(pgrep -f "$ARM_PROGRAMS" | tr '\n' ' ')"
    exit 1
  fi
fi
if ss -tln 2>/dev/null | grep -q ":$PORT "; then
  echo "[start] port $PORT is still in use:"; ss -tlnp 2>/dev/null | grep ":$PORT "; exit 1
fi

# ---- 2. cameras -----------------------------------------------------------------------
if [ "$(pgrep -fc start_xr_img_server)" = "0" ]; then
  echo "[start] cameras are off: starting the image server (tmux 'cams')"
  tmux kill-session -t cams 2>/dev/null
  tmux new-session -d -s cams "bash -lc 'source ~/miniforge3/bin/activate lumosteleop && cd ~/lumosteleop && ./lumosteleop image-server'"
  for i in $(seq 1 20); do [ "$(pgrep -fc start_xr_img_server)" != "0" ] && break; sleep 1; done
  sleep 3
  [ "$(pgrep -fc start_xr_img_server)" = "0" ] && { echo "[start] image server did not start: tmux attach -t cams"; exit 1; }
fi
echo "[start] cameras: on"

# ---- 3. models on the VM ----------------------------------------------------------------
need_model() {   # $1 = right|left, $2 = server URL, $3 = name that must be in /health
  local h wait=5
  case "$2" in https://*) wait=240; echo "[start] $1 model: waking the Modal GPU (first time up to ~3 min)";; esac
  h=$(curl -s -m "$wait" "$2/health")
  if echo "$h" | grep -q "$3"; then echo "[start] $1 model: ready ($3 on $2)"; return 0; fi
  if [ -z "$h" ]; then echo "[start] $1 model: no answer at $2 (VM stopped? run 'bash ~/start_models.sh' on the VM; firewall 8011,8012? Modal: modal deploy, URL right?)"
  else echo "[start] $1 model: wrong model at $2: $h"; fi
  return 1
}
# 2 Dec: tries per brick (shifted / missed / blocked brick is retried); back to his 2: DUPLO_MAX_ATTEMPTS=2
# 2 Dec: arm speed (1.0 = demo speed). 0.25 = careful first tests (default); 0.5 = about twice as fast:
#   DUPLO_SPEED=0.5 bash ~/smolvla/src/start_duplo.sh both
DEFAULT_SPEED=0.25; [ "$MODE" = "sortboth" ] && DEFAULT_SPEED=0.3     # 7 Dec: 0.3 = the speed the box models were tested at
SPEED="${DUPLO_SPEED:-$DEFAULT_SPEED}"
case "$SPEED" in 0.0[5-9]*|0.[1-9]*|1|1.0) ;; *) echo "[start] DUPLO_SPEED must be 0.05..1.0 (got $SPEED)"; exit 1;; esac
ARGS=(--port "$PORT" --max-attempts "${DUPLO_MAX_ATTEMPTS:-5}" --speed "$SPEED")
if [ "$MODE" = "mock" ]; then
  ARGS+=(--mode mock)
else
  ARGS+=(--mode live --confirm-startup-home --confirm-exit-home)
  if [ "$MODE" = "right" ] || [ "$MODE" = "both" ] || [ "$MODE" = "sortboth" ] || [ "$MODE" = "all" ]; then
    need_model right "$RIGHT_SERVER" "$RIGHT_MODEL" || exit 1
    [ -n "${DUPLO_RIGHT_URL:-}" ] && RIGHT_CKPT=$(curl -s -m 30 "$RIGHT_SERVER/health" | python3 -c "import json,sys; print(json.load(sys.stdin)['checkpoint'])")
    ARGS+=(--right-server "$RIGHT_SERVER" --right-checkpoint "$RIGHT_CKPT")
  fi
  if [ "$MODE" = "left" ] || [ "$MODE" = "both" ] || [ "$MODE" = "sort" ] || [ "$MODE" = "sortboth" ] || [ "$MODE" = "all" ]; then
    need_model left "$LEFT_SERVER" "$LEFT_MODEL" || exit 1
    [ -n "${DUPLO_LEFT_URL:-}" ] && LEFT_CKPT=$(curl -s -m 30 "$LEFT_SERVER/health" | python3 -c "import json,sys; print(json.load(sys.stdin)['checkpoint'])")
    ARGS+=(--left-server "$LEFT_SERVER" --left-checkpoint "$LEFT_CKPT")
  fi
  if [ "$MODE" = "all" ]; then
    # the container models only have to answer when the Container button is pressed (it checks them again)
    BOX_CKPT="/home/<VM_USER>/smolvla/outputs"
    need_model "container right" "$VM:8013" right3_45k || echo "[start] -> cork pad works, the Container button will not until this model answers"
    need_model "container left" "$VM:8014" left3_45k || echo "[start] -> cork pad works, the Container button will not until this model answers"
    ARGS+=(--box-right-server "$VM:8013" --box-right-checkpoint "$BOX_CKPT/right3_45k/checkpoints/045000/pretrained_model"
           --box-left-server "$VM:8014" --box-left-checkpoint "$BOX_CKPT/left3_45k/checkpoints/045000/pretrained_model"
           --box-speed "${DUPLO_BOX_SPEED:-0.3}")
  fi
  # 7 Dec, container mode, off unless set:  DUPLO_RISE=1 (hand leaves the box as soon as it let go)
  #   DUPLO_SKIP_HOME=1 (next brick for the same arm: straight to it, no Home in between)
  [ "${DUPLO_RISE:-0}" = "1" ] && ARGS+=(--rise-after-drop) && echo "[start] container: rise after drop ON"
  [ "${DUPLO_SKIP_HOME:-0}" = "1" ] && ARGS+=(--skip-home) && echo "[start] container: skip Home ON"
  # 8 Dec: DUPLO_HOLD_STILL=1 (the hand stays on the centred spot until the fingers are shut)
  [ "${DUPLO_HOLD_STILL:-0}" = "1" ] && ARGS+=(--hold-still) && echo "[start] container: hold still while gripping ON"
  [ "$MODE" = "sort" ] && ARGS+=(--sort)
  [ "$MODE" = "sortboth" ] && ARGS+=(--sort --sort-arms both)
  echo "[start] LIVE: both arms home at the first pick. Keep the table clear of hands, hand on the e-stop."
fi

# ---- 4. the dashboard -------------------------------------------------------------------
echo "[start] dashboard ($MODE) on port $PORT, speed $SPEED. On the laptop: .\\duplo.ps1 open"
python3 -B src/duplo_panel.py "${ARGS[@]}" 2>&1 | tee ~/run_panel.log
