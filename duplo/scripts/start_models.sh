#!/usr/bin/env bash
# start_models.sh  (run on the VM)
#   bash ~/start_models.sh           both DUPLO models: right on 8011, left on 8012
#   bash ~/start_models.sh right     only the right model
#   bash ~/start_models.sh left      only the left model
#   bash ~/start_models.sh sort      7 Dec: the 3-BOX models: right3_45k on 8011, left3_45k on 8012 (instead of the cork-pad ones)
#   bash ~/start_models.sh all       7 Dec: ALL FOUR for the one dashboard: cork pad on 8011 + 8012 as always, container on 8013 (right3_45k)
#                                    + 8014 (left3_45k). Firewall rule allow-robot-8011 needs tcp:8011,8012,8013,8014
#   DUPLO_CALM=boxright bash ~/start_models.sh all     7 Dec: that model plans from zero noise (smoother; needs ~/duplo_server_calm.py).
#                                    Names: right left boxright boxleft, several with commas, or all. Without DUPLO_CALM = as before;
#                                    a model running the other way is restarted, the rest keep running
# Stops the teacher's model that the VM starts at boot (tmux "server"), starts ours in tmux
# sessions "right" / "left" (logs ~/server_right.log, ~/server_left.log), then waits until each
# answers /health. Look at a server with:  tmux attach -t right   (leave with Ctrl+B then D)
set -u
WHICH="${1:-both}"
case "$WHICH" in both|right|left|sort|all) ;; *) echo "usage: bash ~/start_models.sh [all|both|right|left|sort]"; exit 1 ;; esac

RIGHT_CKPT="$HOME/smolvla/outputs/duplo_right7_10k/checkpoints/010000/pretrained_model"
# 30 Nov: which left model (default the 64-demo one); the middle-strip model: DUPLO_LEFT_MODEL=duplo_left84_10k
LEFT_MODEL="${DUPLO_LEFT_MODEL:-duplo_left_10k}"
LEFT_CKPT="$HOME/smolvla/outputs/$LEFT_MODEL/checkpoints/010000/pretrained_model"
NEXT=both
BOX_RIGHT_CKPT="$HOME/smolvla/outputs/right3_45k/checkpoints/045000/pretrained_model"
BOX_LEFT_CKPT="$HOME/smolvla/outputs/left3_45k/checkpoints/045000/pretrained_model"
[ "$WHICH" = "all" ] && NEXT=all
if [ "$WHICH" = "sort" ]; then
  RIGHT_CKPT="$HOME/smolvla/outputs/right3_45k/checkpoints/045000/pretrained_model"
  LEFT_CKPT="$HOME/smolvla/outputs/left3_45k/checkpoints/045000/pretrained_model"
  NEXT=sort
fi

if tmux has-session -t server 2>/dev/null; then
  echo "[models] stopping the teacher's boot model (tmux 'server')"
  tmux kill-session -t server
  sleep 3
fi

CALM="${DUPLO_CALM:-}"
for n in ${CALM//,/ }; do
  case "$n" in right|left|boxright|boxleft|all) ;; *) echo "DUPLO_CALM: unknown name '$n' (right left boxright boxleft all)"; exit 1 ;; esac
done
if [ -n "$CALM" ] && [ ! -f "$HOME/duplo_server_calm.py" ]; then echo "[models] upload duplo_server_calm.py to the VM first"; exit 1; fi
is_calm() { case ",$CALM," in *",$1,"*|*,all,*) return 0 ;; *) return 1 ;; esac; }

start_one() {   # $1 = right|left, $2 = port, $3 = checkpoint
  local side="$1" port="$2" ckpt="$3" want=normal have=normal health prog=src/station_lite_smolvla_right7_server.py
  is_calm "$side" && { want=calm; prog="$HOME/duplo_server_calm.py"; }
  if [ ! -d "$ckpt" ]; then echo "[models] $side: checkpoint not found: $ckpt"; return 1; fi
  health="$(curl -s -m 3 "http://127.0.0.1:$port/health")"
  echo "$health" | grep -q '"start_noise": *"zero"' && have=calm
  if [ "$have" = "$want" ] && echo "$health" | grep -q "$(basename "$(dirname "$(dirname "$(dirname "$ckpt")")")")"; then
    echo "[models] $side: already running on $port ($want)"; return 0
  fi
  tmux kill-session -t "$side" 2>/dev/null
  for i in $(seq 1 20); do curl -s -m 1 "http://127.0.0.1:$port/health" >/dev/null || break; sleep 1; done    # the old one is gone
  tmux new-session -d -s "$side" "bash -lc 'source ~/miniforge3/bin/activate smolvla && cd ~/smolvla && \
export HF_HOME=~/smolvla/.hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && \
python $prog --checkpoint $ckpt --host 0.0.0.0 --port $port \
--seed 42 --seed-mode fixed --offline --no-verify-env 2>&1 | tee ~/server_$side.log'"
  echo "[models] $side: starting on port $port, $want (tmux '$side')"
}

wait_one() {    # $1 = right|left, $2 = port
  local side="$1" port="$2"
  for i in $(seq 1 90); do
    if curl -s -m 3 "http://127.0.0.1:$port/health" | grep -q checkpoint; then
      echo "[models] $side ready: $(curl -s -m 3 "http://127.0.0.1:$port/health" | grep -o '"checkpoint": *"[^"]*"')"
      return 0
    fi
    sleep 2
  done
  echo "[models] $side did NOT come up in 3 min. Look: tail -30 ~/server_$side.log"
  return 1
}

ok=0
[ "$WHICH" != "left" ]  && { start_one right 8011 "$RIGHT_CKPT" || ok=1; }
[ "$WHICH" != "right" ] && { start_one left 8012 "$LEFT_CKPT" || ok=1; }
[ "$WHICH" != "left" ]  && { wait_one right 8011 || ok=1; }
[ "$WHICH" != "right" ] && { wait_one left 8012 || ok=1; }
if [ "$WHICH" = "all" ]; then
  start_one boxright 8013 "$BOX_RIGHT_CKPT" || ok=1
  start_one boxleft 8014 "$BOX_LEFT_CKPT" || ok=1
  wait_one boxright 8013 || ok=1
  wait_one boxleft 8014 || ok=1
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | sed 's/^/[models] GPU memory used, total: /'
fi
[ $ok = 0 ] && echo "[models] all ready. Next: on the robot run  bash ~/smolvla/src/start_duplo.sh $NEXT"
exit $ok
