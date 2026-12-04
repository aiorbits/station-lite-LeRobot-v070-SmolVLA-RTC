#!/usr/bin/env bash
# start_models.sh  (run on the VM)
#   bash ~/start_models.sh           both DUPLO models: right on 8011, left on 8012
#   bash ~/start_models.sh right     only the right model
#   bash ~/start_models.sh left      only the left model
# Stops the teacher's model that the VM starts at boot (tmux "server"), starts ours in tmux
# sessions "right" / "left" (logs ~/server_right.log, ~/server_left.log), then waits until each
# answers /health. Look at a server with:  tmux attach -t right   (leave with Ctrl+B then D)
set -u
WHICH="${1:-both}"
case "$WHICH" in both|right|left) ;; *) echo "usage: bash ~/start_models.sh [both|right|left]"; exit 1 ;; esac

RIGHT_CKPT="$HOME/smolvla/outputs/duplo_right7_10k/checkpoints/010000/pretrained_model"
# 30 Nov: which left model (default the 64-demo one); the middle-strip model: DUPLO_LEFT_MODEL=duplo_left84_10k
LEFT_MODEL="${DUPLO_LEFT_MODEL:-duplo_left_10k}"
LEFT_CKPT="$HOME/smolvla/outputs/$LEFT_MODEL/checkpoints/010000/pretrained_model"

if tmux has-session -t server 2>/dev/null; then
  echo "[models] stopping the teacher's boot model (tmux 'server')"
  tmux kill-session -t server
  sleep 3
fi

start_one() {   # $1 = right|left, $2 = port, $3 = checkpoint
  local side="$1" port="$2" ckpt="$3"
  if [ ! -d "$ckpt" ]; then echo "[models] $side: checkpoint not found: $ckpt"; return 1; fi
  if curl -s -m 3 "http://127.0.0.1:$port/health" | grep -q "$(basename "$(dirname "$(dirname "$(dirname "$ckpt")")")")"; then
    echo "[models] $side: already running on $port"; return 0
  fi
  tmux kill-session -t "$side" 2>/dev/null
  tmux new-session -d -s "$side" "bash -lc 'source ~/miniforge3/bin/activate smolvla && cd ~/smolvla && \
export HF_HOME=~/smolvla/.hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && \
python src/station_lite_smolvla_right7_server.py --checkpoint $ckpt --host 0.0.0.0 --port $port \
--seed 42 --seed-mode fixed --offline --no-verify-env 2>&1 | tee ~/server_$side.log'"
  echo "[models] $side: starting on port $port (tmux '$side')"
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
[ $ok = 0 ] && echo "[models] all ready. Next: on the robot run  bash ~/smolvla/src/start_duplo.sh both"
exit $ok
