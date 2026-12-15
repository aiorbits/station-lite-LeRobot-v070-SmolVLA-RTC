#!/usr/bin/env bash
# duplo_up.sh  (runs on the ROBOT; called by "duplo.ps1 start" on the laptop)  -  7 Dec 2026
#   bash ~/smolvla/src/duplo_up.sh both|right|left|sort|mock
# Runs start_duplo.sh inside tmux "duplo", so a lost connection or a closed laptop window does not kill the
# program while an arm is moving. Already running: shows that one (Ctrl+C stops it, then start again).
MODE="${1:-}"
case "$MODE" in mock|right|left|both|sort|sortboth|all) ;; *) echo "usage: duplo_up.sh all|mock|right|left|both|sort|sortboth"; exit 1 ;; esac
HERE="$(cd "$(dirname "$0")" && pwd)"
if tmux has-session -t duplo 2>/dev/null; then
  echo "[up] a dashboard window is already open on the robot: showing it, NOT starting '$MODE'."
  echo "[up] To change mode: Ctrl+C there, press Enter, then run the start command again."
  sleep 4
  exec tmux attach -t duplo
fi
# 10 Dec: tmux does not hand the DUPLO_* switches to the new window by itself, so pass them on the command line
PASS=""
while IFS='=' read -r k v; do PASS+="$k=$(printf '%q' "$v") "; done < <(env | grep -E '^DUPLO_[A-Z_]+=')
[ -n "$PASS" ] && echo "[up] switches: $PASS"
exec tmux new-session -s duplo "env $PASS bash '$HERE/start_duplo.sh' $MODE; echo; read -r -p '[up] Stopped. Press Enter to close this window. '"
