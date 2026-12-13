#!/bin/bash
# Start the downloader on the LOGIN node, fully detached from your SSH session.
# You can close MobaXterm / lose the connection; it keeps running.
#   bash scripts/start_download.sh          start (or restart after a reboot)
#   tail -f /path/to/data/tier1_hydro_twin/raw/download.log
#   bash scripts/start_download.sh status   progress table
#   bash scripts/start_download.sh stop     stop cleanly (state is saved)
set -eo pipefail
PROJECT=/path/to/tier1_hydro_twin
STATE=/path/to/data/tier1_hydro_twin/raw
cd "$PROJECT"
source /app/utils/anaconda3-2024.02/etc/profile.d/conda.sh
conda activate hydrotwin
export PYTHONPATH="$PROJECT/src:${PYTHONPATH:-}"
mkdir -p "$STATE"

case "${1:-start}" in
  status)
    python -m hydrotwin.data.fetch status ;;
  stop)
    pid=$(sed -n 's/^pid=\([0-9]*\).*/\1/p' "$STATE/download.lock" 2>/dev/null || true)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" && echo "sent stop to pid $pid (it saves state, then exits)"
    else
      echo "no running downloader found"
    fi ;;
  start)
    pid=$(sed -n 's/^pid=\([0-9]*\).*/\1/p' "$STATE/download.lock" 2>/dev/null || true)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      echo "a downloader is already running (pid $pid) - not starting a second one"; exit 0
    fi
    nohup setsid python -m hydrotwin.data.fetch run --until-done \
      >> "$STATE/download_console.log" 2>&1 < /dev/null &
    echo "started (pid $!). Safe to disconnect. Watch:  tail -f $STATE/download.log" ;;
  *)
    echo "usage: $0 [start|status|stop]"; exit 1 ;;
esac
