#!/bin/sh
set -u

if [ "${FACECTOR_RESTART_ON_CRASH:-0}" != "1" ]; then
  exec "$@"
fi

term_child() {
  if [ "${child_pid:-}" ]; then
    kill -TERM "$child_pid" 2>/dev/null || true
    wait "$child_pid" 2>/dev/null || true
  fi
  exit 143
}

trap term_child INT TERM

while true; do
  "$@" &
  child_pid=$!
  wait "$child_pid"
  status=$?
  child_pid=

  if [ "$status" -eq 0 ]; then
    exit 0
  fi

  echo "facector exited with status ${status}; restarting in ${FACECTOR_RESTART_DELAY_SECONDS:-2}s" >&2
  sleep "${FACECTOR_RESTART_DELAY_SECONDS:-2}"
done
