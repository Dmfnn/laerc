#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
MODEL=${1:-$ROOT/chat_v3_q4.bin}
THREADS=${THREADS:-2}
TOKENS=${TOKENS:-64}
if [ ! -f "$MODEL" ]; then echo "model not found: $MODEL" >&2; exit 1; fi
if [ -x /usr/bin/time ]; then
    printf '/len=%s\nbenchmark\n/quit\n' "$TOKENS" | /usr/bin/time -f '[benchmark] wall=%e sec rss=%M KB' "$ROOT/ngrc" chat "$MODEL" --threads "$THREADS" --raw 2>&1 | tee /dev/stderr | grep 'tok/s' || true
else
    start=$(date +%s)
    printf '/len=%s\nbenchmark\n/quit\n' "$TOKENS" | "$ROOT/ngrc" chat "$MODEL" --threads "$THREADS" --raw 2>&1 | tee /dev/stderr | grep 'tok/s' || true
    end=$(date +%s)
    printf '[benchmark] wall=%s sec (RSS unavailable: time(1) is not installed)\n' "$((end - start))"
fi
