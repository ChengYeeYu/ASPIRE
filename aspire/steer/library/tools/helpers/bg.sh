#!/bin/bash
# bg.sh <lab script> <log> [args...]: start an offline lab job in the background (gpu_yield.sh pauses it during adaptation).
S="$1"; L="$2"; shift 2
nohup .venv/bin/python "$S" "$@" > "$L" 2>&1 &
