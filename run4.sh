#!/usr/bin/env bash
set -e
cd "$HOME/hw4"
source /opt/miniconda3/Ascend/cann-8.5.0/set_env.sh
source "$HOME/hw1/.venv-qwen35/bin/activate"
export PYTHONPATH="$PWD/extra:$PWD/deps:$PWD/python:$PWD/tokenspeed-kernel/python:$PWD/tokenspeed-kernel-npu/python:$PWD/tokenspeed-scheduler/python:$PWD:$PYTHONPATH"
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1} OMP_NUM_THREADS=2 TRITON_HOME="$PWD/.triton"
case "$1" in 0.8|4|9|27) ;; *) exit 2;; esac
test -f "models/Qwen3.5-${1}B/model.safetensors.index.json"
python -u bench4.py "$@"
if test -s "$2/runs.jsonl"; then python analyze4.py "$2"; fi
python audit.py "$2"
