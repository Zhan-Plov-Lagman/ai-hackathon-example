#!/usr/bin/env bash
# Поднимает llama-server с GGUF на 4 потоках CPU (как в образе) и гоняет бенч
# через тот же бэкенд llamacpp, что и сервис. Скорость на CPU Kaggle — ориентир.
#   bash train/smoke_gguf.sh /kaggle/working/model.gguf 20
set -euo pipefail

MODEL="${1:?путь к .gguf}"
LIMIT="${2:-20}"
LLAMA_DIR="${LLAMA_DIR:-/kaggle/working/llama}"
PORT=8081
export LD_LIBRARY_PATH="$LLAMA_DIR:${LD_LIBRARY_PATH:-}"

"$LLAMA_DIR/llama-server" -m "$MODEL" --host 127.0.0.1 --port $PORT -t 4 -c 4096 --log-disable &
PID=$!
trap 'kill $PID 2>/dev/null || true' EXIT
for _ in $(seq 1 90); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  sleep 1
done

TUTOR_BACKEND=llamacpp FEWSHOT_K=0 LLAMA_URL="http://127.0.0.1:$PORT" \
  python -m bench.run_bench --csv data/check.csv --limit "$LIMIT" --examples 2
