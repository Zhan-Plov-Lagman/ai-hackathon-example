#!/usr/bin/env bash
# Слитая модель (HF) -> GGUF для llama.cpp той же версии, что в базовом образе.
#   bash train/to_gguf.sh /kaggle/working/run/merged /kaggle/working
# На выходе в OUT_DIR:
#   model.gguf          — Q8_0 (как базовая модель организатора), основной кандидат
#   model-q5_k_m.gguf   — быстрее, чуть хуже качество
#   model-q4_k_m.gguf   — самый быстрый
#   llama/              — бинарники llama.cpp (llama-server, llama-quantize) для smoke-теста
set -euo pipefail

MERGED="${1:?путь к merged}"
OUT_DIR="${2:-/kaggle/working}"
LLAMA_TAG="${LLAMA_TAG:-b13075}"   # как в base/Dockerfile
WORK="${WORK:-/tmp/gguf}"
mkdir -p "$WORK" "$OUT_DIR"

# 1. Конвертер из исходников той же версии
if [ ! -d "$WORK/llama.cpp" ]; then
  git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$WORK/llama.cpp"
fi
pip install -q "$WORK/llama.cpp/gguf-py" sentencepiece protobuf

python "$WORK/llama.cpp/convert_hf_to_gguf.py" "$MERGED" \
  --outtype bf16 --outfile "$WORK/model-bf16.gguf"

# 2. Готовые CPU-бинарники llama.cpp (те же, что в образе); если не запустятся — собираем
LLAMA_DIR="$OUT_DIR/llama"
if [ ! -x "$LLAMA_DIR/llama-quantize" ]; then
  mkdir -p "$WORK/bin" "$LLAMA_DIR"
  curl -fsSL "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/llama-${LLAMA_TAG}-bin-ubuntu-x64.tar.gz" \
    | tar xz -C "$WORK/bin"
  BIN="$(dirname "$(find "$WORK/bin" -type f -name llama-quantize | head -n1)")"
  cp -a "$BIN"/. "$LLAMA_DIR"/
  chmod +x "$LLAMA_DIR"/*
fi
export LD_LIBRARY_PATH="$LLAMA_DIR:${LD_LIBRARY_PATH:-}"
if ! "$LLAMA_DIR/llama-quantize" --help >/dev/null 2>&1 && ! "$LLAMA_DIR/llama-server" --version >/dev/null 2>&1; then
  echo "готовые бинарники не запустились — собираю llama.cpp из исходников (CPU)"
  cmake -S "$WORK/llama.cpp" -B "$WORK/build" -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build "$WORK/build" -j "$(nproc)" --target llama-quantize llama-server >/dev/null
  rm -rf "$LLAMA_DIR" && mkdir -p "$LLAMA_DIR"
  cp -a "$WORK/build/bin"/. "$LLAMA_DIR"/
fi

# 3. Квантование
"$LLAMA_DIR/llama-quantize" "$WORK/model-bf16.gguf" "$OUT_DIR/model.gguf" Q8_0
"$LLAMA_DIR/llama-quantize" "$WORK/model-bf16.gguf" "$OUT_DIR/model-q5_k_m.gguf" Q5_K_M
"$LLAMA_DIR/llama-quantize" "$WORK/model-bf16.gguf" "$OUT_DIR/model-q4_k_m.gguf" Q4_K_M
rm -f "$WORK/model-bf16.gguf"

ls -lh "$OUT_DIR"/*.gguf
sha256sum "$OUT_DIR"/*.gguf
