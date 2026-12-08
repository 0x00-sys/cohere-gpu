#!/usr/bin/env bash
# Download LibriSpeech test-clean (2,620 clips, 5.4 hours) and benchmark cohere-gpu.
# Usage: bench/librispeech.sh [--model nano|2b] [--backend auto|cuda|vulkan|cpu] [--pytorch]
set -euo pipefail

MODEL="nano"
BACKEND="auto"
RUN_PYTORCH=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --pytorch) RUN_PYTORCH=1; shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$ROOT/bench/data"
mkdir -p "$DATA"

if [[ ! -f "$DATA/manifest.jsonl" ]]; then
  echo "downloading LibriSpeech test-clean ..."
  curl -L --fail https://www.openslr.org/resources/12/test-clean.tar.gz | tar -xz -C "$DATA"
  "$ROOT/.venv/bin/python" "$ROOT/bench/prep.py" "$DATA/LibriSpeech/test-clean" "$DATA"
fi

BIN="$ROOT/target/release/cohere-gpu"
if [[ ! -x "$BIN" ]]; then
  cargo build --release --manifest-path "$ROOT/Cargo.toml"
fi

RESULTS=()
for MODE_FLAG in "" "--verbatim"; do
  TAG="${MODE_FLAG:+verbatim}"
  TAG="${TAG:-clean}"
  OUT="$DATA/${MODEL}-${BACKEND}-int4-${TAG}.jsonl"
  "$BIN" --model "$MODEL" --backend "$BACKEND" --quant int4 eval $MODE_FLAG \
    --manifest "$DATA/manifest.jsonl" --out "$OUT"
  RESULTS+=("$OUT")
done

if [[ "$RUN_PYTORCH" -eq 1 ]]; then
  OUT="$DATA/${MODEL}-pytorch-verbatim.jsonl"
  "$ROOT/.venv/bin/python" "$ROOT/bench/pytorch_run.py" \
    --model "$MODEL" --verbatim --manifest "$DATA/manifest.jsonl" --out "$OUT"
  RESULTS+=("$OUT")
fi

"$ROOT/.venv/bin/python" "$ROOT/bench/score.py" "$DATA/refs.jsonl" "${RESULTS[@]}"
