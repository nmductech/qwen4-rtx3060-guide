#!/usr/bin/env bash
# Everyday profile: 131K context, Q4_0 KV on GPU, DFlash2.
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-$HOME/llm/models/qwen4-official}"
DRAFT="${DRAFT:-$HOME/llm/models/dflash2/Qwen4-35B-A3B-DFlash2-MXFP4.gguf}"
BIN="${BIN:-$HOME/Betelgeuse/build/bin/bel-server}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
KEYFILE="${KEYFILE:-$HOME/llm/api-keys.txt}"
CTX="${CTX:-131072}"

"$BIN" \
  -m "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
  --ple "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf" \
  -c "$CTX" -b 512 -ub 512 \
  -ngl 99 -np 1 -t 6 -fa on \
  -ctk q4_0 -ctv q4_0 -kvu \
  --load-mode none --lazy-mode on \
  --cache-ram 4096 --no-warmup --fit off \
  --n-cpu-moe 30 \
  -ot 'blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU' \
  --moe-cache-mib 2400 \
  --moe-cache-cpu-share 0 \
  --prefill-min-tokens 4096 --prefill-ubatch 4096 \
  --spec-type draft-dflash2 \
  -md "$DRAFT" -ngld 99 \
  -ctkd bf16 -ctvd bf16 \
  --spec-draft-n-ubatch 64 \
  --spec-draft-n-max 7 \
  --spec-draft-n-min 1 \
  --spec-draft-p-min 0 \
  --spec-draft-adaptive \
  --spec-verify batched \
  --cuda-graph-min-free-mib 96 \
  --jinja \
  --host "$HOST" --port "$PORT" \
  --api-key-file "$KEYFILE" \
  "$@"
