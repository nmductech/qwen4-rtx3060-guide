#!/usr/bin/env bash
# Everyday profile (tuned 2026-12-13): 128K context, Q4_0 KV on GPU, DFlash2, vision.
#
# Measured on RTX 3060 12 GB + i5-12400F:
#   decode 57-61 tok/s (code prompt), prefill 1880 tok/s @18.7K, VRAM 9.5 GB.
#   Vision works with the mmproj kept in host RAM (--no-mmproj-offload) + ~1.2 s/image encode.
#
# Why these values (all measured, not guessed):
#   -ncmoe 36 + --moe-cache-mib 3072  -> VRAM 9.5 GB instead of 11.4 GB; the old
#       ncmoe 25-30 configs saturated VRAM and decode dropped to ~42 tok/s.
#   -t 4 -tb 4 --prio -1             -> identical speed to -t 6 (66.3 vs 66.4 at 32K)
#       while leaving two cores for the desktop.
#   ctx 131072                       -> same prefill speed as 32K but 4x the context.
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-$HOME/llm/models/qwen4-official}"
DRAFT="${DRAFT:-$HOME/llm/models/dflash2/Qwen4-35B-A3B-DFlash2-MXFP4.gguf}"
MMPROJ="${MMPROJ:-$HOME/llm/models/mmproj/mmproj-Qwen4-35B-A3B-F16.gguf}"
BIN="${BIN:-$HOME/llm/betelgeuse/bin/bel-server}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
KEYFILE="${KEYFILE:-$HOME/llm/api-keys.txt}"
CTX="${CTX:-131072}"
THREADS="${THREADS:-4}"
NCMOE="${NCMOE:-36}"
MOE_CACHE="${MOE_CACHE:-3072}"

"$BIN" \
  -m "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
  --ple "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf" \
  --alias qwen4-35b-official-128k \
  --mmproj "$MMPROJ" --no-mmproj-offload \
  -c "$CTX" -b 512 -ub 512 \
  -ngl 99 -np 1 -t "$THREADS" -tb "$THREADS" --prio -1 -fa on \
  -ctk q4_0 -ctv q4_0 -kvu \
  --load-mode none --lazy-mode on \
  --cache-ram 4096 --no-warmup --fit off \
  --n-cpu-moe "$NCMOE" \
  -ot 'blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU' \
  --moe-cache-mib "$MOE_CACHE" \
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
  --api-key-file "$KEYFILE"
