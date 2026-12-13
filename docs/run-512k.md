# 512K context with host-backed KV

512K tokens of KV cache does not fit in 12 GB VRAM alongside the weights. The
solution is **BasinKV / host-backed KV**: keep the history in system RAM,
leave a small hot cache in VRAM, and let the CUDA kernels stream KV tiles from
host memory.

This path requires the **source build** with tiled QSA support. The prebuilt
release fails with:

```
BEL_QSA_HOST_MIB requires a CUDA backend with tiled QSA support
```

## Changes relative to the 131K profile

Keep the same base command, but replace the context/cache settings:

```
-c 524288 -b 256 -ub 256 \
-ctk nvfp4 -ctv nvfp4 \
--kv-placement host \
--kv-host-mib 3072 \
--kv-hot-mib 64 \
--moe-cache-mib 768 \
--prefill-min-tokens 4096 \
--prefill-ubatch 4096
```

Remove the conflicting `-ctk q4_0 -ctv q4_0` and the old cache values.

## Full example

```bash
"$BIN" \
  -m "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
  --ple "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf" \
  -c 524288 -b 256 -ub 256 \
  -ngl 99 -np 1 -t 6 -fa on \
  -ctk nvfp4 -ctv nvfp4 -kvu \
  --kv-placement host --kv-host-mib 3072 --kv-hot-mib 64 \
  --load-mode none --lazy-mode on \
  --cache-ram 0 --no-warmup --fit off \
  --n-cpu-moe 25 \
  -ot 'blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU' \
  --moe-cache-mib 768 \
  --moe-cache-cpu-share 0 \
  --prefill-min-tokens 4096 --prefill-ubatch 4096 \
  --spec-type draft-dflash2 -md "$DRAFT" -ngld 99 \
  -ctkd bf16 -ctvd bf16 \
  --spec-draft-n-ubatch 64 --spec-draft-n-max 7 \
  --spec-draft-n-min 1 --spec-draft-p-min 0 \
  --spec-draft-adaptive --spec-verify batched \
  --cuda-graph-min-free-mib 96 \
  --jinja --host 127.0.0.1 --port 8080 \
  --api-key-file "$HOME/llm/api-keys.txt"
```

Alternatively: `./scripts/run-512k.sh`.

## Measured trade-off

On the reference machine, at a ~9.6K prompt:

| Config | Prefill | Decode |
|---|---|---|
| 131K, Q4_0 on GPU | ~2030 tok/s | ~38 tok/s |
| 512K, NVFP4 host KV | **237 tok/s** | **27 tok/s** |

The 512K profile is **much slower** at short contexts. Use it only when you
actually need more than 131K tokens. For 131K or less, the GPU-resident Q4_0
profile is faster.

## Notes

- `--kv-host-mib 3072` is host RAM, not VRAM. Budget it separately.
- 512K *allocated* is not 512K *populated*; decode slows as the filled context grows.
- Some GPU/desktop combinations need a smaller expert cache; reduce
  `--moe-cache-mib` if loading fails.
- A desktop compositor may consume ~1 GB of VRAM; a headless server can use the
  full 12 GB.
