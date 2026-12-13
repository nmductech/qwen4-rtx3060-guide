# The everyday configuration: 131K context, Q4_0 KV on the GPU

This is the recommended profile for chat and coding: a 131,072-token context,
Q4_0 KV cache resident on the GPU, a 4 GB prompt cache in host RAM, and DFlash2
speculative decoding.

## Run

```bash
export MODEL_DIR="$HOME/llm/models/qwen4-official"
export DRAFT="$HOME/llm/models/dflash2/Qwen4-35B-A3B-DFlash2-MXFP4.gguf"
export BIN="$HOME/Betelgeuse/build/bin/bel-server"

"$BIN" \
  -m "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
  --ple "$MODEL_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf" \
  -c 131072 -b 512 -ub 512 \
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
  --host 127.0.0.1 --port 8080 \
  --api-key-file "$HOME/llm/api-keys.txt"
```

Alternatively: `./scripts/run-131k.sh`.

## What each group does

| Flag | Why |
|---|---|
| `-m` + `--ple` | main weights + second shard (per-layer embeddings) |
| `-c 131072` | total context; with `-np 1` this is one slot |
| `-b 512 -ub 512` | batch / micro-batch; larger values help prefill but need VRAM |
| `-ngl 99` | offload all layers to GPU where possible |
| `-np 1` | one request at a time; two bots should take turns |
| `-t 6` | CPU threads = physical cores of an i5-12400F |
| `-ctk q4_0 -ctv q4_0` | 4-bit KV cache; halves KV memory vs q8_0 |
| `-kvu` | unified KV buffer |
| `--load-mode none --lazy-mode on` | load weights eagerly, keep lazy expert access |
| `--cache-ram 4096` | 4 GB host prompt cache; makes follow-up turns fast |
| `--n-cpu-moe 30` | keep the first 30 MoE layers' experts on the CPU |
| `--moe-cache-mib 2400` | VRAM cache for hot experts; raise if you have headroom |
| `--prefill-ubatch 4096` | phase-aware prefill; the main reason prefill is ~5× faster |
| `--spec-type draft-dflash2` | DFlash2 draft model |
| `--spec-verify batched` | fast batched verification (not bit-identical to greedy) |
| `--cuda-graph-min-free-mib 96` | leave a little VRAM for CUDA graphs |

## Tuning

- **Fewer desktop apps / headless:** raise `--moe-cache-mib` toward 3200 for
  ~11–17% more generation throughput.
- **More VRAM pressure:** lower `--moe-cache-mib` to 1800–2000.
- **OOM while loading the draft:** lower the expert cache by ~250 MB.
- **Two clients at once:** use `-np 2` and halve `-c` to keep total KV constant.
- **Exact greedy output matters:** use `--spec-verify sequential`.

## Expected performance

On the reference machine (RTX 3060 12 GB, i5-12400F, 32 GB, desktop running):

- Prefill: ~1300 tok/s at 6K, ~2030 tok/s at 15.6K
- Decode: ~38 tok/s at long context, ~55 tok/s on coding prompts
- Draft acceptance: 0.44–0.52
- Prompt reuse: resending a 6K conversation dropped from 6.0 s to 3.5 s

## OpenAI-compatible endpoint

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $YOUR_KEY" \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```
