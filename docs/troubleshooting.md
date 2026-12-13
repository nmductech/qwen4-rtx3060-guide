# Troubleshooting

## `BEL_QSA_HOST_MIB requires a CUDA backend with tiled QSA support`

The prebuilt binary lacks the tiled QSA kernels. Build from source with:

```
-DGGML_CUDA_CCCL_VERSION=v3.3.4
-DGGML_CUDA_ARCHITECTURES=86
```

See [build.md](build.md).

## `fatal error: liburing.h: No such file or directory`

```bash
sudo apt install liburing-dev
```

`liburing` is a system dependency and is not bundled with the engine.

## OOM while loading: `failed to allocate buffer for MoE cache`

The expert cache does not fit in VRAM. Lower it:

```
--moe-cache-mib 2400   # instead of 2800/3200
```

A desktop compositor can use ~1 GB. Headless servers can afford a larger cache.

## OOM while loading the draft model (~200 MB)

VRAM is exhausted by weights + KV + expert cache. Free ~250–400 MB by lowering
`--moe-cache-mib`, or reduce context.

## `couldn't bind HTTP server socket ... port 8080`

Something else owns the port:

```bash
ss -tlnp | grep ':8080 '
```

Stop it or change `--port`. Common culprits: a dev server, another llama-server,
or a leftover process.

## Replies are empty and generation ends early

The model uses reasoning tokens. If `max_tokens` is too small, it spends the
whole budget thinking and returns no content. Increase the limit or lower the
reasoning effort.

## Very slow prefill

- Check `--prefill-ubatch`; 4096 is much faster than 512/1024 on capable GPUs.
- Make sure `--prefill-min-tokens 4096` is set.
- Verify the engine is the source build, not the prebuilt release.
- Watch VRAM: if the phase-aware prefill cannot allocate its batch, it falls back
  to a smaller one.

## Decode much slower than expected

- Lower decode speed usually means low draft acceptance or a small expert cache.
- Check the log for `draft acceptance`.
- Try `--moe-cache-mib 3200` on a headless machine.
- `--spec-verify sequential` is slower but exact; `batched` is faster but may
  diverge from greedy.

## GPU error `Xid 32` or display glitches

VRAM exhaustion can affect the desktop compositor. Free VRAM by lowering the
expert cache or stopping the model when not in use. Disabling browser hardware
acceleration is a workaround for browser rendering glitches.

## Model loads but output is garbled

- Verify both shards downloaded completely.
- Ensure the second shard is passed with `--ple`, not `-m`.
- Check that the draft model matches Qwen4-35B-A3B.
