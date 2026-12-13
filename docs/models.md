# Model files and layout

## Target model — Qwen4-35B-A3B (UD-IQ4_XS)

Download both shards from:

<https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS>

| File | Size | Role |
|---|---|---|
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | ~19.1 GB | main weights |
| `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | ~10.7 GB | PLE / second shard |

The second shard is passed with `--ple` (per-layer embeddings). It is **not** a normal
`-m` shard for this engine.

## Draft model — DFlash2 (sagittarius-a)

<https://huggingface.co/Betelgeuse-AI/sagittarius-a>

| File | Size |
|---|---|
| `Qwen4-35B-A3B-DFlash2-MXFP4.gguf` | ~200 MB |

Pass it with `-md` and `-ngld 99`.

## Suggested layout

```
~/llm/models/
├── qwen4-official/
│   ├── Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
│   └── Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
└── dflash2/
    └── Qwen4-35B-A3B-DFlash2-MXFP4.gguf
```

## Verify downloads

```bash
sha256sum *.gguf
```

Compare against the checksums shown on the Hugging Face file pages. A truncated
second shard loads with confusing tensor errors, so check sizes first.

## Disk budget

- Models: ~30 GB
- Build tree: ~2–4 GB
- CUDA toolkit: ~4 GB
- Free space for page cache and swap: 10 GB+ recommended
