# Benchmarks and methodology

## Machine

| Part | Spec |
|---|---|
| GPU | RTX 3060 12 GB, SM86, driver 620.x |
| CPU | Intel i5-12400F, 6C/12T |
| RAM | 32 GB DDR4-3200 |
| OS | Ubuntu, CUDA 13.1 |
| Storage | SATA SSD |

A desktop session was running during the measurements, using roughly 1 GB of VRAM.

## How numbers were measured

Each request was sent to the OpenAI-compatible endpoint with `temperature: 0`.
The server returns a `timings` object:

- `prompt_n`, `prompt_per_second` — prefill of the prompt
- `predicted_n`, `predicted_per_second` — decode of the generated tokens
- `cache_n` — prompt tokens reused from cache

Long prompts were built by repeating a fixed paragraph, then asking for a
one-sentence summary. Coding prompts were short instructions asking for code.

## Results

### Prefill

| Prompt tokens | Prefill tok/s |
|---|---|
| ~6,000 | 1328 |
| ~15,600 | 2030 |

For comparison, plain llama.cpp on the same machine measured ~347–419 tok/s on
1.2K–3K prompts and ~357 tok/s on an 8.8K prompt.

### Decode

| Case | Decode tok/s |
|---|---|
| Long context (6K–16K) | 37–38 |
| Coding prompt, 400 tokens | 54.9 |
| Short prompt | ~55 |

Plain llama.cpp measured 42–47 tok/s on comparable prompts.

### Prompt cache

Resending the same ~6K prompt:

| Run | Prompt tokens processed | Wall time |
|---|---|---|
| First | 6030 | 6.0 s |
| Repeat | 2048 (3982 cached) | 3.5 s |

### Memory

| Metric | Plain llama.cpp | Betelgeuse 131K |
|---|---|---|
| RSS | 19.6 GB | 16.4 GB |
| Shared memory | 15.1 GB | 12.9 GB |
| Swap used | 1.2–1.4 GB | ~0 |
| VRAM | 11.3/12 GB | 11.5/12 GB |

### 512K profile

At a ~9.6K prompt:

| Metric | Value |
|---|---|
| Prefill | 237 tok/s |
| Decode | 27.4 tok/s |

## Caveats

- These are single-machine measurements, not a controlled benchmark suite.
- Decode depends heavily on draft acceptance; varied prompts give different results.
- A headless machine or a larger expert cache will change both prefill and decode.
- Vendor and third-party benchmark scores for Qwen4-35B-A3B can differ from
  real-world local throughput; treat peak numbers with skepticism.

## Retune 2026-12-13: 128K that is not slower than 32K

The 131K profile above kept VRAM at 11.3–11.5 GB of 12 GB. That ceiling, not the
context length, was what held decode at ~42 tok/s. Moving experts back to the CPU
(`-ncmoe 36`) and growing the expert cache to 3072 MiB drops VRAM to 9.5 GB and
decode goes up:

| Profile | ctx | VRAM | decode (code) | prefill @18.7K |
|---|---:|---:|---:|---:|
| old 131K (`-ncmoe 30`, cache 2400) | 131072 | 11.4 GB | 42.1 tok/s | 1396 tok/s |
| **128K tuned (`-ncmoe 36`, cache 3072)** | 131072 | **9.5 GB** | **60.8 tok/s** | **1880 tok/s** |
| 32K (`-ncmoe 32`, cache 2816) | 32768 | 9.9 GB | 65.4 tok/s | 1908 tok/s |
| 64K (`-ncmoe 40`, cache 4096) | 65536 | 8.2 GB | 42.3 tok/s | 1821 tok/s |

Thread count barely matters for decode, which is why 4 threads is safe:

| Threads | decode (code) | prefill @10.7K | VRAM |
|---|---:|---:|---:|
| `-t 6` (all physical cores) | 66.4 tok/s | 1816 tok/s | 9.25 GB |
| `-t 4 -tb 4 --prio -1` | 66.3 tok/s | 1847 tok/s | 9.25 GB |

Leaving two cores to the desktop costs nothing measurable.

### KV cache location

Host-backed NVFP4 KV (BasinKV) trades decode for VRAM:

| KV placement | ctx | VRAM | decode (code) | prefill @10.7K |
|---|---:|---:|---:|---:|
| q4_0 on GPU | 16384 | 9.25 GB | 66.3 tok/s | 1847 tok/s |
| nvfp4 host (256 MiB) | 16384 | 8.89 GB | 57.6 tok/s | — |
| nvfp4 host (1 GiB) | 131072 | 9.47 GB | 57.8 tok/s | 1529 tok/s |
| nvfp4 host (3 GiB, hot 16 MiB) | 524288 | 8.80 GB | 46.4 tok/s | 1385 tok/s @44K |

At 512K the prefill of a real 44K agent prompt takes ~3 minutes (228 tok/s with the
shipped profile, 1385 tok/s with a 2 GiB expert cache), so 512K stays a one-off
tool, not an everyday profile.

### Cache state matters more than the quant

The same prompt on the same binary measured 1880 tok/s prefill right after a long
session and 513–534 tok/s on a freshly switched model with a cold 11.5 GB PLE
shard (SATA SSD, 91% full, desktop also using CPU). Abliterated and official
weights of the same quant measured the same either way — differences between the
two variants are behavioural, not throughput.

### Vision

`--mmproj mmproj-Qwen4-35B-A3B-F16.gguf` adds ~0.9 GB of VRAM when offloaded to
the GPU. With `--no-mmproj-offload` the projector stays in host RAM (VRAM back to
9.5 GB) and image encoding costs ~1.2 s per image on the CPU; decode is unchanged.
