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
