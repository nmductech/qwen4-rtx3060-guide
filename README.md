# Qwen4-35B-A3B on a 12 GB RTX 3060: ~2000 tok/s prefill, 38–55 tok/s decode

A practical, reproducible guide to running **Qwen4-35B-A3B** (35B MoE, ~3B active) on consumer hardware:
**RTX 3060 12 GB + 32 GB DDR4**, using the **Betelgeuse** engine (a llama.cpp/ggml fork), **DFlash2** speculative decoding, and Q4_0 KV cache on the GPU.

> Measured results on the reference machine. Your numbers will vary with desktop VRAM usage, model version, and draft acceptance.

## Results at a glance

| Metric | Plain llama.cpp (before) | Betelgeuse (this guide) |
|---|---|---|
| Prefill, ~6K prompt | ~400 tok/s | **1328 tok/s** |
| Prefill, ~15.6K prompt | ~360 tok/s | **2030 tok/s** |
| Decode, long context | 42–47 tok/s | 38 tok/s |
| Decode, coding prompt | ~50 tok/s | **55 tok/s** |
| First reply, ~9K prompt | ~25 s | **~4–5 s** |
| Prompt-cache reuse (6K) | re-reads everything | **6.0 s → 3.5 s** |
| Model RSS | 19.6 GB | **16.4 GB** |
| Swap in use | 1.2–1.4 GB | **~0** |

The biggest win is **prefill** (~5×), which is what makes chatting feel instant. Decode improves modestly and depends on how often the draft model is accepted.

## Hardware

| Part | Spec |
|---|---|
| GPU | NVIDIA RTX 3060 12 GB (SM86) |
| CPU | Intel i5-12400F (6C/12T) |
| RAM | 32 GB DDR4-3200 dual-channel |
| OS | Ubuntu, NVIDIA driver 620.x, CUDA 13.1 |
| Storage | SATA SSD (NVMe recommended) |

## Stack

- **Engine:** [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) — llama.cpp/ggml fork with phase-aware prefill, expert cache, and host-backed KV.
- **Model:** `unsloth/Qwen4-35B-A3B-GGUF`, **UD-IQ4_XS** (2 shards).
- **Draft:** `Betelgeuse-AI/sagittarius-a`, DFlash2 MXFP4 (~200 MB).
- **KV cache:** Q4_0 on GPU for 131K context; NVFP4 host-backed for 512K.
- **API:** OpenAI-compatible `/v1/chat/completions`.

## Quick start

```bash
# 1. dependencies
sudo apt install -y cuda-toolkit-13-1 gcc-13 g++-13 liburing-dev git cmake

# 2. build the engine
git clone --recursive https://github.com/Betelgeuse-AI/Betelgeuse.git
cd Betelgeuse
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DGGML_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_CUDA_CCCL_VERSION=v3.3.4 \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF
cmake --build build --target bel-server -j8

# 3. download models (see docs/models.md)

# 4. run
./scripts/run-131k.sh
```

## Documentation

| Document | Contents |
|---|---|
| [docs/build.md](docs/build.md) | Build from source, common errors (`tiled QSA`, `liburing`) |
| [docs/models.md](docs/models.md) | Exact model files and directory layout |
| [docs/run-131k.md](docs/run-131k.md) | The everyday 131K config, flag by flag |
| [docs/run-512k.md](docs/run-512k.md) | 512K host-backed KV, when it is worth it |
| [docs/troubleshooting.md](docs/troubleshooting.md) | OOM, port conflicts, desktop VRAM, empty replies |
| [docs/benchmarks.md](docs/benchmarks.md) | How the numbers were measured |
| [examples/opencode.json](examples/opencode.json) | OpenCode provider config |
| [examples/systemd/llm.service](examples/systemd/llm.service) | Optional service unit |

## Caveats

- VRAM is the bottleneck. A desktop compositor can use ~1 GB, so you may need a smaller expert cache than on a headless server.
- 512K context works but is slower (host-backed KV over PCIe).
- `--spec-verify batched` is fast but not byte-identical to greedy decoding; use `sequential` when exactness matters.
- 4-bit quantization preserves general capability but loses fine visual detail.

## Companion tool

A small CLI to start/stop/monitor the server: <https://github.com/nmductech/tram-ai>

## Credits

- [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) by the Betelgeuse AI team.
- [Qwen4-35B-A3B GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) by Unsloth.
- DFlash2 draft: [sagittarius-a](https://huggingface.co/Betelgeuse-AI/sagittarius-a).
- Inspired by the r/LocalLLaMA community write-up.

## License

MIT. See [LICENSE](LICENSE).
