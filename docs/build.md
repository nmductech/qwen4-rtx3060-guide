# Building Betelgeuse from source

The prebuilt `v0.10.0` release cannot run host-backed KV on many systems and fails with:

```
BEL_QSA_HOST_MIB requires a CUDA backend with tiled QSA support
```

Building from source with CCCL 3.3.4 fixes this.

## Requirements

| Package | Notes |
|---|---|
| `cuda-toolkit-13-1` | matches the driver/CUDA generation; 13.x |
| `gcc-13`, `g++-13` | host compiler; newer GCC versions may be rejected by `nvcc` |
| `liburing-dev` | required by the MoE pager; **not bundled** |
| `cmake` ≥ 3.24 | |
| `git` | recursive submodules |

```bash
sudo apt update
sudo apt install -y cuda-toolkit-13-1 gcc-13 g++-13 liburing-dev git cmake
```

## Clone and configure

```bash
git clone --recursive https://github.com/Betelgeuse-AI/Betelgeuse.git
cd Betelgeuse

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_ARCHITECTURES=86 \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_UI=OFF \
  -DGGML_CUDA_CCCL_VERSION=v3.3.4 \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-13 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13
```

`86` is the CUDA compute capability for RTX 30 series:

| GPU generation | Compute capability |
|---|---|
| RTX 20 | 75 |
| RTX 30 | 86 |
| RTX 40 | 89 |
| RTX 50 | 120 |

## Build

```bash
cmake --build build --target bel-server -j8
```

`-j8` is reasonable with 32 GB RAM. On a 16 GB machine use `-j2` or `-j4`;
CUDA compilation is memory hungry.

The binary is `build/bin/bel-server`. Shared libraries live in the same
directory, so run it from there or set:

```bash
export LD_LIBRARY_PATH="$PWD/build/bin:$LD_LIBRARY_PATH"
```

## Verify

```bash
./build/bin/bel-server --version
./build/bin/bel-server --help | grep -E 'kv-placement|prefill-ubatch|spec-type'
```

## Notes

- `LLAMA_BUILD_INKLING2_ENGINE` is only needed for native Inkling checkpoints,
  not for GGUF models like Qwen4.
- Build into a separate directory to keep the prebuilt release as a fallback.
- If `nvcc` rejects the compiler, set `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13`.
