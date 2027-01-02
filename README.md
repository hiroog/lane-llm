# lane-llm (v0.9)

[![Language: Pure Lane 100%](https://img.shields.io/badge/Language-Pure%20Lane%20100%25-3b82f6?style=flat-square)](https://github.com/hiroog/lane)
[![Dependencies: Zero](https://img.shields.io/badge/Dependencies-Zero-22c55e?style=flat-square)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-eab308?style=flat-square)](LICENSE)

**100% Pure-Lane High-Performance Local LLM Inference Engine & OpenAI-Compatible API Server** — zero Python runtime, zero C++, zero external ML or HTTP dependencies, compiled directly to a single native AVX-512 / Zen 5 executable by the standalone self-hosted [`lanec`](https://github.com/hiroog/lane) compiler in **3.8 seconds**.

Runs the full Qwen family — from **Qwen3-0.6B** all the way up to **35B-parameter Sparse MoE Qwen3.6-35B-A3B** and **32.8 GB multi-shard Qwen4-35B-A3B (`qwen4exp`)** — **on the CPU** and **on NVIDIA and AMD GPUs (`--gpu`)**, with **Native MTP (`blk.40`) + DFlash2 Block-Diffusion Speculative Decoding** (**23.4–25.8 tok/s** on 35B models, equivalent to **73.8 GB/s** DDR5!) AND a built-in **OpenAI-Compatible HTTP/SSE Server + Dark-Mode Web Chat UI (`--serve`)**!

## Benchmarks (Ryzen 7 9700X 8C/16T Zen 5, 128 GB DDR5 — CPU Only)

### Standard Prefill & Decode

| Model | Architecture | Quant | Active Size | Init (`mmap`) | **128-tok Batch Prefill** | **128-tok Decode** | Eff. DDR5 BW |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-0.6B** | Dense GQA | `Q4_1` (12T) | 372 MB | 114 ms | **410.4 tok/s** | **108.9 tok/s** | 40.6 GB/s |
| **Qwen3-4B** | Dense GQA | `Q4_K_M` (12T) | 2,487 MB | 18 ms | **246.1 tok/s** | **19.2 tok/s** | 47.8 GB/s |
| **Qwen3-8B** | Dense GQA | `Q4_K_M` (12T) | 4,734 MB | 22 ms | **139.3 tok/s** | **10.5 tok/s** | 49.0 GB/s |
| **Qwen3.5-0.8B** | Hybrid SSM+Attn | `Q4_K_M` (12T) | 510 MB | 11 ms | **1,121 tok/s** | **89.0 tok/s** | 46.3 GB/s |
| **Qwen3.5-2B** | Hybrid SSM+Attn | `Q4_K_M` (12T) | 1,210 MB | 14 ms | **559.2 tok/s** | **38.1 tok/s** | 48.3 GB/s |
| **Qwen3.5-4B** | Hybrid SSM+Attn | `Q4_K_M` (12T) | 2,608 MB | 18 ms | **234.0 tok/s** | **17.4 tok/s** | 47.4 GB/s |
| **Qwen3.5-9B** | Hybrid SSM+Attn | `Q4_K_M` (12T) | 5,280 MB | 24 ms | **133.9 tok/s** | **9.5 tok/s** | 48.3 GB/s |
| **Qwen3.6-35B-A3B** | Hybrid SSM+MoE (256E top-8) | `UD-Q4_K_M` (12T) | 2,618 MB | 46 ms | **107.0 tok/s** | **16.6 tok/s** | 43.6 GB/s |
| **Qwen4-35B-A3B** | **HC-4 + PLE N-Gram + SSM + MoE** | **`UD-Q4_K_M` (`IQ4_XS`/`IQ4_NL`)** (12T) | **3,152 MB** | **46.3 ms** | **90.5 tok/s** | **13.9 tok/s** | 43.7 GB/s |

MoE models (the two 35B-A3B rows) run batches in exact F32; dense models round batch inputs and weights to BF16, which changes logits by about 0.2–0.7%.

### Ryzen AI Max+ 395 (16C/32T Zen 5, 128 GB LPDDR5X, Ubuntu 24.04 — CPU Only)

128-token prefill and decode with `--threads 16`:

| Model | Prefill | Decode | Eff. BW |
| :--- | ---: | ---: | ---: |
| **Qwen3-4B** `Q4_K_M` | **380–510 tok/s** | **34–36 tok/s** | 85–91 GB/s |
| **Qwen4-35B-A3B** `UD-Q4_K_M` | **179 tok/s** | **24.5 tok/s** | 77 GB/s |
| **Qwen4-35B-A3B** `UD-Q4_K_M` + `--mtp` (Python code, 120 tok) | — | **44 tok/s** | — |

- Set `--threads 16`: the default of 12 threads lowers Qwen4-35B prefill to 160 tok/s, and 32 threads more than halved Qwen3-4B prefill (404 → 163 tok/s).
- Decode is limited by the links between the CPU dies and memory: the cores of one CCD read about 58 GB/s, both CCDs together about 115 GB/s.

### AVX2 CPUs (no `vdpbf16ps`)

128-token prefill, built with `.\build.cmd x86-64-v3`, before → after the F32 batch kernel (best of 4 passes, except the single-pass "before" values of Qwen3-4B):

| Model | Ryzen 9 3950X (16T) | Core i7-13700 (`--threads 8`) |
| :--- | ---: | ---: |
| **Qwen3-4B** `Q4_K_M` | 12.3 → **112 tok/s** | 7.0 → **115 tok/s** |
| **Qwen3.5-4B** `Q4_K_M` | 12.9 → **105 tok/s** | **78 tok/s** |
| **Qwen4-35B-A3B** `UD-Q4_K_M` | 12.0 → **69 tok/s** | **68 tok/s** |

128-token decode, before → after the sequential decode kernels and work claiming:

| Model | Ryzen 9 3950X (16T) | Core i7-13700 (default 12T) |
| :--- | ---: | ---: |
| **Qwen3-4B** `Q4_K_M` | 13.3 → **15.3 tok/s** | **~22 tok/s** |
| **Qwen3.5-4B** `Q4_K_M` | 12.2 → **13.8 tok/s** | **~20 tok/s** |

The i7-13700 (P-cores + E-cores) decoded Qwen3-4B at about 16 tok/s with `--threads 8` before this change; its results vary by about 10–30% between runs.

### ARM64 (Mac mini M4 Pro, Ubuntu 24.04 in a UTM virtual machine with 8 cores — CPU Only)

128-token prefill and decode with `--threads 8`, with F32 kernels → with the integer kernels:

| Model (`Q4_K_M`) | Prefill | Decode |
| :--- | ---: | ---: |
| **Qwen3.5-0.8B** | ~400 → **550–590 tok/s** | ~81 → **187–198 tok/s** |
| **Qwen3-4B** | 61–73 → **94–111 tok/s** | 17–19 → **42–49 tok/s** |
| **Qwen3.5-4B** | **87 tok/s** | **44 tok/s** |
| **Qwen3-8B** | **48 tok/s** | **27 tok/s** |
| **Qwen3.5-9B** | **50 tok/s** | **25 tok/s** |
| **Qwen3.6-35B-A3B** (`UD-Q4_K_M`) | 65 → **82 tok/s** | 23 → **33 tok/s** |
| **Qwen4-35B-A3B** (`UD-Q4_K_M`, before: `--threads 7`) | 43 → **68–73 tok/s** | 18 → **29 tok/s** |

- Built with clang 23. The clang 18 of Ubuntu 24.04 gives the same prefill speed, but about 11% less decode speed.
- The 35B models need about 48 GB of memory and a model file on a disk of the virtual machine. From a folder shared with macOS, Qwen4 prefill fell to 6–8 tok/s. The first run after a start is slower in any case, until the file is in memory.
- The kernels need the DotProd and I8MM instructions (ARMv8.6: Apple M2 or later, AWS Graviton3 or later). On older CPUs such as the Apple M1 or the Raspberry Pi 5 the program stops with an illegal instruction.
- Not tested: macOS itself.

### GPUs (`--gpu`)

The kernels are written in Lane too, and NVIDIA and AMD GPUs run the same source. No SDK is needed, only the driver (on Linux, AMD GPUs also need the ROCm runtime).

#### NVIDIA

| Model (`Q4_K_M`) | GPU | 128-tok Prefill | 512-tok Prefill | 128-tok Decode | Decode at 2,048 tokens |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Qwen3-4B** | RTX 5060 Ti 16 GB | **1,125 tok/s** | **1,490 tok/s** | **111 tok/s** | 95 tok/s |
| **Qwen3-4B** | RTX 4060 Ti 16 GB | **1,190 tok/s** | **1,410 tok/s** | **86 tok/s** | 72 tok/s |
| **Qwen3-8B** | RTX 5060 Ti 16 GB | **678 tok/s** | — | **63 tok/s** | — |
| **Qwen3-8B** | RTX 4060 Ti 16 GB | **685 tok/s** | — | **49 tok/s** | — |
| **Qwen3.5-0.8B** | RTX 5060 Ti 16 GB | **4,630 tok/s** | — | **345 tok/s** | — |
| **Qwen3.5-0.8B** | RTX 4060 Ti 16 GB | **4,840 tok/s** | — | **300 tok/s** | — |
| **Qwen3.5-2B** | RTX 5060 Ti 16 GB | **2,740 tok/s** | — | **198 tok/s** | — |
| **Qwen3.5-2B** | RTX 4060 Ti 16 GB | **2,760 tok/s** | — | **158 tok/s** | — |
| **Qwen3.5-4B** | RTX 5060 Ti 16 GB | **1,145 tok/s** | — | **104 tok/s** | — |
| **Qwen3.5-4B** | RTX 4060 Ti 16 GB | **1,160 tok/s** | — | **79 tok/s** | — |
| **Qwen3.5-9B** | RTX 5060 Ti 16 GB | **628 tok/s** | — | **60 tok/s** | — |
| **Qwen3.5-9B** | RTX 4060 Ti 16 GB | **690 tok/s** | — | **45 tok/s** | — |

For comparison, the Core i7-13700 next to the RTX 5060 Ti runs Qwen3-4B at 115 tok/s prefill and 23 tok/s decode.

**Qwen3.6-35B-A3B** (22.7 GB) and **Qwen4-35B-A3B** (35.2 GB) in `UD-Q4_K_M` do not fit into 16 GB, so the GPU and the CPU share the work:

| Model | PC | 128-tok Prefill | 512-tok Prefill | 2,048-tok Prefill | 128-tok Decode | Decode, CPU only |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.6** | RTX 5060 Ti 16 GB + Core i7-13700 (`--threads 8`) | **230 tok/s** | **490 tok/s** | **940 tok/s** | **55 tok/s** | 18 tok/s |
| **Qwen3.6** | RTX 4060 Ti 16 GB + Ryzen 9 3950X (`--threads 16`) | **185 tok/s** | **506 tok/s** | **580 tok/s** | **45 tok/s** | 13 tok/s |
| **Qwen4** | RTX 5060 Ti 16 GB + Core i7-13700 (`--threads 8`) | **240 tok/s** | **410 tok/s** | **860 tok/s** | **43 tok/s** | 14 tok/s |
| **Qwen4** | RTX 4060 Ti 16 GB + Ryzen 9 3950X (`--threads 16`) | **190 tok/s** | **420 tok/s** | **840 tok/s** | **34 tok/s** | 10 tok/s |

- The experts are 20 of the 22.7 GB of Qwen3.6, but each token uses only 8 of the 256 per layer. Everything else runs on the GPU, together with the experts of as many layers as fit (25 of 40 here, 22 with Qwen4). The CPU computes the experts of the other layers; for 256 or more prompt tokens at once, those experts are copied to the GPU instead. The first long prompt after the start is slower (about 200–290 tok/s for 512 tokens), because the experts are then read through `mmap` for the first time.
- The n-gram embedding table of Qwen4 (11.5 GB) stays in main memory; the CPU looks up the rows of each token.
- `--gpu-experts N` limits the number of layers with experts on the GPU, to leave memory for other programs: with 0, Qwen3.6 needs about 3 GB and decodes at about 32 tok/s, Qwen4 needs 3.8 GB and decodes at 22 tok/s. A larger `--ctx` also takes room from the experts (22 layers with `--ctx 32768`, 20 with Qwen4).
- Set `--threads` to the number of physical (performance) cores: with the default of 12 the two PCs decode at 52 and 33 tok/s (Qwen4, short question: 36 and 27).
- The Qwen4 decode speeds in the table come from `--bench`; it answers a short question at 39 and 30 tok/s.

#### AMD

| Model (`Q4_K_M`) | GPU | 128-tok Prefill | 540-tok Prefill | 2,200-tok Prefill | 128-tok Decode | Decode, CPU only |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-4B** | Radeon AI PRO R9700 32 GB | **1,620 tok/s** | **1,900 tok/s** | **1,940 tok/s** | **169 tok/s** | 19 tok/s (Ryzen 7 9700X) |
| **Qwen3-4B** | Radeon 8060S (Ryzen AI Max+ 395) | **1,030 tok/s** | **990 tok/s** | **910 tok/s** | **71 tok/s** | 36 tok/s |
| **Qwen3.5-0.8B** | Radeon 8060S (Ryzen AI Max+ 395) | **4,550 tok/s** | **5,100 tok/s** | **5,400 tok/s** | **262 tok/s** | — |
| **Qwen4-35B-A3B** | Radeon AI PRO R9700 32 GB | **620 tok/s** | **1,370 tok/s** | **1,700 tok/s** | **107 tok/s** | — |
| **Qwen4-35B-A3B** | Radeon 8060S (Ryzen AI Max+ 395) | **375 tok/s** | **710 tok/s** | **805 tok/s** | **48 tok/s** | 26 tok/s |

- Both GPUs hold Qwen4-35B completely: it takes 23.8 GB, without the n-gram embedding table. The Radeon 8060S is built into the CPU and uses the main memory (128 GB in this PC).
- The speeds come from `--bench`, the longer prompts from single questions. NVIDIA and AMD GPUs run the same kernels; no kernel is specific to one of them.
- Checked with `tests/gpu_check.lane`: the logits differ from the CPU engine by less than 0.0001. On Qwen4-35B, a batch of 700 tokens gives up to 0.007 instead, because rounding can decide between two experts with almost the same score.
- Linux setup: install `hip-runtime-amd` from AMD's apt repository (tested with ROCm 7.2.4) and add your user to the `render` group.
- The small RDNA 2 GPU inside the Ryzen 7 9700X works too, but it is slower than the CPU around it: Qwen3.5-0.8B decodes at 31 tok/s, the CPU at 90 tok/s.
- `--gpu` uses the first GPU. To pick another AMD GPU, set `HIP_VISIBLE_DEVICES` to its number, for example `1`.
- Not tested: other AMD GPUs, and Qwen3.6 on AMD.

#### Notes

- Supported: Qwen3, Qwen3.5, Qwen3.6 and Qwen4 models with `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` / `IQ4_XS` weights (`Q4_K_M` GGUFs). Dense models must fit into GPU memory. Not yet: `--mtp`, `--dflash`.
- All math is F32. Over the whole vocabulary, logits differ from the F32 CPU engine by less than 0.0001 (`tests/gpu_check.lane`). With Qwen3.6, rounding can also decide between two experts with almost the same router score: that happened in 5 of 93,824 choices, always with scores less than 0.00001 apart. From then on the logits differ by 0.01 to 1.
- Qwen3-4B uses about 3.2 GB of GPU memory with the default context; every 1,000 tokens of `--ctx` add about 0.3 GB. Qwen3.5-4B uses 3.0 GB and only 0.07 GB more per 1,000 tokens, because three out of four layers keep a state of fixed size.

### Speculative Decoding (`--mtp` vs `--dflash`, 12T, Fine-Grained MoE Verify)

| Model | Method | Workload | Baseline | **Speculative Decode** | **Speedup** | Tokens / Step | Draft Hit | Eff. DDR5 BW |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B** | **MTP (`--mtp`, built-in `Q5_K`)** | Python Code (256 tok) | 13.0 tok/s | **23.4 tok/s** (42.7 ms/tok) | **1.80×** | **3.81** | **81.5%** | **73.8 GB/s** |
| **Qwen4-35B-A3B** | **MTP (`--mtp`, built-in `Q5_K`)** | Math Reasoning (224 tok) | 13.0 tok/s | **22.7 tok/s** (44.1 ms/tok) | **1.75×** | **3.48** | **80.1%** | **71.6 GB/s** |
| **Qwen4-35B-A3B** | **MTP (`--mtp`, built-in `Q5_K`)** | Japanese Prose (137 tok) | 13.0 tok/s | **14.4 tok/s** (69.6 ms/tok) | **1.11×** | **1.92** | 38.7% | 45.4 GB/s |
| **Qwen4-35B-A3B** | **DFlash2 (`--dflash`, 5L `Q8_0`, `B=8`)** | Math Reasoning (224 tok) | 13.0 tok/s | **19.9 tok/s** (50.3 ms/tok) | **1.53×** | **3.54** | 54.2% | 62.7 GB/s |
| **Qwen4-35B-A3B** | **DFlash2 (`--dflash`, 5L `Q8_0`, `B=8`)** | Python Code (256 tok) | 13.0 tok/s | **18.8 tok/s** (53.1 ms/tok) | **1.45×** | **3.15** | 50.1% | 59.3 GB/s |
| **Qwen3.6-35B-A3B** | **MTP (`--mtp`, built-in `Q8_0`)** | Python Code (160 tok) | 15.4 tok/s | **25.8 tok/s** (38.7 ms/tok) | **1.68×** | **3.88** | **81.5%** | **67.6 GB/s** |

## Architecture & Highlights

1. **Zero-Copy Multi-Shard GGUF v2/v3 & Safetensors Loader**:
   - Supports `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, and `IQ4_XS` directly off `mmap` with automatic multi-shard discovery (`-00001-of-0000N.gguf` → ~46 ms startup).
2. **Zen 5 AVX-512 / BF16 Turbo Kernels**:
   - **Batch Prefill (`mat_batch_gemm`)**: Tokens sit side by side in the registers (6 rows × 64 tokens), and each weight super-block is dequantized once for up to 64 tokens. 2–8 token batches (MTP / DFlash verify, MoE experts) use the 4-row × 4-token `mat_batch_small`; F16 Hyper-Connections use the exact F32 `mat_batch_f16_rows`.
   - **Exact F32 for MoE**: Dense models use BF16 (`vdpbf16ps`), about 1.6× faster than F32. In MoE models small rounding errors grew from token to token (about 20–30% logit error after 64 tokens on Qwen4-35B), so their matrices are marked `exact` and stay in F32: batch results match token-by-token results to about 1e-5, and greedy `--mtp` / `--dflash` text matched plain decoding in our tests.
   - **Sequential Decode Kernels (`matvec_seq`)**: `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` weights are read as one stream per thread with a 2 KB prefetch, reaching about 48 of the ~50 GB/s a Ryzen 7 9700X can read.
   - **Work Claiming**: Matrix phases are cut into 4 slices per thread that threads claim as they become free, so a slow core no longer holds up every barrier.
   - **Fine-Grained Row-Parallel MoE Verify (`bt <= 8`)**: Splits every active expert across all threads (32-row chunks for Gate/Up + disjoint columns for Down), eliminating load imbalance on small speculative verify batches!
   - **AVX2 Batch Kernel**: CPUs without `vdpbf16ps` dequantize to F32 once per 64 tokens and run a 3-row × 4-token FMA kernel. The choice follows `--march` automatically, and batch results match token-by-token results to about 1e-6.
   - **ARM64 Integer Kernels (`src/int_kernels.lane`)**: `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` / `IQ4_XS` weights are multiplied as 8-bit integers with `sdot` and `smmla`, without widening them to F32. The input is rounded to 16 bits per 256 values and split into two bytes, which changes the logits of dense models by 0.01–0.02%. MoE models amplify such errors (to 1–7% on Qwen3.6, 5–30% on Qwen4), so their matrices, marked `exact`, use 23 bits in three bytes: the logits then match F32 to about 0.0005%. `tests/int_check.lane` checks single products, `tests/logit_check.lane` whole models.
3. **Dual Speculative Decoding Backends (`v0.7`–`v0.8`)**:
   - **Native MTP (`--mtp [sidecar.gguf]`)**: Auto-loads built-in `blk.40` (Qwen4 `Q5_K` / Qwen3.6 `Q8_0`) or external sidecar GGUF, with on-the-fly 2×-faster `Q4_1_LANE` draft `lm_head` + logit-margin confidence early-stop.
   - **DFlash2 Block-Diffusion (`--dflash <dflash.gguf>`)**: 5-layer dense drafter (`dflash-Qwen4-35B-A3B-Q8_0.gguf`) with target-layer feature tapping (`[20,24,28,32,36]`), <1 ms KV injection, pre/post local dynamic depthwise convolutions, rank-256 predecessor/successor candidate selector lattice walk, and `p_min` early-stop (`--dflash-pmin`).
   - **Exact Hybrid State Rollback**: Parallel 12-thread snapshots of Gated DeltaNet `ssm_h_state`, `ssm_conv_state`, PLE `ple_conv_state`, and token history for 100% lossless greedy & Leviathan rejection sampling (including multi-turn `--chat`).

4. **Built-in OpenAI-Compatible HTTP/1.1 + SSE Server & Web UI (`v0.9`)**:
   - Zero-dependency Winsock2 (`-l ws2_32`) / POSIX sockets server (`--serve [--port 8080] [--host 0.0.0.0]`).
   - Full `POST /v1/chat/completions` (`stream: true` UTF-8-safe SSE & JSON), `GET /v1/models`, `GET /health`, CORS headers, and **multi-turn KV/SSM/MTP Prefix Cache** (reuses cached prefix tokens automatically across turns!).
   - Built-in dark-mode Web Chat UI at `http://127.0.0.1:8080/` with live SSE streaming, `<think>` accordion, code blocks, and real-time `tok/s` meter.

## Quick Start

### Prerequisites
- Clone [`lane`](https://github.com/hiroog/lane) next to `lane-llm` (so `..\lane\std` is available) and build/copy `lanec` into `bin\lanec.exe` (Windows) or `bin/lanec` (Linux/macOS).
- Download any GGUF model (e.g. `Qwen4-35B-A3B-UD-Q4_K_M`, `Qwen3.6-35B-A3B`, `Qwen3.5`, or `Qwen3`) into `models\`.

### Windows (PowerShell)

```powershell
# Build with standalone zero-Python lanec (Zen 5 AVX-512 + BF16 + Winsock2)
# Use `.\build.cmd x86-64-v3` for AVX2 CPUs (e.g. Zen 2 / Zen 3 / Intel Haswell+)
.\build.cmd

# On an NVIDIA or AMD GPU
.\bin\lane-llm.exe --gguf .\models\Qwen3-4B-Q4_K_M.gguf --gpu --chat

# Launch OpenAI-compatible API Server + Built-in Web Chat UI with Qwen4-35B-A3B + MTP!
.\bin\lane-llm.exe --gguf .\models\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --mtp --threads 12 --serve --port 8080
# -> Open http://127.0.0.1:8080/ in your browser, OR connect Open WebUI / Cline / OpenAI SDK to http://127.0.0.1:8080/v1

# Qwen4-35B-A3B + Built-in MTP CLI Chat (fastest on CPU — up to 24.0 tok/s!)
.\bin\lane-llm.exe --gguf .\models\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --mtp --threads 12 --chat

# Qwen4-35B-A3B + DFlash2 Block-Diffusion Drafter (53 ms startup, 1-pass 8-tok draft!)
.\bin\lane-llm.exe --gguf .\models\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --dflash .\models\dflash-Qwen4-35B-A3B-Q8_0.gguf --threads 12 --chat
```

### Linux / macOS

Tested on Ubuntu 24.04 with clang 20 (`sudo apt install clang-20`). `lanec` calls `clang`, so make sure a command with that name is on your `PATH`. Zen 5 needs clang 19 or newer. On ARM64, clang 18 is enough, but `lanec` must come from hiroog/lane#13 or later.

```bash
# Build lanec once with the Python version of the compiler (needs python3)
mkdir -p bin
python3 ../lane/bin/lane build ../lane/lanec/main.lane -o bin/lanec

# `native` selects BF16 by itself with lanec from hiroog/lane#8 or later; use `--march znver5` with older ones
./bin/lanec build src/main.lane --std-dir ../lane/std --march native -o bin/lane-llm
./bin/lane-llm --gguf ./models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --mtp --threads 16 --serve --port 8080   # --threads = physical cores

# Optional: kernels for --gpu, kept next to the executable (needs lanec from hiroog/lane#16 or later). The first is for NVIDIA, the second for AMD
./bin/lanec build src/gpu_kernels.lane --std-dir ../lane/std --target nvptx64-nvidia-cuda -o bin/lane-llm-gpu.ptx
./bin/lanec build src/gpu_kernels.lane --std-dir ../lane/std --target amdgcn-amd-amdhsa -o bin/lane-llm-gpu.ll
```

## License

MIT License — see [LICENSE](LICENSE).
