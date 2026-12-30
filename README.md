# lane-llm (v0.7)

**100% Pure-Lane High-Performance Local LLM Inference Engine** — zero Python runtime, zero C++, zero external ML dependencies, compiled directly to a single native AVX-512 / Zen 5 executable by the standalone self-hosted [`lanec`](../lane) compiler in **2 seconds**.

Runs the full Qwen family — from **Qwen3-0.6B** all the way up to **35B-parameter Sparse MoE Qwen3.6-35B-A3B** and **32.8 GB multi-shard Qwen4-35B-A3B (`qwen4exp`)** — **100% on CPU**, now with **Native Multi-Token Prediction (MTP) Speculative Decoding** breaking through the DDR5 memory-bandwidth wall (**22.8–25.8 tok/s** on 35B models, equivalent to **72 GB/s** DDR5)!

## Benchmarks (Ryzen 7 9700X 8C/16T Zen 5, 128 GB DDR5 — CPU Only)

### Standard Prefill & Decode

| Model | Architecture | Quant | Active Size | Init (`mmap`) | **128-tok Batch Prefill** | **128-tok Decode** | Eff. DDR5 BW |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-0.6B** | Dense GQA | `Q4_1` (12T) | 372 MB | 114 ms | **410.4 tok/s** | **108.9 tok/s** | 40.6 GB/s |
| **Qwen3-4B** | Dense GQA | `Q4_K_M` | 2,487 MB | 18 ms | — | **16.1 tok/s** | 40.1 GB/s |
| **Qwen3-8B** | Dense GQA | `Q4_K_M` (12T) | 4,734 MB | 22 ms | **43.5 tok/s** | **8.5 tok/s** | 40.2 GB/s |
| **Qwen3.5-0.8B** | Hybrid SSM+Attn | `Q4_K_M` | 510 MB | 11 ms | — | **81.4 tok/s** | 41.5 GB/s |
| **Qwen3.5-2B** | Hybrid SSM+Attn | `Q4_K_M` | 1,210 MB | 14 ms | — | **29.8 tok/s** | 36.1 GB/s |
| **Qwen3.5-4B** | Hybrid SSM+Attn | `Q4_K_M` (12T) | 2,608 MB | 18 ms | **96.4 tok/s** | **14.9 tok/s** | 38.9 GB/s |
| **Qwen3.5-9B** | Hybrid SSM+Attn | `Q4_K_M` | 5,280 MB | 24 ms | — | **7.8 tok/s** | 41.2 GB/s |
| **Qwen3.6-35B-A3B** | Hybrid SSM+MoE (256E top-8) | `UD-Q4_K_M` (12T) | 2,618 MB | 46 ms | **82.2 tok/s** | **15.4 tok/s** | 40.6 GB/s |
| **Qwen4-35B-A3B** | **HC-4 + PLE N-Gram + SSM + MoE** | **`UD-Q4_K_M` (`IQ4_XS`/`IQ4_NL`)** (12T) | **3,152 MB** | **46.3 ms** | **71.9 tok/s** | **13.4 tok/s** | **42.1 GB/s** |

### Native MTP Speculative Decoding (`--mtp`, 12T, Adaptive `K=4`)

| Model | Workload | Baseline Decode | **MTP Decode** | **Speedup** | Tokens / Step | Draft Hit Rate | Eff. DDR5 BW |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B** (`UD-Q4_K_M`) | Python Code (256 tok) | 13.0 tok/s | **22.8 tok/s** (43.8 ms/tok) | **1.75×** | **3.59** | **81.1%** | **71.9 GB/s** |
| **Qwen4-35B-A3B** (`mtp-Q8_0` sidecar) | Mixed Prose + Code | 13.0 tok/s | **18.9 tok/s** (53.0 ms/tok) | **1.45×** | **2.94** | **65.4%** | **59.6 GB/s** |
| **Qwen3.6-35B-A3B** (`UD-Q4_K_M`) | Python Code (160 tok) | 15.4 tok/s | **25.8 tok/s** (38.7 ms/tok) | **1.68×** | **3.88** | **81.5%** | **67.6 GB/s** |

## Architecture & Highlights

1. **Zero-Copy Multi-Shard GGUF v2/v3 & Safetensors Loader**:
   - Supports `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, and `IQ4_XS` directly off `mmap` with automatic multi-shard discovery (`-00001-of-0000N.gguf` → maps all shards into a unified tensor table in ~46 ms).
   - Built-in GPT-2 Byte-Level BPE tokenizer loaded directly from GGUF metadata with lossless Japanese/English UTF-8 console I/O.
2. **Zen 5 AVX-512 / BF16 Turbo Kernels**:
   - **Turbo Prefill & Verify (`vdpbf16ps`)**: On-the-fly super-block dequantization (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q8_0`) into L1-resident BF16 paired with 16/8/5/4/3/2-token `dot_bf16` super-kernels + exact F32 AVX-512 `mat_batch_f16_rows` for F16 Hyper-Connections.
   - **2-Row/4-Row Decode GEMV**: Saturates DDR5 memory bandwidth (`40–42 GB/s`) with `vgatherdps` `IQ4_NL`/`IQ4_XS` lookup and zero-wakeup lock-free spin barriers.
3. **Native MTP Speculative Decoding (`v0.7`)**:
   - Auto-loads built-in `blk.40` MTP head from Qwen4 (`Q5_K`) & Qwen3.6 (`Q8_0`) GGUFs, or optional external MTP sidecar via `--mtp <mtp.gguf>`.
   - **Exact Hybrid State Checkpointing & Rollback**: Per-token parallel snapshots of Gated DeltaNet `ssm_h_state`, `ssm_conv_state`, PLE `ple_conv_state`, and token history for 100% lossless greedy & Leviathan rejection sampling (including multi-turn `--chat`).
   - **2× Faster Draft Head + Adaptive Confidence Early-Stop**: On-the-fly `Q4_1_LANE` draft `lm_head` (~80 ms init) cuts draft latency in half while keeping exact target `lm_head` verification; logit-margin early-stop avoids wasted drafts on high-entropy prose.

## Quick Start (Windows)

```powershell
# Build with standalone zero-Python lanec (Zen 5 AVX-512 + BF16)
.\bin\lanec.exe build src\main.lane --std-dir ..\lane\std --march znver5 -o bin\lane-llm.exe

# Interactive multi-turn UTF-8 chat on Qwen4-35B-A3B with built-in MTP!
.\bin\lane-llm.exe --gguf C:\Users\agent6rou\agproject\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --mtp --threads 12 --chat

# Or use the external Q8_0 MTP sidecar file!
.\bin\lane-llm.exe --gguf C:\Users\agent6rou\agproject\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --mtp C:\Users\agent6rou\agproject\mtp-Qwen4-35B-A3B-Q8_0.gguf --threads 12 --chat

# Run Qwen3.6-35B-A3B with built-in MTP (up to 25.8 tok/s on CPU!)
.\bin\lane-llm.exe --gguf C:\Users\agent6rou\agproject\Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --mtp --threads 12 --chat
```
