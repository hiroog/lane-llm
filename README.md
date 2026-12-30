# lane-llm (v0.6)

**100% Pure-Lane High-Performance Local LLM Inference Engine** — zero Python runtime, zero C++, zero external ML dependencies, compiled directly to a single native AVX-512 / Zen 5 executable by the standalone self-hosted [`lanec`](../lane) compiler in **1.5 seconds**.

Runs the full Qwen family — from **Qwen3-0.6B** all the way up to **35B-parameter Sparse MoE Qwen3.6-35B-A3B** and **32.8 GB multi-shard Qwen4-35B-A3B (`qwen4exp`)** — **100% on CPU** at DDR5 memory-bandwidth saturation (~40–47 GB/s)!

## Benchmarks (Ryzen 7 9700X 8C/16T Zen 5, 128 GB DDR5 — CPU Only)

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
| **Qwen4-35B-A3B** | **HC-4 + PLE N-Gram + SSM + MoE** | **`UD-Q4_K_M` (`IQ4_XS`/`IQ4_NL`)** (12T) | **3,152 MB** | **54.7 ms** | **68.3 tok/s** | **13.4 tok/s** | **42.1 GB/s** |

## Architecture & Highlights

1. **Zero-Copy Multi-Shard GGUF v2/v3 & Safetensors Loader**:
   - Supports `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, **`IQ4_NL`**, and **`IQ4_XS`** directly off `mmap` with automatic multi-shard discovery (`-00001-of-0000N.gguf` → maps all shards into a unified tensor table in ~55 ms).
   - Built-in GPT-2 Byte-Level BPE tokenizer loaded directly from GGUF metadata (`tokens`, `merges`, `token_type`) with lossless Japanese/English UTF-8 console I/O.
2. **Zen 5 AVX-512 / BF16 Turbo Kernels**:
   - **Turbo Prefill (`vdpbf16ps`)**: On-the-fly super-block dequantization (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q8_0`) into L1-resident BF16 paired with 16/8/4/2-token `dot_bf16` super-kernels (`2.2–2.4×` faster prefill).
   - **2-Row/4-Row Decode GEMV**: Saturates DDR5 memory bandwidth (`40–42 GB/s`) with `vpgatherdd`/`vgatherdps` `IQ4_NL`/`IQ4_XS` lookup, K-quant bit-unpacking, and zero-wakeup lock-free spin barriers.
   - **Expert-Parallel Work-Stealing MoE Prefill**: Groups tokens by routed expert across 64-token tiles and dynamically steals experts across threads with atomic counters.
3. **Full Multi-Generation Model Support**:
   - **Dense Transformers**: `Qwen3`, `Qwen2.5`, `LLaMA-3` (GQA, QK-Norm, NeoX/interleaved RoPE).
   - **Hybrid Linear-Attention (`Qwen3.5` / `Qwen3.6-35B-A3B`)**: 1-pass 8-register AVX-512 Gated DeltaNet SSM + Gated Partial-RoPE Attention + 256-Expert Top-8 Sparse MoE + Shared Expert.
   - **Next-Gen `Qwen4-35B-A3B` (`qwen4exp`)**:
     - **4-Lane Hyper-Connections (HC=4)** residual stream mixing before Attention/SSM, MoE, and output head.
     - **Per-Layer N-Gram Embedding (PLE)** (`blk.1`): 16-head bigram/trigram XOR hash lookup into the 10.7 GB `IQ4_NL` shard-2 embedding table + grouped RMSNorm + signed-sqrt sigmoid gate + dilated causal depthwise Conv1d (`k=4, d=3`).
     - **Fused `attn_qkv_gate` / `ssm_beta_alpha`** projections with Sigmoid DeltaNet output gating.

## Quick Start (Windows)

```powershell
# Build with standalone zero-Python lanec (Zen 5 AVX-512 + BF16)
.\bin\lanec.exe build src\main.lane --std-dir ..\lane\std --march znver5 -o bin\lane-llm.exe

# Interactive multi-turn UTF-8 Japanese/English chat on Qwen4-35B-A3B!
.\bin\lane-llm.exe --gguf C:\Users\agent6rou\agproject\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --threads 12 --chat

# Standardized 128-tok Prefill + 128-tok Decode benchmark
.\bin\lane-llm.exe --gguf C:\Users\agent6rou\agproject\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --threads 12 --bench

# Verify all quantization kernels (Q4_0/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS) & BPE tokenizer
python tests\test_gguf.py
```
