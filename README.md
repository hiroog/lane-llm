# lane-llm

**100% Pure-Lane High-Performance Local LLM Inference Engine** — zero Python, zero C++, zero external ML dependencies, built in **23 ms** by the standalone self-hosted [`lanec`](../lane) compiler.

## Benchmarks (Ryzen 7 9700X, CPU Only — Qwen3-0.6B)

| Precision | Active Size | Init + On-the-Fly Quant | **128-tok Batch Prefill (tile=8)** | **128-tok Decode** | Eff. DDR5 BW |
| :--- | ---: | :--- | ---: | ---: | ---: |
| **`--bf16` (8T)** | 1,192 MB | `mmap` **15.6 ms** | **353.4 tok/s** (362 ms) | **39.5 tok/s** (25.3 ms/tok) | **47.1 GB/s** |
| **`--q8` (8T)** | 633 MB | quant **169 ms** | **505.7 tok/s** (253 ms) | **71.8 tok/s** (13.9 ms/tok) | **45.4 GB/s** |
| **`--q4` (12T)** | 372 MB | quant **114 ms** | **410.4 tok/s** (312 ms) | **108.9 tok/s** (9.18 ms/tok) | **40.6 GB/s** |

## Goals & Architecture

1. **Zero-Dependency Native Inference**: Compiles directly to a single native executable via `lanec` (~3 ms frontend).
2. **Dynamic Model Config & Universal Format Support**:
   - **Native GGUF v2/v3** zero-copy `mmap` loader (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q4_K` + embedded BPE tokenizer!)
   - **Native Safetensors + `config.json`** zero-copy `mmap` loader (any hidden size / layer count / GQA / vocab size — zero hardcoded dimensions!)
3. **CPU-First Extreme Performance (AVX-512 / AVX2 Portable SIMD)**:
   - **Batch Prefill GEMM** (`dot_bf16` / `vdpbf16ps` multi-token tiled matmul — turns prompt prefill from memory-bound to 4+ TFLOP/s compute-bound!)
   - **Multi-Precision Decode GEMV**: `BF16` (`vdpbf16ps`), `Q8_0` (near-lossless 2× speedup), `Q4_0` / `Q4_1` (3×+ speedup)
   - **Lock-Free Spin-Barrier Threading** (1 OS wakeup per token across all layers!)
4. **Future-Proof Multi-Architecture Roadmap**:
   - **v0.1**: Dynamic Transformer (`Qwen3`, `Qwen2.5`, `LLaMA-3`) + Batch Prefill GEMM + `Q4_1`/`Q8_0`/`BF16` + Native GGUF v3 + Multi-Turn UTF-8 Interactive Chat (`--chat`)
   - **v0.2**: Full `Q4_K_M` / `Q6_K` GGUF super-block kernels + OpenAI-compatible HTTP server (`--serve`)
   - **v0.3**: **Hybrid Linear-Attention + MoE (`Qwen3.5` / `Qwen4-35B-A3B`)**: Gated DeltaNet state-matrix recurrence + Sparse Top-K MoE + N-gram Engram RAM lookup + Multi-Token Prediction (MTP) speculative decode!

## Quick Start (Windows)

```powershell
# Build with zero-Python standalone lanec
.\build.cmd

# Run Japanese prompt (Batch Prefill + Q4_1 / Q8_0 / BF16)
.\bin\lane-llm.exe --model ..\lane\examples\qwen3\models --q4
.\bin\lane-llm.exe --model ..\lane\examples\qwen3\models --q8
.\bin\lane-llm.exe --model ..\lane\examples\qwen3\models --bf16

# Interactive multi-turn UTF-8 Japanese/English chat!
.\bin\lane-llm.exe --model ..\lane\examples\qwen3\models --q4 --chat

# Load a GGUF v3 model directly (single file, zero conversion!)
.\bin\lane-llm.exe --gguf path\to\model.gguf --chat
```
