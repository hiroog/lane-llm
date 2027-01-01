# lane-llm Architecture & Module Map

```
lane-llm/
  src/
    mmap.lane          # Cross-platform zero-copy file mapping (Win32 MapViewOfFile / POSIX mmap)
    config.lane        # Dynamic ModelConfig + JSON config.json parser (supports any Qwen3/Qwen2.5/LLaMA size!)
    gguf.lane          # Native GGUF v2/v3 parser (metadata KV, tensor index, embedded BPE vocab/merges)
    safetensors.lane   # Zero-copy Safetensors loader binding arbitrary-depth dynamic model layers
    tokenizer.lane     # Unified UTF-8 BPE tokenizer (loads from GGUF metadata OR compact LTKN binary)
    quant.lane         # Cache-aligned Q8_0 (1.06 B/w) + Asymmetric Q4_1 (0.625 B/w) + GGUF Q4_0/Q8_0 kernels
    kernels.lane       # AVX-512/AVX2 Batch Prefill GEMM (dot_bf16) + Multi-Precision Decode GEMV + SpinBarrier
    transformer.lane   # Dynamic Transformer execution engine (RMSNorm, QK-Norm, RoPE, GQA, SwiGLU, KV cache)
    gpu_model.lane     # NVIDIA / AMD GPU engine (--gpu): uploads the weights and starts the kernels
    gpu_kernels.lane   # The kernels themselves, built separately into bin/lane-llm-gpu.ptx (NVIDIA) and .ll (AMD)
    sampler.lane       # Greedy / Temperature / Top-K / Top-P / Repetition Penalty sampler
    main.lane          # CLI: single-shot, --chat (UTF-8 ReadConsoleW multi-turn!), --bench, --gguf/--model
  tests/
    test_gguf.py       # Generates synthetic GGUF v3 files (BF16/Q8_0/Q4_0 + vocab) and verifies Pure-Lane loader
    gpu_check.lane     # Compares GPU logits with the CPU engine on a real model
```

## Key Design Decisions

1. **Zero Hardcoded Dimensions**:
   - Every buffer, loop bound, KV-cache stride, and weight matrix shape is driven by `ModelConfig` (`dim`, `n_layers`, `n_heads`, `n_kv_heads`, `head_dim`, `ffn_dim`, `vocab_size`, `rms_eps`, `rope_theta`, `has_qk_norm`, `has_qkv_bias`, `rope_neox`).
   - Adding Qwen3-1.7B, Qwen3-4B, Qwen3-8B, or Llama-3 requires **zero recompilation**!
2. **True Batch Prefill GEMM (Multi-Token Parallelism)**:
   - During prompt prefill (`seq_len = B` tokens), instead of running `B` sequential GEMVs (memory-bound at ~50–150 tok/s), `lane-llm` packs `[B, in_dim]` activations and computes **`[B, out_dim] = [B, in_dim] × W^T`** in tiled `dot_bf16` (`vdpbf16ps`) / Q4/Q8 batches across all threads!
   - `mat_batch_gemm` (9+ tokens) and `mat_batch_small` (2–8 tokens) run in BF16 for dense models and in F32 when `WeightMat.exact` is set, which the GGUF loader does for MoE models.
   - Without a BF16 dot instruction (AVX2 builds, detected by `has_bf16_dot()` in `quant.lane`), `mat_batch_quant_f32` does the same in F32 and the BF16 activation copies are skipped.
   - Weight reads are amortized `B`-fold across prompt tokens -> **5x–15x faster Prefill (500–1,500+ tok/s on 0.6B!)**!
   - Matrix phases are claimed slice by slice (`claim_slice` on the `SpinBarrier`, reset at every barrier) instead of being split evenly between threads.
3. **Multi-Precision Weights (`WeightMat` tagged descriptor)**:
   - Uniform `WeightMat { kind: WeightKind, data: *const u8, rows: u64, cols: u64 }` supports:
     - `BF16` (direct safetensors/GGUF `vdpbf16ps`)
     - `Q8_0` (near-lossless 8-bit symmetric, 32-group, 64B-aligned: `in_dim + in_dim/16` bytes/row -> **~75+ tok/s** with virtually zero quality loss!)
     - `Q4_1` (asymmetric 4-bit, 32-group, 64B-aligned -> **~115+ tok/s**!)
     - `GGUF_Q4_0` & `GGUF_Q8_0` (standard llama.cpp block layout directly mmapped with zero conversion!)
4. **Windows Native UTF-8 Interactive Chat**:
   - Uses Win32 `ReadConsoleW` + `WideCharToMultiByte(CP_UTF8)` on Windows (and `fgets` on POSIX) so users can type Japanese directly in PowerShell with zero CP932 mojibake, keeping the live KV cache across turns!
5. **GPU Engine (`--gpu`)**:
   - NVIDIA and AMD share all code: `--gpu` takes the first NVIDIA GPU, or else the first AMD GPU, and loads the kernel file for it. The AMD driver compiles the kernels at every start (about 1 second).
   - `transformer_forward_batch` hands over to `gpu_model_forward` when `RunState.gpu` is set, so the CLI, chat and server need no GPU code of their own. The CPU only looks up embeddings and samples.
   - One token (`gemv`): each work-item keeps 32 inputs in registers and reads the matching weights of 16 rows, so neighbouring work-items read neighbouring bytes. The largest matrix reaches about 400 of the RTX 5060 Ti's 448 GB/s.
   - Every kernel start costs several microseconds, so one layer uses only 6 starts per token: Q/K/V share one, gate/up share one, and RMSNorm, SwiGLU and the end of the softmax run on the input side of the next `gemv`.
   - Prompts (`gemm`): up to 512 tokens at once; weights are decoded into group-shared memory once per 64 tokens.
   - Attention answers 8 queries per group so that heads sharing K/V read the cache once, and uses a running softmax, so the context length is limited only by GPU memory.
   - Q6_K blocks are rearranged while uploading into the nibble order of Q4_K, aligned to 16 bytes.
