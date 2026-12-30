"""End-to-end test for lane-llm's native 100% Pure-Lane GGUF v3 loader (BF16, Q8_0, Q4_0 + embedded vocab)."""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_kv_u32(k: str, v: int) -> bytes:
    return pack_str(k) + struct.pack("<II", GGUF_TYPE_UINT32, v)


def pack_kv_f32(k: str, v: float) -> bytes:
    return pack_str(k) + struct.pack("<If", GGUF_TYPE_FLOAT32, v)


def pack_kv_str(k: str, v: str) -> bytes:
    return pack_str(k) + struct.pack("<I", GGUF_TYPE_STRING) + pack_str(v)


def pack_kv_str_array(k: str, items: list[str]) -> bytes:
    out = bytearray()
    out.extend(pack_str(k))
    out.extend(struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, len(items)))
    for s in items:
        out.extend(pack_str(s))
    return bytes(out)


def f32_to_bf16_bytes(val: float) -> bytes:
    u = struct.unpack("<I", struct.pack("<f", val))[0]
    return struct.pack("<H", (u >> 16) & 0xFFFF)


def f32_to_f16_bytes(val: float) -> bytes:
    return struct.pack("<e", val)


def make_tensor_bytes(ggml_type: int, rows: int, cols: int, val: float = 0.05) -> bytes:
    if ggml_type == GGML_TYPE_F32:
        return struct.pack("<f", val) * (rows * cols)
    if ggml_type == GGML_TYPE_BF16:
        return f32_to_bf16_bytes(val) * (rows * cols)
    if ggml_type == GGML_TYPE_Q8_0:
        # 34 bytes per 32 weights: f16 scale + 32 x i8
        blk = f32_to_f16_bytes(val) + bytes([1] * 32)
        return blk * (rows * (cols // 32))
    if ggml_type == GGML_TYPE_Q4_0:
        # 18 bytes per 32 weights: f16 scale + 16 x (q0|q1<<4) where q=9 => (9-8)=+1
        blk = f32_to_f16_bytes(val) + bytes([0x99] * 16)
        return blk * (rows * (cols // 32))
    raise ValueError(ggml_type)


def build_synthetic_gguf(path: Path, weight_type: int) -> None:
    vocab = [f"tok{i}" for i in range(64)]
    dim = 64
    n_layers = 2
    n_heads = 2
    n_kv = 2
    head_dim = 32
    ffn = 128

    kvs = [
        pack_kv_str("general.architecture", "qwen3"),
        pack_kv_u32("general.alignment", 32),
        pack_kv_u32("qwen3.block_count", n_layers),
        pack_kv_u32("qwen3.embedding_length", dim),
        pack_kv_u32("qwen3.attention.head_count", n_heads),
        pack_kv_u32("qwen3.attention.head_count_kv", n_kv),
        pack_kv_u32("qwen3.attention.key_length", head_dim),
        pack_kv_u32("qwen3.feed_forward_length", ffn),
        pack_kv_f32("qwen3.rope.freq_base", 1000000.0),
        pack_kv_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6),
        pack_kv_u32("tokenizer.ggml.bos_token_id", 0),
        pack_kv_u32("tokenizer.ggml.eos_token_id", 1),
        pack_kv_str_array("tokenizer.ggml.tokens", vocab),
    ]

    tensors: list[tuple[str, list[int], int, bytes]] = [
        ("token_embd.weight", [dim, len(vocab)], GGML_TYPE_BF16, make_tensor_bytes(GGML_TYPE_BF16, len(vocab), dim, 0.1)),
        ("output.weight", [dim, len(vocab)], weight_type, make_tensor_bytes(weight_type, len(vocab), dim, 0.05)),
        ("output_norm.weight", [dim], GGML_TYPE_F32, make_tensor_bytes(GGML_TYPE_F32, 1, dim, 1.0)),
    ]
    for l in range(n_layers):
        tensors.extend([
            (f"blk.{l}.attn_norm.weight", [dim], GGML_TYPE_F32, make_tensor_bytes(GGML_TYPE_F32, 1, dim, 1.0)),
            (f"blk.{l}.ffn_norm.weight", [dim], GGML_TYPE_F32, make_tensor_bytes(GGML_TYPE_F32, 1, dim, 1.0)),
            (f"blk.{l}.attn_q_norm.weight", [head_dim], GGML_TYPE_F32, make_tensor_bytes(GGML_TYPE_F32, 1, head_dim, 1.0)),
            (f"blk.{l}.attn_k_norm.weight", [head_dim], GGML_TYPE_F32, make_tensor_bytes(GGML_TYPE_F32, 1, head_dim, 1.0)),
            (f"blk.{l}.attn_q.weight", [dim, dim], weight_type, make_tensor_bytes(weight_type, dim, dim, 0.02)),
            (f"blk.{l}.attn_k.weight", [dim, dim], weight_type, make_tensor_bytes(weight_type, dim, dim, 0.02)),
            (f"blk.{l}.attn_v.weight", [dim, dim], weight_type, make_tensor_bytes(weight_type, dim, dim, 0.02)),
            (f"blk.{l}.attn_output.weight", [dim, dim], weight_type, make_tensor_bytes(weight_type, dim, dim, 0.02)),
            (f"blk.{l}.ffn_gate.weight", [dim, ffn], weight_type, make_tensor_bytes(weight_type, ffn, dim, 0.02)),
            (f"blk.{l}.ffn_up.weight", [dim, ffn], weight_type, make_tensor_bytes(weight_type, ffn, dim, 0.02)),
            (f"blk.{l}.ffn_down.weight", [ffn, dim], weight_type, make_tensor_bytes(weight_type, dim, ffn, 0.02)),
        ])

    out = bytearray()
    out.extend(b"GGUF")
    out.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for kv in kvs:
        out.extend(kv)

    # Align each tensor to 32 bytes inside the data blob
    data_blob = bytearray()
    for name, dims, gty, raw in tensors:
        rem = len(data_blob) % 32
        if rem:
            data_blob.extend(b"\x00" * (32 - rem))
        off = len(data_blob)
        data_blob.extend(raw)
        out.extend(pack_str(name))
        out.extend(struct.pack("<I", len(dims)))
        for d in dims:
            out.extend(struct.pack("<Q", d))
        out.extend(struct.pack("<IQ", gty, off))

    rem = len(out) % 32
    if rem:
        out.extend(b"\x00" * (32 - rem))
    out.extend(data_blob)
    path.write_bytes(out)


def main() -> None:
    exe = Path(__file__).resolve().parent.parent / "bin" / "lane-llm.exe"
    if not exe.is_file():
        exe = exe.with_suffix("")
    with tempfile.TemporaryDirectory() as td:
        for label, gty in [("BF16", GGML_TYPE_BF16), ("GGUF_Q8_0", GGML_TYPE_Q8_0), ("GGUF_Q4_0", GGML_TYPE_Q4_0)]:
            gpath = Path(td) / f"tiny_{label}.gguf"
            build_synthetic_gguf(gpath, gty)
            r = subprocess.run([str(exe), "--gguf", str(gpath), "--gguf-info"], capture_output=True, text=True)
            assert r.returncode == 0, f"{label} failed: {r.stdout}\n{r.stderr}"
            assert "GGUF forward OK" in r.stdout, f"{label} unexpected output: {r.stdout}"
            assert label in r.stdout, f"{label} type not reported: {r.stdout}"
            print(f"PASS GGUF v3 ({label:9s}): {r.stdout.strip().splitlines()[-1]}")


if __name__ == "__main__":
    main()
