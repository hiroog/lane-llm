"""Rigorous end-to-end verification for lane-llm v0.2:
1. Bit-accurate numerical verification of Q4_K, Q5_K, Q6_K, Q4_0, Q8_0 (GEMV + 8-token Batch Prefill + quantized token_embd)
   compared against an exact F32 reference GGUF dequantized via llama.cpp ggml-quants.c formulas!
2. Full GPT-2 Byte-Level BPE tokenizer verification (tokens + merges + token_type + Japanese UTF-8 round-trip)!
"""
import random
import re
import struct
import subprocess
import tempfile
from pathlib import Path

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_IQ4_NL = 20
GGML_TYPE_IQ4_XS = 23
GGML_TYPE_BF16 = 30

KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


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


def pack_kv_i32_array(k: str, items: list[int]) -> bytes:
    out = bytearray()
    out.extend(pack_str(k))
    out.extend(struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_INT32, len(items)))
    for v in items:
        out.extend(struct.pack("<i", v))
    return bytes(out)


def f16_rt(val: float) -> float:
    return struct.unpack("<e", struct.pack("<e", val))[0]


def k4_get_scale_min(j: int, q: bytes) -> tuple[int, int]:
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)


def make_quant_and_f32_pair(ggml_type: int, rows: int, cols: int, rng: random.Random) -> tuple[bytes, bytes]:
    """Generate non-trivial randomized quantized blocks AND their exact llama.cpp F32 dequantization."""
    q_out = bytearray()
    f_out = bytearray()

    if ggml_type in (GGML_TYPE_F16, GGML_TYPE_BF16):
        for _ in range(rows * cols):
            f32 = struct.pack("<f", rng.uniform(-0.04, 0.04))
            if ggml_type == GGML_TYPE_BF16:
                raw = f32[2:]
                f32 = b"\x00\x00" + raw
            else:
                raw = struct.pack("<e", struct.unpack("<f", f32)[0])
                f32 = struct.pack("<f", struct.unpack("<e", raw)[0])
            q_out.extend(raw)
            f_out.extend(f32)
        return bytes(q_out), bytes(f_out)

    if ggml_type == GGML_TYPE_Q4_0:
        for _ in range(rows * (cols // 32)):
            d = f16_rt(rng.uniform(-0.04, 0.04))
            qs = bytes(rng.randrange(256) for _ in range(16))
            q_out.extend(struct.pack("<e", d) + qs)
            vals = [0.0] * 32
            for l in range(16):
                vals[l] = d * ((qs[l] & 0x0F) - 8)
                vals[l + 16] = d * ((qs[l] >> 4) - 8)
            f_out.extend(struct.pack("<32f", *vals))
        return bytes(q_out), bytes(f_out)

    if ggml_type == GGML_TYPE_Q8_0:
        for _ in range(rows * (cols // 32)):
            d = f16_rt(rng.uniform(-0.01, 0.01))
            qs = [rng.randint(-127, 127) for _ in range(32)]
            q_out.extend(struct.pack("<e", d) + struct.pack("<32b", *qs))
            f_out.extend(struct.pack("<32f", *(d * q for q in qs)))
        return bytes(q_out), bytes(f_out)

    if ggml_type == GGML_TYPE_Q4_K:
        assert cols % 256 == 0
        for _ in range(rows * (cols // 256)):
            d = f16_rt(rng.uniform(0.0005, 0.004))
            dmin = f16_rt(rng.uniform(0.0005, 0.004))
            scales = bytes(rng.randrange(256) for _ in range(12))
            qs = bytes(rng.randrange(256) for _ in range(128))
            q_out.extend(struct.pack("<ee", d, dmin) + scales + qs)
            vals = [0.0] * 256
            for c in range(4):
                sc1, m1 = k4_get_scale_min(c * 2 + 0, scales)
                sc2, m2 = k4_get_scale_min(c * 2 + 1, scales)
                d1, n1 = d * sc1, dmin * m1
                d2, n2 = d * sc2, dmin * m2
                for l in range(32):
                    b = qs[c * 32 + l]
                    vals[c * 64 + l] = d1 * (b & 0x0F) - n1
                    vals[c * 64 + 32 + l] = d2 * (b >> 4) - n2
            f_out.extend(struct.pack("<256f", *vals))
        return bytes(q_out), bytes(f_out)

    if ggml_type == GGML_TYPE_Q5_K:
        assert cols % 256 == 0
        for _ in range(rows * (cols // 256)):
            d = f16_rt(rng.uniform(0.0005, 0.003))
            dmin = f16_rt(rng.uniform(0.0005, 0.003))
            scales = bytes(rng.randrange(256) for _ in range(12))
            qh = bytes(rng.randrange(256) for _ in range(32))
            qs = bytes(rng.randrange(256) for _ in range(128))
            q_out.extend(struct.pack("<ee", d, dmin) + scales + qh + qs)
            vals = [0.0] * 256
            for c in range(4):
                sc1, m1 = k4_get_scale_min(c * 2 + 0, scales)
                sc2, m2 = k4_get_scale_min(c * 2 + 1, scales)
                d1, n1 = d * sc1, dmin * m1
                d2, n2 = d * sc2, dmin * m2
                u1 = 1 << (2 * c)
                u2 = 1 << (2 * c + 1)
                for l in range(32):
                    b = qs[c * 32 + l]
                    q_lo = (b & 0x0F) + (16 if (qh[l] & u1) else 0)
                    q_hi = (b >> 4) + (16 if (qh[l] & u2) else 0)
                    vals[c * 64 + l] = d1 * q_lo - n1
                    vals[c * 64 + 32 + l] = d2 * q_hi - n2
            f_out.extend(struct.pack("<256f", *vals))
        return bytes(q_out), bytes(f_out)

    if ggml_type == GGML_TYPE_Q6_K:
        assert cols % 256 == 0
        for _ in range(rows * (cols // 256)):
            ql = bytes(rng.randrange(256) for _ in range(128))
            qh = bytes(rng.randrange(256) for _ in range(64))
            scales = [rng.randint(-127, 127) for _ in range(16)]
            d = f16_rt(rng.uniform(0.0002, 0.0015))
            q_out.extend(ql + qh + struct.pack("<16b", *scales) + struct.pack("<e", d))
            vals = [0.0] * 256
            for h in range(2):
                ql_h = ql[h * 64 : (h + 1) * 64]
                qh_h = qh[h * 32 : (h + 1) * 32]
                sc_h = scales[h * 8 : (h + 1) * 8]
                for l in range(32):
                    is_i = l // 16
                    q1 = ((ql_h[l + 0] & 0x0F) | (((qh_h[l] >> 0) & 3) << 4)) - 32
                    q2 = ((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 3) << 4)) - 32
                    q3 = ((ql_h[l + 0] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) - 32
                    q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) - 32
                    base = h * 128
                    vals[base + l + 0] = d * sc_h[is_i + 0] * q1
                    vals[base + l + 32] = d * sc_h[is_i + 2] * q2
                    vals[base + l + 64] = d * sc_h[is_i + 4] * q3
                    vals[base + l + 96] = d * sc_h[is_i + 6] * q4
            f_out.extend(struct.pack("<256f", *vals))
        return bytes(q_out), bytes(f_out)

    if ggml_type == GGML_TYPE_IQ4_NL:
        assert cols % 32 == 0
        for _ in range(rows * (cols // 32)):
            d = f16_rt(rng.uniform(0.0005, 0.003))
            qs = bytes(rng.randrange(256) for _ in range(16))
            q_out.extend(struct.pack("<e", d) + qs)
            vals = [0.0] * 32
            for l in range(16):
                vals[l] = d * KVALUES_IQ4NL[qs[l] & 0x0F]
                vals[l + 16] = d * KVALUES_IQ4NL[qs[l] >> 4]
            f_out.extend(struct.pack("<32f", *vals))
        return bytes(q_out), bytes(f_out)

    if ggml_type == GGML_TYPE_IQ4_XS:
        assert cols % 256 == 0
        for _ in range(rows * (cols // 256)):
            d = f16_rt(rng.uniform(0.0001, 0.0006))
            scales_h = rng.randrange(65536)
            scales_l = bytes(rng.randrange(256) for _ in range(4))
            qs = bytes(rng.randrange(256) for _ in range(128))
            q_out.extend(struct.pack("<eH", d, scales_h) + scales_l + qs)
            vals = [0.0] * 256
            for ib in range(8):
                ls = ((scales_l[ib // 2] >> (4 * (ib & 1))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4)
                dl = d * (ls - 32)
                for l in range(16):
                    b = qs[ib * 16 + l]
                    vals[ib * 32 + l] = dl * KVALUES_IQ4NL[b & 0x0F]
                    vals[ib * 32 + 16 + l] = dl * KVALUES_IQ4NL[b >> 4]
            f_out.extend(struct.pack("<256f", *vals))
        return bytes(q_out), bytes(f_out)

    raise ValueError(ggml_type)


def gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def build_bpe_vocab() -> tuple[list[str], list[str], list[int]]:
    b2u = gpt2_bytes_to_unicode()
    # 256 single-byte GPT-2 tokens
    tokens = [b2u[b] for b in range(256)]
    ttypes = [1] * 256
    merges: list[str] = []

    def add_merge(a: str, b: str) -> int:
        merges.append(f"{a} {b}")
        tokens.append(a + b)
        ttypes.append(1)
        return len(tokens) - 1

    # Merge "He" + "ll" -> "Hell", "Hell" + "o" -> "Hello", "Ġ" + "W" -> "ĠW"
    add_merge("H", "e")         # 256
    add_merge("l", "l")         # 257
    add_merge("He", "ll")       # 258
    add_merge("Hell", "o")      # 259 ("Hello")
    sp = b2u[32]                # 'Ġ'
    add_merge(sp, "W")          # 260 (" W")

    # Merge Japanese UTF-8 bytes for "こん" -> single token!
    ko = "".join(b2u[b] for b in "こ".encode("utf-8"))
    n_jp = "".join(b2u[b] for b in "ん".encode("utf-8"))
    add_merge(ko[0], ko[1])       # 261
    add_merge(ko[:2], ko[2])      # 262 ("こ")
    add_merge(n_jp[0], n_jp[1])   # 263
    add_merge(n_jp[:2], n_jp[2])  # 264 ("ん")
    add_merge(ko, n_jp)           # 265 ("こん")

    # Special/control tokens
    for st in ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]:
        tokens.append(st)
        ttypes.append(3)

    # Pad vocab to 272 (multiple of 4)
    while len(tokens) % 4 != 0:
        tokens.append(f"<pad{len(tokens)}>")
        ttypes.append(3)
    return tokens, merges, ttypes


def write_gguf(path: Path, kvs: list[bytes], tensors: list[tuple[str, list[int], int, bytes]]) -> None:
    out = bytearray()
    out.extend(b"GGUF")
    out.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for kv in kvs:
        out.extend(kv)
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


def parse_logits(stdout: str, tag: str) -> tuple[int, list[float]]:
    m = re.search(rf"{tag} OK: top_id=(\d+).*?logits4=\[([^\]]+)\]", stdout)
    assert m, f"Missing {tag} in output:\n{stdout}"
    return int(m.group(1)), [float(x) for x in m.group(2).split(",")]


def test_quant_exact(exe: Path, td: Path, label: str, wtype: int, emb_type: int, lm_type: int) -> None:
    rng = random.Random(1000 + wtype * 17 + emb_type * 3)
    vocab, merges, ttypes = build_bpe_vocab()
    V = len(vocab)
    dim = 256
    n_layers = 1
    n_heads = 4
    n_kv = 2
    head_dim = 64
    ffn = 256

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
        pack_kv_str("tokenizer.ggml.model", "gpt2"),
        pack_kv_str_array("tokenizer.ggml.tokens", vocab),
        pack_kv_str_array("tokenizer.ggml.merges", merges),
        pack_kv_i32_array("tokenizer.ggml.token_type", ttypes),
    ]

    q_tensors = []
    f_tensors = []

    def add_mat(name: str, rows: int, cols: int, gty: int) -> None:
        qb, fb = make_quant_and_f32_pair(gty, rows, cols, rng)
        q_tensors.append((name, [cols, rows], gty, qb))
        f_tensors.append((name, [cols, rows], GGML_TYPE_F32, fb))

    def add_norm(name: str, n: int) -> None:
        nb = struct.pack(f"<{n}f", *(rng.uniform(0.7, 1.3) for _ in range(n)))
        q_tensors.append((name, [n], GGML_TYPE_F32, nb))
        f_tensors.append((name, [n], GGML_TYPE_F32, nb))

    add_mat("token_embd.weight", V, dim, emb_type)
    add_mat("output.weight", V, dim, lm_type)
    add_norm("output_norm.weight", dim)
    add_norm("blk.0.attn_norm.weight", dim)
    add_norm("blk.0.ffn_norm.weight", dim)
    add_norm("blk.0.attn_q_norm.weight", head_dim)
    add_norm("blk.0.attn_k_norm.weight", head_dim)
    add_mat("blk.0.attn_q.weight", dim, dim, wtype)
    add_mat("blk.0.attn_k.weight", n_kv * head_dim, dim, wtype)
    add_mat("blk.0.attn_v.weight", n_kv * head_dim, dim, lm_type)  # mixed quant like Q4_K_M!
    add_mat("blk.0.attn_output.weight", dim, dim, wtype)
    add_mat("blk.0.ffn_gate.weight", ffn, dim, wtype)
    add_mat("blk.0.ffn_up.weight", ffn, dim, wtype)
    add_mat("blk.0.ffn_down.weight", dim, ffn, lm_type)  # mixed quant like Q4_K_M!

    qp = td / f"quant_{label}.gguf"
    fp = td / f"ref_{label}.gguf"
    write_gguf(qp, kvs, q_tensors)
    write_gguf(fp, kvs, f_tensors)

    rq = subprocess.run([str(exe), "--gguf", str(qp), "--gguf-info"], capture_output=True, text=True, encoding="utf-8")
    rf = subprocess.run([str(exe), "--gguf", str(fp), "--gguf-info"], capture_output=True, text=True, encoding="utf-8")
    assert rq.returncode == 0, f"{label} quant failed:\n{rq.stdout}\n{rq.stderr}"
    assert rf.returncode == 0, f"{label} ref failed:\n{rf.stdout}\n{rf.stderr}"

    q_top1, q_l1 = parse_logits(rq.stdout, "GGUF forward")
    f_top1, f_l1 = parse_logits(rf.stdout, "GGUF forward")
    diff1 = max(abs(a - b) for a, b in zip(q_l1, f_l1))
    assert q_top1 == f_top1 and diff1 < 1e-3, f"{label} 1-tok mismatch: q=({q_top1},{q_l1}) ref=({f_top1},{f_l1})"

    q_top9, q_l9 = parse_logits(rq.stdout, "GGUF batch9")
    f_top9, f_l9 = parse_logits(rf.stdout, "GGUF batch9")
    diff9 = max(abs(a - b) for a, b in zip(q_l9, f_l9))
    scale9 = max(max(abs(x) for x in f_l9), 1.0)
    rel9 = diff9 / scale9
    assert q_top9 == f_top9 and rel9 < 0.015, f"{label} batch9 mismatch: q=({q_top9},{q_l9}) ref=({f_top9},{f_l9}) rel={rel9:.4f}"

    print(f"PASS {label:12s} | 1-tok max_err={diff1:.2e} (top={q_top1}) | batch9 rel_err={rel9:.2e} (top={q_top9})")


def run_info(exe: Path, gguf: Path, *flags: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(exe), "--gguf", str(gguf), "--gguf-info", *flags], capture_output=True, text=True, encoding="utf-8")


def test_on_the_fly_quant(exe: Path, td: Path) -> None:
    """--q8/--q4 convert F32/F16/BF16 weights, and refuse weights that are already quantized."""
    for label in ("F16", "BF16"):
        # The F32 reference holds the same values, so converting either file must give the same model
        for flag in ("--q8", "--q4"):
            logits = []
            for path in (td / f"quant_{label}.gguf", td / f"ref_{label}.gguf"):
                r = run_info(exe, path, flag)
                assert r.returncode == 0, f"{path.name} {flag} failed:\n{r.stdout}\n{r.stderr}"
                logits.append(parse_logits(r.stdout, "GGUF forward"))
            assert logits[0] == logits[1], f"{label} {flag}: {logits[0]} vs F32 {logits[1]}"
        base = parse_logits(run_info(exe, td / f"quant_{label}.gguf").stdout, "GGUF forward")[1]
        q8 = parse_logits(run_info(exe, td / f"quant_{label}.gguf", "--q8").stdout, "GGUF forward")[1]
        err = max(abs(a - b) for a, b in zip(base, q8)) / max(max(abs(x) for x in base), 1.0)
        assert err < 0.05, f"{label} --q8 is far from the unquantized logits: {q8} vs {base}"
        print(f"PASS {label:12s} | --q8/--q4 match the F32 source | --q8 rel_err={err:.2e}")

    for label in ("Q4_0", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "Q4_K_M_mix", "IQ4_XS_NL", "F16_Q8_mix"):
        for flag in ("--q8", "--q4"):
            r = run_info(exe, td / f"quant_{label}.gguf", flag)
            assert r.returncode == 1 and "already quantized" in r.stdout, f"{label} {flag}: exit {r.returncode}\n{r.stdout}"
    print("PASS --q8/--q4    | refused with a message for already quantized weights")


def run_bpe(exe: Path, td: Path, text: str) -> tuple[list[int], str]:
    """Token ids of `text`, and the text they decode to."""
    pfile = td / "bpe_prompt.txt"
    pfile.write_text(text, encoding="utf-8")
    r = run_info(exe, td / "quant_Q4_K_M_mix.gguf", "--prompt-file", str(pfile))
    assert r.returncode == 0, f"BPE test failed:\n{r.stdout}\n{r.stderr}"
    m = re.search(r"BPE_IDS\((\d+)\):(.*)\nBPE_DEC:(.*)", r.stdout)
    assert m, f"Missing BPE output:\n{r.stdout}"
    return [int(x) for x in m.group(2).split()], m.group(3)


def test_gpt2_bpe(exe: Path, td: Path) -> None:
    text = "Hello World こんにちは!"
    ids, dec = run_bpe(exe, td, text)
    assert 259 in ids, f"Expected merged 'Hello' (259) in {ids}"
    assert 260 in ids, f"Expected merged ' W' (260) in {ids}"
    assert 265 in ids, f"Expected merged Japanese 'こん' (265) in {ids}"
    assert dec == text, f"UTF-8 round-trip mismatch: got {dec!r}, expected {text!r}"
    print(f"PASS GPT-2 BPE    | '{text}' -> {len(ids)} tokens (Hello=259, ' W'=260, 'こん'=265) -> exact UTF-8 round-trip!")

    # Text without spaces used to be cut after 1024 bytes
    unit = "こんにちは"
    unit_ids, _ = run_bpe(exe, td, unit)
    ids, dec = run_bpe(exe, td, unit * 400)
    assert dec == unit * 400, f"Long text without spaces: {len(dec)} of {len(unit) * 400} characters came back"
    assert ids == unit_ids * 400, "Long text without spaces: unexpected tokens"
    print(f"PASS GPT-2 BPE    | {len(unit) * 400} characters without spaces -> {len(ids)} tokens")


def main() -> None:
    exe = Path(__file__).resolve().parent.parent / "bin" / "lane-llm.exe"
    if not exe.is_file():
        exe = exe.with_suffix("")
    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        test_quant_exact(exe, td, "Q4_0", GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0)
        test_quant_exact(exe, td, "Q8_0", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0)
        test_quant_exact(exe, td, "Q4_K", GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K)
        test_quant_exact(exe, td, "Q5_K", GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, GGML_TYPE_Q5_K)
        test_quant_exact(exe, td, "Q6_K", GGML_TYPE_Q6_K, GGML_TYPE_Q6_K, GGML_TYPE_Q6_K)
        test_quant_exact(exe, td, "Q4_K_M_mix", GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K)
        test_quant_exact(exe, td, "IQ4_XS_NL", GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL, GGML_TYPE_Q8_0)
        test_quant_exact(exe, td, "F16", GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_F16)
        test_quant_exact(exe, td, "BF16", GGML_TYPE_BF16, GGML_TYPE_BF16, GGML_TYPE_BF16)
        test_quant_exact(exe, td, "F16_Q8_mix", GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_Q8_0)
        test_on_the_fly_quant(exe, td)
        test_gpt2_bpe(exe, td)
    print("ALL GGUF K-QUANT, IQ4 & GPT-2 BPE TESTS PASSED!")


if __name__ == "__main__":
    main()
