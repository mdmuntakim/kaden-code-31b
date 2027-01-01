"""Patch the .tbin language weights into a gemma-4-31B-it Q4_0 GGUF (used only for layout/tokenizer)."""
import os, re, struct, subprocess, sys
import numpy as np
from gguf import GGUFReader, GGMLQuantizationType as T
from gguf.quants import quantize, dequantize
sys.path.insert(0, ".")
from tbin_format import dequantize_q4_0, quantize_q4_0, read_tbin_meta, DTYPE_Q4_0

REPO = os.environ["GITHUB_REPOSITORY"]
reader = GGUFReader(sys.argv[1], "r+")
gg = {t.name: t for t in reader.tensors}
done = set()
stats = {"raw_copy": 0, "requantized": 0, "f32": 0}

SIMPLE = {
    "input_layernorm": ["attn_norm"],
    "post_attention_layernorm": ["post_attention_norm", "attn_post_norm"],
    "pre_feedforward_layernorm": ["ffn_norm"],
    "post_feedforward_layernorm": ["post_ffw_norm", "ffn_post_norm"],
    "self_attn.q_proj": ["attn_q"], "self_attn.k_proj": ["attn_k"],
    "self_attn.v_proj": ["attn_v"], "self_attn.o_proj": ["attn_output"],
    "self_attn.q_norm": ["attn_q_norm"], "self_attn.k_norm": ["attn_k_norm"],
    "mlp.gate_proj": ["ffn_gate"], "mlp.up_proj": ["ffn_up"], "mlp.down_proj": ["ffn_down"],
    "layer_scalar": ["layer_output_scale"],
}

def target(name):
    n = name.removeprefix("model.language_model.")
    if n == "embed_tokens.weight": return "token_embd.weight"
    if n == "norm.weight": return "output_norm.weight"
    m = re.fullmatch(r"layers\.(\d+)\.(.+?)(\.weight)?", n)
    if m:
        for c in SIMPLE.get(m[2], []):
            k = f"blk.{m[1]}.{c}.weight"
            if k in gg: return k
    return None

unmapped = []
for part in range(10):
    fn = f"kaden-code-31b-q4.part{part:02d}.tbin"
    subprocess.run(["gh", "release", "download", "kaden-code-31b-q4", "--repo", REPO, "-p", fn, "--clobber"], check=True)
    meta = read_tbin_meta(fn)
    with open(fn, "rb") as f:
        meta_len = struct.unpack("<4sHHIII", f.read(20))[3]
        for t in meta["tensors"]:
            if not t["name"].startswith("model.language_model."):
                continue
            k = target(t["name"])
            if k is None:
                unmapped.append(t["name"]); continue
            g = gg[k]
            assert int(np.prod(t["shape"])) == int(np.prod(g.shape)), (t["name"], t["shape"], g.shape)
            f.seek(20 + meta_len + t["offset"]); raw = f.read(t["length"])
            dst = g.data.view(np.uint8).reshape(-1)
            if t["dtype"] == DTYPE_Q4_0 and g.tensor_type == T.Q4_0 and len(raw) == dst.size:
                if not stats["raw_copy"]:
                    a = dequantize_q4_0(raw[:18 * 64], (64 * 32,))
                    b = dequantize(np.frombuffer(raw[:18 * 64], np.uint8).reshape(64, 18), T.Q4_0)
                    assert np.allclose(a, b.ravel()), "Q4_0 layout differs"
                dst[:] = np.frombuffer(raw, np.uint8); stats["raw_copy"] += 1
            else:
                if t["dtype"] == DTYPE_Q4_0:
                    arr = dequantize_q4_0(raw, tuple(t["shape"]))
                else:
                    arr = np.frombuffer(raw, np.float32).reshape(t["shape"])
                arr = np.ascontiguousarray(arr, np.float32)
                if g.tensor_type == T.F32:
                    out = arr; stats["f32"] += 1
                else:
                    print("requantize", k, t["dtype"], "->", g.tensor_type.name, flush=True)
                    if g.tensor_type == T.Q4_0:
                        out = np.frombuffer(quantize_q4_0(arr)[0], np.uint8)
                    else:
                        out = quantize(arr, g.tensor_type)
                    stats["requantized"] += 1
                dst[:] = out.reshape(-1).view(np.uint8)
            done.add(k)
    os.remove(fn)
    print(fn, stats, flush=True)
reader.data.flush()
missing = sorted(set(gg) - done)
print("FINAL", stats, "replaced", len(done), "of", len(gg))
print("template tensors NOT replaced:", len(missing), missing[:20])
print("tbin tensors NOT mapped:", len(unmapped), unmapped[:20])
if missing or unmapped:
    sys.exit("incomplete mapping: refusing to test a model that is partly template weights")
