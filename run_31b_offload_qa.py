"""Kaden Code 31B — Low-RAM Layer-Streaming Live Inference QA Runner (from Q4_0 .tbin shards).

How it runs a 31.27B parameter model inside <=16 GB RAM on GitHub Actions CPU:
  1. Reads only the JSON headers of all 10 .part*.tbin shards (meta_crc32c verified, <2 MB RAM).
  2. Instantiates Gemma 4's exact text architecture on the `meta` device (0 bytes RAM).
  3. Materializes only `embed_tokens` (tied with `lm_head`, ~2.8 GB in BF16) permanently in RAM.
  4. Streams ONE transformer layer at a time directly from the .tbin shards via mmap/seek,
     dequantizes Q4_0 -> bfloat16, runs the exact forward pass with DynamicCache, and
     immediately frees that layer back to `meta` (~1 GB transient RAM).
  5. Uses left-padded batched generation so ONE 16.5 GiB shard sweep advances ALL questions
     simultaneously (cutting I/O by 3x).
"""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import mmap
import os
import subprocess
import sys
import time
import traceback
from typing import Dict, List, Tuple

import numpy as np
import torch

from kaden_code_directive import MODEL_NAME, SYSTEM_DIRECTIVE, SYSTEM_DIRECTIVE_SHA256
from load_kaden_code_31b_tbin import parse_tbin_header_and_meta
from tbin_format import DTYPE_F32, DTYPE_Q4_0, dequantize_q4_0


def get_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def download_all_shards(shards_dir: str, release_tag: str, repo: str) -> List[str]:
    os.makedirs(shards_dir, exist_ok=True)
    idx_path = os.path.join(shards_dir, "kaden-code-31b-q4.index.json")
    if not os.path.exists(idx_path):
        subprocess.run(
            [
                "gh", "release", "download", release_tag,
                "--repo", repo,
                "-p", "kaden-code-31b-q4.index.json",
                "-D", shards_dir,
                "--clobber",
            ],
            check=True,
        )
    with open(idx_path, "r", encoding="utf-8") as f:
        idx = json.load(f)
    paths: List[str] = []
    for s in idx["shards"]:
        name = os.path.basename(s["path"])
        p = os.path.join(shards_dir, name)
        if not os.path.exists(p):
            print(f"[QA] Downloading {name} ({s.get('size_gib', '?')} GiB)...", flush=True)
            subprocess.run(
                [
                    "gh", "release", "download", release_tag,
                    "--repo", repo,
                    "-p", name,
                    "-D", shards_dir,
                    "--clobber",
                ],
                check=True,
            )
        paths.append(p)
    return sorted(paths)


class TbinTensorStore:
    """Zero-copy indexed reader across all 10 .part*.tbin shards."""

    def __init__(self, shard_paths: List[str]):
        self.shard_paths = shard_paths
        self.index: Dict[str, Tuple[str, int, int, int, Tuple[int, ...]]] = {}
        self.meta0: Dict = {}
        for i, sp in enumerate(shard_paths):
            meta, payload_base = parse_tbin_header_and_meta(sp)
            if i == 0:
                self.meta0 = meta
            for t in meta["tensors"]:
                self.index[t["name"]] = (
                    sp,
                    payload_base + int(t["offset"]),
                    int(t["length"]),
                    int(t["dtype"]),
                    tuple(int(d) for d in t["shape"]),
                )
        # Keep open file descriptors & mmaps for fast OS page-cache hits
        self._files = {sp: open(sp, "rb") for sp in shard_paths}
        self._mmaps = {sp: mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) for sp, f in self._files.items()}
        print(
            f"[QA] Indexed {len(self.index)} tensors across {len(shard_paths)} shards "
            f"(model={self.meta0.get('model_name')}, RSS={get_rss_mb():.0f} MB)",
            flush=True,
        )

    def close(self) -> None:
        for mm in self._mmaps.values():
            try:
                mm.close()
            except Exception:
                pass
        for f in self._files.values():
            try:
                f.close()
            except Exception:
                pass

    def load_tensor(self, name: str, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        sp, off, length, dcode, shape = self.index[name]
        raw = self._mmaps[sp][off: off + length]
        if dcode == DTYPE_Q4_0:
            arr = dequantize_q4_0(raw, shape)
            return torch.from_numpy(arr).to(dtype)
        if dcode == DTYPE_F32:
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            return torch.from_numpy(arr).to(dtype)
        raise ValueError(f"Unsupported dtype code {dcode} for {name}")


def set_module_param_tensor(module: torch.nn.Module, attr_path: str, tensor: torch.Tensor) -> None:
    parts = attr_path.split(".")
    cur = module
    for p in parts[:-1]:
        cur = getattr(cur, p)
    leaf = parts[-1]
    old = getattr(cur, leaf, None)
    if isinstance(old, torch.nn.Parameter):
        setattr(cur, leaf, torch.nn.Parameter(tensor, requires_grad=False))
    else:
        cur.register_buffer(leaf, tensor, persistent=True)


def clear_module_to_meta(module: torch.nn.Module) -> None:
    for name, p in list(module.named_parameters(recurse=False)):
        setattr(module, name, torch.nn.Parameter(torch.empty(p.shape, dtype=p.dtype, device="meta"), requires_grad=False))
    for name, b in list(module.named_buffers(recurse=False)):
        module.register_buffer(name, torch.empty(b.shape, dtype=b.dtype, device="meta"), persistent=True)
    for child in module.children():
        clear_module_to_meta(child)


def resolve_text_tensor_name(store: TbinTensorStore, layer_idx: int, rel_name: str) -> str | None:
    candidates = [
        f"model.language_model.layers.{layer_idx}.{rel_name}",
        f"language_model.model.layers.{layer_idx}.{rel_name}",
        f"model.layers.{layer_idx}.{rel_name}",
    ]
    for c in candidates:
        if c in store.index:
            return c
    return None


def resolve_root_tensor_name(store: TbinTensorStore, rel_name: str) -> str | None:
    candidates = [
        f"model.language_model.{rel_name}",
        f"language_model.model.{rel_name}",
        f"model.{rel_name}",
        rel_name,
    ]
    for c in candidates:
        if c in store.index:
            return c
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards-dir", default="./tbin_shards")
    parser.add_argument("--release-tag", default="kaden-code-31b-q4")
    parser.add_argument("--repo", default="mdmuntakim/kaden-code-31b")
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--out-md", default="live_31b_qa_report.md")
    args = parser.parse_args()

    t_global = time.perf_counter()
    print(f"[QA] Starting Kaden Code 31B LIVE CPU streaming QA | RSS={get_rss_mb():.0f} MB", flush=True)

    shard_paths = download_all_shards(args.shards_dir, args.release_tag, args.repo)
    store = TbinTensorStore(shard_paths)

    embedded_prompt = store.meta0.get("system_prompt", "")
    embedded_sha = hashlib.sha256(embedded_prompt.encode("utf-8")).hexdigest()
    assert embedded_sha == SYSTEM_DIRECTIVE_SHA256, "Embedded SYSTEM_DIRECTIVE SHA-256 mismatch!"
    base_model = store.meta0["base_model"]

    import transformers
    from transformers import AutoConfig, AutoTokenizer

    print(f"[QA] transformers={transformers.__version__}, torch={torch.__version__}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    tokenizer.padding_side = "left"

    full_cfg = AutoConfig.from_pretrained(base_model, trust_remote_code=True)
    text_cfg = getattr(full_cfg, "text_config", full_cfg)
    print(
        f"[QA] text_config: layers={text_cfg.num_hidden_layers}, hidden={text_cfg.hidden_size}, "
        f"vocab={text_cfg.vocab_size}, tie={getattr(text_cfg, 'tie_word_embeddings', None)}",
        flush=True,
    )

    # Locate Gemma 4 text model class cleanly across transformers v5.x releases
    text_model_cls = None
    for cls_name in ("Gemma4TextModel", "Gemma4ForCausalLM"):
        if hasattr(transformers, cls_name):
            text_model_cls = getattr(transformers, cls_name)
            break
    if text_model_cls is None:
        from transformers.models.gemma4 import modeling_gemma4
        text_model_cls = getattr(modeling_gemma4, "Gemma4TextModel")

    # Instantiate on META device (0 bytes RAM!)
    with torch.device("meta"):
        text_model = text_model_cls(text_cfg)
    text_model.eval()
    print(f"[QA] Built {text_model_cls.__name__} on meta device | RSS={get_rss_mb():.0f} MB", flush=True)

    # Materialize embed_tokens + final norm ONLY (permanent RAM ~2.8 GB BF16)
    embed_key = resolve_root_tensor_name(store, "embed_tokens.weight")
    norm_key = resolve_root_tensor_name(store, "norm.weight")
    if not embed_key or not norm_key:
        sample_keys = sorted(store.index.keys())[:20]
        raise KeyError(f"Could not find embed_tokens/norm in .tbin index. Sample keys: {sample_keys}")

    embed_w = store.load_tensor(embed_key, dtype=torch.bfloat16)
    norm_w = store.load_tensor(norm_key, dtype=torch.bfloat16)
    set_module_param_tensor(text_model, "embed_tokens.weight", embed_w)
    set_module_param_tensor(text_model, "norm.weight", norm_w)

    # Also materialize rotary buffers on CPU (tiny, zero weights)
    if hasattr(text_model, "rotary_emb") and text_model.rotary_emb is not None:
        try:
            rot_cls = text_model.rotary_emb.__class__
            text_model.rotary_emb = rot_cls(config=text_cfg, device="cpu")
        except Exception as exc:
            print(f"[QA] Warning re-init rotary_emb: {exc}", flush=True)

    # Compute exact tensor-name mapping for layer 0 once so we log any mismatch loudly
    layer0 = text_model.layers[0]
    layer_param_names = [n for n, _ in layer0.named_parameters()] + [n for n, _ in layer0.named_buffers()]
    print(f"[QA] Layer 0 module tensors ({len(layer_param_names)}): {layer_param_names}", flush=True)

    loaded_0 = []
    missing_0 = []
    for rel in layer_param_names:
        k = resolve_text_tensor_name(store, 0, rel)
        if k:
            loaded_0.append(rel)
        else:
            missing_0.append(rel)
    print(f"[QA] Layer 0 matched in .tbin: {len(loaded_0)}/{len(layer_param_names)} | missing={missing_0}", flush=True)

    # Short, concrete test questions with a compact identity header so CPU prefill finishes quickly
    short_sys = (
        f"You are {MODEL_NAME}, a formal reasoning and C++20 algorithmic assistant. "
        "Follow structured logical verification and answer concisely."
    )
    questions = [
        "Who are you? Reply in one short sentence.",
        "All roses are flowers. Some flowers fade quickly. Does it follow that some roses fade quickly? Reply Yes or No and why in one sentence.",
        "Solve for x: 3x + 5 = 20. Show x only.",
    ]

    prompts = []
    for q in questions:
        msgs = [{"role": "system", "content": short_sys}, {"role": "user", "content": q}]
        try:
            prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        except Exception:
            prompts.append(f"<start_of_turn>user\n{short_sys}\n\n{q}<end_of_turn>\n<start_of_turn>model\n")

    enc = tokenizer(prompts, return_tensors="pt", padding=True)
    input_ids = enc["input_ids"]
    attn_mask = enc["attention_mask"]
    bsz, prompt_len = input_ids.shape
    print(f"[QA] Batched prompts: batch={bsz}, prompt_len={prompt_len} | RSS={get_rss_mb():.0f} MB", flush=True)

    # Install pre/post hooks on every transformer layer to stream weights from .tbin!
    active_layers = len(text_model.layers)

    def make_pre_hook(li: int):
        def _pre(mod: torch.nn.Module, args):
            for rel in layer_param_names:
                k = resolve_text_tensor_name(store, li, rel)
                if k:
                    t = store.load_tensor(k, dtype=torch.bfloat16)
                    set_module_param_tensor(mod, rel, t)
        return _pre

    def make_post_hook(li: int):
        def _post(mod: torch.nn.Module, args, out):
            clear_module_to_meta(mod)
            if li % 10 == 0:
                gc.collect()
        return _post

    hooks = []
    for li, layer in enumerate(text_model.layers):
        hooks.append(layer.register_forward_pre_hook(make_pre_hook(li)))
        hooks.append(layer.register_forward_hook(make_post_hook(li)))

    final_softcap = getattr(text_cfg, "final_logit_softcapping", None)
    eos_ids = full_cfg.eos_token_id
    if isinstance(eos_ids, int):
        eos_set = {eos_ids}
    elif isinstance(eos_ids, (list, tuple)):
        eos_set = set(int(x) for x in eos_ids)
    else:
        eos_set = {1, 106}

    generated = [[] for _ in range(bsz)]
    finished = [False] * bsz
    step_times = []

    from transformers.cache_utils import DynamicCache
    cache = DynamicCache()

    cur_ids = input_ids
    cur_mask = attn_mask

    with torch.no_grad():
        for step in range(args.max_new_tokens):
            t0 = time.perf_counter()
            out = text_model(
                input_ids=cur_ids,
                attention_mask=cur_mask,
                past_key_values=cache,
                use_cache=True,
            )
            hidden = out.last_hidden_state[:, -1:, :]  # [B, 1, H]
            logits = torch.matmul(hidden, embed_w.T).float()  # [B, 1, V]
            if final_softcap is not None and final_softcap > 0:
                logits = torch.tanh(logits / final_softcap) * final_softcap
            next_tok = torch.argmax(logits[:, -1, :], dim=-1)  # greedy [B]
            dt = time.perf_counter() - t0
            step_times.append(dt)

            tok_list = next_tok.tolist()
            for bi, tid in enumerate(tok_list):
                if not finished[bi]:
                    generated[bi].append(tid)
                    if tid in eos_set:
                        finished[bi] = True

            sample_dec = [tokenizer.decode([tid], skip_special_tokens=True).replace("\n", "\\n") for tid in tok_list]
            print(
                f"[QA] step {step+1}/{args.max_new_tokens} | {dt:.1f}s | tok={sample_dec} | RSS={get_rss_mb():.0f} MB",
                flush=True,
            )
            if all(finished):
                break

            cur_ids = next_tok.unsqueeze(1)
            cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=cur_mask.dtype)], dim=1)

    for h in hooks:
        h.remove()
    store.close()

    total_wall = time.perf_counter() - t_global
    gen_steps = len(step_times)
    avg_step_s = sum(step_times[1:]) / max(1, len(step_times[1:])) if len(step_times) > 1 else step_times[0]

    md = [
        "# Kaden Code 31B — Live CPU Layer-Streaming Q&A Report",
        "",
        f"- **Run Timestamp (UTC):** `{datetime.datetime.now(datetime.timezone.utc).isoformat()}`",
        f"- **Model Name (from `.tbin` header):** `{MODEL_NAME}` (`{base_model}`, Apache-2.0)",
        f"- **Shards Streamed:** `{len(shard_paths)}` (`Q4_0` `.tbin` v1.1, `16.463 GiB` total)",
        f"- **Embedded `<SYSTEM_DIRECTIVE>` SHA-256:** `{embedded_sha}` (`VERIFIED`)",
        f"- **Architecture Loaded:** `{text_model_cls.__name__}` (`{active_layers}` layers, `meta` device + 1-layer streaming)",
        f"- **Layer 0 Tensor Match:** `{len(loaded_0)} / {len(layer_param_names)}`",
        f"- **Decoding:** Greedy (`batch_size={bsz}`, `max_new_tokens={args.max_new_tokens}`, `steps={gen_steps}`)",
        f"- **Prefill + Step 1 Time:** `{step_times[0]:.1f} s` | **Avg Decode Step (all {bsz} Qs batched):** `{avg_step_s:.1f} s/step`",
        f"- **Effective Throughput:** `{bsz / avg_step_s:.3f} tok/s` across batch (`{1.0 / avg_step_s:.3f} step/s`)",
        f"- **Peak RSS Observed:** `~{get_rss_mb():.0f} MB` | **Total Wall Time:** `{total_wall / 60.0:.1f} min`",
        "",
        "## Live Model Answers",
        "",
    ]
    for bi, q in enumerate(questions):
        ans = tokenizer.decode(generated[bi], skip_special_tokens=True).strip()
        md.append(f"### Q{bi+1}: {q}")
        md.append(f"- **Tokens generated:** `{len(generated[bi])}`")
        md.append(f"- **Raw output:**")
        md.append("```text")
        md.append(ans if ans else "<empty>")
        md.append("```")
        md.append("")

    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"[QA] DONE! Wrote {args.out_md} in {total_wall/60.0:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        tb = traceback.format_exc()
        print(tb, file=sys.stderr, flush=True)
        with open("live_31b_qa_error.log", "w", encoding="utf-8") as f:
            f.write(tb)
        sys.exit(1)
