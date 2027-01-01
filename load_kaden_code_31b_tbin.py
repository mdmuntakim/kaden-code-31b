"""Kaden Code 31B — Sharded Q4_0 .tbin v1.1 Loader, Integrity Verifier & Deep-Thinking CLI.

Modes:
  1. Verify all 10 shards (low-RAM / low-disk, fits GitHub Actions):
       python load_kaden_code_31b_tbin.py --verify-all --remote-release kaden-code-31b-q4 --repo mdmuntakim/kaden-code-31b
       python load_kaden_code_31b_tbin.py --verify-all --shards-dir ./shards

  2. Deep-thinking CLI inference (requires >=24 GB RAM/VRAM host with all 10 shards local):
       python load_kaden_code_31b_tbin.py --shards-dir ./shards --prompt "Solve ..."
       python load_kaden_code_31b_tbin.py --shards-dir ./shards --interactive
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from kaden_code_directive import MODEL_NAME, SYSTEM_DIRECTIVE_SHA256
from tbin_format import DTYPE_F32, DTYPE_Q4_0, TBIN_MAGIC, TBIN_VERSION, crc32c, dequantize_q4_0


def parse_tbin_header_and_meta(path: str) -> Tuple[Dict, int]:
    """Read and CRC32C-verify the 20-byte header + JSON metadata of a .tbin v1.1 shard."""
    with open(path, "rb") as f:
        header = f.read(20)
        if len(header) != 20:
            raise ValueError(f"Truncated .tbin header in {path}")
        magic, version, flags, meta_len, n_tensors, expected_crc = struct.unpack("<4sHHIII", header)
        if magic != TBIN_MAGIC or version != TBIN_VERSION:
            raise ValueError(f"Invalid .tbin header in {path}: magic={magic!r} version={version}")
        meta_bytes = f.read(meta_len)
        if len(meta_bytes) != meta_len:
            raise ValueError(f"Truncated metadata in {path}")
    actual_crc = crc32c(meta_bytes)
    if actual_crc != expected_crc:
        raise ValueError(f"meta_crc32c mismatch in {path}: expected {expected_crc:08x}, got {actual_crc:08x}")
    meta = json.loads(meta_bytes.decode("utf-8"))
    if len(meta.get("tensors", [])) != n_tensors:
        raise ValueError(f"Tensor count mismatch in {path}: header={n_tensors}, meta={len(meta.get('tensors', []))}")
    return meta, 20 + meta_len


def verify_single_shard(path: str, expected_prompt_sha: str, sample_tensors: int = 3) -> Dict:
    t0 = time.perf_counter()
    file_size = os.path.getsize(path)
    meta, payload_base = parse_tbin_header_and_meta(path)

    model_name = meta.get("model_name", "")
    embedded_prompt = meta.get("system_prompt", "")
    actual_prompt_sha = hashlib.sha256(embedded_prompt.encode("utf-8")).hexdigest()
    meta_prompt_sha = meta.get("system_prompt_sha256", "")

    if model_name != MODEL_NAME:
        raise ValueError(f"Unexpected model_name in {path}: {model_name!r}")
    if not embedded_prompt or actual_prompt_sha != meta_prompt_sha:
        raise ValueError(f"Embedded system_prompt SHA256 mismatch inside {path}")
    if expected_prompt_sha and actual_prompt_sha != expected_prompt_sha:
        raise ValueError(f"Embedded system_prompt differs from canonical directive in {path}")

    tensors = meta["tensors"]
    q4_count = 0
    f32_count = 0
    total_elems = 0
    max_end = 0
    for t in tensors:
        end = payload_base + int(t["offset"]) + int(t["length"])
        if end > file_size:
            raise ValueError(f"Tensor {t['name']} overflows {path}: end={end} > file_size={file_size}")
        if end > max_end:
            max_end = end
        if t["dtype"] == DTYPE_Q4_0:
            q4_count += 1
        elif t["dtype"] == DTYPE_F32:
            f32_count += 1
        else:
            raise ValueError(f"Unknown dtype {t['dtype']} for {t['name']}")
        total_elems += int(np.prod(t["shape"]))

    # Spot-dequantize real Q4_0 tensors to verify numeric sanity (zero NaN/Inf)
    spot_checks = []
    q4_entries = [t for t in tensors if t["dtype"] == DTYPE_Q4_0]
    chosen = []
    if q4_entries:
        idxs = sorted(set([0, len(q4_entries) // 2, len(q4_entries) - 1]))[:sample_tensors]
        chosen = [q4_entries[i] for i in idxs]

    with open(path, "rb") as f:
        for entry in chosen:
            f.seek(payload_base + int(entry["offset"]))
            raw = f.read(int(entry["length"]))
            arr = dequantize_q4_0(raw, tuple(entry["shape"]))
            finite = bool(np.isfinite(arr).all())
            if not finite:
                raise ValueError(f"Non-finite values found after Q4_0 dequant of {entry['name']} in {path}")
            spot_checks.append(
                {
                    "name": entry["name"],
                    "shape": entry["shape"],
                    "finite": finite,
                    "min": round(float(arr.min()), 5),
                    "max": round(float(arr.max()), 5),
                    "std": round(float(arr.std()), 5),
                }
            )
            del arr, raw

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "shard": os.path.basename(path),
        "shard_index": meta.get("shard_index"),
        "size_bytes": file_size,
        "size_gib": round(file_size / (1024 ** 3), 3),
        "n_tensors": len(tensors),
        "q4_0_tensors": q4_count,
        "f32_tensors": f32_count,
        "total_elems": total_elems,
        "thinking_mode": bool(meta.get("thinking_mode", False)),
        "model_name": model_name,
        "prompt_sha256_ok": True,
        "bounds_ok": max_end <= file_size,
        "meta_crc32c_ok": True,
        "spot_checks": spot_checks,
        "verify_ms": round(dt_ms, 1),
    }


def extract_thought_and_cpp(text: str) -> Tuple[str, str]:
    thought_m = re.search(r"<thought>(.*?)</thought>", text, flags=re.DOTALL)
    thought = thought_m.group(1).strip() if thought_m else ""
    body = re.sub(r"<thought>.*?</thought>", "", text, flags=re.DOTALL).strip()
    cpp_m = re.search(r"```cpp\s*(.*?)\s*```", body, flags=re.DOTALL)
    return thought, (cpp_m.group(1).strip() if cpp_m else body)


def verify_all_shards(
    shards_dir: str,
    remote_release: str,
    repo: str,
    out_md: str,
    out_json: str,
    delete_downloaded: bool,
) -> int:
    os.makedirs(shards_dir, exist_ok=True)
    shard_names: List[str] = []

    if remote_release:
        idx_local = os.path.join(shards_dir, "kaden-code-31b-q4.index.json")
        if not os.path.exists(idx_local):
            subprocess.run(
                ["gh", "release", "download", remote_release, "--repo", repo, "-p", "kaden-code-31b-q4.index.json", "-D", shards_dir, "--clobber"],
                check=True,
            )
        with open(idx_local, "r", encoding="utf-8") as f:
            index_data = json.load(f)
        shard_names = [os.path.basename(s["path"]) for s in index_data["shards"]]
    else:
        shard_names = sorted(f for f in os.listdir(shards_dir) if f.endswith(".tbin"))

    if not shard_names:
        print("ERROR: No .tbin shards found.", file=sys.stderr)
        return 1

    results = []
    total_bytes = 0
    total_tensors = 0
    total_params = 0

    for name in shard_names:
        path = os.path.join(shards_dir, name)
        downloaded = False
        if remote_release and not os.path.exists(path):
            print(f"[CLI] Downloading {name} from release {remote_release}...", flush=True)
            subprocess.run(
                ["gh", "release", "download", remote_release, "--repo", repo, "-p", name, "-D", shards_dir, "--clobber"],
                check=True,
            )
            downloaded = True

        print(f"[CLI] Verifying {name} (meta_crc32c + embedded SYSTEM_DIRECTIVE + Q4_0 dequant)...", flush=True)
        res = verify_single_shard(path, SYSTEM_DIRECTIVE_SHA256)
        results.append(res)
        total_bytes += res["size_bytes"]
        total_tensors += res["n_tensors"]
        total_params += res["total_elems"]
        print(
            f"  PASS {res['shard']}: {res['size_gib']} GiB | {res['n_tensors']} tensors "
            f"({res['q4_0_tensors']} Q4_0, {res['f32_tensors']} F32) | {res['verify_ms']} ms",
            flush=True,
        )
        if downloaded and delete_downloaded:
            os.remove(path)

    report = {
        "verified_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model_name": MODEL_NAME,
        "system_prompt_sha256": SYSTEM_DIRECTIVE_SHA256,
        "shards_verified": len(results),
        "total_size_gib": round(total_bytes / (1024 ** 3), 3),
        "total_tensors": total_tensors,
        "total_params": total_params,
        "all_passed": all(r["meta_crc32c_ok"] and r["prompt_sha256_ok"] and r["bounds_ok"] for r in results),
        "shards": results,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md = [
        "# Kaden Code 31B — Custom CLI Sharded `.tbin` Verification Report",
        "",
        f"- **Model Name (embedded):** `{MODEL_NAME}`",
        f"- **Shards Verified:** **`{len(results)} / {len(shard_names)}`** (`all_passed: {report['all_passed']}`)",
        f"- **Total Size:** **`{report['total_size_gib']} GiB`** (`{total_bytes:,}` bytes)",
        f"- **Total Tensors:** **`{total_tensors:,}`** | **Total Parameters:** **`{total_params:,}`**",
        f"- **Embedded `<SYSTEM_DIRECTIVE>` SHA-256:** `{SYSTEM_DIRECTIVE_SHA256}`",
        "",
        "| Shard | Size (GiB) | Q4_0 | F32 | `meta_crc32c` | Directive | Bounds | Spot Q4 Dequant |",
        "|---|---:|---:|---:|:---:|:---:|:---:|:---:|",
    ]
    for r in results:
        spot_ok = all(s["finite"] for s in r["spot_checks"])
        md.append(
            f"| `{r['shard']}` | `{r['size_gib']}` | `{r['q4_0_tensors']}` | `{r['f32_tensors']}` | "
            f"PASS | PASS | PASS | {'PASS' if spot_ok else 'FAIL'} |"
        )
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"\n[CLI] ALL {len(results)} SHARDS PASSED. Report saved -> {out_md}", flush=True)
    return 0


def run_cli_inference(shards_dir: str, prompt: str, interactive: bool, max_new_tokens: int) -> int:
    shard_paths = sorted(os.path.join(shards_dir, f) for f in os.listdir(shards_dir) if f.endswith(".tbin"))
    if not shard_paths:
        print(f"ERROR: No .tbin shards found in {shards_dir}", file=sys.stderr)
        return 1

    meta0, _ = parse_tbin_header_and_meta(shard_paths[0])
    embedded_prompt = meta0["system_prompt"]
    print(f"[CLI] Loaded embedded directive from {os.path.basename(shard_paths[0])} (model={meta0['model_name']}, thinking_mode={meta0.get('thinking_mode')})", flush=True)

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    base_model = meta0["base_model"]
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    config = AutoConfig.from_pretrained(base_model, trust_remote_code=True)

    print(f"[CLI] Reconstructing state dict from {len(shard_paths)} Q4_0 .tbin shards...", flush=True)
    state_dict: Dict[str, torch.Tensor] = {}
    for sp in shard_paths:
        m, base = parse_tbin_header_and_meta(sp)
        with open(sp, "rb") as f:
            for t in m["tensors"]:
                f.seek(base + int(t["offset"]))
                raw = f.read(int(t["length"]))
                shape = tuple(t["shape"])
                if t["dtype"] == DTYPE_Q4_0:
                    arr = dequantize_q4_0(raw, shape)
                else:
                    arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
                state_dict[t["name"]] = torch.from_numpy(arr).to(torch.bfloat16)

    model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)
    model.load_state_dict(state_dict, strict=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    del state_dict

    def ask(user_q: str):
        msgs = [{"role": "system", "content": embedded_prompt}, {"role": "user", "content": user_q}]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, temperature=0.2, top_p=0.95, do_sample=True)
        ms = (time.perf_counter() - t0) * 1000.0
        gen = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        thought, final_ans = extract_thought_and_cpp(gen)
        n_tok = int(out[0].shape[0] - inputs["input_ids"].shape[1])
        if thought:
            print(f"\n--- [Internal Deep Thinking] ---\n{thought}\n", flush=True)
        print(f"--- [Kaden Code 31B Output | {n_tok} tok in {ms:.0f} ms] ---\n{final_ans}\n", flush=True)

    if interactive:
        print("Kaden Code 31B Interactive CLI (type 'exit' to quit)")
        while True:
            try:
                q = input("\nYou> ").strip()
            except EOFError:
                break
            if not q or q.lower() in ("exit", "quit"):
                break
            ask(q)
    elif prompt:
        ask(prompt)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaden Code 31B sharded Q4_0 .tbin loader & CLI")
    parser.add_argument("--shards-dir", default="./tbin_shards")
    parser.add_argument("--remote-release", default="")
    parser.add_argument("--repo", default="mdmuntakim/kaden-code-31b")
    parser.add_argument("--verify-all", action="store_true")
    parser.add_argument("--delete-downloaded", action="store_true")
    parser.add_argument("--out-md", default="verify_31b_cli_report.md")
    parser.add_argument("--out-json", default="verify_31b_cli_report.json")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    args = parser.parse_args()

    if args.verify_all:
        sys.exit(
            verify_all_shards(
                shards_dir=args.shards_dir,
                remote_release=args.remote_release,
                repo=args.repo,
                out_md=args.out_md,
                out_json=args.out_json,
                delete_downloaded=args.delete_downloaded,
            )
        )
    if args.prompt or args.interactive:
        sys.exit(run_cli_inference(args.shards_dir, args.prompt, args.interactive, args.max_new_tokens))
    parser.print_help()


if __name__ == "__main__":
    main()
