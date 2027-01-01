"""Convert google/gemma-4-31B-it safetensors shards -> sharded Q4_0 .tbin v1.1 (<=1.85 GiB per part)
with the full Kaden Code 31B <SYSTEM_DIRECTIVE> embedded directly in every .tbin metadata header.

Downloads ONE safetensors shard at a time and deletes the temp copy immediately after quantizing.
Recommended hardware: Linux/cloud instance with >=60 GB free disk and >=24 GB RAM (or A100/L40S).

Usage:
    pip install -U huggingface_hub safetensors torch numpy
    python export_gemma4_31b_tbin_parts.py --base-model google/gemma-4-31B-it --out-prefix kaden-code-31b-q4
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import struct
from typing import Dict, List

import numpy as np
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from kaden_code_directive import (
    BASE_MODEL_ID,
    GENERATION_DEFAULTS,
    LICENSE_NOTICE,
    MODEL_NAME,
    SYSTEM_DIRECTIVE,
    SYSTEM_DIRECTIVE_SHA256,
)
from tbin_format import (
    DTYPE_F32,
    DTYPE_Q4_0,
    Q4_BLOCK_SIZE,
    TBIN_MAGIC,
    TBIN_VERSION,
    crc32c,
    quantize_q4_0,
    read_tbin_meta,
)

MAX_SHARD_BYTES = int(1.85 * 1024 * 1024 * 1024)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=BASE_MODEL_ID)
    parser.add_argument("--out-prefix", default="kaden-code-31b-q4")
    parser.add_argument("--cache-dir", default="./hf_tmp_shard")
    parser.add_argument("--keep-source-shards", action="store_true")
    args = parser.parse_args()

    index_path = hf_hub_download(args.base_model, "model.safetensors.index.json", cache_dir=args.cache_dir)
    with open(index_path, "r", encoding="utf-8") as f:
        weight_map: Dict[str, str] = json.load(f)["weight_map"]
    shard_files = sorted(set(weight_map.values()))
    print(f"Found {len(shard_files)} source safetensors shard(s): {shard_files}", flush=True)

    out_idx = 0
    manifest: List[Dict] = []
    cur_bytes = 0
    out_shards: List[Dict] = []
    total_params = 0
    tmp_payload = f"{args.out_prefix}.payload.tmp"
    pf = open(tmp_payload, "wb")

    def flush():
        nonlocal out_idx, manifest, cur_bytes, pf
        pf.close()
        if not manifest:
            os.remove(tmp_payload)
            return
        out_path = f"{args.out_prefix}.part{out_idx:02d}.tbin"
        meta = {
            "format": "tbin-v1.1",
            "model_name": MODEL_NAME,
            "base_model": args.base_model,
            "license": LICENSE_NOTICE,
            "quant": "q4_0",
            "shard_index": out_idx,
            "thinking_mode": True,
            "system_prompt": SYSTEM_DIRECTIVE,
            "system_prompt_sha256": SYSTEM_DIRECTIVE_SHA256,
            "generation_defaults": GENERATION_DEFAULTS,
            "exported_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "tensors": manifest,
        }
        meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        meta_crc = crc32c(meta_bytes)
        header = struct.pack("<4sHHIII", TBIN_MAGIC, TBIN_VERSION, 0, len(meta_bytes), len(manifest), meta_crc)
        with open(out_path, "wb") as out_f:
            out_f.write(header)
            out_f.write(meta_bytes)
            with open(tmp_payload, "rb") as rf:
                while True:
                    chunk = rf.read(16 * 1024 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
        os.remove(tmp_payload)

        size_bytes = os.path.getsize(out_path)
        verified = read_tbin_meta(out_path)
        assert verified["system_prompt_sha256"] == SYSTEM_DIRECTIVE_SHA256
        out_shards.append(
            {
                "path": out_path,
                "size_bytes": size_bytes,
                "size_gib": round(size_bytes / (1024 ** 3), 3),
                "n_tensors": len(manifest),
                "meta_crc32c": f"{meta_crc:08x}",
                "under_2gb": size_bytes < 2 * 1024 ** 3,
            }
        )
        print(f"wrote {out_path} ({size_bytes / (1024**3):.3f} GiB, {len(manifest)} tensors)", flush=True)
        out_idx += 1
        manifest = []
        cur_bytes = 0
        pf = open(tmp_payload, "wb")

    for sf_name in shard_files:
        print(f"Downloading shard {sf_name}...", flush=True)
        sf_path = hf_hub_download(args.base_model, sf_name, cache_dir=args.cache_dir)
        with safe_open(sf_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                t = f.get_tensor(key)
                total_params += int(t.numel())
                arr = t.float().numpy()
                use_q4 = arr.ndim == 2 and arr.size >= Q4_BLOCK_SIZE
                if use_q4:
                    blob, _ = quantize_q4_0(arr)
                    dtype_code = DTYPE_Q4_0
                else:
                    blob = arr.tobytes()
                    dtype_code = DTYPE_F32
                if manifest and (cur_bytes + len(blob) > MAX_SHARD_BYTES):
                    flush()
                pf.write(blob)
                manifest.append(
                    {"name": key, "dtype": dtype_code, "shape": list(arr.shape), "offset": cur_bytes, "length": len(blob)}
                )
                cur_bytes += len(blob)
        if not args.keep_source_shards and os.path.exists(sf_path):
            os.remove(sf_path)

    flush()
    if pf and not pf.closed:
        pf.close()
    if os.path.exists(tmp_payload):
        os.remove(tmp_payload)

    index_out = {
        "model_name": MODEL_NAME,
        "base_model": args.base_model,
        "license": LICENSE_NOTICE,
        "quant": "q4_0",
        "total_params": total_params,
        "total_size_gib": round(sum(s["size_bytes"] for s in out_shards) / (1024 ** 3), 3),
        "system_prompt_embedded_in_tbin": True,
        "system_prompt_sha256": SYSTEM_DIRECTIVE_SHA256,
        "generation_defaults": GENERATION_DEFAULTS,
        "shards": out_shards,
    }
    with open(f"{args.out_prefix}.index.json", "w", encoding="utf-8") as f:
        json.dump(index_out, f, indent=2)
    print(json.dumps(index_out, indent=2))


if __name__ == "__main__":
    main()
