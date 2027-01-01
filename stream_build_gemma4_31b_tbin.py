"""Stream google/gemma-4-31B-it safetensors via HTTP Range requests -> sharded Q4_0 .tbin v1.1 (<=1.85 GiB).

Never downloads the full 49.8 GB safetensors shard to disk!
Instead:
1. Reads only the safetensors JSON header (a few KB via HTTP Range).
2. Streams one tensor at a time into RAM, converts BF16/F16/F32 -> Q4_0, writes to local shard.
3. Flushes each shard at <=1.85 GiB, optionally uploads straight to a GitHub Release, then deletes it
   so peak disk stays <2 GB and peak RAM stays <3 GB — fitting free GitHub Actions runners.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import struct
import subprocess
import time
from typing import Dict, List, Optional

import numpy as np
import requests

from kaden_code_directive import (
    BASE_MODEL_ID,
    GENERATION_DEFAULTS,
    LICENSE_NOTICE,
    MODEL_NAME,
    SYSTEM_DIRECTIVE,
    SYSTEM_DIRECTIVE_SHA256,
)
from tbin_format import DTYPE_F32, DTYPE_Q4_0, Q4_BLOCK_SIZE, TBIN_MAGIC, TBIN_VERSION, crc32c, quantize_q4_0

MAX_SHARD_BYTES = int(1.80 * 1024 * 1024 * 1024)


def hf_resolve_url(repo_id: str, filename: str) -> str:
    return f"https://huggingface.co/{repo_id}/resolve/main/{filename}"


def make_headers(hf_token: Optional[str]) -> Dict[str, str]:
    h = {"User-Agent": "kaden-code-31b-tbin-streamer/1.0"}
    if hf_token:
        h["Authorization"] = f"Bearer {hf_token}"
    return h


def fetch_range(session: requests.Session, url: str, start: int, end: int, headers: Dict[str, str], retries: int = 5) -> bytes:
    req_h = dict(headers)
    req_h["Range"] = f"bytes={start}-{end}"
    for attempt in range(retries):
        try:
            r = session.get(url, headers=req_h, timeout=180, allow_redirects=True)
            if r.status_code in (200, 206):
                data = r.content
                expected = end - start + 1
                if r.status_code == 206 and len(data) != expected:
                    raise IOError(f"Short range read: got {len(data)}, expected {expected}")
                return data
            raise IOError(f"HTTP {r.status_code}: {r.text[:200]}")
        except Exception as exc:
            if attempt + 1 == retries:
                raise
            wait = 2 ** attempt
            print(f"Retry {attempt + 1}/{retries} after error: {exc} (sleep {wait}s)", flush=True)
            time.sleep(wait)
    raise RuntimeError("Unreachable")


def decode_tensor(raw: bytes, dtype_str: str, shape: List[int]) -> np.ndarray:
    if dtype_str == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32).reshape(shape)
    if dtype_str == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    if dtype_str == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape)
    if dtype_str == "I64":
        return np.frombuffer(raw, dtype=np.int64).astype(np.float32).reshape(shape)
    if dtype_str == "U8":
        return np.frombuffer(raw, dtype=np.uint8).astype(np.float32).reshape(shape)
    raise ValueError(f"Unsupported safetensors dtype: {dtype_str}")


def upload_to_release(release_tag: str, file_path: str) -> None:
    print(f"Uploading {file_path} -> GitHub Release {release_tag}...", flush=True)
    subprocess.run(["gh", "release", "upload", release_tag, file_path, "--clobber"], check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=BASE_MODEL_ID)
    parser.add_argument("--out-prefix", default="kaden-code-31b-q4")
    parser.add_argument("--release-tag", default="")
    parser.add_argument("--max-shards", type=int, default=0, help="0 = build ALL shards")
    parser.add_argument("--delete-after-upload", action="store_true")
    parser.add_argument("--resume-from-shard", type=int, default=0)
    args = parser.parse_args()

    hf_token = os.environ.get("HF_TOKEN") or None
    headers = make_headers(hf_token)
    session = requests.Session()

    idx_url = hf_resolve_url(args.base_model, "model.safetensors.index.json")
    print(f"Fetching index: {idx_url}", flush=True)
    r = session.get(idx_url, headers=headers, timeout=60, allow_redirects=True)
    if r.status_code != 200:
        raise RuntimeError(f"Failed to fetch model.safetensors.index.json: HTTP {r.status_code} -> {r.text[:300]}")
    weight_map: Dict[str, str] = r.json()["weight_map"]
    shard_files = sorted(set(weight_map.values()))
    print(f"Source safetensors shards ({len(shard_files)}): {shard_files}", flush=True)

    # First read ONLY headers of each safetensors shard (tiny!)
    entries = []
    for sf in shard_files:
        url = hf_resolve_url(args.base_model, sf)
        len_bytes = fetch_range(session, url, 0, 7, headers)
        header_len = struct.unpack("<Q", len_bytes)[0]
        header_json = fetch_range(session, url, 8, 8 + header_len - 1, headers)
        header = json.loads(header_json.decode("utf-8"))
        data_base = 8 + header_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            s, e = meta["data_offsets"]
            entries.append((sf, url, data_base + s, data_base + e - 1, name, meta["dtype"], meta["shape"]))
    print(f"Total tensors indexed: {len(entries)}", flush=True)

    # Sort deterministically for clean resumable sharding
    entries.sort(key=lambda x: (x[0], x[2]))

    out_idx = 0
    manifest: List[Dict] = []
    cur_bytes = 0
    built_shards: List[Dict] = []
    total_params = 0
    tmp_payload = f"{args.out_prefix}.payload.tmp"
    pf = open(tmp_payload, "wb")

    def flush():
        nonlocal out_idx, manifest, cur_bytes, pf
        pf.close()
        if not manifest:
            if os.path.exists(tmp_payload):
                os.remove(tmp_payload)
            return
        if out_idx < args.resume_from_shard:
            print(f"Skipping already-built shard part{out_idx:02d}", flush=True)
            os.remove(tmp_payload)
        else:
            path = f"{args.out_prefix}.part{out_idx:02d}.tbin"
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
            with open(path, "wb") as out_f:
                out_f.write(header)
                out_f.write(meta_bytes)
                with open(tmp_payload, "rb") as rf:
                    while True:
                        chunk = rf.read(16 * 1024 * 1024)
                        if not chunk:
                            break
                        out_f.write(chunk)
            os.remove(tmp_payload)
            size_bytes = os.path.getsize(path)
            info = {
                "path": path,
                "size_bytes": size_bytes,
                "size_gib": round(size_bytes / (1024 ** 3), 3),
                "n_tensors": len(manifest),
                "meta_crc32c": f"{meta_crc:08x}",
                "under_2gb": size_bytes < 2 * 1024 ** 3,
            }
            built_shards.append(info)
            print(f"Wrote {path}: {info['size_gib']} GiB, {info['n_tensors']} tensors, meta_crc32c={info['meta_crc32c']}", flush=True)
            if args.release_tag:
                upload_to_release(args.release_tag, path)
                if args.delete_after_upload:
                    os.remove(path)
        out_idx += 1
        manifest = []
        cur_bytes = 0
        pf = open(tmp_payload, "wb")

    # Estimate size of each tensor to skip downloading already-built shards cleanly
    t0 = time.perf_counter()
    for i, (sf, url, abs_s, abs_e, name, dtype_str, shape) in enumerate(entries):
        n_elem = int(np.prod(shape))
        total_params += n_elem
        use_q4 = len(shape) == 2 and n_elem >= Q4_BLOCK_SIZE
        est_bytes = ((n_elem + Q4_BLOCK_SIZE - 1) // Q4_BLOCK_SIZE) * 18 if use_q4 else n_elem * 4

        if manifest and (cur_bytes + est_bytes > MAX_SHARD_BYTES):
            flush()
            if args.max_shards > 0 and len(built_shards) >= args.max_shards:
                print(f"Reached --max-shards={args.max_shards}; stopping cleanly.", flush=True)
                break

        if out_idx < args.resume_from_shard:
            manifest.append({"name": name, "dtype": 0, "shape": shape, "offset": cur_bytes, "length": est_bytes})
            cur_bytes += est_bytes
            continue

        raw = fetch_range(session, url, abs_s, abs_e, headers)
        arr = decode_tensor(raw, dtype_str, shape)
        del raw
        if use_q4:
            blob, _ = quantize_q4_0(arr)
            dtype_code = DTYPE_Q4_0
        else:
            blob = arr.tobytes()
            dtype_code = DTYPE_F32
        del arr

        pf.write(blob)
        manifest.append({"name": name, "dtype": dtype_code, "shape": shape, "offset": cur_bytes, "length": len(blob)})
        cur_bytes += len(blob)

        if (i + 1) % 25 == 0 or i == 0:
            elapsed = time.perf_counter() - t0
            print(f"[{i+1}/{len(entries)}] shard={out_idx} cur={cur_bytes/(1024**3):.2f} GiB last={name} ({elapsed:.0f}s)", flush=True)

    if not (args.max_shards > 0 and len(built_shards) >= args.max_shards):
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
        "system_prompt_embedded_in_tbin": True,
        "system_prompt_sha256": SYSTEM_DIRECTIVE_SHA256,
        "generation_defaults": GENERATION_DEFAULTS,
        "shards": built_shards,
        "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    with open(f"{args.out_prefix}.index.json", "w", encoding="utf-8") as f:
        json.dump(index_out, f, indent=2)
    print(json.dumps(index_out, indent=2), flush=True)


if __name__ == "__main__":
    main()
