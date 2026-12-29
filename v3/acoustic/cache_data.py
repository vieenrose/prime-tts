# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""Precompute compact Phase 2 cache (~1 GB on /) for PrimeCALM-16k training and evaluation.

Per split under <out>/:
  <split>.z.bin      float16 [total_frames, 32] deterministic VAE bottleneck latents (mu) at 12.5 Hz
  <split>.ph.bin     uint8   [total_phones, 3]  (phone_id, tone_id, lang_id in {0, 1})
  <split>.jsonl      manifest rows with z_off, frames, ph_off, n_phones (+ corpus, speaker, text, dur)
and stats.npz (per-channel float32 z_mean, z_std, logvar from frozen zhtw_v2 LinearVAEBottleneck).

Strictly excludes all 41 eval_aishell3 speakers from train.
Usage: python cache_data.py --out runs/cache [--splits dev eval_en eval_zhtw eval_aishell3 train]
"""
import argparse
import io
import json
import logging
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import soxr
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

# Allow importing v3/codec and v3/g2p regardless of CWD
HERE = Path(__file__).resolve().parent
for p in (HERE.parent / "codec", HERE.parent / "g2p", HERE / "codec_src", HERE / "g2p_src"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from frontend import Frontend
from mimi import encode_latents, load_mimi
from primedec import LinearVAEBottleneck, Z
from symbols import SYMBOLS

logging.getLogger("prime-g2p-tw").setLevel(logging.ERROR)


class AudioDataset(IterableDataset):
    """Contiguous-shard IterableDataset so each parquet file is read at most once per worker."""

    def __init__(self, rows):
        self.rows = rows

    def __iter__(self):
        info = get_worker_info()
        n = len(self.rows)
        if info is None:
            start, end = 0, n
        else:
            per = math.ceil(n / info.num_workers)
            start = info.id * per
            end = min(n, start + per)
        cur_path = None
        cur_col = None
        for i in range(start, end):
            r = self.rows[i]
            try:
                if "row" in r:
                    p = r["path"]
                    if p != cur_path:
                        cur_col = pq.read_table(p, columns=["audio"]).column("audio")
                        cur_path = p
                    wav, sr = sf.read(io.BytesIO(cur_col[r["row"]]["bytes"].as_py()), dtype="float32")
                else:
                    wav, sr = sf.read(r["path"], dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(1)
                w24 = soxr.resample(wav, sr, 24000, quality="HQ").astype(np.float32)
                frames = math.ceil(len(w24) / 1920)
                if frames <= 0:
                    continue
                w24 = np.pad(w24, (0, frames * 1920 - len(w24)))
                yield i, w24, frames
            except Exception as e:
                print(f"[warn] failed reading {r.get('path')}: {e}", flush=True)


def collate_audio(batch):
    valid = [(i, w, f) for i, w, f in batch if w is not None and f > 0]
    if not valid:
        return [], None, []
    max_len = max(len(w) for _, w, _ in valid)
    arr = np.zeros((len(valid), max_len), dtype=np.float32)
    idxs, frames = [], []
    for j, (i, w, f) in enumerate(valid):
        arr[j, :len(w)] = w
        idxs.append(i)
        frames.append(f)
    return idxs, torch.from_numpy(arr), frames


_CAPS_APOS = re.compile(r"\b[A-Z]+'[A-Z']+\b")


def g2p_rows(rows, g2p_model_dir):
    assert len(SYMBOLS) <= 128, f"N_SYMBOLS={len(SYMBOLS)} > 128"
    fe = Frontend(model_dir=g2p_model_dir, threads=4)
    phones_list = []
    t0 = time.time()
    for idx, r in enumerate(rows):
        text = _CAPS_APOS.sub(lambda m: m.group(0).lower(), r["text"])
        try:
            out = fe(text)
        except Exception as e:
            print(f"[warn] g2p failed on idx={idx} text={text!r}: {e}", flush=True)
            phones_list.append(np.zeros((0, 3), dtype=np.uint8))
            continue
        pids = out["phone_ids"]
        tids = out["tone_ids"]
        # Map lang_id to {0, 1} to match Phase 0 phone_enc.onnx (2, d) & runner.c (en=1, zh/punct=0)
        lids = [1 if l == 1 else 0 for l in out["lang_ids"]]
        arr = np.stack([pids, tids, lids], axis=1).astype(np.uint8) if pids else np.zeros((0, 3), dtype=np.uint8)
        phones_list.append(arr)
        if (idx + 1) % 50000 == 0:
            print(f"  g2p {idx + 1}/{len(rows)} ({time.time() - t0:.1f}s)", flush=True)
    print(f"  g2p done {len(rows)} rows in {time.time() - t0:.1f}s", flush=True)
    return phones_list


def load_manifest(split, manifest_root, eval_aishell3_path, excluded_spks):
    if split == "eval_aishell3":
        path = Path(eval_aishell3_path)
    else:
        path = Path(manifest_root) / f"{split}.jsonl"
    rows = [json.loads(x) for x in open(path, encoding="utf-8")]
    if split == "train" and excluded_spks:
        before = len(rows)
        rows = [r for r in rows if r["speaker"] not in excluded_spks]
        print(f"train: excluded {before - len(rows)} utterances from {len(excluded_spks)} eval_aishell3 speakers -> {len(rows)}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-root", default="data/codec/manifest", type=Path)
    ap.add_argument("--eval-aishell3", default="runs/codec/manifests/eval_aishell3.jsonl", type=Path)
    ap.add_argument("--g2p-model-dir", default="data/g2p/models_v2", type=Path)
    ap.add_argument("--codec-ckpt", default="runs/codec/zhtw_v2/ema_final.pt", type=Path)
    ap.add_argument("--out", default="runs/cache", type=Path)
    ap.add_argument("--splits", nargs="+", default=["dev", "eval_en", "eval_zhtw", "eval_aishell3", "train"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    out = a.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)

    eval_ai_rows = [json.loads(x) for x in open(a.eval_aishell3.expanduser(), encoding="utf-8")]
    excluded_spks = {r["speaker"] for r in eval_ai_rows}
    print(f"Loaded {len(excluded_spks)} eval_aishell3 speakers to exclude from train", flush=True)

    ck = torch.load(a.codec_ckpt.expanduser(), map_location="cpu", weights_only=True)
    bn = LinearVAEBottleneck()
    bn.load_state_dict(ck["ema_bn"])
    bn.eval().cuda()
    logvar_np = bn.logvar.detach().cpu().numpy().astype(np.float32)

    mimi = load_mimi("cuda")

    for split in a.splits:
        idx_path = out / f"{split}.jsonl"
        if idx_path.exists():
            print(f"{split}: already cached at {idx_path}, skipping", flush=True)
            continue

        rows = load_manifest(split, a.manifest_root, a.eval_aishell3.expanduser(), excluded_spks)
        if a.limit:
            rows = rows[:a.limit]

        # Sort by duration for tight batching (minimal padding overhead in Mimi), then restore order or keep sorted
        # Keeping grouped by parquet path first for libritts_r? Actually sorting by (path, row) keeps parquet cache hot!
        # Since train.jsonl is already grouped by parquet file, batching sequential rows keeps parquet hits ~100%.
        print(f"=== {split}: {len(rows)} utterances ===", flush=True)
        phones_list = g2p_rows(rows, a.g2p_model_dir)

        z_off, ph_off = 0, 0
        s1 = np.zeros(Z, dtype=np.float64)
        s2 = np.zeros(Z, dtype=np.float64)
        index = []
        skipped = 0
        t0 = time.time()

        ds = AudioDataset(rows)
        dl = DataLoader(ds, batch_size=a.batch_size, num_workers=a.workers,
                        collate_fn=collate_audio, prefetch_factor=2 if a.workers > 0 else None)

        with open(out / f"{split}.z.bin", "wb") as fz, open(out / f"{split}.ph.bin", "wb") as fp:
            for step, (idxs, w24, frames_list) in enumerate(dl):
                if not idxs:
                    continue
                with torch.inference_mode():
                    h = encode_latents(mimi, w24[:, None].cuda()).transpose(1, 2).float()  # [B, 512, T_max]
                    mu = bn.encode(h).transpose(1, 2).cpu().numpy()                        # [B, T_max, 32]
                for b_i, row_idx in enumerate(idxs):
                    nf = frames_list[b_i]
                    ph = phones_list[row_idx]
                    if len(ph) == 0 or nf == 0:
                        skipped += 1
                        continue
                    z_u = mu[b_i, :nf]  # [nf, 32] float32
                    if not np.isfinite(z_u).all():
                        skipped += 1
                        continue
                    s1 += z_u.sum(axis=0, dtype=np.float64)
                    s2 += (z_u.astype(np.float64) ** 2).sum(axis=0)
                    fz.write(z_u.astype(np.float16).tobytes())
                    fp.write(ph.tobytes())
                    r = rows[row_idx]
                    rec = {
                        "corpus": r["corpus"],
                        "speaker": r["speaker"],
                        "text": r["text"],
                        "dur": float(r["dur"]),
                        "z_off": z_off,
                        "frames": nf,
                        "ph_off": ph_off,
                        "n_phones": int(len(ph)),
                    }
                    for k in ("snr", "clip", "rms"):
                        if k in r:
                            rec[k] = float(r[k])
                    index.append(rec)
                    z_off += nf
                    ph_off += int(len(ph))
                if (step + 1) % 500 == 0:
                    dt = time.time() - t0
                    print(f"  {split}: {len(index)}/{len(rows)} utts, {z_off} frames ({dt:.1f}s, {len(index)/dt:.1f} utt/s)", flush=True)

        tmp = out / f"{split}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in index)
        tmp.rename(idx_path)

        if split == "train" or not (out / "stats.npz").exists():
            mean = (s1 / max(z_off, 1)).astype(np.float32)
            std = np.sqrt(np.maximum(s2 / max(z_off, 1) - mean.astype(np.float64) ** 2, 1e-8)).astype(np.float32)
            np.savez(out / "stats.npz", z_mean=mean, z_std=std, logvar=logvar_np, frames=z_off, split=split)
            print(f"  saved stats.npz ({split}): z_mean range [{mean.min():.3f}, {mean.max():.3f}], z_std range [{std.min():.3f}, {std.max():.3f}]", flush=True)

        dt = time.time() - t0
        print(f"{split}: DONE {len(index)} utts (skipped {skipped}), {z_off} frames ({z_off*Z*2/1e6:.1f} MB), "
              f"{ph_off} phones ({ph_off*3/1e6:.1f} MB) in {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
