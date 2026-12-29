# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""Encode every manifest utterance with frozen open kyutai/mimi (512-d @ 12.5 Hz).

Writes per split under <root>/<out>/:
  <split>.h.bin     float16 [total_frames, 512] continuous Mimi encoder latents
  <split>.flac.bin  concatenated lossless 16 kHz PCM-16 FLAC blobs (one per utterance)
  <split>.jsonl     manifest rows with offset (frames), frames, flac_off (bytes), flac_len (bytes)
and stats.npz (per-channel float32 h_mean, h_std computed on train or first split).

Usage: python extract_latents.py [--splits dev eval_en eval_zhtw train] [--limit N] [--out latents]
"""
import argparse
import io
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import soxr
import torch
from torch.utils.data import DataLoader, Dataset

from mimi import H_DIM, encode_latents, load_mimi


class Audio(Dataset):
    def __init__(self, rows):
        self.rows, self.tables = rows, {}

    def __len__(self):
        return len(self.rows)

    def read(self, r):
        if "row" in r:
            if r["path"] not in self.tables:
                self.tables = {r["path"]: pq.read_table(r["path"], columns=["audio"]).column("audio")}
            return sf.read(io.BytesIO(self.tables[r["path"]][r["row"]]["bytes"].as_py()), dtype="float32")
        return sf.read(r["path"], dtype="float32")

    def __getitem__(self, i):
        wav, sr = self.read(self.rows[i])
        if wav.ndim > 1:
            wav = wav.mean(1)
        w24 = soxr.resample(wav, sr, 24000, quality="VHQ").astype(np.float32)
        w16 = soxr.resample(wav, sr, 16000, quality="VHQ").astype(np.float32)
        frames = math.ceil(len(w24) / 1920)
        w24 = np.pad(w24, (0, frames * 1920 - len(w24)))
        w16 = np.pad(w16[:frames * 1280], (0, max(0, frames * 1280 - len(w16))))
        w16_i16 = (np.clip(w16, -1, 1) * 32767).astype(np.int16)
        buf = io.BytesIO()
        sf.write(buf, w16_i16, 16000, format="FLAC", subtype="PCM_16")
        return i, torch.from_numpy(w24), w16_i16, buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/media/big-disk-2/primetts-v3/codec", type=Path)
    ap.add_argument("--splits", nargs="+", default=["dev", "eval_en", "eval_zhtw", "train"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="latents")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    mimi = load_mimi()
    out = a.root / a.out
    out.mkdir(exist_ok=True)
    for split in a.splits:
        if (out / f"{split}.jsonl").exists():
            print(f"{split}: already extracted, skipping", flush=True)
            continue
        rows = [json.loads(x) for x in open(a.root / "manifest" / f"{split}.jsonl", encoding="utf-8")]
        rows = rows[:a.limit] if a.limit else rows
        index, offset, flac_off = [], 0, 0
        s1 = np.zeros(H_DIM, dtype=np.float64)
        s2 = np.zeros(H_DIM, dtype=np.float64)
        with open(out / f"{split}.flac.bin", "wb") as ff, open(out / f"{split}.h.bin", "wb") as fh:
            for i, w24, _, flac_bytes in DataLoader(Audio(rows), batch_size=None, num_workers=a.workers,
                                                    prefetch_factor=4):
                h = encode_latents(mimi, w24[None, None].cuda())[0].float().cpu().numpy()
                expected = len(w24) // 1920
                assert h.shape == (expected, H_DIM) and np.isfinite(h).all(), (h.shape, expected)
                s1 += h.sum(axis=0, dtype=np.float64)
                s2 += (h.astype(np.float64) ** 2).sum(axis=0)
                ff.write(flac_bytes)
                fh.write(h.astype(np.float16).tobytes())
                index.append(dict(rows[i], offset=offset, frames=len(h),
                                  flac_off=flac_off, flac_len=len(flac_bytes)))
                offset += len(h)
                flac_off += len(flac_bytes)
                if (len(index) % 20000) == 0:
                    print(f"{split}: {len(index)}/{len(rows)} utterances ({offset} frames)", flush=True)
        with open(out / f"{split}.tmp", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in index)
        (out / f"{split}.tmp").rename(out / f"{split}.jsonl")
        if split == "train" or not (out / "stats.npz").exists():
            mean = (s1 / offset).astype(np.float32)
            std = np.sqrt(np.maximum(s2 / offset - mean.astype(np.float64) ** 2, 1e-8)).astype(np.float32)
            np.savez(out / "stats.npz", mean=mean, std=std, h_dim=H_DIM, frames=offset, split=split)
        print(f"{split}: DONE {len(index)} utterances, {offset} frames, "
              f"flac={flac_off / 1e9:.2f}GB h16={offset * H_DIM * 2 / 1e9:.2f}GB", flush=True)


if __name__ == "__main__":
    main()
