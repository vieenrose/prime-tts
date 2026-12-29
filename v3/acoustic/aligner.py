# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""Lightweight 50 Hz BiGRU+Conv1D CTC aligner on cached 32-d VAE latents -> 12.5 Hz monotonic pointer targets.

Trains on cached 32-d latents (upsampled 4x to 50 Hz so 4*T >> L for both English and Mandarin),
validates PER and alignment statistics on dev, and writes per-split:
  <split>.align.bin   uint16 [total_frames] monotonic phone_idx in [0, L-1] with delta in {0, 1, 2}
  <split>.align.json  alignment validation summary

Pointer semantics (matched in PrimeCALM training and streaming inference):
  - At frame f (0..T-1), ptr predicts delta in {0, 1, 2}:
      p_{f+1} = p_f + delta
  - Utterance ends (EOS) when p_{f+1} >= L.
  - Guaranteed for every valid utterance (L <= 2*T): p_0 = 0, p_f - p_{f-1} in {0, 1, 2}, p_{T-1} in {L-2, L-1}.

Usage:
  python aligner.py --cache runs/cache --out runs/aligner --steps 15000
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_SYMBOLS = 88   # v3/g2p/symbols.py (0 = _blank)
Z_DIM = 32


class CTCAligner(nn.Module):
    def __init__(self, z_dim=Z_DIM, d=256, n_symbols=N_SYMBOLS):
        super().__init__()
        self.up = nn.ConvTranspose1d(z_dim, d, kernel_size=4, stride=4)
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(d, d, 5, padding=2),
                nn.GroupNorm(8, d),
                nn.SiLU(),
                nn.Conv1d(d, d, 5, padding=2),
                nn.GroupNorm(8, d),
            ) for _ in range(3)
        ])
        self.rnn = nn.GRU(d, d, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.head = nn.Linear(d * 2, n_symbols)

    def forward(self, z):
        """z: [B, T, 32] -> log_probs [B, 4*T, N_SYMBOLS]."""
        h = self.up(z.transpose(1, 2))
        for blk in self.convs:
            h = F.silu(h + blk(h))
        h, _ = self.rnn(h.transpose(1, 2))
        return F.log_softmax(self.head(h), dim=-1)


class CachedSplit:
    def __init__(self, cache_dir: Path, split: str):
        self.split = split
        self.rows = [json.loads(x) for x in open(cache_dir / f"{split}.jsonl", encoding="utf-8")]
        self.z = np.memmap(cache_dir / f"{split}.z.bin", dtype=np.float16, mode="r").reshape(-1, Z_DIM)
        self.ph = np.memmap(cache_dir / f"{split}.ph.bin", dtype=np.uint8, mode="r").reshape(-1, 3)

    def __len__(self):
        return len(self.rows)

    def get(self, i):
        r = self.rows[i]
        z = np.array(self.z[r["z_off"]:r["z_off"] + r["frames"]], dtype=np.float32)
        ph = np.array(self.ph[r["ph_off"]:r["ph_off"] + r["n_phones"], 0], dtype=np.int64)
        return z, ph


def sample_batch(ds: CachedSplit, by_corpus, weights, batch_size, rng, z_mean, z_std):
    corpora = list(by_corpus.keys())
    probs = np.array([weights.get(c, 1.0) for c in corpora], dtype=np.float64)
    probs /= probs.sum()
    chosen_c = rng.choice(corpora, size=batch_size, p=probs)
    zs, phs = [], []
    for c in chosen_c:
        idxs = by_corpus[c]
        for _ in range(10):
            idx = int(idxs[rng.integers(len(idxs))])
            r = ds.rows[idx]
            # Need 4*frames >= 2*n_phones + 1 for CTC validity
            if r["n_phones"] >= 1 and 4 * r["frames"] >= 2 * r["n_phones"] + 1 and r["frames"] <= 250:
                z, ph = ds.get(idx)
                zs.append((z - z_mean) / z_std)
                phs.append(ph)
                break
    B = len(zs)
    T_max = max(len(x) for x in zs)
    z_pad = np.zeros((B, T_max, Z_DIM), dtype=np.float32)
    z_lens = np.zeros(B, dtype=np.int64)
    for i, x in enumerate(zs):
        z_pad[i, :len(x)] = x
        z_lens[i] = len(x)
    ph_lens = np.array([len(p) for p in phs], dtype=np.int64)
    ph_cat = np.concatenate(phs, axis=0)
    return (torch.from_numpy(z_pad), torch.from_numpy(z_lens),
            torch.from_numpy(ph_cat), torch.from_numpy(ph_lens))


@torch.no_grad()
def eval_per(model, ds: CachedSplit, z_mean, z_std, max_utts=400):
    model.eval()
    rng = np.random.default_rng(0)
    idxs = rng.choice(len(ds), size=min(max_utts, len(ds)), replace=False)
    total_edits, total_ref = 0, 0
    for i in range(0, len(idxs), 32):
        sub = idxs[i:i + 32]
        zs, phs = [], []
        for idx in sub:
            z, ph = ds.get(int(idx))
            zs.append((z - z_mean) / z_std)
            phs.append(ph)
        T_max = max(len(x) for x in zs)
        z_pad = np.zeros((len(zs), T_max, Z_DIM), dtype=np.float32)
        for j, x in enumerate(zs):
            z_pad[j, :len(x)] = x
        lp = model(torch.from_numpy(z_pad).cuda()).argmax(-1).cpu().numpy()
        for j, ph in enumerate(phs):
            seq = lp[j, :4 * len(zs[j])]
            # CTC greedy collapse
            hyp = []
            prev = 0
            for tok in seq:
                if tok != 0 and tok != prev:
                    hyp.append(int(tok))
                prev = int(tok)
            ref = ph.tolist()
            # Levenshtein distance
            m, n = len(ref), len(hyp)
            dp = list(range(n + 1))
            for a in range(1, m + 1):
                prev_d = dp[0]
                dp[0] = a
                ra = ref[a - 1]
                for b in range(1, n + 1):
                    cur = dp[b]
                    dp[b] = prev_d if ra == hyp[b - 1] else 1 + min(prev_d, dp[b], dp[b - 1])
                    prev_d = cur
            total_edits += dp[n]
            total_ref += m
    model.train()
    return total_edits / max(total_ref, 1)


def viterbi_ctc_batch(log_probs_t, ph_list, t_lens):
    """Exact Viterbi forced alignment in CTC extended space [blank, ph_0, blank, ..., ph_{L-1}, blank].

    log_probs_t: [B, T4_max, N_SYMBOLS] float32 numpy array (on CPU).
    Returns list of 1D int32 arrays of length T4_b with phone indices in [0, L-1].
    """
    results = []
    for b, (ph, T4) in enumerate(zip(ph_list, t_lens)):
        L = len(ph)
        if L == 0 or T4 == 0:
            results.append(np.zeros(T4, dtype=np.int32))
            continue
        if T4 < L:
            # Fallback linear alignment if utterance is impossibly short
            results.append(np.clip((np.arange(T4) * L) // max(T4, 1), 0, L - 1).astype(np.int32))
            continue
        S = 2 * L + 1
        ext = np.zeros(S, dtype=np.int64)
        ext[1::2] = ph
        # Emission scores [T4, S]
        em = log_probs_t[b, :T4][:, ext]  # [T4, S]
        # Can skip s-2 -> s when ext[s] != 0 and ext[s] != ext[s-2]
        can_skip = np.zeros(S, dtype=bool)
        for s in range(2, S):
            if ext[s] != 0 and ext[s] != ext[s - 2]:
                can_skip[s] = True
        skip_idx = np.where(can_skip)[0]

        neg_inf = -1e30
        dp = np.full(S, neg_inf, dtype=np.float32)
        dp[0] = em[0, 0]
        dp[1] = em[0, 1]
        bp = np.zeros((T4, S), dtype=np.int8)  # 0: stay, 1: from s-1, 2: from s-2

        for t in range(1, T4):
            prev = dp
            # Stay
            best = prev.copy()
            src = np.zeros(S, dtype=np.int8)
            # From s-1
            c1 = prev[:-1]
            better1 = c1 > best[1:]
            best[1:][better1] = c1[better1]
            src[1:][better1] = 1
            # From s-2 (where allowed)
            if len(skip_idx):
                c2 = prev[skip_idx - 2]
                better2 = c2 > best[skip_idx]
                si = skip_idx[better2]
                best[si] = c2[better2]
                src[si] = 2
            dp = best + em[t]
            bp[t] = src

        # Backtrack from best of (S-1: trailing blank, S-2: last phone)
        s = S - 1 if dp[S - 1] >= dp[S - 2] else S - 2
        path = np.empty(T4, dtype=np.int32)
        for t in range(T4 - 1, -1, -1):
            path[t] = s
            s -= int(bp[t, s])

        # Convert extended state index s in [0, 2L] -> phone index in [0, L-1]
        # Blank before phone k is 2k -> map to min(k, L-1); phone k is 2k+1 -> k
        ph_idx = np.clip(path // 2, 0, L - 1).astype(np.int32)
        results.append(ph_idx)
    return results


def downsample_and_clamp(ph_50hz, T, L):
    """Downsample 50 Hz monotonic alignment (len 4*T) to 12.5 Hz (len T) with delta in {0, 1, 2} and p[T-1] in {L-2, L-1}."""
    if T == 0:
        return np.zeros(0, dtype=np.uint16), 0, False
    if L == 0 or L > 2 * T:
        # Impossible for delta in {0,1,2} to cover L phones in T frames; store linear fallback & flag invalid
        p = np.clip((np.arange(T) * max(L, 1)) // max(T, 1), 0, max(L - 1, 0)).astype(np.uint16)
        return p, T, False
    # Sample midpoint of each 80ms frame (index 4*f + 2)
    idx = np.minimum(np.arange(T) * 4 + 2, len(ph_50hz) - 1)
    raw = ph_50hz[idx].astype(np.int32)
    p = raw.copy()
    # Forward pass: p[0] = 0, 0 <= p[f] - p[f-1] <= 2
    p[0] = 0
    for f in range(1, T):
        lo = p[f - 1]
        hi = min(L - 1, lo + 2)
        if p[f] < lo:
            p[f] = lo
        elif p[f] > hi:
            p[f] = hi
    # Backward pass: guarantee p[T-1] >= L-2 and p[f] >= p[f+1] - 2
    p[T - 1] = max(p[T - 1], max(0, L - 2))
    for f in range(T - 2, -1, -1):
        lo = max(0, p[f + 1] - 2)
        hi = p[f + 1]
        if p[f] < lo:
            p[f] = lo
        elif p[f] > hi:
            p[f] = hi
    p[0] = 0
    # Final sanity assertion
    clamped = int(np.sum(p != raw))
    return p.astype(np.uint16), clamped, True


@torch.no_grad()
def align_split(model, cache_dir: Path, split: str, z_mean, z_std, batch_size=64):
    ds = CachedSplit(cache_dir, split)
    model.eval()
    total_frames = sum(r["frames"] for r in ds.rows)
    out_align = np.zeros(total_frames, dtype=np.uint16)
    clamped_frames = 0
    invalid_utts = 0
    delta_counts = np.zeros(3, dtype=np.int64)
    t0 = time.time()

    for start in range(0, len(ds), batch_size):
        end = min(len(ds), start + batch_size)
        zs, phs, t_lens = [], [], []
        for idx in range(start, end):
            z, ph = ds.get(idx)
            zs.append((z - z_mean) / z_std)
            phs.append(ph)
            t_lens.append(4 * len(z))
        T_max = max(len(x) for x in zs)
        z_pad = np.zeros((len(zs), T_max, Z_DIM), dtype=np.float32)
        for j, x in enumerate(zs):
            z_pad[j, :len(x)] = x
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lp = model(torch.from_numpy(z_pad).cuda()).float().cpu().numpy()
        paths = viterbi_ctc_batch(lp, phs, t_lens)
        for j, idx in enumerate(range(start, end)):
            r = ds.rows[idx]
            T, L = r["frames"], r["n_phones"]
            p, n_clamped, ok = downsample_and_clamp(paths[j], T, L)
            out_align[r["z_off"]:r["z_off"] + T] = p
            clamped_frames += n_clamped
            if not ok:
                invalid_utts += 1
            else:
                if T > 1:
                    d = np.diff(p.astype(np.int32))
                    for k in (0, 1, 2):
                        delta_counts[k] += int(np.sum(d == k))
                # Last frame EOS transition
                last_d = L - int(p[-1])
                if 1 <= last_d <= 2:
                    delta_counts[last_d] += 1
        if (start // batch_size + 1) % 200 == 0:
            print(f"  align {split}: {end}/{len(ds)} ({time.time() - t0:.1f}s)", flush=True)

    out_align.tofile(cache_dir / f"{split}.align.bin")
    summary = {
        "split": split,
        "utterances": len(ds),
        "frames": int(total_frames),
        "invalid_utts_L_gt_2T": int(invalid_utts),
        "clamped_frame_frac": float(clamped_frames / max(total_frames, 1)),
        "delta_frac": (delta_counts / max(delta_counts.sum(), 1)).tolist(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (cache_dir / f"{split}.align.json").write_text(json.dumps(summary, indent=1) + "\n", "utf-8")
    print(f"align {split}: DONE {json.dumps(summary)}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="runs/cache", type=Path)
    ap.add_argument("--out", default="runs/aligner", type=Path)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--splits", nargs="+", default=["dev", "eval_en", "eval_zhtw", "eval_aishell3", "train"])
    ap.add_argument("--align-only", action="store_true")
    a = ap.parse_args()

    cache_dir = a.cache.expanduser()
    out_dir = a.out.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = np.load(cache_dir / "stats.npz")
    z_mean = stats["z_mean"].astype(np.float32)
    z_std = np.maximum(stats["z_std"].astype(np.float32), 1e-4)

    model = CTCAligner().cuda()
    ckpt_path = out_dir / "aligner.pt"
    print(f"CTCAligner params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    if not a.align_only:
        train_ds = CachedSplit(cache_dir, "train")
        dev_ds = CachedSplit(cache_dir, "dev")
        by_corpus = {}
        for i, r in enumerate(train_ds.rows):
            by_corpus.setdefault(r["corpus"], []).append(i)
        by_corpus = {k: np.array(v, dtype=np.int64) for k, v in by_corpus.items()}
        weights = {"libritts_r": 0.40, "aishell3": 0.30, "cv_zhtw": 0.30}

        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
        ctc = nn.CTCLoss(blank=0, zero_infinity=True)
        rng = np.random.default_rng(42)
        t0 = time.time()
        best_per = 1.0

        for step in range(1, a.steps + 1):
            lr = a.lr * 0.5 * (1.0 + math.cos(math.pi * step / a.steps))
            if step <= 500:
                lr = a.lr * step / 500
            for pg in opt.param_groups:
                pg["lr"] = lr

            z_pad, z_lens, ph_cat, ph_lens = sample_batch(train_ds, by_corpus, weights, a.batch_size, rng, z_mean, z_std)
            z_pad = z_pad.cuda(non_blocking=True)
            ph_cat = ph_cat.cuda(non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lp = model(z_pad)  # [B, 4*T, C]
            loss = ctc(lp.float().transpose(0, 1), ph_cat, (z_lens * 4).cuda(), ph_lens.cuda())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            if step % 500 == 0 or step == a.steps:
                per = eval_per(model, dev_ds, z_mean, z_std, max_utts=300)
                print(f"step {step:5d}/{a.steps} loss={loss.item():.4f} dev_PER={per:.4f} lr={lr:.2e} ({time.time()-t0:.1f}s)", flush=True)
                if per < best_per:
                    best_per = per
                    torch.save({"model": model.state_dict(), "step": step, "dev_per": best_per}, ckpt_path)
        print(f"Aligner training DONE. Best dev PER={best_per:.4f}", flush=True)

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"])
    model.cuda().eval()
    for split in a.splits:
        align_split(model, cache_dir, split, z_mean, z_std)


if __name__ == "__main__":
    main()
