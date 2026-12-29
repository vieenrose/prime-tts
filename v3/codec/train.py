# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""Jointly train LinearVAEBottleneck (512 -> 32) and PrimeDec-16k with on-the-fly frozen kyutai/mimi encoding.

Zero disk latent cache: reads raw audio directly from manifest/{train,dev}.jsonl (with per-worker
parquet shard buffering for LibriTTS-R), encodes 24-frame crops in batched bf16 on GPU, and retains
only last.pt + best.pt (+ ema_final.pt at end) under --run to keep disk usage < 600 MB.
Supports --corpus-weights, --exclude-speakers-from, and --init-from warm-start fine-tuning.
Usage: python train.py --run ~/primetts-v3-codec-runs/base [--variant base|wide] [--steps 300000]
"""
import argparse
import collections
import io
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import soxr
import torch
from torch.utils.data import DataLoader, IterableDataset

from losses import Discriminators, ReconLoss, d_loss, g_loss
from mimi import encode_latents, load_mimi
from primedec import LinearVAEBottleneck, build

SR_IN, SR_OUT = 24000, 16000
FRAME_24K, FRAME_16K = 1920, 1280


def crop_audio(wav, sr, seg_frames, rng):
    """Extract a random seg_frames crop (12.5 Hz) and resample to 24 kHz and 16 kHz."""
    if wav.ndim > 1:
        wav = wav.mean(1)
    need_s = seg_frames / 12.5
    need_src = int(round(need_s * sr))
    margin = int(round(0.02 * sr))
    if len(wav) > need_src + 2 * margin:
        start = int(rng.integers(0, len(wav) - need_src))
        s0 = max(0, start - margin)
        s1 = min(len(wav), start + need_src + margin)
        seg = wav[s0:s1]
        off_s = (start - s0) / sr
    else:
        seg = wav
        off_s = 0.0
    w24 = soxr.resample(seg, sr, SR_IN, quality="HQ").astype(np.float32)
    w16 = soxr.resample(seg, sr, SR_OUT, quality="HQ").astype(np.float32)
    o24 = int(round(off_s * SR_IN))
    o16 = int(round(off_s * SR_OUT))
    n24, n16 = seg_frames * FRAME_24K, seg_frames * FRAME_16K
    c24 = w24[o24:o24 + n24]
    c16 = w16[o16:o16 + n16]
    if len(c24) < n24:
        c24 = np.pad(c24, (0, n24 - len(c24)))
    if len(c16) < n16:
        c16 = np.pad(c16, (0, n16 - len(c16)))
    return np.clip(c24, -1.0, 1.0), np.clip(c16, -1.0, 1.0)


def parse_weights(spec):
    if not spec:
        return None
    out = {}
    for part in spec.split(","):
        k, v = part.split("=")
        out[k.strip()] = float(v.strip())
    return out


class OnTheFlyCrops(IterableDataset):
    """Corpus-weighted, shard-buffered random crop sampler over manifest/*.jsonl (zero disk cache)."""

    def __init__(self, manifest_path, seg_frames, corpus_weights=None, exclude_speakers=None, shard_draws=128):
        min_dur = seg_frames / 12.5
        excl = set(exclude_speakers or ())
        rows = [json.loads(x) for x in open(manifest_path, encoding="utf-8")]
        rows = [r for r in rows if r.get("dur", 0.0) >= min_dur and r.get("speaker") not in excl]
        by_corpus = collections.defaultdict(list)
        for r in rows:
            by_corpus[r["corpus"]].append(r)
        self.corpora = sorted(by_corpus.keys())
        self.buckets = {}
        raw_w = []
        for c in self.corpora:
            crows = by_corpus[c]
            if "row" in crows[0]:
                pq_map = collections.defaultdict(list)
                for r in crows:
                    pq_map[r["path"]].append(r["row"])
                paths = sorted(pq_map.keys())
                rids = [np.array(pq_map[p], dtype=np.int32) for p in paths]
                w = np.array([len(x) for x in rids], dtype=np.float64)
                w /= w.sum()
                self.buckets[c] = ("parquet", paths, rids, w)
            else:
                self.buckets[c] = ("file", [r["path"] for r in crows])
            raw_w.append(corpus_weights[c] if (corpus_weights and c in corpus_weights) else float(len(crows)))
        self.probs = np.array(raw_w, dtype=np.float64)
        self.probs /= self.probs.sum()
        self.seg_frames = seg_frames
        self.shard_draws = shard_draws
        summary = ", ".join(
            f"{c}: {len(by_corpus[c])} utts ({len({r['speaker'] for r in by_corpus[c]})} spk) p={p:.3f}"
            for c, p in zip(self.corpora, self.probs)
        )
        print(f"Sampler ({len(excl)} excluded spk): {summary}", flush=True)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(None if info is None else info.seed)
        pq_state = {}
        while True:
            try:
                c = self.corpora[int(rng.choice(len(self.corpora), p=self.probs))]
                bucket = self.buckets[c]
                if bucket[0] == "parquet":
                    _, paths, rids, w = bucket
                    cur_table, cur_rows, draws_left = pq_state.get(c, (None, None, 0))
                    if draws_left <= 0 or cur_table is None:
                        idx = int(rng.choice(len(paths), p=w))
                        cur_table = pq.read_table(paths[idx], columns=["audio"]).column("audio")
                        cur_rows = rids[idx]
                        draws_left = self.shard_draws
                    row_id = int(cur_rows[int(rng.integers(len(cur_rows)))])
                    pq_state[c] = (cur_table, cur_rows, draws_left - 1)
                    wav, sr = sf.read(io.BytesIO(cur_table[row_id]["bytes"].as_py()), dtype="float32")
                else:
                    paths = bucket[1]
                    wav, sr = sf.read(paths[int(rng.integers(len(paths)))], dtype="float32")
                w24, w16 = crop_audio(wav, sr, self.seg_frames, rng)
                yield torch.from_numpy(w24), torch.from_numpy(w16)
            except Exception:
                continue


def load_dev_batches(manifest_path, seg_frames, batch_size, n_batches=8):
    """Deterministic dev crop batches for reproducible dev_mel tracking."""
    rng = np.random.default_rng(0)
    min_dur = seg_frames / 12.5
    rows = [json.loads(x) for x in open(manifest_path, encoding="utf-8") if json.loads(x).get("dur", 0.0) >= min_dur]
    rng.shuffle(rows)
    tables, batches, b24, b16 = {}, [], [], []
    for r in rows:
        if "row" in r:
            if r["path"] not in tables:
                tables = {r["path"]: pq.read_table(r["path"], columns=["audio"]).column("audio")}
            wav, sr = sf.read(io.BytesIO(tables[r["path"]][r["row"]]["bytes"].as_py()), dtype="float32")
        else:
            wav, sr = sf.read(r["path"], dtype="float32")
        w24, w16 = crop_audio(wav, sr, seg_frames, rng)
        b24.append(torch.from_numpy(w24))
        b16.append(torch.from_numpy(w16))
        if len(b24) == batch_size:
            batches.append((torch.stack(b24), torch.stack(b16)))
            b24, b16 = [], []
            if len(batches) >= n_batches:
                break
    return batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-root", default="/media/big-disk-2/primetts-v3/codec/manifest", type=Path)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--variant", default="base")
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--adv-start", type=int, default=20_000)
    ap.add_argument("--kl-weight", type=float, default=0.05)
    ap.add_argument("--kl-warmup", type=int, default=10_000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seg", type=int, default=16)       # 1.28 s
    ap.add_argument("--ctx", type=int, default=8)        # extra frames of context, excluded from the losses
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lr-d", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--corpus-weights", default="")
    ap.add_argument("--exclude-speakers-from", type=Path)
    ap.add_argument("--init-from", type=Path)
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    run = a.run.expanduser()
    run.mkdir(parents=True, exist_ok=True)

    mimi = load_mimi()
    BN = LinearVAEBottleneck().cuda()
    G, D, rec = build(a.variant).cuda(), Discriminators().cuda(), ReconLoss().cuda()
    g_params = list(BN.parameters()) + list(G.parameters())
    opt_g = torch.optim.AdamW(g_params, a.lr, betas=(0.8, 0.9), fused=True)
    opt_d = torch.optim.AdamW(D.parameters(), a.lr_d, betas=(0.8, 0.9), fused=True)
    decay = lambda step: 0.5 ** (step / (a.steps / 3))     # x1/8 at the end
    sch_g = torch.optim.lr_scheduler.LambdaLR(opt_g, decay)
    sch_d = torch.optim.lr_scheduler.LambdaLR(opt_d, decay)
    ema = {k: v.clone() for k, v in G.state_dict().items()}
    ema_bn = {k: v.clone() for k, v in BN.state_dict().items()}
    step, best_dm, need_stats = 0, float("inf"), True

    if (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location="cuda", weights_only=True)
        G.load_state_dict(ck["g"]); BN.load_state_dict(ck["bn"]); D.load_state_dict(ck["d"])
        ema, ema_bn, step = ck["ema"], ck["ema_bn"], ck["step"]
        best_dm = ck.get("best_dm", float("inf"))
        opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
        sch_g.load_state_dict(ck["sch_g"]); sch_d.load_state_dict(ck["sch_d"])
        need_stats = False
        print(f"Resumed from {run / 'last.pt'} at step={step} best_dm={best_dm:.4f}", flush=True)
    elif a.init_from:
        ck = torch.load(a.init_from.expanduser(), map_location="cuda", weights_only=True)
        G.load_state_dict(ck["ema"]); BN.load_state_dict(ck["ema_bn"])
        if "d" in ck:
            D.load_state_dict(ck["d"])
        ema = {k: v.clone() for k, v in G.state_dict().items()}
        ema_bn = {k: v.clone() for k, v in BN.state_dict().items()}
        need_stats = False
        print(f"Warm-started from {a.init_from} (src step={ck.get('step')}, has_d={'d' in ck})", flush=True)

    excl_spk = None
    if a.exclude_speakers_from:
        ep = a.exclude_speakers_from.expanduser()
        excl_spk = {json.loads(x)["speaker"] for x in open(ep, encoding="utf-8")}
    loader = DataLoader(
        OnTheFlyCrops(a.manifest_root / "train.jsonl", a.seg + a.ctx,
                      corpus_weights=parse_weights(a.corpus_weights), exclude_speakers=excl_spk),
        batch_size=a.batch, num_workers=a.workers, pin_memory=True, prefetch_factor=4,
    )
    dev_raw = load_dev_batches(a.manifest_root / "dev.jsonl", a.seg + a.ctx, a.batch, n_batches=8)
    amp_dtype = torch.bfloat16 if a.bf16 else torch.float32

    # Pre-encode the 8 small dev batches in RAM (~25 MB) for fast, exact dev evaluation
    dev_batches = []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=a.bf16):
        for w24_d, w16_d in dev_raw:
            h_d = encode_latents(mimi, w24_d[:, None].cuda()).transpose(1, 2).float().cpu()
            dev_batches.append((h_d, w16_d))
    del dev_raw

    it = iter(loader)
    if need_stats:
        s1 = torch.zeros(512, dtype=torch.float64, device="cuda")
        s2 = torch.zeros(512, dtype=torch.float64, device="cuda")
        cnt = 0
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=a.bf16):
            for _ in range(50):
                w24_s, _ = next(it)
                hs = encode_latents(mimi, w24_s[:, None].cuda(non_blocking=True)).double()  # [B, T, 512]
                s1 += hs.sum(dim=(0, 1))
                s2 += (hs ** 2).sum(dim=(0, 1))
                cnt += hs.shape[0] * hs.shape[1]
        mean = (s1 / cnt).float()
        std = torch.sqrt((s2 / cnt - mean.double() ** 2).clamp(min=1e-8)).float()
        BN.h_mean.copy_(mean); BN.h_std.copy_(std)
        ema_bn["h_mean"].copy_(mean); ema_bn["h_std"].copy_(std)
        print(f"Estimated Mimi 512-d stats on {cnt} frames: mean_abs={mean.abs().mean():.4f} std={std.mean():.4f}", flush=True)

    cut = a.ctx * FRAME_16K
    t0, s0 = time.time(), step
    for w24, y in it:
        if step >= a.steps:
            break
        w24 = w24.cuda(non_blocking=True)
        y = y.cuda(non_blocking=True)[:, cut:]
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=a.bf16):
            h = encode_latents(mimi, w24[:, None]).transpose(1, 2)           # [B, 512, T]
        h = h.clone()                                                       # exit inference tensor mode
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=a.bf16):
            z, kl = BN(h, sample=True)
            y_hat = G(z)[:, cut:]
        y_hat_f = y_hat.float()
        adv_on = step >= a.adv_start
        ld = torch.zeros((), device="cuda")
        if adv_on:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=a.bf16):
                ld = d_loss(D(y), D(y_hat_f.detach()))
            opt_d.zero_grad(set_to_none=True)
            ld.backward()
            torch.nn.utils.clip_grad_norm_(D.parameters(), 10.0)
            opt_d.step()
            sch_d.step()
        stft, mel = rec(y_hat_f, y)
        beta = a.kl_weight * (min(1.0, step / a.kl_warmup) if a.kl_warmup > 0 else 1.0)
        loss = 45 * mel + 10 * stft + beta * kl.float()
        adv = fm = torch.zeros((), device="cuda")
        if adv_on:
            D.requires_grad_(False)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=a.bf16):
                with torch.no_grad():
                    real = D(y)
                adv, fm = g_loss(real, D(y_hat_f))
            loss = loss + 10 * adv.float() + 20 * fm.float()
        opt_g.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(g_params, 10.0)
        opt_g.step()
        sch_g.step()
        D.requires_grad_(True)
        step += 1
        with torch.no_grad():
            alpha = 0.001 if (step > 1000 or a.init_from is not None) else 1.0
            for k, v in G.state_dict().items():
                ema[k].lerp_(v, alpha)
            for k, v in BN.state_dict().items():
                ema_bn[k].lerp_(v, alpha)
        if step % 200 == 0 or step == a.steps:
            assert torch.isfinite(loss), "loss diverged"
            rate = (step - s0) / max(1e-6, time.time() - t0)
            line = (f"step={step} mel={mel.item():.3f} stft={stft.item():.3f} kl={kl.item():.3f} "
                    f"d={ld.item():.3f} adv={adv.item():.3f} fm={fm.item():.3f} gn={float(gn):.1f} "
                    f"{rate:.2f} it/s eta_h={(a.steps - step) / rate / 3600:.1f}")
            print(line, flush=True)
            with open(run / "train.log", "a") as f:
                f.write(line + "\n")
        if step % 2000 == 0 or step == a.steps:
            live_g = {k: v.clone() for k, v in G.state_dict().items()}
            live_bn = {k: v.clone() for k, v in BN.state_dict().items()}
            G.load_state_dict(ema); BN.load_state_dict(ema_bn)
            with torch.no_grad():
                dm = float(np.mean([
                    rec(G(BN.encode(hb.cuda()))[:, cut:].float(), yb.cuda()[:, cut:])[1].item()
                    for hb, yb in dev_batches
                ]))
            G.load_state_dict(live_g); BN.load_state_dict(live_bn)
            if dm < best_dm and (step >= a.adv_start or step == a.steps):
                best_dm = dm
                torch.save({"ema": ema, "ema_bn": ema_bn, "variant": a.variant, "step": step, "dev_mel": dm},
                           run / "best.tmp.pt")
                (run / "best.tmp.pt").rename(run / "best.pt")
            ck = {"g": G.state_dict(), "bn": BN.state_dict(), "d": D.state_dict(),
                  "ema": ema, "ema_bn": ema_bn, "step": step, "best_dm": best_dm, "variant": a.variant,
                  "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
                  "sch_g": sch_g.state_dict(), "sch_d": sch_d.state_dict()}
            torch.save(ck, run / "tmp.pt")
            (run / "tmp.pt").rename(run / "last.pt")
            if step == a.steps:
                torch.save({"ema": ema, "ema_bn": ema_bn, "variant": a.variant, "step": step, "dev_mel": dm},
                           run / "ema_final.pt")
            (run / "STATUS.md").write_text(f"step {step}/{a.steps}, dev mel L1 {dm:.4f} (best {best_dm:.4f})\n")
            print(f"step={step} dev_mel={dm:.4f} best={best_dm:.4f}", flush=True)


if __name__ == "__main__":
    main()
