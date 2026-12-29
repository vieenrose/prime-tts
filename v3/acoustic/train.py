# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""Train PrimeCALM-16k (primary) + LSD flow-map head.

Features:
  - Balanced bilingual corpus sampling: 40% libritts_r, 30% aishell3 (excl. eval spks), 30% cv_zhtw
  - Zero-shot .pvoice speaker prompt conditioning (up to PV=62 frames from another utterance of same speaker,
    with 15% prompt dropout)
  - Causal phone prefill + autoregressive audio frames with latent noise augmentation against exposure bias
  - Joint rectified flow-matching (s=t) + dyadic Shortcut/LSD flow-map consistency (s<t) so 1-step & 2-step work
  - 3-way monotonic pointer supervision (delta in {0, 1, 2}, EOS when p + delta >= L)
  - Periodic dev validation + streaming synthesis EOS / length-ratio checks + resumable checkpoints

Usage:
  python train.py --cache runs/cache --run runs/primary --steps 150000
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from infer import decode_primedec_onnx, synthesize_torch
from model import D_MODEL, PV_MAX, Z_DIM, PrimeCALM

CORPUS_WEIGHTS = {"libritts_r": 0.40, "aishell3": 0.30, "cv_zhtw": 0.30}


class CachedDataset:
    def __init__(self, cache_dir: Path, split: str, filter_cv: bool = True):
        self.rows = [json.loads(x) for x in open(cache_dir / f"{split}.jsonl", encoding="utf-8")]
        self.z = np.memmap(cache_dir / f"{split}.z.bin", dtype=np.float16, mode="r").reshape(-1, Z_DIM)
        self.ph = np.memmap(cache_dir / f"{split}.ph.bin", dtype=np.uint8, mode="r").reshape(-1, 3)
        self.align = np.memmap(cache_dir / f"{split}.align.bin", dtype=np.uint16, mode="r")

        self.valid_by_corpus = {}
        self.by_speaker = {}
        dropped = 0
        for i, r in enumerate(self.rows):
            T, L = r["frames"], r["n_phones"]
            if T < 4 or T > 250 or L < 1 or L > 2 * T:
                dropped += 1
                continue
            if filter_cv and r["corpus"] == "cv_zhtw":
                if r.get("snr", 100.0) < 10.0 or r.get("clip", 0.0) > 0.05:
                    dropped += 1
                    continue
            self.valid_by_corpus.setdefault(r["corpus"], []).append(i)
            self.by_speaker.setdefault(r["speaker"], []).append(i)
        self.valid_by_corpus = {k: np.array(v, dtype=np.int64) for k, v in self.valid_by_corpus.items()}
        self.all_valid = np.concatenate(list(self.valid_by_corpus.values())) if self.valid_by_corpus else np.zeros(0, dtype=np.int64)
        print(f"Dataset[{split}]: valid={len(self.all_valid)}/{len(self.rows)} (dropped {dropped}), "
              f"corpora={{ {', '.join(f'{k}: {len(v)}' for k, v in self.valid_by_corpus.items())} }}", flush=True)

    def get_item(self, idx: int, trim_silence: bool = True):
        r = self.rows[idx]
        z = np.array(self.z[r["z_off"]:r["z_off"] + r["frames"]], dtype=np.float32)
        ph = np.array(self.ph[r["ph_off"]:r["ph_off"] + r["n_phones"]], dtype=np.int64)
        al = np.array(self.align[r["z_off"]:r["z_off"] + r["frames"]], dtype=np.int64)
        if trim_silence and len(ph) >= 2 and len(z) > 8:
            # Trim excessive leading (al==0) silence to <=2 frames and trailing (al==L-1) silence to <=3 frames
            # Preserves al[0]==0, al[-1] in {L-2, L-1}, and delta in {0, 1, 2}.
            nz0 = np.where(al > 0)[0]
            s = max(0, int(nz0[0]) - 2) if len(nz0) else 0
            L = len(ph)
            nzL = np.where(al < L - 1)[0]
            e = min(len(z), int(nzL[-1]) + 4) if len(nzL) else len(z)
            if e - s >= 4:
                z = z[s:e]
                al = al[s:e]
        return r, z, ph, al

    def sample_prompt(self, idx: int, rng: np.random.Generator, dropout: float = 0.15):
        if rng.random() < dropout:
            return np.zeros((0, Z_DIM), dtype=np.float32)
        spk = self.rows[idx]["speaker"]
        pool = self.by_speaker.get(spk, [])
        if len(pool) < 2:
            return np.zeros((0, Z_DIM), dtype=np.float32)
        for _ in range(8):
            other = int(pool[rng.integers(len(pool))])
            if other != idx:
                _, z, _, _ = self.get_item(other, trim_silence=True)
                if len(z) <= PV_MAX:
                    return z
                # Half the time use full PV_MAX=62, half random [25..62]
                plen = PV_MAX if rng.random() < 0.5 else int(rng.integers(25, PV_MAX + 1))
                off = int(rng.integers(0, len(z) - plen + 1))
                return z[off:off + plen]
        return np.zeros((0, Z_DIM), dtype=np.float32)


def build_batch(ds: CachedDataset, idxs, rng: np.random.Generator, prompt_dropout: float = 0.15,
                z_noise_max: float = 0.25, z_std: np.ndarray = None):
    """Assemble padded batch tensors for fast batched causal training."""
    items = []
    for idx in idxs:
        r, z, ph, al = ds.get_item(int(idx))
        pz = ds.sample_prompt(int(idx), rng, dropout=prompt_dropout)
        T, L, P = len(z), len(ph), len(pz)
        # Pointer delta targets for f = 0..T-1
        delta = np.empty(T, dtype=np.int64)
        if T > 1:
            delta[:-1] = np.clip(al[1:] - al[:-1], 0, 2)
        delta[-1] = int(np.clip(L - al[-1], 1, 2))
        items.append((pz, ph, z, al, delta, P, L, T))

    B = len(items)
    L_max = max(it[6] for it in items)
    S_max = max(it[5] + it[6] + it[7] - 1 for it in items)
    T_max = max(it[7] for it in items)

    ph_ids = np.zeros((B, L_max), dtype=np.int64)
    ph_tone = np.zeros((B, L_max), dtype=np.int64)
    ph_lang = np.zeros((B, L_max), dtype=np.int64)
    ph_mask = np.zeros((B, L_max), dtype=np.float32)

    z_seq = np.zeros((B, S_max, Z_DIM), dtype=np.float32)
    # Gather index into U [B, L_max, D] for every sequence position; -1 means zero vector (prompt/pad)
    u_gather = np.full((B, S_max), -1, dtype=np.int64)

    aud_pos = np.zeros((B, T_max), dtype=np.int64)
    aud_mask = np.zeros((B, T_max), dtype=np.bool_)
    z_tgt = np.zeros((B, T_max, Z_DIM), dtype=np.float32)
    ptr_tgt = np.zeros((B, T_max), dtype=np.int64)

    for b, (pz, ph, z, al, delta, P, L, T) in enumerate(items):
        ph_ids[b, :L] = ph[:, 0]
        ph_tone[b, :L] = ph[:, 1]
        ph_lang[b, :L] = ph[:, 2]
        ph_mask[b, :L] = 1.0

        # 1. Prompt: [0 .. P-1], x=0 (u_gather=-1), z=pz
        if P > 0:
            z_seq[b, :P] = pz
        # 2. Phone prefill: [P .. P+L-1], x=U[0..L-1], z=0
        u_gather[b, P:P + L] = np.arange(L, dtype=np.int64)
        # 3. Audio steps f=1..T-1 at [P+L .. P+L+T-2], x=U[al[1..T-1]], z=z_noisy[0..T-2]
        if T > 1:
            u_gather[b, P + L:P + L + T - 1] = al[1:]
            if z_noise_max > 0:
                sigma = float(rng.uniform(0.0, z_noise_max))
                scale = z_std[None, :] if z_std is not None else 1.0
                z_prev = z[:-1] + sigma * scale * rng.standard_normal(z[:-1].shape).astype(np.float32)
            else:
                z_prev = z[:-1]
            z_seq[b, P + L:P + L + T - 1] = z_prev

        # Output positions predicting frame f=0..T-1 are [P+L-1 .. P+L+T-2]
        aud_pos[b, :T] = np.arange(P + L - 1, P + L + T - 1, dtype=np.int64)
        aud_mask[b, :T] = True
        z_tgt[b, :T] = z
        ptr_tgt[b, :T] = delta

    return {
        "ph_ids": torch.from_numpy(ph_ids),
        "ph_tone": torch.from_numpy(ph_tone),
        "ph_lang": torch.from_numpy(ph_lang),
        "ph_mask": torch.from_numpy(ph_mask),
        "z_seq": torch.from_numpy(z_seq),
        "u_gather": torch.from_numpy(u_gather),
        "aud_pos": torch.from_numpy(aud_pos),
        "aud_mask": torch.from_numpy(aud_mask),
        "z_tgt": torch.from_numpy(z_tgt),
        "ptr_tgt": torch.from_numpy(ptr_tgt),
    }


def sample_train_indices(ds: CachedDataset, batch_size: int, rng: np.random.Generator):
    corpora = list(ds.valid_by_corpus.keys())
    probs = np.array([CORPUS_WEIGHTS.get(c, 1.0) for c in corpora], dtype=np.float64)
    probs /= probs.sum()
    chosen = rng.choice(corpora, size=batch_size, p=probs)
    idxs = [int(ds.valid_by_corpus[c][rng.integers(len(ds.valid_by_corpus[c]))]) for c in chosen]
    return idxs


def forward_loss(model: PrimeCALM, ema_lsd: nn.Module, batch: dict, lsd_w: float, ptr_w: float):
    dev = next(model.parameters()).device
    ph_ids = batch["ph_ids"].to(dev, non_blocking=True)
    ph_tone = batch["ph_tone"].to(dev, non_blocking=True)
    ph_lang = batch["ph_lang"].to(dev, non_blocking=True)
    ph_mask = batch["ph_mask"].to(dev, non_blocking=True)
    z_seq = batch["z_seq"].to(dev, non_blocking=True)
    u_gather = batch["u_gather"].to(dev, non_blocking=True)
    aud_pos = batch["aud_pos"].to(dev, non_blocking=True)
    aud_mask = batch["aud_mask"].to(dev, non_blocking=True)
    z_tgt = batch["z_tgt"].to(dev, non_blocking=True)
    ptr_tgt = batch["ptr_tgt"].to(dev, non_blocking=True)

    U = model.phone_enc(ph_ids, ph_tone, ph_lang, mask=ph_mask)  # [B, L_max, D]
    B, S_max = u_gather.shape
    valid_u = u_gather >= 0
    safe_idx = u_gather.clamp(min=0).unsqueeze(-1).expand(B, S_max, D_MODEL)
    x_seq = torch.gather(U, 1, safe_idx) * valid_u.unsqueeze(-1).to(U.dtype)

    h_seq, ptr_seq = model.backbone.forward_train(x_seq, z_seq)  # [B, S_max, D], [B, S_max, 3]

    # Gather audio-frame hidden states and pointer logits
    T_max = aud_pos.shape[1]
    h_aud = torch.gather(h_seq, 1, aud_pos.unsqueeze(-1).expand(B, T_max, D_MODEL))
    ptr_aud = torch.gather(ptr_seq, 1, aud_pos.unsqueeze(-1).expand(B, T_max, 3))

    # Flatten valid audio frames
    h_flat = h_aud[aud_mask]       # [N, D]
    ptr_flat = ptr_aud[aud_mask]   # [N, 3]
    z1 = z_tgt[aud_mask].float()   # [N, 32]
    d_tgt = ptr_tgt[aud_mask]      # [N]
    N = h_flat.shape[0]

    # 1. Pointer cross-entropy
    loss_ptr = F.cross_entropy(ptr_flat.float(), d_tgt)
    ptr_acc = (ptr_flat.argmax(-1) == d_tgt).float().mean()

    # 2. Rectified flow-matching loss (s = t)
    x0 = torch.randn_like(z1)
    t = torch.sigmoid(torch.randn(N, device=dev)).clamp(1e-3, 1.0 - 1e-3)
    xt = (1.0 - t[:, None]) * x0 + t[:, None] * z1
    st_fm = torch.stack([t, t], dim=-1)
    v_fm = model.lsd(h_flat, xt.to(h_flat.dtype), st_fm.to(h_flat.dtype)).float()
    loss_fm = F.mse_loss(v_fm, z1 - x0)

    # 3. Dyadic Shortcut / LSD flow-map consistency loss (s < t)
    loss_lsd = torch.zeros((), device=dev)
    if lsd_w > 0.0 and N >= 4:
        M = max(4, N // 2)
        h_sub = h_flat[:M]
        z1_sub = z1[:M]
        x0_sub = torch.randn_like(z1_sub)
        # Dyadic half-step d in {1/16, 1/8, 1/4, 1/2} -> full step 2*d in {1/8, 1/4, 1/2, 1}
        k = torch.randint(0, 4, (M,), device=dev)
        d_vals = torch.tensor([1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0 / 2], device=dev)
        n_slots = torch.tensor([8, 4, 2, 1], device=dev)
        d = d_vals[k]
        # Random grid start s in {0, 2d, ..., 1 - 2d}
        slot = (torch.rand(M, device=dev) * n_slots[k].float()).floor()
        s = slot * (2.0 * d)
        m = s + d
        t_end = s + 2.0 * d
        xs = (1.0 - s[:, None]) * x0_sub + s[:, None] * z1_sub

        with torch.no_grad():
            h_sg = h_sub.detach()
            is_base = (k == 0)
            st1 = torch.stack([s, torch.where(is_base, s, m)], dim=-1)
            v1 = ema_lsd(h_sg, xs.to(h_sg.dtype), st1.to(h_sg.dtype)).float()
            xm = xs + d[:, None] * v1
            st2 = torch.stack([m, torch.where(is_base, m, t_end)], dim=-1)
            v2 = ema_lsd(h_sg, xm.to(h_sg.dtype), st2.to(h_sg.dtype)).float()
            v_tgt = 0.5 * (v1 + v2)

        st_full = torch.stack([s, t_end], dim=-1)
        v_pred = model.lsd(h_sub, xs.to(h_sub.dtype), st_full.to(h_sub.dtype)).float()
        loss_lsd = F.mse_loss(v_pred, v_tgt)

    loss = loss_fm + lsd_w * loss_lsd + ptr_w * loss_ptr
    return loss, {
        "loss": float(loss.item()),
        "fm": float(loss_fm.item()),
        "lsd": float(loss_lsd.item()),
        "ptr": float(loss_ptr.item()),
        "ptr_acc": float(ptr_acc.item()),
    }


@torch.no_grad()
def evaluate_dev(model: PrimeCALM, dev_ds: CachedDataset, dec_sess=None, sample_dir: Path = None, step: int = 0):
    model.eval()
    rng = np.random.default_rng(0)
    # Fixed subset of 128 dev utterances (mix of corpora)
    idxs = rng.choice(dev_ds.all_valid, size=min(128, len(dev_ds.all_valid)), replace=False)
    agg = {"fm": [], "lsd": [], "ptr": [], "ptr_acc": []}
    for i in range(0, len(idxs), 16):
        batch = build_batch(dev_ds, idxs[i:i + 16], rng, prompt_dropout=0.0, z_noise_max=0.0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, m = forward_loss(model, model.lsd, batch, lsd_w=0.5, ptr_w=0.25)
        for k in agg:
            agg[k].append(m[k])

    # Streaming synthesis check on 8 dev utterances (4 per corpus if available)
    synth_idxs = []
    for c in sorted(dev_ds.valid_by_corpus.keys()):
        synth_idxs.extend(dev_ds.valid_by_corpus[c][:4].tolist())
    eos_ok, len_ratios = [], []
    for j, idx in enumerate(synth_idxs):
        r, z_gt, ph, _ = dev_ds.get_item(idx)
        pz = dev_ds.sample_prompt(idx, rng, dropout=0.0)
        out = synthesize_torch(model, ph[:, 0], ph[:, 1], ph[:, 2], prompt_z=pz, steps=2, temp=0.7, max_frames=200)
        eos_ok.append(1.0 if out["eos"] else 0.0)
        len_ratios.append(len(out["z"]) / max(len(z_gt), 1))
        if dec_sess is not None and sample_dir is not None and j < 4:
            sample_dir.mkdir(parents=True, exist_ok=True)
            wav = decode_primedec_onnx(dec_sess, out["z"], step=1)
            sf.write(sample_dir / f"step{step:06d}_{r['corpus']}_{j}.wav", np.clip(wav, -1, 1), 16000)

    res = {k: float(np.mean(v)) for k, v in agg.items()}
    res["eos_rate"] = float(np.mean(eos_ok)) if eos_ok else 0.0
    res["len_ratio"] = float(np.mean(len_ratios)) if len_ratios else 0.0
    model.train()
    return res


def update_ema(ema: nn.Module, model: nn.Module, decay: float):
    with torch.no_grad():
        for p_e, p in zip(ema.parameters(), model.parameters()):
            p_e.lerp_(p.data, 1.0 - decay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="runs/cache", type=Path)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--codec-onnx", default="runs/codec/zhtw_v2/primedec_16k.onnx", type=Path)
    ap.add_argument("--steps", type=int, default=150000)
    ap.add_argument("--total-steps", type=int, default=0, help="Cosine schedule horizon (defaults to --steps)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--lsd-start", type=int, default=2000)
    ap.add_argument("--lsd-w", type=float, default=0.5)
    ap.add_argument("--ptr-w", type=float, default=0.25)
    ap.add_argument("--z-noise", type=float, default=0.25)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    run_dir = a.run.expanduser()
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = a.cache.expanduser()

    train_ds = CachedDataset(cache_dir, "train", filter_cv=True)
    dev_ds = CachedDataset(cache_dir, "dev", filter_cv=False)
    stats = np.load(cache_dir / "stats.npz")
    z_std = np.maximum(stats["z_std"].astype(np.float32), 0.1)

    dec_sess = None
    if a.codec_onnx.expanduser().exists():
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        dec_sess = ort.InferenceSession(str(a.codec_onnx.expanduser()), so, providers=["CPUExecutionProvider"])

    model = PrimeCALM().cuda()
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    print(f"PrimeCALM params={model.param_counts()}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=1e-2)

    start_step = 0
    best_score = 1e9
    last_ckpt = run_dir / "last.pt"
    if last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        best_score = float(ck.get("best_score", 1e9))
        print(f"Resumed from {last_ckpt} at step {start_step} (best_score={best_score:.4f})", flush=True)

    rng = np.random.default_rng(1234 + start_step)
    t0 = time.time()
    acc = {"loss": [], "fm": [], "lsd": [], "ptr": [], "ptr_acc": []}

    sched_total = a.total_steps if a.total_steps > 0 else a.steps
    for step in range(start_step + 1, a.steps + 1):
        # Cosine LR with linear warmup
        if step <= a.warmup:
            lr = a.lr * step / max(a.warmup, 1)
        else:
            prog = min(1.0, (step - a.warmup) / max(sched_total - a.warmup, 1))
            lr = a.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        # Ramp LSD consistency weight smoothly after lsd_start
        if step < a.lsd_start:
            cur_lsd_w = 0.0
        else:
            ramp = min(1.0, (step - a.lsd_start) / max(1000 if not a.smoke else 50, 1))
            cur_lsd_w = a.lsd_w * ramp

        idxs = sample_train_indices(train_ds, a.batch_size, rng)
        batch = build_batch(train_ds, idxs, rng, prompt_dropout=0.15, z_noise_max=a.z_noise, z_std=z_std)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, m = forward_loss(model, ema.lsd, batch, lsd_w=cur_lsd_w, ptr_w=a.ptr_w)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        decay = min(0.999, (1.0 + step) / (10.0 + step))
        update_ema(ema, model, decay)

        for k in acc:
            acc[k].append(m[k])

        if step % a.log_every == 0 or step == a.steps:
            dt = time.time() - t0
            sps = (step - start_step) / max(dt, 1e-3)
            msg = (f"step {step:6d}/{a.steps} loss={np.mean(acc['loss']):.4f} "
                   f"fm={np.mean(acc['fm']):.4f} lsd={np.mean(acc['lsd']):.4f} "
                   f"ptr={np.mean(acc['ptr']):.4f} acc={np.mean(acc['ptr_acc']):.3f} "
                   f"lr={lr:.2e} ({sps:.1f} step/s)")
            print(msg, flush=True)
            for k in acc:
                acc[k].clear()

        if step % a.eval_every == 0 or step == a.steps:
            dev_m = evaluate_dev(ema, dev_ds, dec_sess=dec_sess, sample_dir=run_dir / "samples", step=step)
            score = dev_m["fm"] + 0.5 * dev_m["lsd"] + 0.25 * dev_m["ptr"]
            print(f"  [DEV step {step}] {json.dumps(dev_m)} score={score:.4f}", flush=True)
            # Atomic save last.pt
            tmp = run_dir / "last.tmp"
            torch.save({
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "opt": opt.state_dict(),
                "step": step,
                "best_score": min(best_score, score),
                "dev": dev_m,
            }, tmp)
            tmp.rename(last_ckpt)
            if score < best_score:
                best_score = score
                btmp = run_dir / "best.tmp"
                torch.save({"ema": ema.state_dict(), "step": step, "dev": dev_m}, btmp)
                btmp.rename(run_dir / "best.pt")
            # Update STATUS.md
            (run_dir / "STATUS.md").write_text(
                f"step={step}/{a.steps} score={score:.4f} best={best_score:.4f} "
                f"fm={dev_m['fm']:.4f} lsd={dev_m['lsd']:.4f} ptr_acc={dev_m['ptr_acc']:.3f} "
                f"eos={dev_m['eos_rate']:.2f} len_ratio={dev_m['len_ratio']:.2f}\n",
                "utf-8",
            )

    ftmp = run_dir / "ema_final.tmp"
    torch.save({"ema": ema.state_dict(), "step": a.steps, "best_score": best_score}, ftmp)
    ftmp.rename(run_dir / "ema_final.pt")
    print(f"TRAINING DONE: {a.steps} steps, best_score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
