#!/usr/bin/env python3
"""English OOV G2P trained only on cmudict (BSD-2-Clause).  train_oov.py <out dir>"""
import json
import math
import pathlib
import random
import sys
import zlib

from frontend import Frontend

LETTERS = ["<pad>"] + list("abcdefghijklmnopqrstuvwxyz'.-")


def split(word):
    """Deterministic 90/5/5 by word; spelling variants of one stem stay together."""
    h = zlib.crc32(word.split("'")[0].rstrip("s").encode()) % 20
    return "test" if h == 0 else "dev" if h == 1 else "train"


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def per(pairs):
    """phoneme error rate with stress and ignoring stress"""
    strip = lambda s: [p.rstrip("012") for p in s]
    n = sum(len(r) for _, r in pairs)
    return (sum(edit_distance(h, r) for h, r in pairs) / n,
            sum(edit_distance(strip(h), strip(r)) for h, r in pairs) / n)


def main():
    import torch
    import torch.nn.functional as F

    from models import OovNet, export, n_params

    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    rng = random.Random(0)
    cmu = Frontend(neural=False).cmu
    data = {"train": [], "dev": [], "test": []}
    for w, p in cmu.items():
        data[split(w)].append((w, p.split()))
    phones = ["<blank>"] + sorted({x for _, p in cmu.items() for x in p.split()})
    pid = {p: i for i, p in enumerate(phones)}
    lid = {c: i for i, c in enumerate(LETTERS)}
    dev = "cuda"
    model = OovNet(len(LETTERS), len(phones), drop=0.1).to(dev)
    print("oov params", n_params(model), {k: len(v) for k, v in data.items()}, flush=True)

    def batch(rows):
        ids = torch.nn.utils.rnn.pad_sequence([torch.tensor([lid[c] for c in w]) for w, _ in rows], batch_first=True)
        tgt = torch.tensor([pid[x] for _, p in rows for x in p])
        return (ids.to(dev), tgt.to(dev), torch.tensor([2 * len(w) for w, _ in rows]),
                torch.tensor([len(p) for _, p in rows]))

    def decode(rows):
        model.eval()
        res = []
        with torch.no_grad():
            for i in range(0, len(rows), 512):
                chunk = rows[i:i + 512]
                best = model(batch(chunk)[0]).argmax(-1).cpu()
                for (w, ref), seq in zip(chunk, best):
                    hyp, prev = [], 0
                    for k in seq[:2 * len(w)].tolist():
                        if k and k != prev:
                            hyp.append(phones[k])
                        prev = k
                    res.append((hyp, ref))
        model.train()
        return res

    epochs, bs = 80, 512
    steps = epochs * math.ceil(len(data["train"]) / bs)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=0.02)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps, pct_start=0.05)
    best = 1.0
    for ep in range(epochs):
        rng.shuffle(data["train"])
        for i in range(0, len(data["train"]), bs):
            ids, tgt, il, tl = batch(data["train"][i:i + bs])
            lp = F.log_softmax(model(ids), -1).transpose(0, 1)
            loss = F.ctc_loss(lp, tgt, il, tl, zero_infinity=True)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sch.step()
        if ep % 4 == 3 or ep == epochs - 1:
            p, p0 = per(decode(data["dev"]))
            print(f"epoch {ep + 1} loss {loss.item():.3f} dev PER {p:.4f} (no stress {p0:.4f})", flush=True)
            if p < best:
                best = p
                torch.save(model.state_dict(), out / "oov.pt")
    model.load_state_dict(torch.load(out / "oov.pt"))
    p, p0 = per(decode(data["test"]))
    export(model, out, "oov", len(LETTERS))
    info = {"params": n_params(model), "dev_per": best, "test_per": p, "test_per_nostress": p0,
            "test_words": len(data["test"])}
    (out / "oov_info.json").write_text(json.dumps({**info, "letters": LETTERS, "oov_phones": phones}))
    print("test", info, flush=True)


if __name__ == "__main__":
    main()
