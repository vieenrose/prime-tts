#!/usr/bin/env python3
"""Train the polyphone disambiguator.  train_poly.py <train.jsonl> <out dir>"""
import collections
import json
import math
import pathlib
import random
import sys

import torch
import torch.nn.functional as F

from frontend import load_polyphones
from models import PolyNet, export, n_params

VOCAB, BUDGET = 4000, 1_700_000


def main():
    train_path, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    rng = random.Random(0)
    cands, _ = load_polyphones()
    cands = {c: r for c, r in cands.items() if len(r) > 1}
    labels = sorted({r for rs in cands.values() for r in rs})
    lid = {r: i for i, r in enumerate(labels)}
    rows = [json.loads(x) for x in train_path.read_text("utf-8").split("\n") if x]
    rng.shuffle(rows)
    ndev = max(len(rows) // 50, 1)
    held, rows = rows[:ndev], rows[ndev:]
    freq = collections.Counter(c for r in rows for c in r["t"])
    chars = ["<pad>", "<unk>"] + sorted(set(cands) | {c for c, _ in freq.most_common(VOCAB - 2 - len(cands))
                                                       if freq[c] > 1})
    chars = chars[:VOCAB]
    cid = {c: i for i, c in enumerate(chars)}
    count = collections.Counter((r["t"][i], y) for r in rows for i, y, w in r["y"] if w == 1)
    top = {c: max((count[c, r] for r in rs), default=1) for c, rs in cands.items()}
    balance = {(c, r): min(max(top[c] / max(count[c, r], 1), 1) ** 0.5, 6.0) for c, rs in cands.items() for r in rs}
    mask = torch.zeros(len(chars), len(labels), dtype=torch.bool)
    for c, rs in cands.items():
        mask[cid[c], [lid[r] for r in rs]] = True
    dev = "cuda"
    mask = mask.to(dev)
    model = PolyNet(len(chars), len(labels), drop=0.1).to(dev)
    print("poly params", n_params(model), "vocab", len(chars), "labels", len(labels), "train", len(rows),
          "heldout", len(held), flush=True)
    assert n_params(model) <= BUDGET
    encoded = [([cid.get(c, 1) for c in r["t"]],
                [(i, lid[y], w * (balance[r["t"][i], y] if w == 1 else 1)) for i, y, w in r["y"] if r["t"][i] in cands])
               for r in rows]

    def collate(items, augment):
        T = max(len(x) for x, _ in items)
        ids = torch.zeros(len(items), T, dtype=torch.long)
        y = torch.full((len(items), T), -1, dtype=torch.long)
        w = torch.zeros(len(items), T)
        for b, (x, labs) in enumerate(items):
            ids[b, :len(x)] = torch.tensor(x)
            for i, lab, weight in labs:
                y[b, i], w[b, i] = lab, weight
        if augment:
            drop = (torch.rand_like(w) < 0.04) & (y < 0) & (ids > 0)
            ids[drop] = 1
        return ids.to(dev), y.to(dev), w.to(dev)

    def joined(batch):
        """glue a random neighbour sentence before/after, so clause boundaries vary like real paragraphs"""
        out = []
        for x, labs in batch:
            if rng.random() < 0.3:
                x2, labs2 = encoded[rng.randrange(len(encoded))]
                if rng.random() < 0.5:
                    x, labs, x2, labs2 = x2, labs2, x, labs
                x, labs = x + x2, labs + [(i + len(x), a, w) for i, a, w in labs2]
            out.append((x, labs))
        return out

    def evaluate():
        model.eval()
        ok = n = 0
        with torch.no_grad():
            for i in range(0, len(held), 256):
                items = [([cid.get(c, 1) for c in r["t"]], [(j, lid[a], w) for j, a, w in r["y"]
                                                            if r["t"][j] in cands]) for r in held[i:i + 256]]
                ids, y, w = collate(items, False)
                sel = (y >= 0) & (w == 1)
                logits = model(ids)[sel].masked_fill(~mask[ids[sel]], -1e9)
                ok += (logits.argmax(-1) == y[sel]).sum().item()
                n += sel.sum().item()
        model.train()
        return ok / n

    epochs, bs = 24, 256
    steps = epochs * math.ceil(len(encoded) / bs)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps, pct_start=0.05)
    best = 0.0
    for ep in range(epochs):
        rng.shuffle(encoded)
        for i in range(0, len(encoded), bs):
            ids, y, w = collate(joined(encoded[i:i + bs]), True)
            sel = y >= 0
            logits = model(ids)[sel].masked_fill(~mask[ids[sel]], -1e9)
            loss = (F.cross_entropy(logits, y[sel], reduction="none") * w[sel]).sum() / w[sel].sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sch.step()
        acc = evaluate()
        print(f"epoch {ep + 1} loss {loss.item():.4f} heldout synthetic acc {acc:.4f}", flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), out / "poly.pt")
    model.load_state_dict(torch.load(out / "poly.pt"))
    export(model, out, "poly", len(chars))
    info = {"params": n_params(model), "heldout_synthetic_acc": best, "train_sentences": len(rows)}
    oov = json.loads((out / "oov_info.json").read_text())
    total = info["params"] + oov["params"]
    assert total <= 2_200_000, total
    (out / "g2p_meta.json").write_text(json.dumps(
        {"chars": chars, "labels": labels, "letters": oov.pop("letters"), "oov_phones": oov.pop("oov_phones"),
         "poly": info, "oov": oov, "total_params": total}, ensure_ascii=False))
    print("poly", info, "total params", total, flush=True)


if __name__ == "__main__":
    main()
