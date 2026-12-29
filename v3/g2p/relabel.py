#!/usr/bin/env python3
"""Replace the weak "table default" labels of gen_data.py with in-context judgements by gemma-4-E4B-it
(Apache-2.0): one multiple-choice question per polyphone position, read from the next-token logits.

    relabel.py <train.jsonl> <out.jsonl>
Weight-1 labels (known by construction) are kept. A weak label becomes the judged reading at weight 0.5
when the judge's probability is at least MIN_P, and is dropped otherwise. The judge's accuracy is measured
on a sample of the weight-1 positions and printed.
"""
import json
import os
import pathlib
import random
import sys
import time

from bopomofo import from_marked

HERE = pathlib.Path(__file__).resolve().parent
LETTERS = "ABCDEF"
MARKS = {"1": "", "2": "ˊ", "3": "ˇ", "4": "ˋ", "5": "˙"}
MIN_P, WEIGHT = 0.8, 0.5


def table():
    """char -> [(reading, example phrases)]"""
    out = {}
    for line in (HERE / "data" / "polyphones.src").read_text("utf-8").split("\n"):
        if not line or line.startswith("#"):
            continue
        char, reading, locked, usages = line.split("|")
        examples = [p for p in locked.split()[:4] + usages.split()[:4] if char in p][:5]
        out.setdefault(char, []).append((from_marked(reading), examples))
    return {c: v for c, v in out.items() if len(v) > 1}


def question(sentence, i, options):
    c = sentence[i]
    lines = [f"{LETTERS[k]}. {r[:-1]}{MARKS[r[-1]]}" + (f"（如：{'、'.join(ex)}）" if ex else "")
             for k, (r, ex) in enumerate(options)]
    return (f"句子：{sentence[:i]}【{c}】{sentence[i + 1:]}\n依照臺灣國語的讀音，句中標記【】的「{c}」字應該讀哪一個？\n"
            + "\n".join(lines) + "\n只回答一個英文字母。")


def main():
    src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    cands = table()
    rows = [json.loads(x) for x in src.read_text("utf-8").split("\n") if x]
    weak = [(n, i) for n, r in enumerate(rows) for i, _, w in r["y"] if w < 1 and r["t"][i] in cands]
    known = [(n, i, a) for n, r in enumerate(rows) for i, a, w in r["y"] if w == 1 and r["t"][i] in cands]
    sample = random.Random(0).sample(known, min(4000, len(known)))
    todo = weak + [(n, i) for n, i, _ in sample]
    print("weak positions", len(weak), "control positions", len(sample), flush=True)

    import torch
    from transformers import AutoModelForMultimodalLM, AutoTokenizer
    name = os.environ.get("GEN_MODEL", "google/gemma-4-E4B-it")
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    model = AutoModelForMultimodalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda",
                                                     attn_implementation="sdpa").eval()
    letter_ids = [tok.encode(x, add_special_tokens=False)[0] for x in LETTERS]
    prompts = [tok.apply_chat_template([{"role": "user", "content": question(rows[n]["t"], i, cands[rows[n]["t"][i]])}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
               for n, i in todo]
    order = sorted(range(len(todo)), key=lambda k: len(prompts[k]))
    result, batch, t0 = [None] * len(todo), 128, time.time()
    for s in range(0, len(order), batch):
        ks = order[s:s + batch]
        x = tok([prompts[k] for k in ks], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            logits = model(**x, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        full = logits.softmax(-1)
        for b, k in enumerate(ks):
            n, i = todo[k]
            options = cands[rows[n]["t"][i]]
            p = full[b, letter_ids[:len(options)]]
            j = int(p.argmax())
            result[k] = (options[j][0], float(p[j]))      # absolute probability: low if off-format
        if s // batch % 100 == 0:
            print(f"judged {s + len(ks)}/{len(todo)} {time.time() - t0:.0f}s", flush=True)

    control = list(zip(sample, result[len(weak):]))
    ok = sum(a == r for (_, _, a), (r, _) in control)
    sure = [(a == r) for (_, _, a), (r, p) in control if p >= MIN_P]
    print(f"judge on constructed labels: {ok / len(control):.4f}; at p>={MIN_P}: {sum(sure) / len(sure):.4f} "
          f"covering {len(sure) / len(control):.3f}", flush=True)
    judged = {k: v for k, v in zip(weak, result)}
    kept = changed = 0
    with dst.open("w", encoding="utf-8") as f:
        for n, r in enumerate(rows):
            y = []
            for i, a, w in r["y"]:
                if w == 1:
                    y.append([i, a, w])
                elif (n, i) in judged and judged[n, i][1] >= MIN_P:
                    y.append([i, judged[n, i][0], WEIGHT])
                    kept += 1
                    changed += judged[n, i][0] != a
            f.write(json.dumps({"t": r["t"], "y": y}, ensure_ascii=False) + "\n")
    print("weak labels kept", kept, "of", len(weak), "changed from default", changed, flush=True)


if __name__ == "__main__":
    main()
