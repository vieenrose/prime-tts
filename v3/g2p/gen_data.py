#!/usr/bin/env python3
"""Synthesize polyphone training sentences with gemma-4-E4B-it (Apache-2.0) on one GPU via transformers.

    gen_data.py <out.jsonl> <eval dir>
Each row: {"t": sentence, "y": [[position, reading, weight]]}. A label is only given where the reading is
known by construction: the requested phrase, or a fixed word of the hand-written table (weight 1); other
polyphone positions get the table default at weight 0.15. Sentences sharing any 8-character span with an
evaluation sentence are dropped.
"""
import json
import pathlib
import random
import re
import sys
import time

from bopomofo import from_marked
from frontend import Frontend

HERE = pathlib.Path(__file__).resolve().parent
STYLES = ["日常口語對話", "新聞報導", "客服或公告用語", "工作與校園生活"]
PATTERNS = {   # context-dependent readings: productive frames on top of the listed usages
    ("得", "ㄉㄟˇ"): [s + "得" + v for s in ["我", "你", "他", "我們", "大家", "這次", "明天就"] for v in
                     ["趕快", "先去", "再想想", "自己來", "加班", "出門", "回家", "準備", "注意", "小心"]],
    ("地", "ㄉㄜ˙"): [a + "地" + v for a, v in zip(
        "悄悄 靜靜 好好 狠狠 緩緩 紛紛 不斷 耐心 努力 高興 快速 簡單 熱情 專心 小聲 用力 主動 順利 清楚 興奮".split(),
        "走 看 休息 瞪 站起來 離開 增加 解釋 工作 笑 成長 說明 招呼 聽 說 推 幫忙 完成 寫 跑".split())],
    ("得", "ㄉㄜ˙"): [v + "得" + a for v, a in zip(
        "唱 跳 畫 講 長 吃 睡 玩 過 忙 累 氣 笑 哭 冷 熱 學 考 打 變".split(),
        "很好聽 很棒 真像 太快 很高 很飽 很沉 很開心 不錯 不可開交 說不出話 直跳腳 肚子痛 很傷心 發抖 受不了 很快 很理想 很漂亮 越來越好".split())],
}


def items():
    out = []
    for line in (HERE / "data" / "polyphones.src").read_text("utf-8").split("\n"):
        if not line or line.startswith("#"):
            continue
        char, reading, locked, usages = line.split("|")
        r = from_marked(reading)
        for phrase in locked.split() + usages.split() + PATTERNS.get((char, reading), []):
            if char in phrase:
                out.append((char, r, phrase))
    return out


def grams(s, n=8):
    s = re.sub(r"[^\u3400-\u9fff]", "", s)
    return {s[i:i + n] for i in range(max(len(s) - n + 1, 1))} if s else set()


def main():
    out_path, eval_dir = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    held = set()
    for f in eval_dir.glob("*.jsonl"):
        for line in f.read_text("utf-8").split("\n"):
            if line.strip():
                held |= grams(json.loads(line)["text"])

    import os
    import torch
    from transformers import AutoModelForMultimodalLM, AutoTokenizer
    name = os.environ.get("GEN_MODEL", "google/gemma-4-E4B-it")
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    model = AutoModelForMultimodalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda",
                                                     attn_implementation="sdpa").eval()
    torch.manual_seed(1)
    todo, prompts = [], []
    rng = random.Random(0)
    for char, r, phrase in items():
        long_phrase = len(phrase) > 4
        for style in (STYLES if not long_phrase else rng.sample(STYLES, 2)):
            msg = (f"請用臺灣慣用的繁體中文，以{style}的風格寫出20個不同的句子。"
                   f"每一句都必須原封不動地包含「{phrase}」這幾個字，句子長短和內容要多變。"
                   "每行一句，不要編號，不要任何說明。")
            todo.append((char, r, phrase))
            prompts.append(tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False))
    print("items", len(items()), "prompts", len(prompts), flush=True)
    raw, batch, t0 = out_path.with_suffix(".raw.jsonl"), 96, time.time()
    res = [json.loads(x) for x in raw.read_text("utf-8").split("\n") if x] if raw.exists() else []   # resume
    with raw.open("a", encoding="utf-8") as f:
        for i in range(len(res), len(prompts), batch):
            x = tok(prompts[i:i + batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.inference_mode():
                g = model.generate(**x, do_sample=True, temperature=1.0, top_p=0.95, max_new_tokens=700,
                                   pad_token_id=tok.pad_token_id)
            for text in tok.batch_decode(g[:, x.input_ids.shape[1]:], skip_special_tokens=True):
                res.append(text)
                f.write(json.dumps(text, ensure_ascii=False) + "\n")
            f.flush()
            print(f"generated {len(res)}/{len(prompts)} {time.time() - t0:.0f}s", flush=True)
    fe = Frontend(neural=False)
    seen, n, dropped = set(), 0, 0
    with out_path.open("w", encoding="utf-8") as f:
        for (char, r, phrase), o in zip(todo, res):
            for line in o.split("\n"):
                s = re.sub(r"^[\s\d.、)\-*•]+", "", line).strip().strip("「」\"*")
                if phrase not in s or not 4 <= len(s) <= 90 or s in seen:
                    continue
                seen.add(s)
                if grams(s) & held:
                    dropped += 1
                    continue
                y = {}
                for i, c in enumerate(s):
                    if len(fe.cands.get(c, ())) > 1:
                        y[i] = (fe.cands[c][0], 0.15)
                for i, lr in fe._lock(s, fe.words).items():
                    if len(fe.cands.get(s[i], ())) > 1:
                        y[i] = (lr, 1.0)
                at = s.find(phrase)
                while at >= 0:
                    for j, c in enumerate(phrase):
                        if c == char:
                            y[at + j] = (r, 1.0)
                    at = s.find(phrase, at + 1)
                f.write(json.dumps({"t": s, "y": [[i, a, w] for i, (a, w) in sorted(y.items())]},
                                   ensure_ascii=False) + "\n")
                n += 1
    print("sentences", n, "dropped_eval_overlap", dropped)


if __name__ == "__main__":
    main()
