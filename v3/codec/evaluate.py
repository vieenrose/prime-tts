# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""Copy-synthesis gate on eval_en / eval_zhtw: gt, mimi_ref (upstream kyutai/mimi 32-cb ceiling), primedec_16k.

Encodes audio on-the-fly with frozen kyutai/mimi (zero latent cache needed).
Metrics: CER (Breeze-ASR-25 for zh-TW, Whisper large-v3 for EN), WavLM speaker cosine vs gt, UTMOS,
PESQ-wb, STOI. Writes <out>/metrics.json and 14 paired WAVs under <out>/samples/.
Usage: python evaluate.py --out ~/primetts-v3-codec-runs/base/eval --ckpt ~/primetts-v3-codec-runs/base/ema_final.pt
"""
import argparse
import io
import json
import math
import re
import unicodedata
from pathlib import Path

import jiwer
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import soxr
import torch
from opencc import OpenCC
from pesq import pesq
from pystoi import stoi
from torchaudio.functional import resample
from transformers import AutoFeatureExtractor, AutoModelForAudioXVector, pipeline

from primedec import LinearVAEBottleneck, build

ASR = {
    "eval_zhtw": ("MediaTek-Research/Breeze-ASR-25", "chinese"),
    "eval_aishell3": ("MediaTek-Research/Breeze-ASR-25", "chinese"),
    "eval_en": ("openai/whisper-large-v3", "english"),
}
SV = "microsoft/wavlm-base-plus-sv"
T2S = OpenCC("t2s")


def norm(text, split):
    text = unicodedata.normalize("NFKC", text).lower()
    if split in ("eval_zhtw", "eval_aishell3"):
        return "".join(c for c in T2S.convert(text) if c.isalnum())
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", text).split())


class EvalAudio:
    def __init__(self, rows):
        self.rows, self.tables = rows, {}

    def __getitem__(self, i):
        r = self.rows[i]
        if "row" in r:
            if r["path"] not in self.tables:
                self.tables = {r["path"]: pq.read_table(r["path"], columns=["audio"]).column("audio")}
            wav, sr = sf.read(io.BytesIO(self.tables[r["path"]][r["row"]]["bytes"].as_py()), dtype="float32")
        else:
            wav, sr = sf.read(r["path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(1)
        w24 = soxr.resample(wav, sr, 24000, quality="VHQ").astype(np.float32)
        w16 = soxr.resample(wav, sr, 16000, quality="VHQ").astype(np.float32)
        frames = math.ceil(len(w24) / 1920)
        w24 = np.pad(w24, (0, frames * 1920 - len(w24)))
        w16 = np.pad(w16[:frames * 1280], (0, max(0, frames * 1280 - len(w16))))
        return torch.from_numpy(w24), np.clip(w16, -1.0, 1.0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-root", default="/media/big-disk-2/primetts-v3/codec/manifest", type=Path)
    ap.add_argument("--extra-manifest-root", default="~/primetts-v3-codec-runs/manifests", type=Path)
    ap.add_argument("--splits", nargs="+", default=["eval_zhtw", "eval_en"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = a.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    dec = bn = mimi = None
    if a.ckpt:
        from mimi import decode_ref, encode_latents, load_mimi
        ck = torch.load(a.ckpt.expanduser(), map_location="cpu", weights_only=True)
        dec = build(ck["variant"])
        dec.load_state_dict(ck["ema"])
        dec.eval().cuda()
        bn = LinearVAEBottleneck()
        bn.load_state_dict(ck["ema_bn"])
        bn.eval().cuda()
        mimi = load_mimi()
    fe = AutoFeatureExtractor.from_pretrained(SV)
    sv = AutoModelForAudioXVector.from_pretrained(SV).eval().cuda()
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval().cuda()
    results = {}
    for split in a.splits:
        asr_id, lang = ASR[split]
        mpath = a.manifest_root / f"{split}.jsonl"
        if not mpath.exists():
            mpath = a.extra_manifest_root.expanduser() / f"{split}.jsonl"
        rows = [json.loads(x) for x in open(mpath, encoding="utf-8")]
        rows = rows[:a.limit] if a.limit else rows
        audio = EvalAudio(rows)
        wavs = {}
        for i in range(len(rows)):
            w24, gt = audio[i]
            item = {"gt": gt}
            if dec:
                with torch.inference_mode():
                    w24_g = w24[None, None].cuda()
                    h = encode_latents(mimi, w24_g).transpose(1, 2).float()     # [1, 512, T]
                    z = bn.encode(h)                                            # [1, 32, T]
                    st = [z.new_zeros(s) for s in dec.state_shapes()]
                    chunks = []
                    for t in range(z.shape[2]):                                 # streaming, 1 frame at a time
                        w, st = dec(z[:, :, t:t + 1], st)
                        chunks.append(w[0])
                    item["primedec_16k"] = torch.cat(chunks).cpu().numpy()
                    ref = decode_ref(mimi, w24_g)
                    item["mimi_ref"] = resample(ref[0, 0], 24000, 16000).cpu().numpy()
            wavs[i] = item
        asr = pipeline("automatic-speech-recognition", model=asr_id, device=0, dtype=torch.float16)
        systems = list(wavs[0])
        res = {}
        embeds = {}
        for s in systems:
            batch = [np.clip(wavs[i][s], -1, 1).astype(np.float32) for i in range(len(rows))]
            hyps = asr([{"raw": w.copy(), "sampling_rate": 16000} for w in batch], batch_size=16,
                       generate_kwargs={"language": lang, "task": "transcribe"})
            refs = [norm(r["text"], split) for r in rows]
            cer = jiwer.cer(refs, [norm(h["text"], split) for h in hyps])
            emb, mos, pq_, st_ = [], [], [], []
            for i, w in enumerate(batch):
                with torch.inference_mode():
                    x = fe(w, sampling_rate=16000, return_tensors="pt").to("cuda")
                    emb.append(torch.nn.functional.normalize(sv(**x).embeddings, dim=-1)[0])
                    mos.append(float(utmos(torch.from_numpy(w.copy())[None].cuda(), 16000)))
                if s != "gt":
                    g = wavs[i]["gt"]
                    n = min(len(g), len(w))
                    try:
                        pq_.append(pesq(16000, g[:n], w[:n], "wb"))
                    except Exception:
                        pass
                    st_.append(stoi(g[:n], w[:n], 16000))
            embeds[s] = torch.stack(emb)
            res[s] = {"cer": cer, "utmos": float(np.mean(mos)), "n": len(batch)}
            if s != "gt":
                res[s].update(delta_cer=cer - res["gt"]["cer"],
                              pesq=float(np.mean(pq_)) if pq_ else float("nan"),
                              stoi=float(np.mean(st_)),
                              spk_cos=float((embeds[s] * embeds["gt"]).sum(1).mean()))
        results[split] = res
        print(split, json.dumps(res, indent=1), flush=True)
        if dec:
            sdir = out / "samples"
            sdir.mkdir(parents=True, exist_ok=True)
            for i in range(min(7, len(rows))):
                for s in systems:
                    sf.write(sdir / f"{split}_{i:02d}_{s}.wav", np.clip(wavs[i][s], -1, 1), 16000)
        del asr
        torch.cuda.empty_cache()
    json.dump(results, open(out / "metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
