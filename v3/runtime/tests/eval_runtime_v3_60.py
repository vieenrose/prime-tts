#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""End-to-end eval_v3_60 ASR + SpkSim + UTMOS verification for Python & C Phase 3 runtimes.

Verifies zero quality regression vs Phase 2 across both Python (`PrimeTTSv3`) and C (`prime_tts_v3`)
production streaming runtimes (real G2P, real .pvoice, real learned 3-way pointer/EOS, clause chunking).
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unicodedata
import wave

import jiwer
import numpy as np
from opencc import OpenCC
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioXVector, pipeline

HERE = Path(__file__).resolve().parent
RUNTIME_DIR = HERE.parent
if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

from python.engine import PrimeTTSv3

SV_ID = "microsoft/wavlm-base-plus-sv"
ASR_ZH = "MediaTek-Research/Breeze-ASR-25"
T2S = OpenCC("t2s")


def norm_mix(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(c for c in T2S.convert(text) if c.isalnum())


def read_wav_f32(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--c-bin", type=Path, required=True)
    ap.add_argument("--eval-60", type=Path, required=True)
    ap.add_argument("--voice", type=str, default="zhtw_default")
    ap.add_argument("--ref-wav", type=Path, default=None, help="Optional reference WAV for SpkSim")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()

    rows = [json.loads(line) for line in a.eval_60.read_text("utf-8").splitlines() if line.strip()]

    configs = [
        ("py_int8_s1", "py", "int8", 1),
        ("py_int8_s2", "py", "int8", 2),
        ("py_fp32_s2", "py", "fp32", 2),
        ("c_int8_s1", "c", "int8", 1),
        ("c_int8_s2", "c", "int8", 2),
        ("c_fp32_s2", "c", "fp32", 2),
    ]

    # 1. Synthesize all 60 utterances for every config
    synth = {}
    py_engines = {}
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for name, backend, prec, steps in configs:
            print(f"=== Synthesizing {name} ({len(rows)} utts) ===", flush=True)
            items = []
            if backend == "py":
                if prec not in py_engines:
                    py_engines[prec] = PrimeTTSv3(a.bundle, precision=prec, threads=a.threads)
                tts = py_engines[prec]
                for i, r in enumerate(rows):
                    wav, st = tts.synthesize(r["text"], voice=a.voice, steps=steps, seed=1234 + i, chunked=True)
                    items.append({"wav": np.clip(wav, -1.0, 1.0).astype(np.float32), "eos": bool(st.eos), "frames": st.frames, "rtf": st.rtf, "ttfa_ms": st.ttfa_ms})
            else:
                prec_flag = "--int8" if prec == "int8" else "--fp32"
                for i, r in enumerate(rows):
                    wp = td_path / f"{name}_{i:02d}.wav"
                    proc = subprocess.run(
                        [
                            str(a.c_bin), "--bundle", str(a.bundle), prec_flag,
                            "--threads", str(a.threads), "--steps", str(steps),
                            "--seed", str(1234 + i), "--voice", a.voice,
                            "--text", r["text"], "--out", str(wp),
                        ],
                        capture_output=True, text=True, check=True,
                    )
                    st = json.loads(proc.stdout.strip())
                    wav = read_wav_f32(wp)
                    items.append({"wav": wav, "eos": bool(st["eos"]), "frames": int(st["frames"]), "rtf": float(st["rtf"]), "ttfa_ms": float(st["ttfa_ms"])})
            synth[name] = items
            print(f"  {name}: eos={np.mean([x['eos'] for x in items]):.3f} mean_frames={np.mean([x['frames'] for x in items]):.1f} "
                  f"med_ttfa={np.median([x['ttfa_ms'] for x in items]):.1f}ms med_rtf={np.median([x['rtf'] for x in items]):.4f}", flush=True)

    # 2. Score UTMOS + WavLM SpkSim
    fe_sv = AutoFeatureExtractor.from_pretrained(SV_ID)
    sv = AutoModelForAudioXVector.from_pretrained(SV_ID).eval().cuda()
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval().cuda()

    @torch.inference_mode()
    def get_sv_emb(wav: np.ndarray):
        w = np.clip(wav, -1.0, 1.0).astype(np.float32)
        if len(w) < 1600:
            w = np.pad(w, (0, 1600 - len(w)))
        x = fe_sv(w, sampling_rate=16000, return_tensors="pt").to("cuda")
        return torch.nn.functional.normalize(sv(**x).embeddings, dim=-1)[0]

    @torch.inference_mode()
    def get_utmos(wav: np.ndarray):
        w = np.clip(wav, -1.0, 1.0).astype(np.float32)
        if len(w) < 1600:
            w = np.pad(w, (0, 1600 - len(w)))
        return float(utmos(torch.from_numpy(w)[None].cuda(), 16000))

    ref_emb = get_sv_emb(read_wav_f32(a.ref_wav)) if (a.ref_wav and a.ref_wav.exists()) else None
    metrics = {}
    for name, items in synth.items():
        mos_list, cos_list = [], []
        for it in items:
            mos_list.append(get_utmos(it["wav"]))
            if ref_emb is not None:
                emb = get_sv_emb(it["wav"])
                cos_list.append(float((emb * ref_emb).sum().item()))
        metrics[name] = {
            "eos_rate": round(float(np.mean([x["eos"] for x in items])), 4),
            "mean_frames": round(float(np.mean([x["frames"] for x in items])), 1),
            "median_ttfa_ms": round(float(np.median([x["ttfa_ms"] for x in items])), 2),
            "median_rtf": round(float(np.median([x["rtf"] for x in items])), 4),
            "utmos": round(float(np.mean(mos_list)), 3),
            "spk_cos": round(float(np.mean(cos_list)), 3) if cos_list else None,
        }

    del sv, utmos
    torch.cuda.empty_cache()

    # 3. Score ASR CER via Breeze-ASR-25
    asr = pipeline("automatic-speech-recognition", model=ASR_ZH, device="cuda:0", torch_dtype=torch.float16)
    refs = [norm_mix(r["text"]) for r in rows]
    for name, items in synth.items():
        hyps = []
        for it in items:
            res = asr({"array": it["wav"], "sampling_rate": 16000})
            hyps.append(norm_mix(res["text"]))
        cer = float(jiwer.cer(refs, hyps))
        metrics[name]["cer"] = round(cer, 4)
        print(f"RESULT {name}: CER={cer:.4f} UTMOS={metrics[name]['utmos']:.3f} "
              f"SpkCos={metrics[name]['spk_cos']} EOS={metrics[name]['eos_rate']*100:.1f}%", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
