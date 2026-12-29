# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""End-to-end Phase 2 TTS evaluation on unseen speakers (eval_en, eval_aishell3, eval_zhtw, eval_v3_60).

Evaluates 1-step and 2-step LSD, FP32 and INT8 ONNX (plus optional PyTorch GPU fast eval during training):
  - ASR CER: Whisper large-v3 (EN), Breeze-ASR-25 (zh-TW / AISHELL-3 / code-switched mix)
  - Zero-shot WavLM speaker similarity vs .pvoice prompt audio
  - UTMOS naturalness
  - Pointer/EOS completion rate & duration ratio

Usage:
  python evaluate.py --cache runs/cache --onnx-dir runs/primary/onnx \
      --out runs/primary/eval [--eval-v3-60 /path/to/eval_v3_60.jsonl]
"""
import argparse
import json
import logging
import re
import sys
import time
import unicodedata
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf
import torch
from opencc import OpenCC
from transformers import AutoFeatureExtractor, AutoModelForAudioXVector, pipeline

from infer import OnnxTTS, decode_primedec_onnx, synthesize_torch
from model import PV_MAX, Z_DIM, PrimeCALM

HERE = Path(__file__).resolve().parent
for p in (HERE.parent / "g2p", HERE / "g2p_src"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from frontend import Frontend

logging.getLogger("prime-g2p-tw").setLevel(logging.ERROR)

SV_ID = "microsoft/wavlm-base-plus-sv"
ASR_ZH = "MediaTek-Research/Breeze-ASR-25"
ASR_EN = "openai/whisper-large-v3"
T2S = OpenCC("t2s")


def norm_text(text: str, lang: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    if lang == "zh":
        return "".join(c for c in T2S.convert(text) if c.isalnum())
    if lang == "mix":
        # Keep both CJK (simplified) and ascii alnum
        return "".join(c for c in T2S.convert(text) if c.isalnum())
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", text).split())


def load_cached_split(cache_dir: Path, split: str):
    rows = [json.loads(x) for x in open(cache_dir / f"{split}.jsonl", encoding="utf-8")]
    z = np.memmap(cache_dir / f"{split}.z.bin", dtype=np.float16, mode="r").reshape(-1, Z_DIM)
    ph = np.memmap(cache_dir / f"{split}.ph.bin", dtype=np.uint8, mode="r").reshape(-1, 3)
    al_path = cache_dir / f"{split}.align.bin"
    al = np.memmap(al_path, dtype=np.uint16, mode="r") if al_path.exists() else None
    by_spk = {}
    for i, r in enumerate(rows):
        by_spk.setdefault(r["speaker"], []).append(i)
    return rows, z, ph, al, by_spk


def pick_prompt_z(rows, z_mm, al_mm, by_spk, idx: int):
    """Pick a different utterance from the same speaker for zero-shot .pvoice prompt; fallback to self-prefix if single-utt."""
    spk = rows[idx]["speaker"]
    pool = by_spk.get(spk, [])
    other = None
    for cand in pool:
        if cand != idx:
            other = cand
            break
    if other is None:
        other = idx
    r = rows[other]
    z = np.array(z_mm[r["z_off"]:r["z_off"] + r["frames"]], dtype=np.float32)
    if al_mm is not None and r["n_phones"] >= 2 and len(z) > 8:
        a = np.array(al_mm[r["z_off"]:r["z_off"] + r["frames"]], dtype=np.int64)
        nz0 = np.where(a > 0)[0]
        s = max(0, int(nz0[0]) - 2) if len(nz0) else 0
        nzL = np.where(a < r["n_phones"] - 1)[0]
        e = min(len(z), int(nzL[-1]) + 4) if len(nzL) else len(z)
        if e - s >= 4:
            z = z[s:e]
    pz = z[:PV_MAX]
    return pz, other


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="runs/cache", type=Path)
    ap.add_argument("--codec-onnx", default="runs/codec/zhtw_v2/primedec_16k.onnx", type=Path)
    ap.add_argument("--g2p-model-dir", default="data/g2p/models_v2", type=Path)
    ap.add_argument("--eval-v3-60", default=None, type=Path)
    ap.add_argument("--onnx-dir", type=Path, default=None)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--configs", nargs="+", default=["fp32_s2", "fp32_s1", "int8_s2", "int8_s1"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()

    out = a.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = a.cache.expanduser()
    dec_onnx = a.codec_onnx.expanduser()

    # Load acoustic evaluator models (WavLM-SV + UTMOS)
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

    # Optional PyTorch model for fast GPU checkpoint eval during training
    pt_model = None
    dec_sess_for_pt = None
    if a.ckpt and not a.onnx_dir:
        import onnxruntime as ort
        ck = torch.load(a.ckpt.expanduser(), map_location="cpu", weights_only=True)
        pt_model = PrimeCALM()
        pt_model.load_state_dict(ck.get("ema", ck.get("model", ck)))
        pt_model.eval().cuda()
        so = ort.SessionOptions()
        so.intra_op_num_threads = a.threads
        dec_sess_for_pt = ort.InferenceSession(str(dec_onnx), so, providers=["CPUExecutionProvider"])

    # Pre-load splits and prompt embeddings (decoded from prompt_z via primedec_16k for clean same-domain ref)
    import onnxruntime as ort
    so_dec = ort.SessionOptions()
    so_dec.intra_op_num_threads = a.threads
    ref_dec = ort.InferenceSession(str(dec_onnx), so_dec, providers=["CPUExecutionProvider"])

    splits_meta = [
        ("eval_en", "en"),
        ("eval_aishell3", "zh"),
        ("eval_zhtw", "zh"),
    ]
    split_data = {}
    for sp, lang in splits_meta:
        all_rows, z_mm, ph_mm, al_mm, by_spk = load_cached_split(cache_dir, sp)
        rows = all_rows[:a.limit] if a.limit else all_rows
        items = []
        for i, r in enumerate(rows):
            ph = np.array(ph_mm[r["ph_off"]:r["ph_off"] + r["n_phones"]], dtype=np.int64)
            pz, other_idx = pick_prompt_z(all_rows, z_mm, al_mm, by_spk, i)
            p_wav = decode_primedec_onnx(ref_dec, pz, step=2)
            p_emb = get_sv_emb(p_wav)
            items.append({
                "text": r["text"],
                "lang": lang,
                "ph": ph,
                "pz": pz,
                "gt_frames": r["frames"],
                "p_emb": p_emb,
                "same_utt_prompt": (other_idx == i),
            })
        split_data[sp] = items

    # Optional eval_v3_60 bilingual benchmark
    if a.eval_v3_60 and a.eval_v3_60.expanduser().exists():
        g2p = Frontend(model_dir=a.g2p_model_dir, threads=4)
        v3_rows = [json.loads(x) for x in open(a.eval_v3_60.expanduser(), encoding="utf-8")]
        # Use fixed unseen speaker prompts: zh/mix -> eval_zhtw[0], en -> eval_en[0]
        pz_zh = split_data["eval_zhtw"][0]["pz"]
        emb_zh = split_data["eval_zhtw"][0]["p_emb"]
        pz_en = split_data["eval_en"][0]["pz"]
        emb_en = split_data["eval_en"][0]["p_emb"]
        v3_items = []
        for r in v3_rows:
            g = g2p(r["text"])
            pids = np.array(g["phone_ids"], dtype=np.int64)
            tids = np.array(g["tone_ids"], dtype=np.int64)
            lids = np.array([1 if l == 1 else 0 for l in g["lang_ids"]], dtype=np.int64)
            ph = np.stack([pids, tids, lids], axis=1)
            cat = r.get("category", "zh")
            v3_items.append({
                "id": r["id"],
                "text": r["text"],
                "lang": "en" if cat == "en" else ("mix" if cat == "mix" else "zh"),
                "ph": ph,
                "pz": pz_en if cat == "en" else pz_zh,
                "gt_frames": 0,
                "p_emb": emb_en if cat == "en" else emb_zh,
                "same_utt_prompt": False,
            })
        split_data["eval_v3_60"] = v3_items

    # Synthesize all configs first, then run ASR pipelines cleanly (freeing VRAM between models)
    synth_results = {}  # cfg -> split -> list of dicts
    for cfg in a.configs:
        is_int8 = cfg.startswith("int8")
        steps = int(cfg.split("_s")[1])
        print(f"=== Synthesizing config={cfg} (int8={is_int8}, steps={steps}) ===", flush=True)
        t0 = time.time()
        tts = None
        if a.onnx_dir:
            tts = OnnxTTS(a.onnx_dir.expanduser(), dec_onnx, int8=is_int8, threads=a.threads)

        synth_results[cfg] = {}
        for sp, items in split_data.items():
            out_list = []
            for i, it in enumerate(items):
                ph = it["ph"]
                if tts is not None:
                    res = tts.synthesize(ph[:, 0], ph[:, 1], ph[:, 2], prompt_z=it["pz"],
                                         steps=steps, temp=a.temp, max_frames=250, seed=1234 + i)
                    wav = res["wav"]
                else:
                    res = synthesize_torch(pt_model, ph[:, 0], ph[:, 1], ph[:, 2], prompt_z=it["pz"],
                                           steps=steps, temp=a.temp, max_frames=250, seed=1234 + i)
                    wav = decode_primedec_onnx(dec_sess_for_pt, res["z"], step=1)
                emb = get_sv_emb(wav)
                cos = float((emb * it["p_emb"]).sum().item())
                mos = get_utmos(wav)
                out_list.append({
                    "wav": np.clip(wav, -1.0, 1.0).astype(np.float32),
                    "eos": bool(res["eos"]),
                    "frames": int(len(res["z"])),
                    "gt_frames": int(it["gt_frames"]),
                    "spk_cos": cos,
                    "utmos": mos,
                })
                if i < 5 and cfg in ("fp32_s2", "fp32_s1", "pt_s2"):
                    sdir = out / "samples" / cfg
                    sdir.mkdir(parents=True, exist_ok=True)
                    sf.write(sdir / f"{sp}_{i:02d}.wav", out_list[-1]["wav"], 16000)
            synth_results[cfg][sp] = out_list
            eos_r = np.mean([x["eos"] for x in out_list])
            print(f"  {cfg}/{sp}: n={len(out_list)} eos={eos_r:.3f} spk_cos={np.mean([x['spk_cos'] for x in out_list]):.3f} "
                  f"utmos={np.mean([x['utmos'] for x in out_list]):.3f} ({time.time()-t0:.1f}s)", flush=True)

    # Run ASR evaluations (Whisper large-v3 for EN, Breeze-ASR-25 for ZH / MIX)
    metrics = {cfg: {} for cfg in a.configs}
    for asr_lang, asr_id, gen_lang in [("en", ASR_EN, "english"), ("zh", ASR_ZH, "chinese")]:
        asr = pipeline("automatic-speech-recognition", model=asr_id, device=0, dtype=torch.float16)
        for cfg in a.configs:
            for sp, items in split_data.items():
                # Filter indices matching this ASR model
                if asr_lang == "en":
                    idxs = [i for i, it in enumerate(items) if it["lang"] == "en"]
                else:
                    idxs = [i for i, it in enumerate(items) if it["lang"] in ("zh", "mix")]
                if not idxs:
                    continue
                outs = synth_results[cfg][sp]
                batch = [{"raw": outs[i]["wav"].copy(), "sampling_rate": 16000} for i in idxs]
                hyps = asr(batch, batch_size=16, generate_kwargs={"language": gen_lang, "task": "transcribe"})
                refs = [norm_text(items[i]["text"], items[i]["lang"]) for i in idxs]
                hyps_n = [norm_text(h["text"], items[i]["lang"]) for i, h in zip(idxs, hyps)]
                cer = float(jiwer.cer(refs, hyps_n))

                sub_outs = [outs[i] for i in idxs]
                entry = {
                    "n": len(idxs),
                    "cer": cer,
                    "spk_cos": float(np.mean([x["spk_cos"] for x in sub_outs])),
                    "utmos": float(np.mean([x["utmos"] for x in sub_outs])),
                    "eos_rate": float(np.mean([x["eos"] for x in sub_outs])),
                    "mean_frames": float(np.mean([x["frames"] for x in sub_outs])),
                }
                gt_fs = [x["gt_frames"] for x in sub_outs if x["gt_frames"] > 0]
                if gt_fs:
                    entry["len_ratio"] = float(np.mean([x["frames"] / x["gt_frames"] for x in sub_outs if x["gt_frames"] > 0]))
                key = sp if sp != "eval_v3_60" else f"eval_v3_60_{asr_lang}"
                metrics[cfg][key] = entry
                print(f"[METRIC] {cfg} {key}: {json.dumps(entry)}", flush=True)
        del asr
        torch.cuda.empty_cache()

    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n", "utf-8")
    print(f"Saved metrics to {out / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
