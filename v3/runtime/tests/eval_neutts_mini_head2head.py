#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""Head-to-head zero-shot voice cloning benchmark: NeuTTS Mini 1 vs PrimeTTS v3 (P1 10-speaker set).

Runs on the exact same 10 unseen LibriSpeech validation.clean speakers and multi-sentence
English utterance used in PrimeTTS v3 P1 evaluation (`v3/web-demo/DEMO_VERIFICATION.md`),
plus Mandarin/bilingual normal and quiet (-18 dB) reference checks.

Scores every output with:
  - microsoft/wavlm-base-plus-sv (raw + loudness-normalized -20 dBFS, early 5s -> late 5s decay)
  - tarepan/SpeechMOS utmos22_strong (UTMOS)
  - Active RMS (dBFS), p95-p5 (dB), first-5s vs last-5s RMS drift (dB), peak, clipped, duration, SR.

Usage (on GPU):
  python3 v3/runtime/tests/eval_neutts_mini_head2head.py --out ./neutts_h2h_results.json
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from datasets import load_dataset
from scipy.signal import resample_poly
from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

TARGET_SPEAKERS = [
    "2277", "2035", "2086", "7976", "1988",
    "777", "84", "1673", "8297", "5536",
]

LONG_TEXT_EN = (
    "Welcome to PrimeTTS version three! Audio streams frame by frame directly inside your browser with zero server calls. "
    "Today the weather is sunny and warm, twenty six degrees Celsius, a great day to go outside for a walk. "
    "Real time neural speech synthesis should keep both volume and speaker identity rock solid from the first sentence to the very last word."
)

LONG_TEXT_MIX = (
    "今天台北天氣晴朗，氣溫攝氏 26 度，非常適合出門散步。"
    "台積電 2026 年第一季營收成長百分之 18.5，AI 伺服器需求持續強勁。"
    "您好，幫您轉接給 Jason 王經理，他的分機是 2580。"
    "PrimeTTS v3 runs 100% locally in WebAssembly, 支援台灣繁體中文與 English 混合語音合成。"
)


def to_db(x: float) -> float:
    return 20.0 * math.log10(max(float(x), 1e-7))


def analyze_pcm(wav: np.ndarray, sr: int) -> dict:
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    clipped = int(np.sum(np.abs(wav) >= 0.999))
    frame_len = max(1, int(sr * 0.08))
    n_frames = len(wav) // frame_len
    if n_frames == 0:
        return {
            "sample_rate": sr,
            "duration_s": 0.0,
            "active_db": -140.0,
            "p95_p5_db": 0.0,
            "first_last_db": 0.0,
            "peak": round(peak, 4),
            "clipped": clipped,
        }
    frames = wav[: n_frames * frame_len].reshape(n_frames, frame_len)
    f_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    active = f_rms[f_rms >= 0.025]
    if len(active) == 0:
        active = f_rms[f_rms >= 0.005]
    if len(active) == 0:
        active = f_rms
    active_rms = float(np.sqrt(np.mean(active ** 2)))
    p5 = float(np.percentile(active, 5))
    p95 = float(np.percentile(active, 95))

    win = min(int(5.0 / 0.08), max(1, n_frames // 2))
    first_a = f_rms[:win]
    first_a = first_a[first_a >= 0.025] if np.any(first_a >= 0.025) else first_a
    last_a = f_rms[max(0, n_frames - win):]
    last_a = last_a[last_a >= 0.025] if np.any(last_a >= 0.025) else last_a
    f5_db = to_db(float(np.sqrt(np.mean(first_a ** 2))))
    l5_db = to_db(float(np.sqrt(np.mean(last_a ** 2))))

    return {
        "sample_rate": sr,
        "duration_s": round(len(wav) / sr, 2),
        "active_db": round(to_db(active_rms), 2),
        "p95_p5_db": round(to_db(p95) - to_db(p5), 2),
        "first_last_db": round(abs(f5_db - l5_db), 2),
        "peak": round(peak, 4),
        "clipped": clipped,
    }


def load_10_speakers():
    """Stream the exact same 10 unseen LibriSpeech validation.clean speakers as P1."""
    ds = load_dataset("openslr/librispeech_asr", "clean", split="validation", streaming=True)
    clips = []
    seen = set()
    for row in ds:
        arr = np.asarray(row["audio"]["array"], dtype=np.float32)
        sr = int(row["audio"]["sampling_rate"])
        dur = len(arr) / sr
        spk = str(row.get("speaker_id", ""))
        if 3.2 <= dur <= 9.0 and spk not in seen:
            seen.add(spk)
            clips.append({
                "id": f"spk_{spk}",
                "speaker_id": spk,
                "wav": arr,
                "sr": sr,
                "dur": round(dur, 2),
                "text": row.get("text", ""),
            })
            if len(clips) >= 10:
                break
    return clips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("./neutts_h2h_results.json"))
    ap.add_argument("--work-dir", type=Path, default=Path("./neutts_h2h_wavs"))
    ap.add_argument("--backend", choices=["auto", "native", "space"], default="auto")
    ap.add_argument("--pace-s", type=float, default=1.5, help="Delay between Space API requests")
    a = ap.parse_args()

    a.work_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print("=== Loading WavLM-SV & UTMOS on GPU ===")
    sv_id = "microsoft/wavlm-base-plus-sv"
    fe_sv = AutoFeatureExtractor.from_pretrained(sv_id)
    sv = AutoModelForAudioXVector.from_pretrained(sv_id).eval().cuda()
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval().cuda()

    @torch.inference_mode()
    def get_sv_emb(wav: np.ndarray, sr: int = 16000) -> torch.Tensor:
        w = np.asarray(wav, dtype=np.float32)
        if w.ndim == 2:
            w = w.mean(axis=1)
        if sr != 16000:
            g = math.gcd(16000, sr)
            w = resample_poly(w, 16000 // g, sr // g).astype(np.float32)
        w = np.clip(w, -1.0, 1.0)
        if len(w) < 1600:
            w = np.pad(w, (0, 1600 - len(w)))
        x = fe_sv(w, sampling_rate=16000, return_tensors="pt").to("cuda")
        return F.normalize(sv(**x).embeddings, dim=-1)[0]

    @torch.inference_mode()
    def get_utmos(wav: np.ndarray, sr: int = 16000) -> float:
        w = np.asarray(wav, dtype=np.float32)
        if w.ndim == 2:
            w = w.mean(axis=1)
        if sr != 16000:
            g = math.gcd(16000, sr)
            w = resample_poly(w, 16000 // g, sr // g).astype(np.float32)
        w = np.clip(w, -1.0, 1.0)
        if len(w) < 1600:
            w = np.pad(w, (0, 1600 - len(w)))
        return float(utmos(torch.from_numpy(w)[None].cuda(), 16000))

    def score_vs_ref(ref_emb: torch.Tensor, synth_wav: np.ndarray, sr: int) -> dict:
        w = np.asarray(synth_wav, dtype=np.float32)
        if w.ndim == 2:
            w = w.mean(axis=1)
        cos_full = float(torch.dot(ref_emb, get_sv_emb(w, sr)).item())
        rms = float(np.sqrt(np.mean(w ** 2) + 1e-12))
        norm_w = np.clip(w * (0.10 / max(rms, 1e-6)), -1.0, 1.0)
        cos_norm = float(torch.dot(ref_emb, get_sv_emb(norm_w, sr)).item())
        win = min(5 * sr, len(w) // 2)
        if win >= sr:
            cos_early = float(torch.dot(ref_emb, get_sv_emb(w[:win], sr)).item())
            cos_late = float(torch.dot(ref_emb, get_sv_emb(w[-win:], sr)).item())
        else:
            cos_early = cos_late = cos_full
        return {
            "spk_cos": round(cos_full, 4),
            "spk_cos_norm": round(cos_norm, 4),
            "spk_cos_early": round(cos_early, 4),
            "spk_cos_late": round(cos_late, 4),
            "spk_cos_decay": round(cos_early - cos_late, 4),
            "utmos": round(get_utmos(w, sr), 3),
        }

    print("=== Streaming 10 unseen LibriSpeech validation.clean speakers ===")
    clips = load_10_speakers()
    print("Speakers:", [(c["id"], c["dur"]) for c in clips])
    assert [c["speaker_id"] for c in clips] == TARGET_SPEAKERS, f"Speaker mismatch: {[c['speaker_id'] for c in clips]}"
    ref_embs = {c["id"]: get_sv_emb(c["wav"], c["sr"]) for c in clips}

    # Initialize backend (native NeuTTSMini preferred if accessible, else public Gradio Space)
    backend_used = None
    ntts = None
    gradio_client = None

    if a.backend in ("auto", "native"):
        try:
            from neutts import NeuTTSMini
            ntts = NeuTTSMini(backbone_repo="neuphonic/neutts-mini-1", language="en", seed=1234, watermark=False)
            backend_used = "native:neuphonic/neutts-mini-1"
            print(f"Loaded native NeuTTSMini (sample_rate={getattr(ntts, 'sample_rate', 24000)})")
        except Exception as e:
            print(f"Native NeuTTSMini unavailable ({e}); falling back to public Gradio Space...")
            if a.backend == "native":
                raise

    if backend_used is None:
        from gradio_client import Client, handle_file
        gradio_client = Client("neuphonic/neutts-mini-1")
        backend_used = "space:neuphonic/neutts-mini-1"
        print("Connected to public Space neuphonic/neutts-mini-1")

    def synth_neutts(cid: str, ref_wav_path: Path, ref_text: str, target_text: str, lang_code: str = "en"):
        if ntts is not None:
            ntts.add_voice(cid, str(ref_wav_path), transcript=ref_text, language="en")
            wav_out = np.asarray(ntts.infer(target_text, speaker=cid, language=lang_code), dtype=np.float32)
            sr_out = int(getattr(ntts, "sample_rate", 24000))
            ntts.remove_voice(cid)
            return wav_out, sr_out
        else:
            from gradio_client import handle_file
            lang_name = "English" if lang_code == "en" else "Chinese"
            time.sleep(a.pace_s)
            res = gradio_client.predict(
                text=target_text,
                lang_name=lang_name,
                source="Custom voice",
                voice=None,
                ref_audio=handle_file(str(ref_wav_path)),
                ref_text=ref_text,
                seed=1234,
                api_name="/generate",
            )
            audio_path = res[0] if isinstance(res, (list, tuple)) else res
            wav_out, sr_out = sf.read(str(audio_path), dtype="float32", always_2d=False)
            return np.asarray(wav_out, dtype=np.float32), int(sr_out)

    print(f"\n=== Running 10-Speaker English Evaluation ({backend_used}) ===")
    en_rows = []
    failures = 0
    for c in clips:
        cid = c["id"]
        ref_path = a.work_dir / f"ref_{cid}.wav"
        sf.write(str(ref_path), c["wav"], c["sr"])
        try:
            wav_out, sr_out = synth_neutts(cid, ref_path, c["text"], LONG_TEXT_EN, lang_code="en")
            sf.write(str(a.work_dir / f"out_en_{cid}.wav"), wav_out, sr_out)
            an = analyze_pcm(wav_out, sr_out)
            sc = score_vs_ref(ref_embs[cid], wav_out, sr_out)
            row = {"clip": cid, "ref_dur_s": c["dur"], **an, **sc}
            en_rows.append(row)
            print(
                f"  {cid}: SpkCos={sc['spk_cos']} (norm={sc['spk_cos_norm']}, early={sc['spk_cos_early']}->late={sc['spk_cos_late']}, decay={sc['spk_cos_decay']}) "
                f"UTMOS={sc['utmos']} active_dB={an['active_db']} f5-l5={an['first_last_db']} dur={an['duration_s']}s sr={sr_out}"
            )
        except Exception as e:
            failures += 1
            print(f"  {cid}: FAILED ({e})")
            en_rows.append({"clip": cid, "error": str(e)})

    ok_rows = [r for r in en_rows if "spk_cos" in r]
    en_agg = {
        "backend": backend_used,
        "n_ok": len(ok_rows),
        "n_total": len(clips),
        "success_rate": round(len(ok_rows) / max(1, len(clips)), 3),
        "sample_rate": ok_rows[0]["sample_rate"] if ok_rows else None,
        "mean_duration_s": round(float(np.mean([r["duration_s"] for r in ok_rows])), 2) if ok_rows else 0.0,
        "mean_spk_cos": round(float(np.mean([r["spk_cos"] for r in ok_rows])), 4) if ok_rows else 0.0,
        "mean_spk_cos_norm": round(float(np.mean([r["spk_cos_norm"] for r in ok_rows])), 4) if ok_rows else 0.0,
        "mean_spk_cos_early": round(float(np.mean([r["spk_cos_early"] for r in ok_rows])), 4) if ok_rows else 0.0,
        "mean_spk_cos_late": round(float(np.mean([r["spk_cos_late"] for r in ok_rows])), 4) if ok_rows else 0.0,
        "mean_spk_cos_decay": round(float(np.mean([r["spk_cos_decay"] for r in ok_rows])), 4) if ok_rows else 0.0,
        "mean_utmos": round(float(np.mean([r["utmos"] for r in ok_rows])), 3) if ok_rows else 0.0,
        "mean_active_db": round(float(np.mean([r["active_db"] for r in ok_rows])), 2) if ok_rows else 0.0,
        "mean_p95_p5_db": round(float(np.mean([r["p95_p5_db"] for r in ok_rows])), 2) if ok_rows else 0.0,
        "mean_first_last_db": round(float(np.mean([r["first_last_db"] for r in ok_rows])), 2) if ok_rows else 0.0,
    }
    print("\n=== EN 10-Speaker Aggregate ===")
    print(json.dumps(en_agg, indent=2))

    # Bilingual / Mandarin (zh) check on spk_2277 (normal & quiet -18 dB) matching P0 bilingual A/B
    print("\n=== Bilingual / Mandarin (zh) Check on spk_2277 (normal & quiet -18 dB) ===")
    c0 = clips[0]
    zh_results = {}
    for tag, scale in [("normal_mix", 1.0), ("quiet_18db_mix", 0.12)]:
        ref_p = a.work_dir / f"ref_zh_{tag}.wav"
        sf.write(str(ref_p), c0["wav"] * scale, c0["sr"])
        try:
            wav_out, sr_out = synth_neutts(f"zh_{tag}", ref_p, c0["text"], LONG_TEXT_MIX, lang_code="zh")
            sf.write(str(a.work_dir / f"out_zh_{tag}.wav"), wav_out, sr_out)
            an = analyze_pcm(wav_out, sr_out)
            sc = score_vs_ref(ref_embs[c0["id"]], wav_out, sr_out)
            zh_results[tag] = {**an, **sc}
            print(f"  {tag}: SpkCos={sc['spk_cos']} (norm={sc['spk_cos_norm']}, decay={sc['spk_cos_decay']}) UTMOS={sc['utmos']} active_dB={an['active_db']} f5-l5={an['first_last_db']} dur={an['duration_s']}s")
        except Exception as e:
            print(f"  {tag}: FAILED ({e})")
            zh_results[tag] = {"error": str(e)}

    payload = {
        "backend": backend_used,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "en_10spk_agg": en_agg,
        "en_10spk_per_clip": en_rows,
        "zh_mix_check": zh_results,
    }
    a.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved results to {a.out} in {payload['elapsed_s']}s")


if __name__ == "__main__":
    main()
