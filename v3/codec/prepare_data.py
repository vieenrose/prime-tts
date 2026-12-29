# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""Select, filter and split the Phase 1A audio (encoder-independent). Writes <root>/manifest/*.jsonl.

Splits: train, dev, eval_en (LibriTTS-R test.clean) and eval_zhtw (held-out Common Voice speakers).
No speaker of dev or eval_* appears in train.
Usage: python prepare_data.py [--root /media/big-disk-2/primetts-v3/codec] [--workers 16]
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

MIN_S, MAX_S = 1.0, 20.0
CV_MIN_SNR_DB = 30.0
CV_EVAL_SPEAKERS_PCT, CV_DEV_SPEAKERS_PCT = 12, 3


def speaker_bucket(client_id):
    return int(hashlib.sha1(("primetts-v3:" + client_id).encode()).hexdigest(), 16) % 100


def quality(wav, sr):
    """(SNR estimate in dB from 32 ms frame energies, clipped-sample ratio, rms)."""
    n = int(sr * 0.032)
    k = len(wav) // n
    if k < 10:
        return 0.0, 1.0, 0.0
    e = (wav[:k * n].reshape(k, n) ** 2).mean(1) + 1e-10
    snr = 10 * np.log10(np.percentile(e, 95) / np.percentile(e, 5))
    return float(snr), float((np.abs(wav) > 0.999).mean()), float(np.sqrt((wav ** 2).mean()))


def scan_cv(item):
    path, meta = item
    try:
        wav, sr = sf.read(path, dtype="float32")
    except Exception as err:                         # corrupt clip: counted, not used
        return dict(meta, error=str(err))
    if wav.ndim > 1:
        wav = wav.mean(1)
    snr, clip, rms = quality(wav, sr)
    return dict(meta, path=path, dur=len(wav) / sr, snr=snr, clip=clip, rms=rms)


def common_voice(root, workers, stats):
    cv = root / "data/cv_zhtw"
    clips = {}
    for tar in sorted(cv.glob("audio/zh-TW/*/*.tar")):
        out = cv / "clips" / tar.stem
        if not (out / ".done").exists():
            import tarfile
            out.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar) as t:
                t.extractall(out, filter="data")
            (out / ".done").touch()
        clips.update({p.name: str(p) for p in out.rglob("*.mp3")})
    tsv = next(cv.rglob("transcript/zh-TW/validated.tsv"))
    rows = list(csv.DictReader(open(tsv, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE))
    items = [(clips[r["path"]], {"corpus": "cv_zhtw", "speaker": r["client_id"], "text": r["sentence"]})
             for r in rows if r["path"] in clips]
    stats["cv_validated_rows"], stats["cv_with_audio"] = len(rows), len(items)
    with ProcessPoolExecutor(workers) as ex:
        scanned = list(ex.map(scan_cv, items, chunksize=64))
    kept = []
    for r in scanned:
        if "error" in r:
            stats["cv_drop_corrupt"] += 1
        elif not MIN_S <= r["dur"] <= MAX_S:
            stats["cv_drop_duration"] += 1
        elif r["snr"] < CV_MIN_SNR_DB or r["clip"] > 0.001 or r["rms"] < 0.003:
            stats["cv_drop_quality"] += 1
        else:
            kept.append(r)
    return kept


def libritts(root, stats):
    out = collections.defaultdict(list)
    for name, split in (("train.clean.100", "train"), ("train.clean.360", "train"),
                        ("dev.clean", "dev"), ("test.clean", "eval_en")):
        for f in sorted((root / "data/libritts_r/data" / name).glob("*.parquet")):
            t = pq.read_table(f)
            text = t.column("text_normalized").to_pylist()
            spk = t.column("speaker_id").to_pylist()
            audio = t.column("audio")
            for i in range(t.num_rows):
                info = sf.info(io.BytesIO(audio[i]["bytes"].as_py()))
                dur = info.frames / info.samplerate
                if MIN_S <= dur <= MAX_S:
                    out[split].append({"corpus": "libritts_r", "speaker": f"libri_{spk[i]}", "text": text[i],
                                       "path": str(f), "row": i, "dur": dur})
                else:
                    stats["libritts_drop_duration"] += 1
    return out


def aishell3(root, stats):
    base = root / "data/aishell3/x"
    out = []
    for content in sorted(base.rglob("content.txt")):
        wavs = {p.name: p for p in content.parent.rglob("*.wav")}
        for line in open(content, encoding="utf-8"):
            name, ann = line.rstrip("\n").split("\t", 1)
            p = wavs.get(name)
            if p is None:
                stats["aishell3_missing"] += 1
                continue
            info = sf.info(str(p))
            dur = info.frames / info.samplerate
            if MIN_S <= dur <= MAX_S:
                out.append({"corpus": "aishell3", "speaker": name[:7], "text": "".join(ann.split()[0::2]),
                            "path": str(p), "dur": dur})
            else:
                stats["aishell3_drop_duration"] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/media/big-disk-2/primetts-v3/codec", type=Path)
    ap.add_argument("--workers", default=16, type=int)
    a = ap.parse_args()
    stats = collections.Counter()
    splits = libritts(a.root, stats)
    splits["train"] += aishell3(a.root, stats)
    eval_zh = []
    for r in common_voice(a.root, a.workers, stats):
        b = speaker_bucket(r["speaker"])
        if b < CV_EVAL_SPEAKERS_PCT:
            eval_zh.append(r)
        elif b < CV_EVAL_SPEAKERS_PCT + CV_DEV_SPEAKERS_PCT:
            splits["dev"].append(r)
        else:
            splits["train"].append(r)

    # fixed-size evaluation sets: 3-12 s, at most 8 utterances per speaker
    def pick(rows, n=200, per_speaker=8):
        rows = sorted((r for r in rows if 3 <= r["dur"] <= 12), key=lambda r: (r["speaker"], r["path"], r.get("row", 0)))
        random.Random(0).shuffle(rows)
        used, out = collections.Counter(), []
        for r in rows:
            if used[r["speaker"]] < per_speaker and len(out) < n:
                used[r["speaker"]] += 1
                out.append(r)
        return out

    splits["eval_zhtw"] = pick(eval_zh)
    splits["eval_en"] = pick(splits["eval_en"])
    train_spk = {r["speaker"] for r in splits["train"]}
    for s in ("dev", "eval_en", "eval_zhtw"):
        assert not train_spk & {r["speaker"] for r in splits[s]}, f"speaker leak in {s}"

    (a.root / "manifest").mkdir(exist_ok=True)
    summary = {"filters": dict(stats), "splits": {}}
    for s, rows in splits.items():
        with open(a.root / "manifest" / f"{s}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        per = {}
        for c in sorted({r["corpus"] for r in rows}):
            sub = [r for r in rows if r["corpus"] == c]
            per[c] = {"utterances": len(sub), "speakers": len({r["speaker"] for r in sub}),
                      "hours": round(sum(r["dur"] for r in sub) / 3600, 2)}
        summary["splits"][s] = per
    json.dump(summary, open(a.root / "manifest/summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
