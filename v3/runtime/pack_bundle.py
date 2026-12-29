#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""Assemble a self-contained PrimeTTS v3 runtime bundle (bundle.json + models + g2p + voices).

Copies the trained Phase 1A, Phase 1B, and Phase 2 ONNX models and G2P resources,
compiles the pre-resolved flat G2P table (`g2p/g2p_c.tsv`) for the C runtime,
records exact PrimeDec-16k state shapes, and writes SHA-256 checksums into `bundle.json`.

Usage:
  python v3/runtime/pack_bundle.py \
      --out ./bundle \
      --acoustic-dir ./runs/primary/onnx \
      --codec-onnx ./runs/codec/zhtw_v2/primedec_16k.onnx \
      --g2p-model-dir ./runs/g2p/models_v2 \
      --voices-dir ./voices
"""
import argparse
import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

import onnxruntime as ort

HERE = Path(__file__).resolve().parent
V3_ROOT = HERE.parent
G2P_DIR = V3_ROOT / "g2p"
if str(G2P_DIR) not in sys.path:
    sys.path.insert(0, str(G2P_DIR))

from bopomofo import from_marked
from frontend import SOFT_WORDS, _tsv, load_polyphones
from symbols import SYMBOLS

G2P_DATA_FILES = [
    "chars.tsv",
    "tw_chars.tsv",
    "s2tw.tsv",
    "lexicon_tw.tsv",
    "polyphones.src",
    "tw_overrides.tsv",
    "cmudict.txt.gz",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_decoder_shapes(dec_onnx: Path) -> list:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(dec_onnx), so, providers=["CPUExecutionProvider"])
    return [[int(d) for d in inp.shape] for inp in sess.get_inputs()[1:]]


def export_c_g2p_table(g2p_data_dir: Path, g2p_meta_path: Path, out_path: Path):
    """Export pre-resolved G2P tables so the C runtime achieves 100% parity with Python Frontend.

    Line formats (tab-separated):
      S\t<id>\t<symbol>                      # unified 88-symbol phone table
      M\t<id>\t<codepoint>                   # poly model char vocab (id >= 2)
      L\t<id>\t<reading>                     # poly model output labels
      A\t<id>\t<char>                        # oov model input letter vocab (id >= 1)
      O\t<id>\t<phone>                       # oov model output phone vocab
      T\t<src_cp>\t<dst_cp>                  # s2tw single-char mapping
      C\t<cp>\t<reading>                     # default char reading
      P\t<cp>\t<label_id,label_id,...>       # polyphone candidate label IDs
      W\t<word>\t<off:reading,...>           # locked words (polyphones.src + lexicon_tw - SOFT_WORDS)
      U\t<word>\t<off:reading,...>           # user_words (tw_overrides.tsv)
      J\t<cp>\t<reading>                     # conj overrides (X[conj])
      N\t<lower_word>\t<arpabet>             # user_en overrides
      E\t<lower_word>\t<arpabet>             # sorted cmudict entries
    """
    meta = json.loads(g2p_meta_path.read_text("utf-8"))
    label_id = {r: i for i, r in enumerate(meta["labels"])}

    chars = dict(_tsv(g2p_data_dir / "chars.tsv"))
    chars.update({c: from_marked(r) for c, r in _tsv(g2p_data_dir / "tw_chars.tsv")})
    s2tw = dict(_tsv(g2p_data_dir / "s2tw.tsv"))
    cands, words = load_polyphones(g2p_data_dir / "polyphones.src")
    for c, r in cands.items():
        chars[c] = r[0]
    for word, reading in _tsv(g2p_data_dir / "lexicon_tw.tsv"):
        words[word] = dict(enumerate(map(from_marked, reading.split())))
    for w in SOFT_WORDS:
        words.pop(w, None)

    user_words, user_en, conj = {}, {}, {}
    for text, reading in _tsv(g2p_data_dir / "tw_overrides.tsv"):
        if text.endswith("[conj]"):
            conj[text[:-6]] = from_marked(reading)
        elif text.isascii():
            user_en[text.lower()] = reading
        else:
            syl = [from_marked(x) for x in reading.split()]
            user_words[text] = dict(enumerate(syl))

    with gzip.open(g2p_data_dir / "cmudict.txt.gz", "rt", encoding="utf-8") as f:
        cmu = sorted((line.rstrip("\n").split(" ", 1) for line in f), key=lambda x: x[0])

    lines = []
    for i, sym in enumerate(SYMBOLS):
        lines.append(f"S\t{i}\t{sym}")
    for i, ch in enumerate(meta["chars"]):
        if i >= 2 and len(ch) == 1:
            lines.append(f"M\t{i}\t{ord(ch)}")
    for i, lab in enumerate(meta["labels"]):
        lines.append(f"L\t{i}\t{lab}")
    for i, lt in enumerate(meta["letters"]):
        if i >= 1 and len(lt) == 1:
            lines.append(f"A\t{i}\t{lt}")
    for i, ph in enumerate(meta["oov_phones"]):
        lines.append(f"O\t{i}\t{ph}")
    for src, dst in sorted(s2tw.items()):
        if len(src) == 1 and len(dst) == 1:
            lines.append(f"T\t{ord(src)}\t{ord(dst)}")
    for ch, r in sorted(chars.items()):
        if len(ch) == 1:
            lines.append(f"C\t{ord(ch)}\t{r}")
    for ch, rlist in sorted(cands.items()):
        if len(ch) == 1 and len(rlist) > 1:
            ids = [str(label_id[r]) for r in rlist if r in label_id]
            if len(ids) > 1:
                lines.append(f"P\t{ord(ch)}\t{','.join(ids)}")
    for w, mapping in sorted(words.items()):
        spec = ",".join(f"{off}:{r}" for off, r in sorted(mapping.items()))
        lines.append(f"W\t{w}\t{spec}")
    for w, mapping in sorted(user_words.items()):
        spec = ",".join(f"{off}:{r}" for off, r in sorted(mapping.items()))
        lines.append(f"U\t{w}\t{spec}")
    for ch, r in sorted(conj.items()):
        if len(ch) == 1:
            lines.append(f"J\t{ord(ch)}\t{r}")
    for w, arp in sorted(user_en.items()):
        lines.append(f"N\t{w}\t{arp}")
    for w, arp in cmu:
        lines.append(f"E\t{w}\t{arp}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Pack a self-contained PrimeTTS v3 runtime bundle.")
    ap.add_argument("--out", type=Path, required=True, help="Output bundle directory")
    ap.add_argument("--acoustic-dir", type=Path, required=True, help="Directory with phone_enc/backbone/lsd ONNX")
    ap.add_argument("--codec-onnx", type=Path, required=True, help="Path to primedec_16k.onnx")
    ap.add_argument("--g2p-model-dir", type=Path, required=True, help="Directory with poly/oov ONNX + g2p_meta.json")
    ap.add_argument("--g2p-data-dir", type=Path, default=G2P_DIR / "data", help="Directory with G2P TSV/lexicon files")
    ap.add_argument("--voices-dir", type=Path, default=None, help="Optional directory containing .pvoice files")
    ap.add_argument("--default-voice", type=str, default=None, help="Default voice name (stem of .pvoice)")
    ap.add_argument("--int8-only", action="store_true", help="Omit FP32 backbone/poly/oov to build minimal ~52 MB bundle")
    a = ap.parse_args()

    out = a.out.expanduser().resolve()
    models_dir = out / "models"
    g2p_out = out / "g2p"
    voices_out = out / "voices"
    for d in (models_dir, g2p_out, voices_out):
        d.mkdir(parents=True, exist_ok=True)

    acoustic_dir = a.acoustic_dir.expanduser()
    g2p_model_dir = a.g2p_model_dir.expanduser()
    codec_onnx = a.codec_onnx.expanduser()
    g2p_data_dir = a.g2p_data_dir.expanduser()

    # Copy shared models
    copies = [
        (acoustic_dir / "phone_enc.onnx", models_dir / "phone_enc.onnx"),
        (acoustic_dir / "lsd.onnx", models_dir / "lsd.onnx"),
        (codec_onnx, models_dir / "primedec_16k.onnx"),
        (g2p_model_dir / "g2p_meta.json", models_dir / "g2p_meta.json"),
        (g2p_model_dir / "oov_info.json", models_dir / "oov_info.json"),
        (acoustic_dir / "backbone.int8.onnx", models_dir / "backbone.int8.onnx"),
        (g2p_model_dir / "poly_int8.onnx", models_dir / "poly_int8.onnx"),
        (g2p_model_dir / "oov_int8.onnx", models_dir / "oov_int8.onnx"),
    ]
    precisions = {
        "int8": {
            "backbone": "models/backbone.int8.onnx",
            "poly": "models/poly_int8.onnx",
            "oov": "models/oov_int8.onnx",
        }
    }
    if not a.int8_only:
        copies.extend([
            (acoustic_dir / "backbone.onnx", models_dir / "backbone.onnx"),
            (g2p_model_dir / "poly_fp32.onnx", models_dir / "poly_fp32.onnx"),
            (g2p_model_dir / "oov_fp32.onnx", models_dir / "oov_fp32.onnx"),
        ])
        precisions["fp32"] = {
            "backbone": "models/backbone.onnx",
            "poly": "models/poly_fp32.onnx",
            "oov": "models/oov_fp32.onnx",
        }

    for src, dst in copies:
        if not src.exists():
            raise FileNotFoundError(f"Missing required artifact: {src}")
        shutil.copy2(src, dst)

    # Copy G2P data files + symbol_table.json
    for fname in G2P_DATA_FILES:
        src = g2p_data_dir / fname
        if not src.exists():
            raise FileNotFoundError(f"Missing G2P data file: {src}")
        shutil.copy2(src, g2p_out / fname)
    sym_src = G2P_DIR / "symbol_table.json"
    if sym_src.exists():
        shutil.copy2(sym_src, g2p_out / "symbol_table.json")

    # Export flat C G2P table
    export_c_g2p_table(g2p_out, models_dir / "g2p_meta.json", g2p_out / "g2p_c.tsv")

    # Inspect decoder state shapes
    dec_shapes = inspect_decoder_shapes(models_dir / "primedec_16k.onnx")

    # Also write a compact plain-text runtime_dims.txt for the C runtime (avoids needing a full JSON parser)
    dims_lines = [f"448 {len(dec_shapes)}"] + [f"{s[0]} {s[1]} {s[2]}" for s in dec_shapes]
    (models_dir / "dec_dims.txt").write_text("\n".join(dims_lines) + "\n", encoding="utf-8")

    # Copy voices if provided
    voices_map = {}
    if a.voices_dir:
        vdir = a.voices_dir.expanduser()
        if vdir.exists():
            for p in sorted(vdir.glob("*.pvoice")):
                shutil.copy2(p, voices_out / p.name)
    for p in sorted(voices_out.glob("*.pvoice")):
        voices_map[p.stem] = f"voices/{p.name}"

    default_voice = a.default_voice
    if not default_voice and voices_map:
        default_voice = next(iter(voices_map))

    # Compute SHA-256 for all files in models/, g2p/, voices/
    checksums = {}
    total_bytes = 0
    for sub in (models_dir, g2p_out, voices_out):
        for p in sorted(sub.iterdir()):
            if p.is_file():
                rel = p.relative_to(out).as_posix()
                checksums[rel] = sha256_file(p)
                total_bytes += p.stat().st_size

    manifest = {
        "format": "primetts-v3-bundle",
        "version": 1,
        "license": "LicenseRef-Prime-Open-Source-1.0",
        "architecture": {
            "d_model": 448,
            "n_layers": 8,
            "n_heads": 7,
            "head_dim": 64,
            "z_dim": 32,
            "pv_max": 62,
            "sample_rate": 16000,
            "frame_samples": 1280,
            "frame_rate_hz": 12.5,
            "max_stay": 8,
            "dec_state_shapes": dec_shapes,
        },
        "precisions": precisions,
        "shared_models": {
            "phone_enc": "models/phone_enc.onnx",
            "lsd": "models/lsd.onnx",
            "decoder": "models/primedec_16k.onnx",
            "g2p_meta": "models/g2p_meta.json",
            "oov_info": "models/oov_info.json",
            "dec_dims": "models/dec_dims.txt",
        },
        "g2p": {
            "data_dir": "g2p",
            "c_table": "g2p/g2p_c.tsv",
        },
        "default_precision": "int8",
        "default_voice": default_voice,
        "voices": voices_map,
        "sha256": checksums,
    }
    (out / "bundle.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Compute INT8-only footprint summary
    int8_files = [
        "models/phone_enc.onnx",
        "models/backbone.int8.onnx",
        "models/lsd.onnx",
        "models/primedec_16k.onnx",
        "models/poly_int8.onnx",
        "models/oov_int8.onnx",
        "models/g2p_meta.json",
        "models/oov_info.json",
    ]
    int8_mb = sum((out / f).stat().st_size for f in int8_files if (out / f).exists()) / 1e6
    print(f"Packed bundle at {out}")
    print(f"  Total size: {total_bytes / 1e6:.2f} MB ({len(checksums)} files)")
    print(f"  INT8 ONNX model footprint: {int8_mb:.2f} MB")
    print(f"  Voices: {list(voices_map.keys())}")


if __name__ == "__main__":
    main()
