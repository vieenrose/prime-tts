# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""PrimeTTS v3 (PrimeCALM-16k) production Python streaming runtime (NumPy + ONNX Runtime only, zero PyTorch)."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, Iterator, List, Optional, Tuple
import wave

import numpy as np
import onnxruntime as ort

from .pvoice import HEAD_DIM_DEFAULT, N_LAYERS_DEFAULT, PVoice, empty_pvoice, load_pvoice

HERE = Path(__file__).resolve().parent
V3_G2P_DIR = HERE.parent.parent / "g2p"
if V3_G2P_DIR.exists() and str(V3_G2P_DIR) not in sys.path:
    sys.path.insert(0, str(V3_G2P_DIR))

from bopomofo import from_marked
from frontend import SOFT_WORDS, Frontend, _tsv, chunks as _g2p_chunks, load_polyphones

D_MODEL = 448
N_LAYERS = N_LAYERS_DEFAULT
HEAD_DIM = HEAD_DIM_DEFAULT
Z_DIM = 32
SAMPLE_RATE = 16000
FRAME_SAMPLES = 1280
MAX_STAY_DEFAULT = 8


@dataclass
class SynthStats:
    ttfa_ms: float = 0.0
    total_ms: float = 0.0
    frontend_ms: float = 0.0
    prefill_ms: float = 0.0
    step_ms: float = 0.0
    lsd_ms: float = 0.0
    dec_ms: float = 0.0
    underrun_ms: float = 0.0
    frames: int = 0
    chunks: int = 0
    phones: int = 0
    steps_run: int = 0
    samples: int = 0
    eos: bool = True

    @property
    def audio_s(self) -> float:
        return self.samples / float(SAMPLE_RATE)

    @property
    def rtf(self) -> float:
        return (self.total_ms / 1000.0) / self.audio_s if self.audio_s > 0 else 0.0

    def to_dict(self) -> dict:
        return {
            "ttfa_ms": round(self.ttfa_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "rtf": round(self.rtf, 4),
            "audio_s": round(self.audio_s, 3),
            "frontend_ms": round(self.frontend_ms, 2),
            "prefill_ms": round(self.prefill_ms, 2),
            "step_ms_per_frame": round(self.step_ms / max(1, self.steps_run), 3),
            "lsd_ms_per_frame": round(self.lsd_ms / max(1, self.frames), 3),
            "dec_ms_per_frame": round(self.dec_ms / max(1, self.frames), 3),
            "underrun_ms": round(self.underrun_ms, 2),
            "frames": self.frames,
            "chunks": self.chunks,
            "phones": self.phones,
            "eos": self.eos,
        }


def chunk_text(text: str, first: float = 8.0, later: float = 24.0) -> List[str]:
    """Clause-level streaming chunker (Han = 1.0, English word = 1.5; first ~8, subsequent ~24)."""
    pieces = _g2p_chunks(text, first=first, later=later)
    return [p.strip() for p in pieces if p.strip()]


class _BundleFrontend(Frontend):
    """Self-contained prime-g2p-tw Frontend loading lexicon tables from a bundle's g2p/ directory."""

    def __init__(self, data_dir: Path, model_dir: Path, int8: bool = True, threads: int = 2):
        import gzip

        data = Path(data_dir)
        self.chars = dict(_tsv(data / "chars.tsv"))
        self.chars.update({c: from_marked(r) for c, r in _tsv(data / "tw_chars.tsv")})
        self.s2tw = str.maketrans(dict(_tsv(data / "s2tw.tsv")))
        with gzip.open(data / "cmudict.txt.gz", "rt", encoding="utf-8") as f:
            self.cmu = dict(line.rstrip("\n").split(" ", 1) for line in f)
        self.cands, self.words = load_polyphones(data / "polyphones.src")
        for c, r in self.cands.items():
            self.chars[c] = r[0]
        for word, reading in _tsv(data / "lexicon_tw.tsv"):
            self.words[word] = dict(enumerate(map(from_marked, reading.split())))
        for w in SOFT_WORDS:
            self.words.pop(w, None)
        self.user_words, self.user_en, self.conj = {}, {}, {}
        for text, reading in _tsv(data / "tw_overrides.tsv"):
            self.add_override(text, reading)
        self.poly = self.oov = None
        self._load_models(Path(model_dir), int8, threads)


class _XorshiftGauss:
    """Portable xorshift32 + Box-Muller Gaussian PRNG matching the C runtime bit-for-bit."""

    def __init__(self, seed: int = 1234):
        self.state = (int(seed) & 0xFFFFFFFF) or 1234

    def _next_u32(self) -> int:
        s = self.state
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= (s >> 17) & 0xFFFFFFFF
        s ^= (s << 5) & 0xFFFFFFFF
        self.state = s
        return s

    def sample(self, n: int) -> np.ndarray:
        out = np.empty(n, dtype=np.float32)
        for i in range(n):
            u0 = (self._next_u32() >> 8) * (1.0 / 16777216.0) + 3e-8
            u1 = (self._next_u32() >> 8) * (1.0 / 16777216.0) + 3e-8
            out[i] = math.sqrt(-2.0 * math.log(u0)) * math.cos(6.283185307179586 * u1)
        return out


def make_rope(start: int, n: int) -> Tuple[np.ndarray, np.ndarray]:
    half = HEAD_DIM // 2
    inv = np.power(10000.0, -np.arange(half, dtype=np.float32) / half)
    pos = np.arange(start, start + n, dtype=np.float32)[:, None]
    ang = pos * inv[None, :]
    c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    return np.concatenate([c, c], axis=-1), np.concatenate([s, s], axis=-1)


def make_causal_mask(n: int, past: int) -> np.ndarray:
    m = np.zeros((n, past + n), dtype=np.float32)
    for i in range(n):
        m[i, past + i + 1:] = -1e9
    return m


def _apply_fade(wav: np.ndarray, fade_samples: int, fade_in: bool = False, fade_out: bool = False) -> np.ndarray:
    if fade_samples <= 0 or len(wav) == 0:
        return wav
    out = wav.copy()
    k = min(fade_samples, len(out))
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, k, dtype=np.float32)))
    if fade_in:
        out[:k] *= ramp
    if fade_out:
        out[-k:] *= ramp[::-1]
    return out


class StreamLoudnessNormalizer:
    """Active-speech-gated symmetric RMS-power EMA normalizer + soft-knee peak limiter (<= 0.98)."""

    def __init__(
        self,
        target_rms: float = 0.10,
        silence_gate: float = 0.015,
        min_gain: float = 0.20,
        max_gain: float = 8.0,
        alpha: float = 0.25,
        clause_alpha: float = 0.50,
        clause_warmup_frames: int = 4,
        attack_samples: int = 128,
        knee: float = 0.90,
        ceiling: float = 0.98,
    ):
        self.target_rms = target_rms
        self.silence_gate = silence_gate
        self.min_gain = min_gain
        self.max_gain = max_gain
        self.alpha = alpha
        self.clause_alpha = clause_alpha
        self.clause_warmup_frames = clause_warmup_frames
        self.attack_samples = attack_samples
        self.knee = knee
        self.ceiling = ceiling
        self.initialized = False
        self.env_power = target_rms * target_rms
        self.prev_gain = 1.0
        self.clause_active_count = 0

    def on_new_clause(self):
        self.clause_active_count = 0

    def _clamp_gain(self, g: float) -> float:
        return min(self.max_gain, max(self.min_gain, g))

    def process_frame(self, pcm: np.ndarray) -> np.ndarray:
        n = len(pcm)
        if n == 0:
            return pcm
        clean = np.nan_to_num(pcm.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
        raw_power = float(np.mean(clean * clean))
        raw_rms = math.sqrt(raw_power)
        start_gain = self.prev_gain
        end_gain = self.prev_gain
        if raw_rms >= self.silence_gate:
            if not self.initialized:
                self.env_power = raw_power
                self.initialized = True
                start_gain = self._clamp_gain(self.target_rms / max(math.sqrt(self.env_power), 1e-6))
                end_gain = start_gain
            else:
                a = self.clause_alpha if self.clause_active_count < self.clause_warmup_frames else self.alpha
                self.env_power = (1.0 - a) * self.env_power + a * raw_power
                end_gain = self._clamp_gain(self.target_rms / max(math.sqrt(self.env_power), 1e-6))
            self.clause_active_count += 1
        ramp_len = min(n, self.attack_samples) if end_gain < start_gain else n
        gain_arr = np.full(n, end_gain, dtype=np.float32)
        if ramp_len > 1:
            gain_arr[:ramp_len] = np.linspace(start_gain, end_gain, ramp_len, dtype=np.float32)
        out = clean * gain_arr
        ax = np.abs(out)
        over = ax > self.knee
        if np.any(over):
            headroom = max(1e-4, self.ceiling - self.knee)
            out[over] = np.sign(out[over]) * np.minimum(
                self.ceiling, self.knee + headroom * np.tanh((ax[over] - self.knee) / headroom)
            )
        self.prev_gain = end_gain
        return out.astype(np.float32, copy=False)


def float_to_pcm16(wav: np.ndarray) -> bytes:
    clipped = np.clip(wav, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def write_wav(path, wav: np.ndarray, sample_rate: int = SAMPLE_RATE):
    pcm = float_to_pcm16(wav)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)


class PrimeTTSv3:
    """Production streaming PrimeTTS v3 runtime (NumPy + ONNX Runtime only)."""

    def __init__(
        self,
        bundle_dir,
        precision: str = "int8",
        threads: int = 4,
        verify_checksums: bool = False,
    ):
        self.bundle_dir = Path(bundle_dir).expanduser().resolve()
        manifest_path = self.bundle_dir / "bundle.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing bundle.json in {self.bundle_dir}")
        self.manifest = json.loads(manifest_path.read_text("utf-8"))
        if self.manifest.get("format") != "primetts-v3-bundle":
            raise ValueError(f"Unsupported bundle format: {self.manifest.get('format')!r}")

        if precision not in self.manifest["precisions"]:
            avail = list(self.manifest["precisions"].keys())
            raise ValueError(f"Precision {precision!r} not in bundle (available: {avail})")
        self.precision = precision
        self.threads = int(threads)

        if verify_checksums:
            self.verify_bundle()

        arch = self.manifest["architecture"]
        self.d_model = int(arch.get("d_model", D_MODEL))
        self.n_layers = int(arch.get("n_layers", N_LAYERS))
        self.head_dim = int(arch.get("head_dim", HEAD_DIM))
        self.z_dim = int(arch.get("z_dim", Z_DIM))
        self.sample_rate = int(arch.get("sample_rate", SAMPLE_RATE))
        self.frame_samples = int(arch.get("frame_samples", FRAME_SAMPLES))
        self.max_stay = int(arch.get("max_stay", MAX_STAY_DEFAULT))

        so = ort.SessionOptions()
        so.intra_op_num_threads = self.threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        shared = self.manifest["shared_models"]
        prec = self.manifest["precisions"][precision]
        self.pe = ort.InferenceSession(str(self.bundle_dir / shared["phone_enc"]), so, providers=["CPUExecutionProvider"])
        self.bb = ort.InferenceSession(str(self.bundle_dir / prec["backbone"]), so, providers=["CPUExecutionProvider"])
        self.lsd = ort.InferenceSession(str(self.bundle_dir / shared["lsd"]), so, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(self.bundle_dir / shared["decoder"]), so, providers=["CPUExecutionProvider"])
        self.dec_state_inps = self.dec.get_inputs()[1:]

        # Load real prime-g2p-tw frontend from bundle
        g2p_data_dir = self.bundle_dir / self.manifest["g2p"]["data_dir"]
        g2p_model_dir = (self.bundle_dir / prec["poly"]).parent
        self.g2p = _BundleFrontend(
            data_dir=g2p_data_dir,
            model_dir=g2p_model_dir,
            int8=(precision == "int8"),
            threads=min(self.threads, 2),
        )

        # Preload bundled .pvoice prompts
        self.voices: Dict[str, PVoice] = {}
        for name, rel_path in self.manifest.get("voices", {}).items():
            vp = self.bundle_dir / rel_path
            if vp.exists():
                self.voices[name] = load_pvoice(vp)
        self.default_voice: Optional[str] = self.manifest.get("default_voice")
        if self.default_voice not in self.voices and self.voices:
            self.default_voice = next(iter(self.voices))

    def verify_bundle(self):
        for rel, expected in self.manifest.get("sha256", {}).items():
            p = self.bundle_dir / rel
            if not p.exists():
                raise FileNotFoundError(f"Bundle file missing: {rel}")
            h = hashlib.sha256()
            with p.open("rb") as f:
                for blk in iter(lambda: f.read(1 << 20), b""):
                    h.update(blk)
            actual = h.hexdigest()
            if actual != expected:
                raise ValueError(f"SHA-256 mismatch for {rel}: {actual} != {expected}")

    def list_voices(self) -> List[dict]:
        return [
            {
                "id": name,
                "pv_frames": pv.pv_frames,
                "duration_s": round(pv.pv_frames * 0.08, 2),
                "sample_rate": pv.sample_rate,
            }
            for name, pv in self.voices.items()
        ]

    def resolve_voice(self, voice=None) -> PVoice:
        if voice is None:
            if self.default_voice and self.default_voice in self.voices:
                return self.voices[self.default_voice]
            return empty_pvoice(self.n_layers, self.head_dim)
        if isinstance(voice, PVoice):
            return voice
        if isinstance(voice, str) and voice in self.voices:
            return self.voices[voice]
        vp = Path(voice).expanduser()
        if vp.exists():
            return load_pvoice(vp)
        raise KeyError(f"Unknown voice {voice!r}. Available: {list(self.voices.keys())}")

    def g2p_text(self, text: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run prime-g2p-tw and map lang_id (zh/punct->0, en->1) for phone_enc.onnx."""
        g = self.g2p(text)
        ids = np.array(g["phone_ids"], dtype=np.int64)
        tones = np.array(g["tone_ids"], dtype=np.int64)
        langs = np.array([1 if l == 1 else 0 for l in g["lang_ids"]], dtype=np.int64)
        return ids, tones, langs

    def _new_dec_state(self) -> Dict[str, np.ndarray]:
        return {inp.name: np.zeros(inp.shape, dtype=np.float32) for inp in self.dec_state_inps}

    def _decode_frame(self, z_frame: np.ndarray, dec_state: Dict[str, np.ndarray]) -> np.ndarray:
        z_in = z_frame.reshape(1, self.z_dim, 1).astype(np.float32)
        out = self.dec.run(None, {"z": z_in, **dec_state})
        for j, inp in enumerate(self.dec_state_inps):
            dec_state[inp.name] = out[1 + j]
        return out[0].astype(np.float32)

    def synthesize_stream(
        self,
        text: str,
        voice=None,
        steps: int = 1,
        temp: float = 0.45,
        seed: int = 1234,
        chunked: bool = True,
        first_weight: float = 8.0,
        later_weight: float = 24.0,
        clause_pause_ms: float = 40.0,
        fade_ms: float = 4.0,
        max_frames_per_clause: int = 250,
        rng_mode: str = "xorshift",
        normalize: bool = True,
        stats: Optional[SynthStats] = None,
    ) -> Iterator[np.ndarray]:
        """Yield 16 kHz float32 PCM chunks (1280 samples / 80 ms per frame) as each frame is decoded."""
        if steps not in (1, 2):
            raise ValueError(f"steps must be 1 or 2, got {steps}")
        t0 = time.perf_counter()
        pv = self.resolve_voice(voice)
        pv_feed = pv.to_ort_feed()
        pv_len = pv.pv_frames

        clauses = chunk_text(text, first=first_weight, later=later_weight) if chunked else [text.strip()]
        clauses = [c for c in clauses if c]
        if stats is None:
            stats = SynthStats()
        stats.chunks = len(clauses)
        stats.eos = True

        xrng = _XorshiftGauss(seed) if rng_mode == "xorshift" else None
        nrng = np.random.default_rng(seed) if rng_mode != "xorshift" else None
        normalizer = StreamLoudnessNormalizer() if normalize else None

        fade_samples = int(self.sample_rate * fade_ms / 1000.0)
        pause_samples = int(self.sample_rate * clause_pause_ms / 1000.0)

        for c_idx, clause in enumerate(clauses):
            t_fe = time.perf_counter()
            ids, tones, langs = self.g2p_text(clause)
            stats.frontend_ms += (time.perf_counter() - t_fe) * 1000.0
            L = len(ids)
            stats.phones += L
            if L == 0:
                continue
            if normalizer is not None and c_idx > 0:
                normalizer.on_new_clause()

            # Phone encoder + backbone prefill on top of .pvoice KV prefix
            t_pre = time.perf_counter()
            U = self.pe.run(None, {"ids": ids, "tone": tones, "lang": langs})[0]
            kv = dict(pv_feed)
            pos = pv_len
            cos, sin = make_rope(pos, L)
            mask = make_causal_mask(L, pos)
            out = self.bb.run(None, {
                "x": U,
                "z": np.zeros((L, self.z_dim), dtype=np.float32),
                "cos": cos,
                "sin": sin,
                "mask": mask,
                **kv,
            })
            h_last = out[0][-1:].astype(np.float32)
            ptr_last = out[1][-1]
            kv = {f"p{'k' if j % 2 == 0 else 'v'}{j // 2}": out[2 + j] for j in range(2 * self.n_layers)}
            pos += L
            stats.prefill_ms += (time.perf_counter() - t_pre) * 1000.0

            dec_state = self._new_dec_state()
            p = 0
            stay = 0
            clause_eos = False
            max_f = max(max_frames_per_clause, min(400, L * 4))

            for f in range(max_f):
                t_lsd = time.perf_counter()
                if xrng is not None:
                    z = (temp * xrng.sample(self.z_dim)).reshape(1, self.z_dim).astype(np.float32)
                else:
                    z = (temp * nrng.standard_normal((1, self.z_dim))).astype(np.float32)
                for s_i in range(steps):
                    s0 = float(s_i) / steps
                    s1 = float(s_i + 1) / steps
                    st = np.array([[s0, s1]], dtype=np.float32)
                    v = self.lsd.run(None, {"h": h_last, "z": z, "st": st})[0]
                    z = z + (s1 - s0) * v
                stats.lsd_ms += (time.perf_counter() - t_lsd) * 1000.0

                # Learned 3-way monotonic pointer with anti-stall guard
                delta = int(np.argmax(ptr_last))
                if delta == 0:
                    stay += 1
                    if stay >= self.max_stay:
                        delta = 1
                        stay = 0
                else:
                    stay = 0
                p_next = p + delta
                is_last = (p_next >= L) or (f + 1 >= max_f)
                if p_next >= L:
                    clause_eos = True

                # Decode 80 ms PCM frame immediately
                t_dec = time.perf_counter()
                pcm = self._decode_frame(z[0], dec_state)
                if normalizer is not None:
                    pcm = normalizer.process_frame(pcm)
                t_dec_end = time.perf_counter()
                stats.dec_ms += (t_dec_end - t_dec) * 1000.0

                # Smooth fade-in on clause start (after first clause) and fade-out on clause end
                need_fi = (f == 0 and c_idx > 0)
                need_fo = (is_last and c_idx + 1 < len(clauses))
                if need_fi or need_fo:
                    pcm = _apply_fade(pcm, fade_samples, fade_in=need_fi, fade_out=need_fo)

                now_ms = (t_dec_end - t0) * 1000.0
                if stats.samples == 0:
                    stats.ttfa_ms = now_ms
                else:
                    late = now_ms - (stats.ttfa_ms + stats.samples * 1000.0 / self.sample_rate)
                    if late > stats.underrun_ms:
                        stats.underrun_ms = late
                stats.frames += 1
                stats.samples += len(pcm)
                yield pcm

                if is_last:
                    break

                # Step backbone for next frame
                p = p_next
                t_step = time.perf_counter()
                cos, sin = make_rope(pos, 1)
                mask = np.zeros((1, pos + 1), dtype=np.float32)
                out = self.bb.run(None, {
                    "x": U[p:p + 1],
                    "z": z,
                    "cos": cos,
                    "sin": sin,
                    "mask": mask,
                    **kv,
                })
                h_last = out[0]
                ptr_last = out[1][0]
                kv = {f"p{'k' if j % 2 == 0 else 'v'}{j // 2}": out[2 + j] for j in range(2 * self.n_layers)}
                pos += 1
                stats.step_ms += (time.perf_counter() - t_step) * 1000.0
                stats.steps_run += 1

            stats.eos = stats.eos and clause_eos
            if c_idx + 1 < len(clauses) and pause_samples > 0:
                silence = np.zeros(pause_samples, dtype=np.float32)
                stats.samples += pause_samples
                yield silence

        stats.total_ms = (time.perf_counter() - t0) * 1000.0

    def synthesize(
        self,
        text: str,
        voice=None,
        steps: int = 1,
        temp: float = 0.45,
        seed: int = 1234,
        chunked: bool = True,
        clause_pause_ms: float = 40.0,
        rng_mode: str = "xorshift",
        normalize: bool = True,
    ) -> Tuple[np.ndarray, SynthStats]:
        stats = SynthStats()
        chunks = list(
            self.synthesize_stream(
                text=text,
                voice=voice,
                steps=steps,
                temp=temp,
                seed=seed,
                chunked=chunked,
                clause_pause_ms=clause_pause_ms,
                rng_mode=rng_mode,
                normalize=normalize,
                stats=stats,
            )
        )
        wav = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return wav, stats
