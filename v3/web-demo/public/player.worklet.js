// SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
/**
 * Streaming 16 kHz PCM AudioWorklet player with:
 * - growing FIFO queue
 * - small startup jitter cushion (reduces mid-utterance underruns)
 * - automatic linear resampling when AudioContext.sampleRate !== inputSampleRate (16 kHz)
 * - underrun/zero-fill & peak telemetry reporting
 */
class PrimeTTSPlayer extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const po = options?.processorOptions || {};
    this.inputSampleRate = Number(po.inputSampleRate) || 16000;
    this.outputSampleRate = typeof sampleRate === "number" ? sampleRate : this.inputSampleRate;
    this.ratio = this.inputSampleRate / this.outputSampleRate;
    // Startup jitter cushion: 2 frames (160 ms @ 16 kHz) before starting playback unless 'end' arrives sooner
    this.minStartSamples = Number(po.minStartSamples ?? 2560);

    this.buf = new Float32Array(1 << 16);
    this.r = 0;
    this.w = 0;
    this.frac = 0.0;
    this.started = false;
    this.playing = false;
    this.ended = false;
    this.drainSent = false;

    this.underrunSamples = 0;
    this.underrunEvents = 0;
    this.totalOutputSamples = 0;
    this.peakOutput = 0;
    this.inUnderrun = false;

    this.port.onmessage = (e) => {
      const d = e.data;
      if (d === "start") {
        this.started = true;
        this.playing = false;
        this.ended = false;
        this.drainSent = false;
        this.frac = 0.0;
        this.underrunSamples = 0;
        this.underrunEvents = 0;
        this.totalOutputSamples = 0;
        this.peakOutput = 0;
        this.inUnderrun = false;
      } else if (d === "end") {
        this.ended = true;
        if (this.started && !this.playing && this.w > this.r) {
          this.playing = true;
        }
      } else if (d === "stop") {
        this.started = false;
        this.playing = false;
        this.ended = false;
        this.r = 0;
        this.w = 0;
        this.frac = 0.0;
        this.inUnderrun = false;
      } else if (d === "telemetry") {
        this._postTelemetry();
      } else if (d instanceof Float32Array) {
        this.push(d);
      }
    };
  }

  _postTelemetry() {
    this.port.postMessage({
      type: "telemetry",
      inputSampleRate: this.inputSampleRate,
      outputSampleRate: this.outputSampleRate,
      underrunSamples: this.underrunSamples,
      underrunEvents: this.underrunEvents,
      totalOutputSamples: this.totalOutputSamples,
      peakOutput: this.peakOutput,
    });
  }

  push(f) {
    if (this.w + f.length > this.buf.length) {
      const queued = this.w - this.r;
      let cap = this.buf.length;
      while (cap < queued + f.length) cap *= 2;
      if (cap === this.buf.length) {
        this.buf.copyWithin(0, this.r, this.w);
      } else {
        const nb = new Float32Array(cap);
        nb.set(this.buf.subarray(this.r, this.w));
        this.buf = nb;
      }
      this.w = queued;
      this.r = 0;
    }
    this.buf.set(f, this.w);
    this.w += f.length;

    if (this.started && !this.playing) {
      if ((this.w - this.r) >= this.minStartSamples || this.ended) {
        this.playing = true;
      }
    }
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    if (!this.started || !this.playing) {
      out.fill(0);
      if (this.started && this.ended && this.w <= this.r && !this.drainSent) {
        this.drainSent = true;
        this.started = false;
        this.playing = false;
        this._postTelemetry();
        this.port.postMessage("drained");
      }
      return true;
    }

    let filled = 0;
    if (Math.abs(this.ratio - 1.0) < 1e-6) {
      const avail = this.w - this.r;
      const n = Math.min(avail, out.length);
      for (let i = 0; i < n; i++) {
        let s = this.buf[this.r + i];
        if (!Number.isFinite(s)) s = 0;
        else if (s > 0.98) s = 0.98;
        else if (s < -0.98) s = -0.98;
        out[i] = s;
        const a = Math.abs(s);
        if (a > this.peakOutput) this.peakOutput = a;
      }
      this.r += n;
      filled = n;
    } else {
      // Linear resampling from inputSampleRate -> outputSampleRate
      let pos = this.r + this.frac;
      while (filled < out.length) {
        const i0 = Math.floor(pos);
        const i1 = i0 + 1;
        if (i1 >= this.w) {
          if (this.ended && i0 < this.w) {
            let s = this.buf[i0];
            if (!Number.isFinite(s)) s = 0;
            out[filled++] = Math.max(-0.98, Math.min(0.98, s));
            pos += this.ratio;
            continue;
          }
          break;
        }
        const t = pos - i0;
        let s = this.buf[i0] * (1.0 - t) + this.buf[i1] * t;
        if (!Number.isFinite(s)) s = 0;
        else if (s > 0.98) s = 0.98;
        else if (s < -0.98) s = -0.98;
        out[filled++] = s;
        const a = Math.abs(s);
        if (a > this.peakOutput) this.peakOutput = a;
        pos += this.ratio;
      }
      this.r = Math.min(this.w, Math.floor(pos));
      this.frac = this.r < this.w ? pos - this.r : 0.0;
    }

    this.totalOutputSamples += filled;

    if (filled < out.length) {
      out.fill(0, filled);
      if (!this.ended) {
        const missing = out.length - filled;
        this.underrunSamples += missing;
        if (!this.inUnderrun) {
          this.underrunEvents += 1;
          this.inUnderrun = true;
        }
      } else if (!this.drainSent) {
        this.drainSent = true;
        this.started = false;
        this.playing = false;
        this._postTelemetry();
        this.port.postMessage("drained");
      }
    } else {
      this.inUnderrun = false;
    }

    return true;
  }
}

registerProcessor("primetts-player", PrimeTTSPlayer);
