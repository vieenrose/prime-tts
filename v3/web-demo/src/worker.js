// SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
/**
 * Web Worker hosting PrimeTTSv3Engine (onnxruntime-web WASM) so the UI thread stays responsive.
 */
import * as ort from "onnxruntime-web/wasm";
import { PrimeTTSv3Engine, DEFAULT_MODEL_BASE } from "./tts_engine.js";

let engine = null;

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === "init") {
      ort.env.wasm.wasmPaths = msg.wasmPaths || "./ort/";
      // Single-threaded WASM works everywhere without COOP/COEP SharedArrayBuffer headers
      // (HF Static Spaces do not send COOP/COEP by default).
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;

      engine = new PrimeTTSv3Engine(ort, msg.modelBase || DEFAULT_MODEL_BASE);
      const info = await engine.init((p) => {
        self.postMessage({ type: "progress", ...p });
      });
      self.postMessage({ type: "ready", ...info });
    } else if (msg.type === "speak") {
      if (!engine) throw new Error("Engine not initialized");
      const stats = await engine.synthesizeStream({
        text: msg.text,
        voiceId: msg.voiceId,
        steps: msg.steps || 1,
        temp: msg.temp ?? 0.45,
        seed: msg.seed ?? 1234,
        normalize: msg.normalize ?? true,
        carryDecState: msg.carryDecState ?? false,
        onChunk: (pcm, snap) => {
          self.postMessage({ type: "chunk", pcm, stats: snap }, [pcm.buffer]);
        },
      });
      self.postMessage({ type: "done", stats });
    } else if (msg.type === "stop") {
      if (engine) engine.abort();
    } else if (msg.type === "clone") {
      if (!engine) throw new Error("Engine not initialized");
      const res = await engine.cloneVoice({
        wav24: msg.wav24,
        id: msg.id,
        label: msg.label,
        onProgress: (p) => self.postMessage({ type: "clone_progress", ...p }),
      });
      const copy = new Uint8Array(res.pvoiceBytes);
      self.postMessage(
        {
          type: "cloned",
          id: res.id,
          label: res.label,
          frames: res.frames,
          duration_s: res.duration_s,
          encodeMs: res.encodeMs,
          prefillMs: res.prefillMs,
          pvoiceBytes: copy,
        },
        [copy.buffer]
      );
    } else if (msg.type === "import_pvoice") {
      if (!engine) throw new Error("Engine not initialized");
      const meta = engine.importPVoice(msg.id, msg.label, msg.bytes);
      self.postMessage({ type: "imported", ...meta });
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      op: msg.type,
      message: err?.message || String(err),
    });
  }
};
