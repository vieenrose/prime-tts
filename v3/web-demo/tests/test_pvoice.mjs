// SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
import assert from "node:assert/strict";
import { emptyPVoice, parsePVoice, serializePVoice, HEADER_SIZE } from "../src/pvoice.js";

// 1. Empty voice
const emp = emptyPVoice(8, 64);
const empBytes = serializePVoice({ layers: emp.layers, pvFrames: 0, fp16: true });
assert.equal(empBytes.byteLength, HEADER_SIZE);
const empParsed = parsePVoice(empBytes, true);
assert.equal(empParsed.pvFrames, 0);
assert.equal(empParsed.layers.length, 8);

// 2. FP32 exact round-trip
const P = 12;
const layers = [];
for (let l = 0; l < 8; l++) {
  const k = new Float32Array(P * 64);
  const v = new Float32Array(P * 64);
  for (let i = 0; i < P * 64; i++) {
    k[i] = Math.sin(l * 100 + i) * 0.5;
    v[i] = Math.cos(l * 100 + i) * 0.5;
  }
  layers.push({ k, v });
}
const fp32Bytes = serializePVoice({ layers, pvFrames: P, fp16: false, precisionHint: 0 });
assert.equal(fp32Bytes.byteLength, HEADER_SIZE + 8 * 2 * P * 64 * 4);
const fp32Parsed = parsePVoice(fp32Bytes, true);
assert.equal(fp32Parsed.pvFrames, P);
assert.equal(fp32Parsed.storedFp32, true);
for (let l = 0; l < 8; l++) {
  for (let i = 0; i < P * 64; i++) {
    assert.equal(fp32Parsed.layers[l].k[i], layers[l].k[i]);
    assert.equal(fp32Parsed.layers[l].v[i], layers[l].v[i]);
  }
}

// 3. FP16 round-trip + CRC-32 corruption detection
const fp16Bytes = serializePVoice({ layers, pvFrames: P, fp16: true, precisionHint: 1 });
assert.equal(fp16Bytes.byteLength, HEADER_SIZE + 8 * 2 * P * 64 * 2);
const fp16Parsed = parsePVoice(fp16Bytes, true);
let maxErr = 0;
for (let l = 0; l < 8; l++) {
  for (let i = 0; i < P * 64; i++) {
    maxErr = Math.max(maxErr, Math.abs(fp16Parsed.layers[l].k[i] - layers[l].k[i]));
  }
}
assert.ok(maxErr < 1e-3, `FP16 max error too large: ${maxErr}`);

const corrupted = new Uint8Array(fp16Bytes);
corrupted[HEADER_SIZE + 10] ^= 0xff;
assert.throws(() => parsePVoice(corrupted, true), /CRC32 mismatch/);

console.log(`pvoice tests PASS (fp32 exact, fp16 maxErr=${maxErr.toExponential(2)}, CRC-32 verified)`);
