// SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
/**
 * Binary .pvoice v1 reader/writer for PrimeTTS v3.
 *
 * Header (64 bytes, little-endian):
 *   magic[8]        = "PVOICE01"
 *   version         = uint32 (1)
 *   flags           = uint32 (bit 0: 0=fp16, 1=fp32)
 *   n_layers        = uint32 (8)
 *   head_dim        = uint32 (64)
 *   pv_frames       = uint32 (0..62)
 *   sample_rate     = uint32 (16000)
 *   precision_hint  = uint32 (0=fp32, 1=int8)
 *   payload_crc32   = uint32 (IEEE CRC-32 of payload)
 *   reserved[24]    = 24 zero bytes
 * Payload:
 *   contiguous [n_layers, 2, pv_frames, head_dim] float16 or float32 array.
 */

export const PVOICE_MAGIC = "PVOICE01";
export const PVOICE_VERSION = 1;
export const HEADER_SIZE = 64;
export const FLAG_FP32 = 1 << 0;
export const N_LAYERS_DEFAULT = 8;
export const HEAD_DIM_DEFAULT = 64;
export const PV_MAX = 62;

// IEEE 802.3 CRC-32 lookup table
const CRC_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) {
    c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
  }
  CRC_TABLE[i] = c >>> 0;
}

export function crc32(bytes) {
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    crc = CRC_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

// IEEE-754 half-precision (binary16) <-> float32 conversion
const _f32View = new Float32Array(1);
const _u32View = new Uint32Array(_f32View.buffer);

export function fp16ToFp32(h) {
  const s = (h & 0x8000) << 16;
  let e = (h >>> 10) & 0x1f;
  let m = h & 0x03ff;
  if (e === 0) {
    if (m === 0) {
      _u32View[0] = s;
      return _f32View[0];
    }
    // subnormal
    while ((m & 0x0400) === 0) {
      m <<= 1;
      e -= 1;
    }
    e += 1;
    m &= ~0x0400;
  } else if (e === 31) {
    _u32View[0] = s | 0x7f800000 | (m << 13);
    return _f32View[0];
  }
  _u32View[0] = s | ((e + 112) << 23) | (m << 13);
  return _f32View[0];
}

export function fp32ToFp16(val) {
  _f32View[0] = val;
  const x = _u32View[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x007fffff;

  if (((x >>> 23) & 0xff) === 0xff) {
    // NaN or Inf
    return sign | 0x7c00 | (mant ? 0x0200 : 0);
  }
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x00800000) >>> (1 - exp);
    if (mant & 0x00001000) mant += 0x00002000;
    return sign | (mant >>> 13);
  }
  if (exp >= 31) {
    return sign | 0x7c00;
  }
  // Round to nearest even
  const roundBit = mant & 0x00001000;
  const sticky = mant & 0x00000fff;
  const lsb = (mant >>> 13) & 1;
  let out = sign | (exp << 10) | (mant >>> 13);
  if (roundBit && (sticky || lsb)) {
    out += 1;
  }
  return out & 0xffff;
}

/**
 * Parse a .pvoice v1 ArrayBuffer/Uint8Array into { nLayers, headDim, pvFrames, sampleRate, precisionHint, storedFp32, layers }.
 * `layers` is an array of length nLayers, each `{ k: Float32Array(pvFrames*headDim), v: Float32Array(pvFrames*headDim) }`.
 */
export function parsePVoice(input, verifyCrc = true) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (bytes.byteLength < HEADER_SIZE) {
    throw new Error(`Truncated .pvoice file (${bytes.byteLength} < ${HEADER_SIZE})`);
  }
  const magic = String.fromCharCode(...bytes.subarray(0, 8));
  if (magic !== PVOICE_MAGIC) {
    throw new Error(`Invalid .pvoice magic: ${JSON.stringify(magic)}`);
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = dv.getUint32(8, true);
  const flags = dv.getUint32(12, true);
  const nLayers = dv.getUint32(16, true);
  const headDim = dv.getUint32(20, true);
  const pvFrames = dv.getUint32(24, true);
  const sampleRate = dv.getUint32(28, true);
  const precisionHint = dv.getUint32(32, true);
  const expectedCrc = dv.getUint32(36, true);

  if (version !== PVOICE_VERSION) {
    throw new Error(`Unsupported .pvoice version: ${version}`);
  }
  if (pvFrames > PV_MAX) {
    throw new Error(`Invalid pv_frames=${pvFrames} > ${PV_MAX}`);
  }

  const storedFp32 = Boolean(flags & FLAG_FP32);
  const elemSize = storedFp32 ? 4 : 2;
  const totalElems = nLayers * 2 * pvFrames * headDim;
  const expectedBytes = totalElems * elemSize;
  const payload = bytes.subarray(HEADER_SIZE);
  if (payload.byteLength !== expectedBytes) {
    throw new Error(`Payload size mismatch: got ${payload.byteLength}, expected ${expectedBytes}`);
  }
  if (verifyCrc) {
    const actualCrc = crc32(payload);
    if (actualCrc !== expectedCrc) {
      throw new Error(`CRC32 mismatch: got 0x${actualCrc.toString(16)}, expected 0x${expectedCrc.toString(16)}`);
    }
  }

  const flat = new Float32Array(totalElems);
  const pdv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
  if (storedFp32) {
    for (let i = 0; i < totalElems; i++) {
      flat[i] = pdv.getFloat32(i * 4, true);
    }
  } else {
    for (let i = 0; i < totalElems; i++) {
      flat[i] = fp16ToFp32(pdv.getUint16(i * 2, true));
    }
  }

  const stride = pvFrames * headDim;
  const layers = [];
  for (let l = 0; l < nLayers; l++) {
    const base = l * 2 * stride;
    layers.push({
      k: flat.slice(base, base + stride),
      v: flat.slice(base + stride, base + 2 * stride),
    });
  }

  return {
    nLayers,
    headDim,
    pvFrames,
    sampleRate,
    precisionHint,
    storedFp32,
    layers,
  };
}

/**
 * Serialize `{ layers, pvFrames, nLayers=8, headDim=64, sampleRate=16000, precisionHint=1, fp16=true }` to Uint8Array.
 */
export function serializePVoice({
  layers,
  pvFrames,
  nLayers = N_LAYERS_DEFAULT,
  headDim = HEAD_DIM_DEFAULT,
  sampleRate = 16000,
  precisionHint = 1,
  fp16 = true,
}) {
  if (layers.length !== nLayers) {
    throw new Error(`Expected ${nLayers} layers, got ${layers.length}`);
  }
  if (pvFrames > PV_MAX) {
    throw new Error(`pvFrames=${pvFrames} exceeds PV_MAX=${PV_MAX}`);
  }
  const stride = pvFrames * headDim;
  const totalElems = nLayers * 2 * stride;
  const elemSize = fp16 ? 2 : 4;
  const out = new Uint8Array(HEADER_SIZE + totalElems * elemSize);
  const dv = new DataView(out.buffer);

  let idx = 0;
  for (let l = 0; l < nLayers; l++) {
    for (const arr of [layers[l].k, layers[l].v]) {
      if (arr.length !== stride) {
        throw new Error(`Layer ${l} KV length ${arr.length} != ${stride}`);
      }
      if (fp16) {
        for (let i = 0; i < stride; i++, idx++) {
          dv.setUint16(HEADER_SIZE + idx * 2, fp32ToFp16(arr[i]), true);
        }
      } else {
        for (let i = 0; i < stride; i++, idx++) {
          dv.setFloat32(HEADER_SIZE + idx * 4, arr[i], true);
        }
      }
    }
  }

  const crc = crc32(out.subarray(HEADER_SIZE));
  for (let i = 0; i < 8; i++) out[i] = PVOICE_MAGIC.charCodeAt(i);
  dv.setUint32(8, PVOICE_VERSION, true);
  dv.setUint32(12, fp16 ? 0 : FLAG_FP32, true);
  dv.setUint32(16, nLayers, true);
  dv.setUint32(20, headDim, true);
  dv.setUint32(24, pvFrames, true);
  dv.setUint32(28, sampleRate, true);
  dv.setUint32(32, precisionHint, true);
  dv.setUint32(36, crc, true);
  // bytes 40..63 remain zero
  return out;
}

export function emptyPVoice(nLayers = N_LAYERS_DEFAULT, headDim = HEAD_DIM_DEFAULT) {
  const layers = [];
  for (let l = 0; l < nLayers; l++) {
    layers.push({ k: new Float32Array(0), v: new Float32Array(0) });
  }
  return {
    nLayers,
    headDim,
    pvFrames: 0,
    sampleRate: 16000,
    precisionHint: 1,
    storedFp32: false,
    layers,
  };
}
