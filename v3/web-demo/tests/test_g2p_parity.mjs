// SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
/**
 * Verify JS prime-g2p-tw parity against Python v3/g2p/frontend.py on eval_v3_60.jsonl.
 *
 * Usage:
 *   node tests/test_g2p_parity.mjs [ref_json_path]
 */
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import assert from "node:assert/strict";
import * as ort from "onnxruntime-web";
import { PrimeG2P } from "../src/g2p.js";
import { DEFAULT_MODEL_BASE } from "../src/tts_engine.js";

const refPath = process.argv[2];
if (!refPath || !fs.existsSync(refPath)) {
  console.error("Usage: node tests/test_g2p_parity.mjs <python_ref.json>");
  process.exit(1);
}

ort.env.wasm.numThreads = 1;

const dataDir = path.resolve("../g2p/data");
const readStr = (f) => fs.readFileSync(path.join(dataDir, f), "utf-8");
const cmudictTxt = zlib.gunzipSync(fs.readFileSync(path.join(dataDir, "cmudict.txt.gz"))).toString("utf-8");

async function fetchBuf(rel) {
  const resp = await fetch(`${DEFAULT_MODEL_BASE}/${rel}`);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${rel}`);
  return new Uint8Array(await resp.arrayBuffer());
}

const [polyBuf, oovBuf, metaBuf] = await Promise.all([
  fetchBuf("models/poly_int8.onnx"),
  fetchBuf("models/oov_int8.onnx"),
  fetchBuf("models/g2p_meta.json"),
]);
const g2pMeta = JSON.parse(new TextDecoder().decode(metaBuf));
const [polySession, oovSession] = await Promise.all([
  ort.InferenceSession.create(polyBuf, { executionProviders: ["wasm"] }),
  ort.InferenceSession.create(oovBuf, { executionProviders: ["wasm"] }),
]);

const g2p = new PrimeG2P({
  charsTsv: readStr("chars.tsv"),
  twCharsTsv: readStr("tw_chars.tsv"),
  s2twTsv: readStr("s2tw.tsv"),
  lexiconTwTsv: readStr("lexicon_tw.tsv"),
  polyphonesSrc: readStr("polyphones.src"),
  twOverridesTsv: readStr("tw_overrides.tsv"),
  cmudictTxt,
  g2pMeta,
  polySession,
  oovSession,
  ort,
});

const refs = JSON.parse(fs.readFileSync(refPath, "utf-8"));
let exact = 0;
const mismatches = [];
for (const r of refs) {
  const got = await g2p.convert(r.text);
  const ok =
    JSON.stringify(got.phoneIds) === JSON.stringify(r.phone_ids) &&
    JSON.stringify(got.toneIds) === JSON.stringify(r.tone_ids) &&
    JSON.stringify(got.langIds) === JSON.stringify(r.lang_ids);
  if (ok) {
    exact += 1;
  } else {
    mismatches.push({
      id: r.id,
      text: r.text,
      ref_clean: r.clean,
      got_clean: got.text,
      ref_phones: r.phones,
      got_phones: got.phones,
    });
  }
}

console.log(`G2P JS vs Python parity: ${exact}/${refs.length} (${((exact / refs.length) * 100).toFixed(1)}%)`);
if (mismatches.length > 0) {
  for (const m of mismatches.slice(0, 10)) {
    console.log(`  MISMATCH [${m.id}]: ${m.text}`);
    console.log(`    ref_clean: ${m.ref_clean}`);
    console.log(`    got_clean: ${m.got_clean}`);
    console.log(`    ref_phones: ${m.ref_phones.join(" ")}`);
    console.log(`    got_phones: ${m.got_phones.join(" ")}`);
  }
}
assert.ok(exact / refs.length >= 0.98, `Parity below 98%: ${exact}/${refs.length}`);
