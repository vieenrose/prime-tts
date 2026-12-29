// SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
import { defineConfig } from "vite";
import fs from "node:fs";
import path from "node:path";

function copyOrtWasmPlugin() {
  const ortDist = path.resolve("node_modules/onnxruntime-web/dist");
  const files = [
    "ort-wasm-simd-threaded.mjs",
    "ort-wasm-simd-threaded.wasm",
  ];
  return {
    name: "copy-ort-wasm",
    buildStart() {
      const pubOrt = path.resolve("public/ort");
      fs.mkdirSync(pubOrt, { recursive: true });
      for (const f of files) {
        const src = path.join(ortDist, f);
        const dst = path.join(pubOrt, f);
        if (fs.existsSync(src)) {
          fs.copyFileSync(src, dst);
        }
      }
    },
  };
}

export default defineConfig({
  base: "./",
  plugins: [copyOrtWasmPlugin()],
  worker: {
    format: "es",
  },
  optimizeDeps: {
    exclude: ["onnxruntime-web"],
  },
  build: {
    target: "es2022",
    outDir: "dist",
    assetsDir: "assets",
  },
});
