/*
 * check_web_parity.js — NeuroHazard
 * =================================
 * Proves the browser inference path agrees with the Python one.
 *
 * Checks two things against reference data exported by src/export_web.py:
 *   1. every feature value the JS window builder produces matches Python's
 *   2. every class the JS forward pass predicts matches Keras's
 *
 * A silent divergence in either would make the demo look correct while
 * classifying with a different model than the one that was evaluated.
 *
 *   node tools/check_web_parity.js
 */
const fs = require("fs");
const path = require("path");

if (typeof performance === "undefined") global.performance = { now: () => Number(process.hrtime.bigint()) / 1e6 };

const WEB = path.join(__dirname, "..", "web");
const { NH_MODEL } = require(path.join(WEB, "model.js"));
const { NH_TRACES } = require(path.join(WEB, "traces.js"));
const { nhBuildFeatures, nhPredict } = require(path.join(WEB, "nh-engine.js"));
const ref = JSON.parse(fs.readFileSync(path.join(WEB, "parity.json"), "utf8"));

let featBad = 0, predBad = 0, maxDelta = 0, agree = 0;
for (const r of ref) {
  const f = nhBuildFeatures(NH_TRACES[r.program], r.i);
  for (let k = 0; k < r.features.length; k++) {
    const d = Math.abs(f[k] - r.features[k]);
    if (d > maxDelta) maxDelta = d;
    if (d > 1e-5) featBad++;
  }
  const out = nhPredict(NH_MODEL, f);
  if (out.cls !== r.pred) predBad++;
  if (out.cls === r.truth) agree++;
}

const n = ref.length;
console.log(`reference vectors        : ${n}`);
console.log(`feature mismatches       : ${featBad}  (max delta ${maxDelta.toExponential(2)})`);
console.log(`prediction mismatches    : ${predBad}`);
console.log(`agreement w/ ground truth: ${((agree / n) * 100).toFixed(2)}%`);
const ok = featBad === 0 && predBad === 0;
console.log(ok ? "\nWEB PARITY OK — browser runs the evaluated model"
                : "\nWEB PARITY FAILED — the demo is not the evaluated model");
process.exit(ok ? 0 : 1);
