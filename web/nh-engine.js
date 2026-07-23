/*
 * nh-engine.js — NeuroHazard browser inference engine
 * ===================================================
 * Two jobs, and nothing else:
 *
 *   buildFeatures()  rebuilds the 102-value window from raw fetch records —
 *                    a line-for-line port of buildFeatures() in
 *                    firmware/neurohazard_esp32.ino and of build() in
 *                    src/generate_dataset.py
 *   predict()        runs the trained MLP forward pass in float32
 *
 * Verified against the Python pipeline by tools/check_web_parity.js.
 *
 * Author: Helen Soffia | Subject: AI for Chip
 */

const NH_WINDOW = 4;      // current fetch + 3 predecessors
const NH_OPCLASS_N = 7;   // ALU_R ALU_I LOAD STORE BRANCH JUMP UPPER
const NH_REGBITS = 6;     // 1 validity bit + 5-bit register index
const NH_FEATURES = 102;
const NH_CLASSES = ["NORMAL", "DATA", "CONTROL", "STRUCTURAL"];

/* 6 values: validity bit, then the register index in binary.
   Binary rather than a scalar index so the network can express register
   equality as a bitwise agreement instead of a comb function. */
function nhEncodeReg(out, p, v) {
  if (v < 0 || v >= 32) {
    for (let i = 0; i < NH_REGBITS; i++) out[p + i] = 0;
    return p + NH_REGBITS;
  }
  out[p] = 1;
  for (let b = 0; b < 5; b++) out[p + 1 + b] = (v >> b) & 1;
  return p + NH_REGBITS;
}

/**
 * Build the feature vector for fetch `i` of a trace.
 * Slots before the start of the trace read as absent, matching the Python
 * pipeline's per-program window reset.
 */
function nhBuildFeatures(trace, i, out) {
  const f = out || new Float32Array(NH_FEATURES);
  f.fill(0);
  let p = 0;
  for (let k = 0; k < NH_WINDOW; k++) {
    const j = i - k;
    const present = j >= 0;
    for (let c = 0; c < NH_OPCLASS_N; c++) {
      f[p + c] = present && trace.op[j] === c ? 1 : 0;
    }
    p += NH_OPCLASS_N;
    p = nhEncodeReg(f, p, present ? trace.rd[j] : -1);
    p = nhEncodeReg(f, p, present ? trace.rs1[j] : -1);
    p = nhEncodeReg(f, p, present ? trace.rs2[j] : -1);
  }
  // branch resolution for the two preceding slots — an input the branch unit
  // provides, not the label
  f[p++] = i - 1 >= 0 && trace.tk[i - 1] > 0 ? 1 : 0;
  f[p++] = i - 2 >= 0 && trace.tk[i - 2] > 0 ? 1 : 0;
  return f;
}

/** Forward pass: relu, relu, softmax. Returns {cls, conf, probs, us}. */
function nhPredict(model, x) {
  const t0 = performance.now();
  let a = x;
  for (let L = 0; L < model.layers.length; L++) {
    const lyr = model.layers[L];
    const last = L === model.layers.length - 1;
    const z = new Float32Array(lyr.out);
    for (let o = 0; o < lyr.out; o++) {
      let s = lyr.b[o];
      const base = o * lyr.in;
      for (let k = 0; k < lyr.in; k++) s += lyr.W[base + k] * a[k];
      z[o] = last ? s : (s > 0 ? s : 0);
    }
    a = z;
  }
  let m = a[0];
  for (let i = 1; i < a.length; i++) if (a[i] > m) m = a[i];
  let sum = 0;
  const probs = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) { probs[i] = Math.exp(a[i] - m); sum += probs[i]; }
  let cls = 0;
  for (let i = 0; i < probs.length; i++) {
    probs[i] /= sum;
    if (probs[i] > probs[cls]) cls = i;
  }
  return { cls, conf: probs[cls], probs, us: (performance.now() - t0) * 1000 };
}

if (typeof module !== "undefined") {
  module.exports = { nhBuildFeatures, nhPredict, NH_FEATURES, NH_CLASSES };
}
