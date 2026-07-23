const pptxgen = require("pptxgenjs");

const DARK = "0F1626";
const DARK2 = "1C2740";
const AMBER = "F5A623";
const TEAL = "2EC4B6";
const RED = "E4572E";
const GREY = "6B7280";
const LIGHT = "F4F5F7";
const WHITE = "FFFFFF";

const HFONT = "Cambria";
const BFONT = "Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625
pres.author = "Helen Soffia";
pres.title = "NeuroHazard";

const W = 10, H = 5.625, M = 0.55;

function darkSlide() {
  const s = pres.addSlide();
  s.background = { color: DARK };
  return s;
}
function lightSlide(title, kicker) {
  const s = pres.addSlide();
  s.background = { color: WHITE };
  if (kicker) {
    s.addText(kicker.toUpperCase(), {
      x: M, y: 0.32, w: 8, h: 0.22, fontFace: BFONT, fontSize: 10.5,
      color: AMBER, bold: true, charSpacing: 2, margin: 0,
    });
  }
  s.addText(title, {
    x: M, y: 0.56, w: W - 2 * M, h: 0.62, fontFace: HFONT, fontSize: 30,
    bold: true, color: DARK, margin: 0,
  });
  return s;
}
// motif: numbered circle
function chip(s, x, y, n, color) {
  s.addShape(pres.ShapeType.ellipse, {
    x, y, w: 0.34, h: 0.34, fill: { color: color || AMBER },
  });
  s.addText(String(n), {
    x, y, w: 0.34, h: 0.34, align: "center", valign: "middle",
    fontFace: BFONT, fontSize: 13, bold: true, color: DARK, margin: 0,
  });
}
function card(s, x, y, w, h, fill) {
  s.addShape(pres.ShapeType.roundRect, {
    x, y, w, h, rectRadius: 0.06,
    fill: { color: fill || LIGHT },
  });
}
function stat(s, x, y, w, value, label, color) {
  s.addText(value, {
    x, y, w, h: 0.72, fontFace: HFONT, fontSize: 40, bold: true,
    color: color || DARK, align: "center", margin: 0,
  });
  s.addText(label, {
    x, y: y + 0.74, w, h: 0.5, fontFace: BFONT, fontSize: 11,
    color: GREY, align: "center", margin: 0,
  });
}

/* ---------------------------------------------------------------- 1 title */
{
  const s = darkSlide();
  s.addShape(pres.ShapeType.rect, { x: 0, y: 0, w: 0.001, h: 0.001, fill: { color: DARK } });
  s.addText("NeuroHazard", {
    x: M, y: 1.55, w: 8.5, h: 0.95, fontFace: HFONT, fontSize: 54, bold: true,
    color: WHITE, margin: 0,
  });
  s.addText("TinyML-powered RISC-V pipeline hazard classification", {
    x: M, y: 2.52, w: 8.5, h: 0.42, fontFace: BFONT, fontSize: 17,
    color: AMBER, margin: 0,
  });
  s.addText(
    "Can a 7.66 KB neural network on a microcontroller reproduce the hazard-detection\n" +
    "function that a RISC-V pipeline implements in comparator logic?",
    { x: M, y: 3.12, w: 8.3, h: 0.7, fontFace: BFONT, fontSize: 13, color: "AEB6C4", margin: 0 });
  s.addText("Helen Soffia   ·   VLSI Design, Chennai Institute of Technology   ·   AI for Chip   ·   July 2026", {
    x: M, y: 4.65, w: 8.8, h: 0.3, fontFace: BFONT, fontSize: 11, color: GREY, margin: 0,
  });
  s.addNotes("Frame the project as a question, not a product claim. The whole deck answers it: yes within a workload, only partly across workloads.");
}

/* ---------------------------------------------------------------- 2 hazards */
{
  const s = lightSlide("Three ways an in-order pipeline loses cycles", "Background");
  const items = [
    ["Data hazard", "An instruction needs a result not yet written back. Without forwarding, a dependency 1–3 slots back costs 3, 2 or 1 stall cycles.", RED],
    ["Control hazard", "A taken branch invalidates the two instructions already fetched behind it. They are squashed.", AMBER],
    ["Structural hazard", "IF and MEM contend for a single unified memory port when a load or store sits three slots ahead.", TEAL],
  ];
  items.forEach(([t, d, c], i) => {
    const x = M + i * 3.06;
    card(s, x, 1.42, 2.85, 2.5);
    s.addShape(pres.ShapeType.ellipse, { x: x + 0.22, y: 1.64, w: 0.36, h: 0.36, fill: { color: c } });
    s.addText(t, { x: x + 0.22, y: 2.12, w: 2.4, h: 0.32, fontFace: HFONT, fontSize: 16, bold: true, color: DARK, margin: 0 });
    s.addText(d, { x: x + 0.22, y: 2.5, w: 2.42, h: 1.3, fontFace: BFONT, fontSize: 11.5, color: "3C4655", margin: 0 });
  });
  s.addText("Resolved in hardware by fixed comparators and a flush signal — fast, exact, and invisible from outside the core.", {
    x: M, y: 4.28, w: W - 2 * M, h: 0.4, fontFace: BFONT, fontSize: 12.5, italic: true, color: GREY, margin: 0,
  });
  s.addNotes("The comparator is the incumbent. Say so early — it makes the later scoping honest rather than defensive.");
}

/* ---------------------------------------------------------------- 3 question */
{
  const s = lightSlide("What we are actually asking", "Scope");
  card(s, M, 1.4, 4.35, 2.9, LIGHT);
  s.addText("The question", { x: M + 0.3, y: 1.62, w: 3.8, h: 0.34, fontFace: HFONT, fontSize: 17, bold: true, color: DARK, margin: 0 });
  s.addText(
    "Given only the raw instruction encodings in a four-deep fetch window, can a " +
    "microcontroller-class network reproduce the pipeline's hazard classification?",
    { x: M + 0.3, y: 2.02, w: 3.75, h: 1.1, fontFace: BFONT, fontSize: 12.5, color: "3C4655", margin: 0 });
  s.addText("Answerable. Measurable. Falsifiable.", { x: M + 0.3, y: 3.72, w: 3.75, h: 0.3, fontFace: BFONT, fontSize: 12, bold: true, color: TEAL, margin: 0 });

  card(s, 5.15, 1.4, 4.3, 2.9, DARK);
  s.addText("What we do NOT claim", { x: 5.45, y: 1.62, w: 3.8, h: 0.34, fontFace: HFONT, fontSize: 17, bold: true, color: AMBER, margin: 0 });
  const nots = [
    "That ML should replace the hazard-detection unit",
    "That 48 µs inference belongs in a critical path",
    "That this was measured on silicon — no board was available",
  ];
  s.addText(nots.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < nots.length - 1 } })), {
    x: 5.45, y: 2.06, w: 3.75, h: 1.5, fontFace: BFONT, fontSize: 12.5, color: "D6DBE4", paraSpaceAfter: 8, margin: 0,
  });
  s.addText("Target: offline observability, not in-loop control.", { x: 5.45, y: 3.72, w: 3.75, h: 0.3, fontFace: BFONT, fontSize: 12, bold: true, color: WHITE, margin: 0 });
  s.addNotes("If a reviewer asks 'why not just use a comparator' — this slide already agreed with them.");
}

/* ---------------------------------------------------------------- 4 pipeline */
{
  const s = lightSlide("From assembly to alert", "System architecture");
  const steps = [
    ["RV32I\nassembly", "8 programs"],
    ["Simulator +\npipeline model", "ground truth"],
    ["Feature\nwindow", "102 features"],
    ["MLP\n102-32-16-4", "3,892 params"],
    ["INT8\nTFLite", "7.66 KB"],
    ["MCU +\nLED/OLED", "alert"],
  ];
  steps.forEach(([t, sub], i) => {
    const x = M + i * 1.53;
    card(s, x, 1.75, 1.35, 1.15, i === 5 ? DARK : LIGHT);
    s.addText(t, { x: x + 0.05, y: 1.9, w: 1.25, h: 0.62, fontFace: BFONT, fontSize: 11, bold: true, align: "center", color: i === 5 ? WHITE : DARK, margin: 0 });
    s.addText(sub, { x: x + 0.05, y: 2.5, w: 1.25, h: 0.28, fontFace: BFONT, fontSize: 9.5, align: "center", color: i === 5 ? AMBER : GREY, margin: 0 });
    if (i < 5) {
      s.addText("→", { x: x + 1.35, y: 2.05, w: 0.18, h: 0.4, fontFace: BFONT, fontSize: 15, align: "center", color: AMBER, margin: 0 });
    }
  });
  s.addText("The laptop demo and the firmware load the same .tflite file — the classifier on screen is the deployment path, not a re-implementation of it.", {
    x: M, y: 3.35, w: W - 2 * M, h: 0.4, fontFace: BFONT, fontSize: 12, color: "3C4655", margin: 0,
  });
  s.addText("tools/check_parity.py verifies the C and Python feature encoders element-wise:  1,590 / 1,590 windows identical.", {
    x: M, y: 3.85, w: W - 2 * M, h: 0.4, fontFace: BFONT, fontSize: 12, italic: true, color: TEAL, margin: 0,
  });
  s.addNotes("The parity check is worth a sentence out loud — it is the kind of thing that separates a working system from a demo.");
}

/* ---------------------------------------------------------------- 5 ground truth */
{
  const s = lightSlide("The labels come from a pipeline, not a random number generator", "Dataset");
  s.addText(
    "We wrote a two-pass RV32I assembler, a functional simulator with real memory and " +
    "data-dependent branch outcomes, and a five-stage pipeline model. Every fetch is " +
    "labelled by the model itself.",
    { x: M, y: 1.35, w: W - 2 * M, h: 0.62, fontFace: BFONT, fontSize: 13, color: "3C4655", margin: 0 });
  stat(s, M, 2.15, 2.1, "8", "benchmark programs", DARK);
  stat(s, M + 2.25, 2.15, 2.1, "30,554", "instruction fetches", AMBER);
  stat(s, M + 4.5, 2.15, 2.1, "2.324", "modelled CPI (ideal 1.0)", DARK);
  stat(s, M + 6.75, 2.15, 2.1, "40,441", "stall cycles", DARK);
  s.addText(
    "bubble sort · fibonacci · dot product · 6×6 matmul · Euclid GCD · memcpy+checksum · recursive factorial · popcount",
    { x: M, y: 3.95, w: W - 2 * M, h: 0.4, fontFace: BFONT, fontSize: 11.5, color: GREY, italic: true, margin: 0 });
  s.addNotes("Programs genuinely execute — branch outcomes are data-dependent. That matters: a random taken/not-taken bit would make the control class meaningless.");
}

/* ---------------------------------------------------------------- 6 balance */
{
  const s = lightSlide("Class balance across the suite", "Dataset");
  s.addChart(pres.ChartType.bar, [{
    name: "share of fetches",
    labels: ["NORMAL", "DATA", "CONTROL", "STRUCTURAL"],
    values: [37.34, 39.10, 21.56, 1.99],
  }], {
    x: M, y: 1.4, w: 5.6, h: 3.3,
    barDir: "col", chartColors: [GREY, RED, AMBER, TEAL],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0.0"%"',
    dataLabelFontSize: 11, dataLabelColor: DARK,
    showLegend: false, valAxisMaxVal: 50,
    catAxisLabelColor: DARK, valAxisLabelColor: GREY,
    valGridLine: { color: "E6E8EC", size: 1 }, catGridLine: { style: "none" },
    valAxisLabelFormatCode: '0"%"',
  });
  card(s, 6.4, 1.55, 3.05, 2.9, LIGHT);
  s.addText("The minority class problem", { x: 6.65, y: 1.78, w: 2.6, h: 0.34, fontFace: HFONT, fontSize: 15, bold: true, color: DARK, margin: 0 });
  s.addText(
    "STRUCTURAL is 1.99 % of the data — 609 fetches. It is learnable within a workload " +
    "and collapses entirely across workloads.\n\nThis is flagged here because it explains a result four slides from now.",
    { x: 6.65, y: 2.2, w: 2.6, h: 2.0, fontFace: BFONT, fontSize: 11.5, color: "3C4655", margin: 0 });
  s.addNotes("Foreshadow the F1 = 0.00 result so it doesn't look like a surprise failure.");
}

/* ---------------------------------------------------------------- 7 the trap */
{
  const s = lightSlide("The feature-design trap", "Method — negative control");
  card(s, M, 1.35, 4.35, 1.65, "FDEBE4");
  s.addText("What most implementations do", { x: M + 0.28, y: 1.52, w: 3.8, h: 0.3, fontFace: BFONT, fontSize: 12, bold: true, color: RED, margin: 0 });
  s.addText("Feed the model a reg_dependency flag as an input feature — then report 99.9 % accuracy.", {
    x: M + 0.28, y: 1.85, w: 3.8, h: 0.95, fontFace: BFONT, fontSize: 12.5, color: "3C4655", margin: 0 });

  card(s, 5.15, 1.35, 4.3, 1.65, "E4F6F3");
  s.addText("Why that number is worthless", { x: 5.43, y: 1.52, w: 3.8, h: 0.3, fontFace: BFONT, fontSize: 12, bold: true, color: "1A7F72", margin: 0 });
  s.addText("reg_dependency is computed by the same comparison that defines a data hazard. The label is a function of the input.", {
    x: 5.43, y: 1.85, w: 3.8, h: 0.95, fontFace: BFONT, fontSize: 12.5, color: "3C4655", margin: 0 });

  s.addText("The tell: a logistic regression scores 99.92 % on it. If the simplest possible model is perfect, the answer was in the input.", {
    x: M, y: 3.2, w: W - 2 * M, h: 0.4, fontFace: BFONT, fontSize: 13.5, bold: true, color: DARK, margin: 0 });
  s.addText(
    "We keep this feature set in the project as a deliberate negative control, and evaluate two leak-free alternatives against it.",
    { x: M, y: 3.7, w: W - 2 * M, h: 0.4, fontFace: BFONT, fontSize: 12.5, color: GREY, italic: true, margin: 0 });
  s.addNotes("This is the slide that distinguishes the project. Say plainly: we found this in our own first version and fixed it.");
}

/* ---------------------------------------------------------------- 8 ablation */
{
  const s = lightSlide("Feature-set ablation", "Results — stratified 80/20 split");
  s.addChart(pres.ChartType.bar, [
    { name: "LogReg", labels: ["A — naive (leaks)", "B — static only", "C — static + BRU"], values: [99.92, 97.19, 99.93] },
    { name: "Decision tree", labels: ["A — naive (leaks)", "B — static only", "C — static + BRU"], values: [99.93, 97.17, 99.92] },
    { name: "MLP", labels: ["A — naive (leaks)", "B — static only", "C — static + BRU"], values: [99.92, 97.01, 99.98] },
  ], {
    x: M, y: 1.35, w: 5.5, h: 3.35,
    barDir: "col", chartColors: [GREY, TEAL, AMBER],
    showValue: false, showLegend: true, legendPos: "b", legendColor: DARK, legendFontSize: 10,
    valAxisMinVal: 90, valAxisMaxVal: 101,
    catAxisLabelColor: DARK, catAxisLabelFontSize: 10, valAxisLabelColor: GREY,
    valGridLine: { color: "E6E8EC", size: 1 }, catGridLine: { style: "none" },
    valAxisLabelFormatCode: '0"%"',
  });
  const notes = [
    ["A", "8 features incl. dependency flag. Every model is perfect — that is the leak, not a result.", RED],
    ["B", "100 features: opcode class + 5-bit binary register encodings, 4-deep window. Nothing about runtime.", TEAL],
    ["C", "B + branch-resolution bit for the two preceding slots — a signal a real hazard unit receives.", AMBER],
  ];
  notes.forEach(([k, t, c], i) => {
    const y = 1.5 + i * 1.05;
    s.addShape(pres.ShapeType.ellipse, { x: 6.35, y: y, w: 0.3, h: 0.3, fill: { color: c } });
    s.addText(k, { x: 6.35, y: y, w: 0.3, h: 0.3, align: "center", valign: "middle", fontFace: BFONT, fontSize: 12, bold: true, color: WHITE, margin: 0 });
    s.addText(t, { x: 6.78, y: y - 0.04, w: 2.68, h: 0.95, fontFace: BFONT, fontSize: 11, color: "3C4655", margin: 0 });
  });
  s.addText("Set B still reaches 97 % — the network really is learning register matching from binary-encoded operands.", {
    x: 6.35, y: 4.72, w: 3.1, h: 0.5, fontFace: BFONT, fontSize: 10.5, italic: true, color: GREY, margin: 0 });
  s.addNotes("The 3 % Set B misses is almost entirely control hazards — undecidable without a branch-outcome signal. Adding exactly that signal closes it.");
}

/* ---------------------------------------------------------------- 9 headline */
{
  const s = darkSlide();
  s.addText("DEPLOYED MODEL — SET C, INT8", {
    x: M, y: 0.65, w: 8, h: 0.28, fontFace: BFONT, fontSize: 11, bold: true, color: AMBER, charSpacing: 2, margin: 0 });
  s.addText("99.98 %", {
    x: M, y: 1.05, w: 4.6, h: 1.25, fontFace: HFONT, fontSize: 76, bold: true, color: WHITE, margin: 0 });
  s.addText("on a stratified random split — one misclassification in 6,111 test fetches", {
    x: M, y: 2.35, w: 4.4, h: 0.6, fontFace: BFONT, fontSize: 13, color: "AEB6C4", margin: 0 });
  const rows = [
    ["NORMAL", "1.000", "2,282"],
    ["DATA", "1.000", "2,390"],
    ["CONTROL", "1.000", "1,317"],
    ["STRUCTURAL", "1.000", "122"],
  ];
  s.addText("class", { x: 5.5, y: 1.12, w: 1.6, h: 0.26, fontFace: BFONT, fontSize: 10, color: GREY, margin: 0 });
  s.addText("F1", { x: 7.2, y: 1.12, w: 0.9, h: 0.26, fontFace: BFONT, fontSize: 10, color: GREY, align: "right", margin: 0 });
  s.addText("support", { x: 8.2, y: 1.12, w: 1.2, h: 0.26, fontFace: BFONT, fontSize: 10, color: GREY, align: "right", margin: 0 });
  rows.forEach(([c, f, n], i) => {
    const y = 1.48 + i * 0.44;
    s.addText(c, { x: 5.5, y, w: 1.7, h: 0.32, fontFace: BFONT, fontSize: 13, color: WHITE, margin: 0 });
    s.addText(f, { x: 7.2, y, w: 0.9, h: 0.32, fontFace: BFONT, fontSize: 13, bold: true, color: TEAL, align: "right", margin: 0 });
    s.addText(n, { x: 8.2, y, w: 1.2, h: 0.32, fontFace: BFONT, fontSize: 13, color: "AEB6C4", align: "right", margin: 0 });
  });
  s.addText("This is the number a project like this usually stops at. The next slide is why it should not.", {
    x: M, y: 4.55, w: 8.9, h: 0.4, fontFace: BFONT, fontSize: 13, italic: true, color: AMBER, margin: 0 });
  s.addNotes("Deliver the 99.98 flatly, then turn it. Do not let it be the takeaway.");
}

/* ---------------------------------------------------------------- 10 honest test */
{
  const s = lightSlide("Train on seven workloads, test on the eighth", "Results — generalization");
  s.addChart(pres.ChartType.bar, [{
    name: "held-out accuracy",
    labels: ["bubble\nsort", "fib", "dot\nproduct", "matmul", "gcd", "memcpy", "factorial", "popcount"],
    values: [79.62, 89.10, 90.12, 67.88, 81.12, 80.12, 70.76, 78.27],
  }], {
    x: M, y: 1.35, w: 6.0, h: 3.05,
    barDir: "col", chartColors: [AMBER],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0.0',
    dataLabelFontSize: 9, dataLabelColor: DARK,
    showLegend: false, valAxisMinVal: 60, valAxisMaxVal: 100,
    catAxisLabelColor: DARK, catAxisLabelFontSize: 9, valAxisLabelColor: GREY,
    valGridLine: { color: "E6E8EC", size: 1 }, catGridLine: { style: "none" },
    valAxisLabelFormatCode: '0"%"',
  });
  card(s, 6.75, 1.4, 2.7, 3.0, DARK);
  s.addText("99.98 %", { x: 6.95, y: 1.6, w: 2.3, h: 0.5, fontFace: HFONT, fontSize: 24, bold: true, color: GREY, margin: 0 });
  s.addText("random split", { x: 6.95, y: 2.05, w: 2.3, h: 0.26, fontFace: BFONT, fontSize: 10.5, color: GREY, margin: 0 });
  s.addText("↓", { x: 6.95, y: 2.32, w: 2.3, h: 0.32, fontFace: BFONT, fontSize: 16, color: AMBER, margin: 0 });
  s.addText("79.62 %", { x: 6.95, y: 2.66, w: 2.3, h: 0.55, fontFace: HFONT, fontSize: 30, bold: true, color: WHITE, margin: 0 });
  s.addText("unseen workload\nmacro-F1 0.669", { x: 6.95, y: 3.2, w: 2.3, h: 0.5, fontFace: BFONT, fontSize: 10.5, color: AMBER, margin: 0 });
  s.addText("STRUCTURAL → F1 0.00 on several folds", { x: 6.95, y: 3.85, w: 2.3, h: 0.42, fontFace: BFONT, fontSize: 10, color: "AEB6C4", margin: 0 });
  s.addText("The random split lets the model memorise instruction sequences that recur thousands of times inside a loop body. Removing that crutch costs 20 points — and that gap is the finding.", {
    x: M, y: 4.52, w: W - 2 * M, h: 0.55, fontFace: BFONT, fontSize: 12, color: "3C4655", margin: 0 });
  s.addNotes("If you only remember one slide, remember this one. A deployed monitor sees code it was not trained on.");
}

/* ---------------------------------------------------------------- 11 deployment */
{
  const s = lightSlide("What actually ships", "Deployment");
  stat(s, M, 1.35, 2.1, "3,892", "parameters", DARK);
  stat(s, M + 2.25, 1.35, 2.1, "7.66 KB", "INT8 .tflite", AMBER);
  stat(s, M + 4.5, 1.35, 2.1, "3,840", "MACs / inference", DARK);
  stat(s, M + 6.75, 1.35, 2.1, "0.00 %", "accuracy lost to INT8", TEAL);

  card(s, M, 3.0, 4.35, 1.5, LIGHT);
  s.addText("Measured", { x: M + 0.28, y: 3.16, w: 3.8, h: 0.3, fontFace: BFONT, fontSize: 12, bold: true, color: TEAL, margin: 0 });
  s.addText("2.5 µs per inference — x86 host, INT8 TFLite, 1,000 timed invocations after warm-up.", {
    x: M + 0.28, y: 3.5, w: 3.8, h: 0.85, fontFace: BFONT, fontSize: 12, color: "3C4655", margin: 0 });

  card(s, 5.15, 3.0, 4.3, 1.5, "FDEBE4");
  s.addText("Estimated — not measured", { x: 5.43, y: 3.16, w: 3.8, h: 0.3, fontFace: BFONT, fontSize: 12, bold: true, color: RED, margin: 0 });
  s.addText("48 µs @ 240 MHz · 144 µs @ 80 MHz, from MAC count at ~3 cycles/MAC. No board was available for this review.", {
    x: 5.43, y: 3.5, w: 3.8, h: 0.85, fontFace: BFONT, fontSize: 12, color: "3C4655", margin: 0 });
  s.addNotes("Say the word 'estimated' out loud. It is labelled as an estimate in the code, in metrics.json and in the report.");
}

/* ---------------------------------------------------------------- 12 demo */
{
  const s = lightSlide("Live demonstration", "Demo");
  s.addText("demo_live.py streams a trace through the quantized model one fetch at a time and renders the peripherals the firmware drives in hardware.", {
    x: M, y: 1.32, w: W - 2 * M, h: 0.45, fontFace: BFONT, fontSize: 13, color: "3C4655", margin: 0 });
  const feats = [
    ["Red / green LED", "hazard vs normal execution"],
    ["Buzzer", "1200 Hz data, 2000 Hz control"],
    ["128×64 OLED panel", "class, confidence, running CPI"],
    ["Live agreement", "prediction vs pipeline ground truth"],
  ];
  feats.forEach(([t, d], i) => {
    const y = 1.95 + i * 0.66;
    chip(s, M, y, i + 1, i % 2 ? TEAL : AMBER);
    s.addText(t, { x: M + 0.5, y: y - 0.02, w: 2.0, h: 0.3, fontFace: BFONT, fontSize: 12.5, bold: true, color: DARK, margin: 0 });
    s.addText(d, { x: M + 2.55, y: y - 0.02, w: 2.6, h: 0.3, fontFace: BFONT, fontSize: 12, color: GREY, margin: 0 });
  });
  card(s, 5.55, 1.9, 3.9, 2.75, DARK);
  const mono = [
    "+------------------------------+",
    "|  NEUROHAZARD  RV32I MONITOR  |",
    "+------------------------------+",
    "| PC 0x0000013c   instr    79  |",
    "| mv  t1, t2                   |",
    "+------------------------------+",
    "|         DATA HAZARD          |",
    "| conf [###################.]  |",
    "+------------------------------+",
    "| N:46  D:34  C:0   S:0        |",
    "| est. CPI 1.850               |",
    "+------------------------------+",
    "  [R] ON   [G] off   ))) BUZZER",
  ];
  s.addText(mono.join("\n"), {
    x: 5.72, y: 2.05, w: 3.6, h: 2.45, fontFace: "Courier New", fontSize: 9,
    color: TEAL, lineSpacing: 11, margin: 0,
  });
  s.addNotes("Run 01_bubble_sort at 0.05 s — it is the most visually varied. Have 04_matmul ready if asked for something longer.");
}

/* ---------------------------------------------------------------- 13 limits */
{
  const s = darkSlide();
  s.addText("LIMITATIONS", { x: M, y: 0.6, w: 8, h: 0.28, fontFace: BFONT, fontSize: 11, bold: true, color: AMBER, charSpacing: 2, margin: 0 });
  s.addText("Stated before you have to ask", { x: M, y: 0.92, w: 8.5, h: 0.55, fontFace: HFONT, fontSize: 30, bold: true, color: WHITE, margin: 0 });
  const lims = [
    "Simulated, not silicon — textbook five-stage model without forwarding",
    "The comparator is better for in-loop detection, on every axis",
    "Eight workloads, and popcount alone is 63 % of the fetches",
    "STRUCTURAL is 1.99 % of data and does not transfer across workloads",
    "MCU latency is an estimate from MAC count, never measured on hardware",
    "Set C needs a branch-resolution signal; Set B (97.01 %) is the fallback",
  ];
  lims.forEach((t, i) => {
    const y = 1.72 + i * 0.52;
    s.addShape(pres.ShapeType.ellipse, { x: M, y: y + 0.05, w: 0.14, h: 0.14, fill: { color: AMBER } });
    s.addText(t, { x: M + 0.36, y: y - 0.03, w: 8.5, h: 0.36, fontFace: BFONT, fontSize: 13.5, color: "D6DBE4", margin: 0 });
  });
  s.addNotes("Reviewers reward a project that knows its own weaknesses. Do not soften these.");
}

/* ---------------------------------------------------------------- 14 close */
{
  const s = lightSlide("Where this goes next", "Future work");
  const next = [
    ["Flash an ESP32", "replace two estimated latencies with measurements"],
    ["Add forwarding", "do load-use hazards stay separable?"],
    ["30+ workloads", "compiler output, not hand-written assembly"],
    ["1-D CNN / GRU", "compare sequence models over the fetch window"],
    ["Real trace port", "RISC-V E-Trace / Nexus instead of UART"],
  ];
  next.forEach(([t, d], i) => {
    const y = 1.4 + i * 0.62;
    chip(s, M, y, i + 1, i === 0 ? AMBER : TEAL);
    s.addText(t, { x: M + 0.5, y: y - 0.01, w: 2.3, h: 0.3, fontFace: BFONT, fontSize: 13, bold: true, color: DARK, margin: 0 });
    s.addText(d, { x: M + 2.85, y: y - 0.01, w: 4.3, h: 0.3, fontFace: BFONT, fontSize: 12.5, color: GREY, margin: 0 });
  });
  card(s, M, 4.55, W - 2 * M, 0.62, DARK);
  s.addText("99.98 % within a workload · 79.62 % on one it has never seen · 7.66 KB · every number reproducible from src/", {
    x: M + 0.25, y: 4.55, w: W - 2 * M - 0.5, h: 0.62, fontFace: BFONT, fontSize: 12.5, bold: true,
    color: WHITE, valign: "middle", margin: 0 });
  s.addNotes("Close on the pair of numbers, not the big one alone.");
}

pres.writeFile({ fileName: "/home/claude/neurohazard/docs/NeuroHazard_Review.pptx" })
  .then(f => console.log("written:", f));
