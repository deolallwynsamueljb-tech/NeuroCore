# NeuroHazard

**TinyML-powered RISC-V pipeline hazard classification**
Helen Soffia · VLSI Design, Chennai Institute of Technology · *AI for Chip*

---

## The question

> Given only the raw instruction encodings visible in a four-deep fetch window, can a
> microcontroller-class neural network reproduce the hazard-classification function that
> a RISC-V pipeline implements in comparator logic?

**Answer:** 99.98 % within a workload; 79.62 % on a workload it has never seen. The gap
is the result.

---

## Headline numbers

| | |
|---|---|
| Benchmark programs | 8 hand-written RV32I |
| Instruction fetches traced | 30,554 |
| Modelled CPI (ideal 1.000) | 2.324 |
| Accuracy, stratified 80/20 split | **99.98 %** |
| Accuracy, leave-one-workload-out | **79.62 %** (macro-F1 0.669) |
| Model | MLP 102-32-16-4, 3,892 parameters |
| INT8 `.tflite` size | **7.66 KB** |
| Accuracy lost to INT8 quantization | **0.00 %** |
| Latency, measured (x86 host) | 2.5 µs |
| Latency, *estimated* (ESP32 @240 MHz) | *48 µs — not measured on hardware* |
| Firmware/host feature-encoder parity | 1,590 / 1,590 windows identical |

Every figure above is produced by the code in this repository. Nothing is hand-entered.
The two MCU latency figures are analytical estimates from MAC count and are labelled as
such in the code, in `results/metrics.json`, and in the report.

---

## Live demo — runs in the browser

`web/index.html` runs the **real trained network** in JavaScript: it rebuilds the
102-feature window from raw fetch records exactly as the firmware does, then runs the
forward pass in float32. No server, no API call, no CDN — about 145 KB total.

The signature view is a **pipeline waterfall**: each instruction marching through
IF→ID→EX→MEM→WB, with the stall bubbles the predicted hazard opens up. Alongside it are
the same peripherals the firmware drives — red/green LEDs, a WebAudio buzzer at the
firmware's own 1200/2000 Hz, and live counters for class mix, agreement and CPI.

### Run it locally

```bash
./serve.sh              # then open http://localhost:8000
./serve.sh 3000         # or pick a port
```

Or with no server at all — `open web/index.html` works from the filesystem, since
everything loads via `<script src>` rather than `fetch`.

### Is the demo really the evaluated model?

```bash
node tools/check_web_parity.js
```

Compares 200 reference feature vectors and Keras predictions against the JavaScript
path: **0 feature mismatches, 0 prediction mismatches.** This runs in CI on every push,
so the demo cannot silently drift from the model that produced the numbers above.

---

## Control panel — Streamlit app and REST API

Six views, backed by the real model. Nothing on screen is a placeholder metric:
every number is read from `results/metrics.json` or computed live by the network.

| View | What it does |
|---|---|
| Hazard analyzer | paste RISC-V assembly → assembles it, runs the five-stage pipeline model for ground truth, classifies every fetch, reports where the network and the model disagree |
| Performance | the measured results, with the held-in and cross-workload figures side by side |
| Assistant | LLM chat, grounded in `metrics.json` and instructed to refuse figures that were never measured |
| Learning | static reference notes on the hazard classes and quantization — no key needed |
| Code generator | emits hazard patterns, then analyses what it generated so the annotations are checked rather than asserted |
| Model card | architecture, limitations, and what the model is *not* suitable for |

```bash
pip install -r requirements-app.txt
streamlit run app/streamlit_app.py      # http://localhost:8501
python3 app/api.py                      # http://127.0.0.1:5000
```

The app needs no TensorFlow — the forward pass runs in numpy from `web/model.json`.

### API

```bash
curl -X POST localhost:5000/api/analyze -H 'Content-Type: application/json' \
  -d '{"instructions":"add x1, x2, x3\nsub x4, x1, x5\nlw x6, 0(x4)"}'
```

`/api/health` · `/api/metrics` · `/api/analyze` · `/api/predict` · `/api/chat`

Every endpoint computes its answer. There are no mocked constants.

### The assistant key

```bash
cp .env.example .env        # then fill in ONE of the two keys
export GROQ_API_KEY=...     # or ANTHROPIC_API_KEY
```

Keys are read from the environment (or `.streamlit/secrets.toml`) and never
appear in any file. `.env` and `secrets.toml` are gitignored.

**If a key has ever been pasted into a chat, a commit, an issue or a screenshot,
treat it as public and rotate it immediately.** Groq keys are rotated at
console.groq.com/keys, Anthropic keys at console.anthropic.com.

---

## Screenshots

All captured from the running application with live backends — the browser demo,
the Streamlit control panel and the Flask API all served locally.

| | |
|---|---|
| ![browser demo](docs/screenshots/1_web_demo.png) | **Browser demo** mid-run: pipeline waterfall, LEDs, live counters. 358 fetches classified, 100% agreement, 105 µs/inference in-browser. |
| ![analyzer](docs/screenshots/2_analyzer.png) | **Hazard analyzer**: assembles your code, labels it with the pipeline model, classifies each fetch, and flags where the network disagrees. |
| ![performance](docs/screenshots/3_performance.png) | **Performance**: held-in vs cross-workload accuracy side by side, ablation, confusion matrix, measured vs estimated latency. |
| ![code generator](docs/screenshots/4_codegen.png) | **Code generator**: emits a hazard pattern, then analyses what it generated so the annotations are verified. |
| ![model card](docs/screenshots/5_modelcard.png) | **Model card**: architecture, limitations, and what the model is not suitable for. |

---

## Push it to GitHub

```bash
git remote add origin https://github.com/<your-username>/neurohazard.git
git branch -M main
git push -u origin main
```

### Publish the demo

Two workflows are already in `.github/workflows/`:

| Workflow | What it does |
|---|---|
| `parity.yml` | runs the browser/Python parity check on every push |
| `pages.yml` | publishes `web/` to GitHub Pages on every push to `main` |

To turn on the public URL: **Settings → Pages → Source: "GitHub Actions"**. The next push
publishes to `https://<your-username>.github.io/neurohazard/`.

Any static host works too — Netlify, Vercel, Cloudflare Pages — point it at the `web/`
directory with no build command.

---

## Layout

```
neurohazard/
├── asm/                        8 RV32I benchmark programs
├── src/
│   ├── riscv_sim.py            assembler + functional sim + 5-stage pipeline model
│   ├── generate_dataset.py     4-deep window -> 3 ablation feature sets
│   ├── train_model.py          training, evaluation, INT8 export, plots
│   ├── export_web.py           exports weights + traces for the browser demo
│   └── demo_live.py            live monitor for laptop demonstration
├── firmware/
│   └── neurohazard_esp32.ino   TFLite Micro + LED / buzzer / SSD1306 OLED
├── tools/
│   ├── stream_trace.py         UART feed for the hardware demo
│   ├── check_parity.py         verifies C and Python feature encoders agree
│   └── check_web_parity.js     verifies the browser runs the evaluated model
├── app/                        Streamlit control panel + Flask REST API
├── web/                        browser demo (index.html + exported weights)
├── results/                    traces, model, plots, metrics.json
└── docs/
    ├── REPORT.md               full write-up
    └── NeuroHazard_Review.pptx 14-slide review deck
```

---

## Reproducing everything

Requires `tensorflow`, `scikit-learn`, `pandas`, `matplotlib`.

```bash
python3 src/riscv_sim.py           # assemble, execute, label      (~5 s)
python3 src/generate_dataset.py    # build the three feature sets  (~20 s)
python3 src/train_model.py e1      # feature-set ablation          (~3 min)
python3 src/train_model.py e2      # leave-one-workload-out        (~4 min)
python3 src/train_model.py e3      # quantize, measure, plot       (~1 min)
python3 tools/check_parity.py      # firmware encoder parity
```

`train_model.py` runs in stages and checkpoints between them, so a long run can be
resumed. Passing no argument runs all three back to back.

### Demonstration (no hardware needed)

```bash
python3 src/demo_live.py 01_bubble_sort 0.05
```

Streams the trace through the quantized model one fetch at a time and renders the LED,
buzzer and OLED state in the terminal with running class counts, estimated CPI, live
agreement against ground truth, and measured inference latency. Other workloads:
`02_fibonacci`, `03_dot_product`, `04_matmul`, `05_gcd_euclid`, `06_memcpy_checksum`,
`07_factorial_recursive`, `08_popcount`.

### Deploying to hardware

1. Copy `results/neurohazard_model.h` next to `firmware/neurohazard_esp32.ino`.
2. Install `Arduino_TensorFlowLite` (or `esp-tflite-micro`) and `Adafruit_SSD1306`.
3. Flash, then feed it a trace: `python3 tools/stream_trace.py /dev/ttyUSB0 04_matmul`.

Wiring: red LED GPIO 25, green LED GPIO 26, buzzer GPIO 27, OLED SDA 21 / SCL 22.

---

## The one thing worth knowing about this project

The first version of the feature set included a `reg_dependency` flag as an input.
Every model scored ~99.9 % on it — including logistic regression, which was the tell.
That flag is computed by exactly the comparison that *defines* a data hazard, so the
label was a function of the input and nothing had been learned.

That feature set is still here, as **Set A**, kept deliberately as a negative control
and reported alongside two leak-free alternatives. See §3.3 and §4.1 of `docs/REPORT.md`.
