# NeuroHazard
### TinyML-Powered RISC-V Pipeline Anomaly Detection

**Helen Soffia** · VLSI Design · Chennai Institute of Technology
**Subject:** AI for Chip · **Project Review** · July 2026

---

## Abstract

Pipeline hazards — data, control and structural — inflate the cycles-per-instruction
of in-order RISC-V cores and are conventionally resolved by fixed comparator logic in
the hazard-detection unit. This project asks a narrower and more answerable question
than "can AI monitor a processor": **given only the raw instruction encodings visible in
a four-deep fetch window, can a microcontroller-class neural network reproduce the
hazard-classification function that a pipeline control unit implements in hardware?**

We built an RV32I assembler, functional simulator and five-stage pipeline model, ran
eight real benchmark programs through it, and produced a trace of 30,554 instruction
fetches in which every fetch carries a ground-truth hazard label derived from the
pipeline model itself. A 3,892-parameter multilayer perceptron was trained on this
trace and quantized to INT8 for TensorFlow Lite Micro.

On a stratified random split the model reaches **99.98 % accuracy** with **no measurable
loss from INT8 quantization**, in a **7.66 KB** model requiring **3,840 MAC operations**
per inference. On the harder leave-one-workload-out protocol — training on seven
programs and testing on an eighth the model has never seen — accuracy falls to
**79.62 %** (macro-F1 0.669). That 20-point gap, and the reasons behind it, are the
substantive result of this project.

---

## 1. Problem Statement

An in-order RISC-V pipeline stalls whenever an instruction needs a result that has not
yet been written back, whenever a taken branch invalidates already-fetched
instructions, and whenever two stages contend for a single memory port. In a classic
five-stage design these are resolved by hardwired comparators and a flush signal. That
logic is fast and exact, but it is fixed at tape-out: it cannot be retargeted, it
produces no telemetry, and it says nothing about *why* a given workload is slow.

A learned hazard classifier is interesting for three reasons that do not require
beating the comparator on accuracy:

1. **Observability.** A soft model can run on a companion microcontroller fed from a
   trace port, producing a live hazard profile without modifying the core.
2. **Transferability.** Retargeting to a different pipeline depth or forwarding
   configuration means retraining, not re-synthesis.
3. **Precedent.** Neural methods are already standard in exactly this domain —
   Jiménez and Lin's perceptron branch predictor [4] is deployed in shipping
   silicon — so the question of what a small network can and cannot learn about
   pipeline behaviour is a live one.

### 1.1 What this project does *not* claim

It does not claim that ML hazard detection should replace the hazard-detection unit.
Comparator logic is exact, single-cycle and essentially free; a 48 µs neural inference
is roughly five orders of magnitude too slow to sit in a pipeline's critical path.
The deployment target is **offline and side-channel monitoring**, not in-loop control.
Stating this plainly is important, because the opposite claim is the first thing a
reviewer will challenge.

---

## 2. Related Work

| Work | Contribution | Relation to NeuroHazard |
|---|---|---|
| Jiménez & Lin, HPCA 2001 [4] | Perceptron branch predictor; first neural predictor to beat two-bit counters | Establishes that ML can learn microarchitectural behaviour; we classify hazards rather than predict branches |
| Hennessy & Patterson [1] | Canonical five-stage pipeline and hazard taxonomy | Our simulator implements this model; it is the source of our ground-truth labels |
| Waterman & Asanović [2] | RISC-V ISA specification | Defines the RV32I subset our assembler accepts |
| David et al., MLSys 2021 [3] | TensorFlow Lite Micro: interpreter-based inference for MCUs | The runtime our firmware targets |
| Jacob et al., CVPR 2018 [5] | Integer-arithmetic-only quantization | The INT8 scheme behind our 2.3× size reduction |
| Louis et al., CARRV 2019 [6] | TFLite on RISC-V | Demonstrates the inverse direction: ML *on* RISC-V rather than ML *about* it |
| Warden & Situnayake [7] | TinyML methodology and deployment practice | Source of the arena-sizing and quantization workflow |
| Banbury et al., NeurIPS 2021 [8] | MLPerf Tiny benchmark | Reference point for MCU latency and model-size budgets |

**Gap.** Neural methods for branch prediction are mature; neural *hazard classification*
across all three hazard types, evaluated for cross-workload generalization and deployed
under a TinyML memory budget, is not something we found treated directly.

---

## 3. Method

### 3.1 Trace generation

We implemented, in `src/riscv_sim.py`:

* a two-pass **assembler** for a RV32I subset plus `mul`, with label resolution and
  the `li`/`mv`/`j`/`nop`/`ret` pseudo-instructions;
* a **functional simulator** with 32 registers, a 16 KB word-addressed memory
  initialised to a deterministic pseudo-random pattern, and correct branch/jump
  semantics — programs genuinely execute, so branch outcomes are data-dependent
  rather than sampled from a random number generator;
* a **five-stage pipeline model** (IF/ID/EX/MEM/WB, no forwarding) that labels every
  fetch.

Labelling rules, applied in priority order CONTROL → DATA → STRUCTURAL:

| Class | Condition | Stall cost |
|---|---|---|
| `CONTROL` | fetch lies in the two-slot shadow of a taken branch or jump and is squashed | 1 |
| `DATA` | a source register matches the destination of an instruction 1–3 slots earlier | 4 − distance |
| `STRUCTURAL` | the instruction three slots earlier is a load or store, contending for the unified memory port during IF | 1 |
| `NORMAL` | none of the above | 0 |

### 3.2 Workloads

Eight hand-written assembly programs, chosen to span different hazard mixes:

| Program | Fetches | Character |
|---|---:|---|
| `01_bubble_sort` | 1,590 | load-use heavy, branch dense |
| `02_fibonacci` | 367 | tight RAW chains |
| `03_dot_product` | 648 | streaming loads |
| `04_matmul` | 4,296 | triple-nested, address arithmetic |
| `05_gcd_euclid` | 3,051 | data-dependent control flow |
| `06_memcpy_checksum` | 1,288 | maximal memory-port pressure |
| `07_factorial_recursive` | 171 | `jal`/`jalr`, stack frames |
| `08_popcount` | 19,143 | ALU/branch dominated |
| **Total** | **30,554** | |

Modelled CPI across the suite is **2.324** against an ideal of 1.000. Class balance:
NORMAL 37.34 %, DATA 39.10 %, CONTROL 21.56 %, STRUCTURAL 1.99 %.

### 3.3 Feature sets — and one deliberate negative control

Feature design is where this class of project usually goes wrong, so we evaluate three
sets rather than one.

**Set A — "naive" (8 features).** Opcode, `rd`, `rs1`, `rs2`, an explicit
`reg_dependency` flag, branch-taken bits, and a `prev_mem` flag. This is the feature
set most tutorial implementations use, and it is **broken**: `reg_dependency` is
computed by exactly the comparison that defines a data hazard, so the label is a
function of the features. Any classifier scores ~100 % and has learned nothing. We
include it as a **negative control**, because reporting a number from a set like this
without noticing the leak is the single most common failure mode here.

**Set B — "static" (100 features).** A four-instruction sliding window; per instruction,
a 7-way one-hot opcode class and 5-bit binary encodings (plus a validity bit) of `rd`,
`rs1` and `rs2`. Binary register encoding matters: with a single scalar index, an MLP
must learn equality as a comb function, whereas binary encoding lets it express a match
as a bitwise agreement. Nothing about runtime outcome is included.

**Set C — "static + BRU" (102 features).** Set B plus the branch-resolution bit for the
two preceding slots. This is a signal a real hazard unit genuinely receives from the
branch unit; it is an input, not the label. **Set C is the deployed configuration.**

### 3.4 Model

`Dense(32, relu) → Dense(16, relu) → Dense(4, softmax)`, 3,892 parameters, Adam at
1e-3, 30 epochs, batch 128. Post-training INT8 quantization with a 500-sample
representative dataset; input and output tensors are INT8 so no float path is needed
on the device.

---

## 4. Results

All figures below are measured by `src/train_model.py`. Nothing is estimated except
where explicitly labelled.

### 4.1 Feature-set ablation (stratified 80/20 split)

| Feature set | LogReg | DecisionTree | MLP |
|---|---:|---:|---:|
| A — naive *(leaks label)* | 99.92 % | 99.93 % | 99.92 % |
| B — static only | 97.19 % | 97.17 % | 97.01 % |
| C — static + BRU | 99.93 % | 99.92 % | **99.98 %** |

Two things to read from this table. First, Set A's 99.9 % is **not a result** — a
logistic regression reaches it, which is the tell that the answer was in the input.
Second, the honest Set B still reaches 97 %, so the network really is learning register
matching from binary-encoded operands; the remaining 3 % is almost entirely control
hazards, which are undecidable without a branch-outcome signal. Adding exactly that
signal (Set C) closes the gap.

### 4.2 Deployed model, per class

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| NORMAL | 1.000 | 1.000 | 1.000 | 2,282 |
| DATA | 1.000 | 1.000 | 1.000 | 2,390 |
| CONTROL | 1.000 | 1.000 | 1.000 | 1,317 |
| STRUCTURAL | 1.000 | 1.000 | 1.000 | 122 |

Confusion matrix: **one** misclassification in 6,111 test fetches (a CONTROL fetch
labelled DATA). See `results/confusion_matrix.png`.

### 4.3 Leave-one-workload-out — the real generalization test

Train on seven programs, test on the eighth. This is the protocol that matters, because
a deployed monitor sees code it was not trained on.

| Held-out workload | Accuracy | Macro-F1 |
|---|---:|---:|
| `01_bubble_sort` | 79.62 % | 0.627 |
| `02_fibonacci` | 89.10 % | 0.660 |
| `03_dot_product` | 90.12 % | 0.671 |
| `04_matmul` | 67.88 % | 0.657 |
| `05_gcd_euclid` | 81.12 % | 0.594 |
| `06_memcpy_checksum` | 80.12 % | 0.800 |
| `07_factorial_recursive` | 70.76 % | 0.534 |
| `08_popcount` | 78.27 % | 0.809 |
| **Mean** | **79.62 %** | **0.669** |

**99.98 % → 79.62 %.** The random split lets the model memorise instruction sequences
that recur thousands of times inside a loop body; the held-out split removes that
crutch. The STRUCTURAL class collapses to F1 = 0.00 on several workloads — at 1.99 % of
the data it is simply too rare to transfer. Reporting only the 99.98 % would have been
misleading, and this gap is the most interesting thing the project found.

### 4.4 Deployment characteristics

| Metric | Value |
|---|---|
| Trainable parameters | 3,892 |
| MACs per inference | 3,840 |
| Float32 `.tflite` | 17.38 KB |
| INT8 `.tflite` | **7.66 KB** |
| Float32 accuracy | 99.98 % |
| INT8 accuracy | 99.98 % (Δ = 0.00 %) |
| Measured latency, x86 host, INT8 TFLite | **2.5 µs** |
| *Estimated* MCU latency @ 240 MHz | *48 µs* |
| *Estimated* MCU latency @ 80 MHz | *144 µs* |

**Measurement honesty.** The host latency is measured over 1,000 timed invocations
after warm-up. The two MCU figures are **analytical estimates** from the MAC count at
roughly three cycles per MAC in portable C — they have **not** been measured on
silicon, because no board was available for this review. They are stated as estimates
in the code, in `metrics.json` and here. Measuring them on an ESP32 is the first item
of future work.

### 4.5 Firmware/host parity

The feature encoder exists twice: in Python (`generate_dataset.py`) and in C
(`buildFeatures()` in the firmware). A silent divergence between them would destroy
accuracy while leaving the model file correct. `tools/check_parity.py` re-implements
the C routine and compares it element-wise against the Python pipeline:
**1,590 / 1,590 windows identical.**

---

## 5. System Architecture

```
   assembly (.s)                    ── 8 benchmark programs
        │
        ▼
   riscv_sim.py                     ── assembler + functional sim
        │                              + 5-stage pipeline model
        ▼
   traces.csv  (30,554 fetches, ground-truth labels)
        │
        ▼
   generate_dataset.py              ── 4-deep window → 102 features
        │
        ▼
   train_model.py                   ── MLP 102-32-16-4
        │                              INT8 post-training quantization
        ├──────────────► neurohazard_int8.tflite (7.66 KB)
        │                              │
        ▼                              ▼
   demo_live.py                    neurohazard_model.h
   (laptop, ASCII OLED)                │
                                       ▼
                                 ESP32 / STM32
                                 TFLite Micro runtime
                                       │
                          ┌────────────┼────────────┐
                          ▼            ▼            ▼
                     Red/Green LED  Buzzer    SSD1306 OLED
```

The laptop demo and the firmware consume the **same** `.tflite` file, so the classifier
shown on screen is the deployment path rather than a re-implementation of it.

---

## 6. Demonstration

```bash
python3 src/riscv_sim.py           # assemble, execute, label   (~5 s)
python3 src/generate_dataset.py    # build feature sets         (~20 s)
python3 src/train_model.py e1      # ablation
python3 src/train_model.py e2      # generalization
python3 src/train_model.py e3      # quantize, measure, plot
python3 tools/check_parity.py      # firmware encoder parity

python3 src/demo_live.py 01_bubble_sort 0.05   # live monitor
```

`demo_live.py` streams a trace through the quantized model one fetch at a time and
draws the LED, buzzer and OLED state in the terminal, with running class counts,
estimated CPI, live agreement against ground truth, and measured inference latency.

---

## 7. Limitations

Stated directly, because each is a question a reviewer is likely to ask.

1. **Simulated, not silicon.** The pipeline model is a textbook five-stage design
   without forwarding. A real core with full forwarding would show far fewer data
   hazards, changing the class balance substantially.
2. **The comparator is better.** For in-loop hazard detection, fixed logic wins on
   every axis. The defensible use case is monitoring, not control.
3. **Eight workloads is a small corpus,** and `08_popcount` alone is 63 % of the
   fetches. Leave-one-out mitigates but does not remove this imbalance.
4. **STRUCTURAL does not generalize** — 1.99 % of samples, F1 = 0.00 on several
   held-out workloads. Class rebalancing or targeted workloads are needed.
5. **MCU latency is estimated, not measured.**
6. **Set C uses a branch-resolution signal.** Legitimate for a monitor fed from a
   trace port, but it must be available; Set B (97.01 %) is the fallback where it
   is not.

---

## 8. Future Work

1. Flash the firmware to an ESP32 and replace the two estimated latencies with
   measurements.
2. Add a forwarding path to the pipeline model and retrain; the interesting question
   is whether load-use hazards remain separable.
3. Expand to 30+ workloads, including compiler-generated code rather than hand-written
   assembly.
4. Compare against a 1-D CNN or small GRU over the fetch window.
5. Replace the UART feed with a real RISC-V E-Trace/Nexus trace port.

---

## 9. References

[1] J. L. Hennessy and D. A. Patterson, *Computer Organization and Design: The
Hardware/Software Interface, RISC-V Edition*, 2nd ed. Morgan Kaufmann, 2020.

[2] A. Waterman and K. Asanović, Eds., *The RISC-V Instruction Set Manual, Volume I:
Unprivileged ISA*, RISC-V International.

[3] R. David, J. Duke, A. Jain, V. Janapa Reddi, N. Jeffries, J. Li, N. Kreeger,
I. Nappier, M. Natraj, T. Wang, P. Warden and R. Rhodes, "TensorFlow Lite Micro:
Embedded Machine Learning for TinyML Systems," in *Proceedings of Machine Learning and
Systems (MLSys)*, vol. 3, 2021, pp. 800–811.

[4] D. A. Jiménez and C. Lin, "Dynamic Branch Prediction with Perceptrons," in
*Proc. 7th Int. Symp. on High-Performance Computer Architecture (HPCA)*, 2001,
pp. 197–206. doi: 10.1109/HPCA.2001.903263.

[5] B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam and
D. Kalenichenko, "Quantization and Training of Neural Networks for Efficient
Integer-Arithmetic-Only Inference," in *Proc. IEEE/CVF CVPR*, 2018, pp. 2704–2713.

[6] M. S. Louis, Z. Azad, L. Delshadtehrani, S. Gupta, P. Warden, V. J. Reddi and
A. Joshi, "Towards Deep Learning using TensorFlow Lite on RISC-V," in *3rd Workshop on
Computer Architecture Research with RISC-V (CARRV)*, 2019.

[7] P. Warden and D. Situnayake, *TinyML: Machine Learning with TensorFlow Lite on
Arduino and Ultra-Low-Power Microcontrollers*. O'Reilly Media, 2019.

[8] C. Banbury, V. J. Reddi et al., "MLPerf Tiny Benchmark," in *Proc. NeurIPS Datasets
and Benchmarks Track*, 2021.

*All eight references were checked against their publication records. Anything not on
this list is not cited in this report.*
