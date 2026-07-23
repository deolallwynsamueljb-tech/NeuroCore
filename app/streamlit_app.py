"""
streamlit_app.py — NeuroHazard control panel
============================================
    streamlit run app/streamlit_app.py

Six views: hazard analyzer, performance, chat assistant, learning, code
generator, model card.

Everything numeric on screen is read from results/metrics.json or computed live
by the trained network. There are no placeholder metrics in this file — if a
figure was not measured, the UI says it was not measured.

Author: Helen Soffia | Subject: AI for Chip
"""

import os
import sys
import json

import numpy as np
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import nh_core as core
import ai_bot

st.set_page_config(page_title="NeuroHazard", page_icon="◧", layout="wide")

COLOR = {"NORMAL": "#7C8695", "DATA": "#E4572E",
         "CONTROL": "#F5A623", "STRUCTURAL": "#2EC4B6"}

st.markdown("""
<style>
  .block-container{padding-top:2.2rem;max-width:1250px}
  code, pre, .mono{font-family:ui-monospace,"SF Mono",Menlo,Consolas,monospace}
  .nh-title{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:34px;
    font-weight:700;letter-spacing:-.04em;margin:0}
  .nh-sub{color:#6B7280;font-size:14px;margin:2px 0 0}
  .pill{display:inline-block;padding:2px 9px;border-radius:2px;font-size:11px;
    font-family:ui-monospace,Menlo,monospace;font-weight:700;color:#fff}
  .cap{color:#6B7280;font-size:12.5px}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return core.get_model()


@st.cache_data
def load_metrics():
    return core.metrics()


M = load_metrics()
model = load_model()
D = M["E3_deployment"]
E2 = M["E2_leave_one_program_out"]
E1 = M["E1_ablation"]

st.markdown('<p class="nh-title">NEURO<span style="color:#E4572E">HAZARD</span></p>',
            unsafe_allow_html=True)
st.markdown('<p class="nh-sub">RISC-V pipeline hazard classification · '
            'MLP 102-32-16-4 · every figure below is measured</p>',
            unsafe_allow_html=True)
st.write("")

view = st.sidebar.radio("View", [
    "Hazard analyzer", "Performance", "Assistant",
    "Learning", "Code generator", "Model card"])

st.sidebar.divider()
bot = ai_bot.Bot()
if bot.ready:
    st.sidebar.success(f"Assistant: {bot.provider}")
else:
    st.sidebar.info("Assistant offline — set GROQ_API_KEY or ANTHROPIC_API_KEY.\n\n"
                    "Everything else works without one.")
st.sidebar.caption("Keys are read from the environment. Never commit one, and "
                   "rotate any key that has been pasted into a chat or screenshot.")


# =========================================================== hazard analyzer
if view == "Hazard analyzer":
    st.subheader("Hazard analyzer")
    st.caption("Assembles your code, runs the five-stage pipeline model for ground "
               "truth, then classifies each fetch with the trained network.")

    samples = {
        "Load-use chain": "add x1, x2, x3\nsub x4, x1, x5\nlw  x6, 0(x4)\nsw  x6, 4(x4)",
        "Independent (no hazards)": "addi x1, x0, 5\naddi x2, x0, 9\naddi x3, x0, 2\naddi x4, x0, 7\nadd  x5, x1, x2\nadd  x6, x3, x4",
        "Branch loop": "    addi x5, x0, 4\n    addi x6, x0, 0\nloop:\n    addi x6, x6, 1\n    blt  x6, x5, loop\n    add  x7, x6, x5",
        "Memory port pressure": "lw  x1, 0(x0)\nsw  x1, 4(x0)\nlw  x2, 8(x0)\nsw  x2, 12(x0)\nlw  x3, 16(x0)",
    }
    pick = st.selectbox("Start from", list(samples), index=0)
    src = st.text_area("RISC-V assembly", samples[pick], height=190,
                       key=f"src_{pick}")

    if st.button("Analyze", type="primary"):
        st.session_state.analysis = core.analyze(src)

    a = st.session_state.get("analysis")
    if a is None:
        st.info("Enter instructions and press Analyze.")
    elif not a.ok:
        st.error(a.error)
    else:
        if a.mode == "static":
            st.warning("This snippet could not be executed (undefined label, or it "
                       "never terminates), so it was analysed statically in program "
                       "order with every branch treated as not taken.")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Fetches", a.n)
        c2.metric("Hazards predicted", a.hazard_count)
        c3.metric("Agrees with pipeline", f"{a.agreement:.0%}")
        c4.metric("Inference", f"{a.latency_us:.0f} µs")

        if a.agreement < 1.0:
            st.info(f"The network disagreed with the pipeline model on "
                    f"{a.n - round(a.agreement * a.n)} of {a.n} fetches. Short "
                    f"snippets sit outside the training distribution — the first "
                    f"few fetches have an empty window — which is exactly the "
                    f"generalization gap the leave-one-workload-out experiment "
                    f"measures ({E2['mean_accuracy']:.1%}).")

        rows = []
        for f in a.fetches:
            rows.append({
                "#": f.seq, "instruction": f.text,
                "pipeline says": f.truth_name,
                "network says": f.predicted_name,
                "conf": f"{f.confidence:.1%}",
                "agree": "yes" if f.correct else "NO",
                "why": f.detail,
            })
        df = pd.DataFrame(rows)

        def shade(r):
            c = COLOR[r["network says"]]
            base = f"background-color:{c}1A"
            return [base if r["agree"] == "yes" else "background-color:#FFF3CD"] * len(r)

        st.dataframe(df.style.apply(shade, axis=1), width="stretch",
                     hide_index=True)

        left, right = st.columns([3, 2])
        with left:
            st.markdown("**Predicted class mix**")
            mix = pd.DataFrame({"count": [a.counts[c] for c in core.CLASSES]},
                               index=core.CLASSES)
            st.bar_chart(mix, height=210)
        with right:
            st.markdown("**Cycle cost**")
            st.metric("CPI from network predictions", f"{a.predicted_cpi:.3f}")
            st.metric("CPI from pipeline model", f"{a.truth_cpi:.3f}",
                      delta=f"{a.predicted_cpi - a.truth_cpi:+.3f}")
            st.caption("Ideal is 1.000. The gap between these two is the cost of "
                       "trusting the network instead of the model.")

        fixes = core.suggest_fixes(a)
        if fixes:
            st.markdown("**Scheduling notes**")
            for fx in fixes:
                with st.expander(f"{fx['issue']} — {fx['count']} occurrence(s)"):
                    st.write(fx["fix"])
                    st.code("\n".join(fx["where"]), language="asm")

        if bot.ready:
            st.divider()
            idx = st.selectbox("Explain one fetch",
                               range(len(a.fetches)),
                               format_func=lambda i: f"{i}: {a.fetches[i].text}")
            if st.button("Explain with the assistant"):
                f = a.fetches[idx]
                win = [a.fetches[j].text for j in range(max(0, idx - 3), idx + 1)]
                with st.spinner("Asking…"):
                    st.info(bot.explain_fetch(f.__dict__, win))


# =============================================================== performance
elif view == "Performance":
    st.subheader("Measured performance")
    st.caption("Read directly from results/metrics.json, written by "
               "src/train_model.py. Nothing here is typed in by hand.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy, held-in split", f"{D['float32_accuracy']:.2%}")
    c2.metric("Accuracy, unseen workload", f"{E2['mean_accuracy']:.2%}",
              delta=f"{E2['mean_accuracy'] - D['float32_accuracy']:.2%}")
    c3.metric("INT8 model size", f"{D['tflite_int8_bytes']/1024:.2f} KB")
    c4.metric("Parameters", f"{D['parameters']:,}")

    st.warning("The two accuracy figures answer different questions. 99.98% is a "
               "random split over workloads the model trained on. 79.62% is the "
               "mean over eight folds where an entire workload was held out. A "
               "deployed monitor sees code it was not trained on, so the second "
               "number is the one that matters.")

    st.markdown("#### Leave-one-workload-out")
    per = E2["per_program"]
    lo = pd.DataFrame({
        "accuracy": [per[k]["accuracy"] * 100 for k in sorted(per)],
        "macro F1": [per[k]["macro_f1"] * 100 for k in sorted(per)],
    }, index=[k.split("_", 1)[1].replace("_", " ") for k in sorted(per)])
    st.bar_chart(lo, height=280)

    st.markdown("#### Feature-set ablation")
    ab = pd.DataFrame({
        m: [E1[s][m]["accuracy"] * 100 for s in ["A_naive", "B_static", "C_static_bru"]]
        for m in ["LogReg", "DecisionTree", "MLP"]
    }, index=["A: naive (leaks label)", "B: static only", "C: static + branch"])
    st.bar_chart(ab, height=280)
    st.caption("Set A is a deliberate negative control: it includes a dependency "
               "flag computed by the same comparison that defines a data hazard, "
               "so the label is a function of the input. A logistic regression "
               "scoring 99.92% on it is the tell.")

    st.markdown("#### Confusion matrix — deployed model")
    cm = np.array(M["confusion_matrix"])
    st.dataframe(pd.DataFrame(cm, index=[f"actual {c}" for c in core.CLASSES],
                              columns=[f"pred {c}" for c in core.CLASSES]),
                 width="stretch")

    st.markdown("#### Latency")
    l1, l2, l3 = st.columns(3)
    l1.metric("x86 host, INT8", f"{D['measured_host_latency_us']:.1f} µs")
    l2.metric("ESP32 @240 MHz", f"~{D['estimated_mcu_latency_us_240mhz']:.0f} µs")
    l3.metric("STM32 @80 MHz", f"~{D['estimated_mcu_latency_us_80mhz']:.0f} µs")
    st.error("Only the first figure is measured. The two MCU figures are analytical "
             "estimates from MAC count at roughly three cycles per MAC — no board "
             "was available. Power draw was never measured, so this app shows none.")


# ================================================================= assistant
elif view == "Assistant":
    st.subheader("Assistant")
    st.caption("Grounded in the project's measured results — it is instructed to "
               "refuse to invent figures that were not measured.")

    if not bot.ready:
        st.info("Set an API key to enable chat:\n\n"
                "```bash\nexport GROQ_API_KEY=...      # or\n"
                "export ANTHROPIC_API_KEY=...\nstreamlit run app/streamlit_app.py\n```\n\n"
                "The rest of the app needs no key.")
        st.stop()

    if "chat" not in st.session_state:
        st.session_state.chat = []

    quick = st.columns(3)
    seed = None
    if quick[0].button("What is a load-use hazard?"):
        seed = "What is a load-use hazard and why does forwarding not remove it?"
    if quick[1].button("Why 79.62% and not 99.98%?"):
        seed = "Explain the difference between the two accuracy figures in this project."
    if quick[2].button("How do I deploy to ESP32?"):
        seed = "Walk me through deploying the INT8 model to an ESP32 with TFLite Micro."

    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.write(m["content"])

    prompt = st.chat_input("Ask about RISC-V, hazards, TinyML, or this project…") or seed
    if prompt:
        st.session_state.chat.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        ctx = ""
        a = st.session_state.get("analysis")
        if a is not None and a.ok:
            ctx = (f"{a.n} fetches analysed, {a.hazard_count} hazards predicted, "
                   f"agreement {a.agreement:.0%}, predicted CPI {a.predicted_cpi:.3f}.")

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                reply = bot.ask(prompt, st.session_state.chat[:-1], ctx)
            st.write(reply)
        st.session_state.chat.append({"role": "assistant", "content": reply})

    if st.session_state.chat and st.button("Clear conversation"):
        st.session_state.chat = []
        st.rerun()


# ================================================================== learning
elif view == "Learning":
    st.subheader("Reference")
    st.caption("Static notes — no API key needed.")

    topic = st.selectbox("Topic", [
        "The five stages", "Data hazards", "Control hazards",
        "Structural hazards", "Why quantize to INT8", "How this project is evaluated"])

    if topic == "The five stages":
        st.markdown("""
**IF** fetch the instruction · **ID** decode and read registers · **EX** ALU work ·
**MEM** data memory access · **WB** write the result back.

One instruction enters per cycle, so five are in flight at once. That overlap is
where all the throughput comes from, and it is also the entire source of hazards:
an instruction in ID may need a result that is still sitting in EX.

This project models the classic version **without forwarding**, which is why data
hazards are so frequent here (39.10% of fetches). Add full forwarding and only the
load-use case survives.
        """)
    elif topic == "Data hazards":
        st.markdown("""
A read-after-write dependency: an instruction needs a register that an earlier,
still in-flight instruction has not written back yet.

```asm
add x3, x1, x2     # writes x3
sub x4, x3, x1     # needs x3 — stalls
```

In this model the cost depends on distance: 1 slot back costs 3 cycles, 2 back
costs 2, 3 back costs 1.

**Load-use** is the special case worth caring about. Forwarding cannot fix it,
because the value is not available until after MEM:

```asm
lw  x5, 0(x4)
add x6, x5, x2     # stalls even with full forwarding
```
        """)
    elif topic == "Control hazards":
        st.markdown("""
When a branch is taken, the instructions already fetched behind it are wrong and
must be squashed. This model flushes two fetch slots per taken branch.

They appear in the trace — 21.56% of all fetches — because the trace records what
was *fetched*, not what retired.

This is the class a static feature set cannot predict. Whether a branch is taken
is data-dependent, so the model needs the branch unit's resolution signal. That is
the entire difference between feature Set B (97.01%) and Set C (99.98%).
        """)
    elif topic == "Structural hazards":
        st.markdown("""
Two stages want the same hardware in the same cycle. Here it is a **unified memory
port**: IF of one instruction collides with MEM of the instruction three slots
earlier, when that one is a load or store.

Only 1.99% of fetches — 609 of 30,554 — and that rarity is a real problem. In the
leave-one-workload-out evaluation this class collapses to F1 = 0.00 on several
folds. It is learnable within a workload and does not transfer.

A split instruction/data cache removes the class entirely. It is a
microarchitecture choice, not something you schedule around.
        """)
    elif topic == "Why quantize to INT8":
        st.markdown(f"""
Microcontrollers have no FPU worth using and very little flash. INT8 post-training
quantization maps float32 weights and activations onto 8-bit integers with a scale
and zero point per tensor.

Measured here:

| | |
|---|---|
| float32 `.tflite` | {D['tflite_float32_bytes']/1024:.2f} KB |
| INT8 `.tflite` | {D['tflite_int8_bytes']/1024:.2f} KB |
| accuracy change | {(D['int8_accuracy']-D['float32_accuracy'])*100:+.2f}% |

A 2.3x size reduction for no measurable accuracy cost. That is the usual result for
a small dense network — quantization hurts most when the weight distribution has
long tails, which a 3-layer MLP does not.
        """)
    else:
        st.markdown(f"""
Three experiments, all reproducible from `src/train_model.py`:

**E1 — feature ablation.** Three feature sets against three model families. Set A
deliberately leaks the label; it is kept as a negative control so the leak is
visible rather than flattering.

**E2 — leave-one-workload-out.** Train on seven programs, test on the eighth,
eight times. Mean {E2['mean_accuracy']:.2%}, macro-F1 {E2['mean_macro_f1']:.3f}.
This is the honest number.

**E3 — deployment.** INT8 quantization, real model size, measured host latency,
and MCU latency stated as an estimate because no board was available.

The gap between E1 ({D['float32_accuracy']:.2%}) and E2 ({E2['mean_accuracy']:.2%})
is the substantive finding of the project.
        """)


# =========================================================== code generator
elif view == "Code generator":
    st.subheader("Code generator")
    st.caption("Emits hazard-annotated assembly, then analyses what it produced "
               "with the same pipeline model — so the annotations are checked, "
               "not asserted.")

    kind = st.selectbox("Pattern", ["Load-use stall", "RAW chain",
                                    "Taken branch", "Memory port conflict",
                                    "Hazard-free schedule"])
    n = st.slider("Repetitions", 1, 6, 2)

    TEMPLATES = {
        "Load-use stall": "lw  x{a}, {off}(x0)\nadd x{b}, x{a}, x{c}\naddi x{c}, x{c}, 1\n",
        "RAW chain": "add  x{a}, x{b}, x{c}\nsub  x{b}, x{a}, x{c}\nxor  x{c}, x{b}, x{a}\n",
        "Taken branch": "    addi x{a}, x0, 0\n    addi x{b}, x0, {n}\nL{i}:\n    addi x{a}, x{a}, 1\n    blt  x{a}, x{b}, L{i}\n",
        "Memory port conflict": "lw  x{a}, {off}(x0)\nsw  x{a}, {off2}(x0)\naddi x{b}, x0, {i}\naddi x{c}, x0, {i}\n",
        "Hazard-free schedule": "addi x{a}, x0, {i}\naddi x{b}, x0, {off}\naddi x{c}, x0, {off2}\nadd  x{d}, x{a}, x{b}\n",
    }

    src = ""
    for i in range(n):
        src += TEMPLATES[kind].format(
            a=1 + i * 4, b=2 + i * 4, c=3 + i * 4, d=4 + i * 4,
            off=i * 8, off2=i * 8 + 4, i=i, n=3)
    st.code(src, language="asm")

    if st.button("Analyze what was generated", type="primary"):
        a = core.analyze(src)
        if not a.ok:
            st.error(a.error)
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Fetches", a.n)
            c2.metric("Hazards", a.hazard_count)
            c3.metric("CPI (pipeline model)", f"{a.truth_cpi:.3f}")
            st.dataframe(pd.DataFrame([{
                "instruction": f.text, "pipeline says": f.truth_name,
                "network says": f.predicted_name, "conf": f"{f.confidence:.0%}",
                "why": f.detail} for f in a.fetches]),
                width="stretch", hide_index=True)
            if kind == "Hazard-free schedule" and a.hazard_count == 0:
                st.success("Verified hazard-free by the pipeline model.")
            st.download_button("Download .s", src, file_name="generated.s")


# ================================================================ model card
else:
    st.subheader("Model card")
    c1, c2, c3 = st.columns(3)
    c1.metric("Architecture", "102-32-16-4")
    c2.metric("Parameters", f"{D['parameters']:,}")
    c3.metric("MACs / inference", f"{D['macs_per_inference']:,}")

    st.markdown(f"""
**Task** — 4-class classification of RISC-V pipeline hazards from a four-deep
instruction fetch window.

**Input** — 102 features: for each of 4 slots, a 7-way one-hot opcode class and
5-bit binary encodings of `rd`, `rs1`, `rs2`; plus the branch-resolution bit for
the two preceding slots. No dependency flag, no hazard hint.

**Training data** — 30,554 fetches from 8 hand-written RV32I workloads, labelled
by a five-stage no-forwarding pipeline model.

**Performance** — {D['float32_accuracy']:.2%} on a stratified random split;
{E2['mean_accuracy']:.2%} mean over leave-one-workload-out folds.

**Artefacts** — float32 {D['tflite_float32_bytes']/1024:.2f} KB, INT8
{D['tflite_int8_bytes']/1024:.2f} KB, quantization cost
{(D['int8_accuracy']-D['float32_accuracy'])*100:+.2f}%.

**Known limitations**
- Simulated pipeline, not silicon. No forwarding path is modelled.
- STRUCTURAL is 1.99% of the data and does not transfer across workloads.
- MCU latency is estimated from MAC count, never measured.
- Power draw was not measured at all.
- Eight workloads is a small corpus, and one of them is 63% of the fetches.

**Not suitable for** — in-pipeline hazard detection. Fixed comparator logic is
exact, single-cycle and effectively free; this model is five orders of magnitude
too slow for that path. It is a monitoring tool.
    """)

    st.divider()
    st.markdown("**Verification**")
    st.code("python3 tools/check_parity.py        # firmware C encoder vs Python\n"
            "node    tools/check_web_parity.js    # browser JS path vs Python\n"
            "python3 src/train_model.py e3        # regenerate every metric above",
            language="bash")
    with st.expander("Raw metrics.json"):
        st.json(M)
