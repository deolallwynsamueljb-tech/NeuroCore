"""
train_model.py — NeuroHazard
============================
Trains and honestly evaluates the hazard classifier.

Experiments
-----------
E1  Feature-set ablation (A naive / B static / C static+BRU) x
    (LogReg / DecisionTree / MLP), stratified 80-20 split.
E2  Leave-one-program-out cross validation on the deployable feature set —
    tests whether the model generalises to a workload it has never seen.
E3  INT8 post-training quantization to TFLite, measured model size and
    measured host inference latency; MCU latency given as a MAC-count estimate.

Every number printed by this script is measured, not assumed.

Author: Helen Soffia | Subject: AI for Chip
"""

import os, sys, json, time, pickle
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

tf.random.set_seed(42)
np.random.seed(42)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
CLASSES = ["NORMAL", "DATA", "CONTROL", "STRUCTURAL"]
SETS = {"A_naive": "XA", "B_static": "XB", "C_static_bru": "XC"}


def make_mlp(n_in):
    m = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_in,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(4, activation="softmax"),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def evaluate(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "per_class_f1": {c: float(v) for c, v in zip(
            CLASSES, f1_score(y_true, y_pred, average=None, labels=[0, 1, 2, 3]))},
    }


STAGE = sys.argv[1] if len(sys.argv) > 1 else "all"


def main():
    d = np.load(os.path.join(RES, "dataset.npz"), allow_pickle=True)
    y, prog = d["y"], d["prog"]
    report = {}

    # ---------------------------------------------------------------- E1
    print("=" * 74)
    print("E1  FEATURE-SET ABLATION  (stratified 80/20 split)")
    print("=" * 74)
    print(f"{'feature set':<16}{'model':<16}{'accuracy':>10}{'macro-F1':>10}")
    print("-" * 74)
    e1, history_c, best = {}, None, None
    for sname, key in SETS.items():
        X = d[key]
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2,
                                              stratify=y, random_state=42)
        e1[sname] = {}
        for mname in ["LogReg", "DecisionTree", "MLP"]:
            if mname == "LogReg":
                clf = LogisticRegression(max_iter=2000)
                clf.fit(Xtr, ytr); pred = clf.predict(Xte)
            elif mname == "DecisionTree":
                clf = DecisionTreeClassifier(max_depth=10, random_state=42)
                clf.fit(Xtr, ytr); pred = clf.predict(Xte)
            else:
                m = make_mlp(X.shape[1])
                h = m.fit(Xtr, ytr, epochs=30, batch_size=128, verbose=0,
                          validation_data=(Xte, yte))
                pred = m.predict(Xte, verbose=0).argmax(1)
                if sname == "C_static_bru":
                    history_c = h.history
                    best = (m, Xtr, Xte, yte, pred)
            e1[sname][mname] = evaluate(yte, pred)
            print(f"{sname:<16}{mname:<16}"
                  f"{e1[sname][mname]['accuracy']:>9.2%}"
                  f"{e1[sname][mname]['macro_f1']:>10.3f}")
    report["E1_ablation"] = e1

    model, Xtr, Xte, yte, pred = best
    print("\nDeployable model (Set C, MLP) — per-class detail")
    print(classification_report(yte, pred, target_names=CLASSES, digits=3))
    report["E1_classification_report"] = classification_report(
        yte, pred, target_names=CLASSES, digits=3, output_dict=True)

    cm = confusion_matrix(yte, pred)
    report["confusion_matrix"] = cm.tolist()
    model.save(os.path.join(RES, "mlp_setC.keras"))
    with open(os.path.join(RES, "_e1.pkl"), "wb") as f:
        pickle.dump({"report": report, "history": history_c}, f)
    if STAGE == "e1":
        print("\n[stage e1 complete]"); return

    # ---------------------------------------------------------------- E2
    if STAGE in ("e2", "e3"):
        with open(os.path.join(RES, "_e1.pkl"), "rb") as f:
            ck = pickle.load(f)
        report, history_c = ck["report"], ck["history"]
        model = tf.keras.models.load_model(os.path.join(RES, "mlp_setC.keras"))
        Xtr, Xte, _, yte = train_test_split(d["XC"], y, test_size=0.2,
                                            stratify=y, random_state=42)
        pred = model.predict(Xte, verbose=0).argmax(1)
        cm = confusion_matrix(yte, pred)

    if STAGE == "e3":
        with open(os.path.join(RES, "_e2.pkl"), "rb") as f:
            report["E2_leave_one_program_out"] = pickle.load(f)

    print("=" * 74)
    print("E2  LEAVE-ONE-PROGRAM-OUT  (train on 7 workloads, test on the 8th)")
    print("=" * 74)
    XC = d["XC"]
    e2 = {}
    if STAGE == "e3":
        print("  [loaded from checkpoint]")
        for k, v in report["E2_leave_one_program_out"]["per_program"].items():
            print(f"  held out {k:<26} acc {v['accuracy']:>7.2%}   "
                  f"macro-F1 {v['macro_f1']:.3f}")
        e2 = None
    for p in (sorted(set(prog.tolist())) if e2 is not None else []):
        te = prog == p
        tr = ~te
        if te.sum() < 20 or len(set(y[tr].tolist())) < 4:
            continue
        m = make_mlp(XC.shape[1])
        m.fit(XC[tr], y[tr], epochs=20, batch_size=128, verbose=0)
        pr = m.predict(XC[te], verbose=0).argmax(1)
        e2[p] = evaluate(y[te], pr)
        print(f"  held out {p:<26} acc {e2[p]['accuracy']:>7.2%}   "
              f"macro-F1 {e2[p]['macro_f1']:.3f}")
    if e2 is not None:
        mean_acc = float(np.mean([v["accuracy"] for v in e2.values()]))
        mean_f1 = float(np.mean([v["macro_f1"] for v in e2.values()]))
        report["E2_leave_one_program_out"] = {"per_program": e2,
                                              "mean_accuracy": mean_acc,
                                              "mean_macro_f1": mean_f1}
        with open(os.path.join(RES, "_e2.pkl"), "wb") as f:
            pickle.dump(report["E2_leave_one_program_out"], f)
    print(f"\n  MEAN across held-out workloads: acc "
          f"{report['E2_leave_one_program_out']['mean_accuracy']:.2%}  "
          f"macro-F1 {report['E2_leave_one_program_out']['mean_macro_f1']:.3f}")
    if STAGE == "e2":
        print("\n[stage e2 complete]"); return

    # ---------------------------------------------------------------- E3
    print("\n" + "=" * 74)
    print("E3  QUANTIZATION, SIZE AND LATENCY")
    print("=" * 74)
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    float_model = conv.convert()

    def rep():
        for i in range(min(500, len(Xtr))):
            yield [Xtr[i:i + 1].astype(np.float32)]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    int8_model = conv.convert()

    open(os.path.join(RES, "neurohazard_float.tflite"), "wb").write(float_model)
    open(os.path.join(RES, "neurohazard_int8.tflite"), "wb").write(int8_model)

    params = int(sum(np.prod(w.shape) for w in model.get_weights()))
    macs = XC.shape[1] * 32 + 32 * 16 + 16 * 4

    itp = tf.lite.Interpreter(model_content=int8_model)
    itp.allocate_tensors()
    inp, out = itp.get_input_details()[0], itp.get_output_details()[0]
    sc, zp = inp["quantization"]
    q = np.clip(np.round(Xte[:1000] / sc + zp), -128, 127).astype(np.int8)

    for i in range(50):                       # warm-up
        itp.set_tensor(inp["index"], q[i:i + 1]); itp.invoke()
    t0 = time.perf_counter()
    for i in range(1000):
        itp.set_tensor(inp["index"], q[i:i + 1]); itp.invoke()
    host_us = (time.perf_counter() - t0) / 1000 * 1e6

    qpred = []
    for i in range(len(Xte)):
        qi = np.clip(np.round(Xte[i:i + 1] / sc + zp), -128, 127).astype(np.int8)
        itp.set_tensor(inp["index"], qi); itp.invoke()
        qpred.append(itp.get_tensor(out["index"])[0].argmax())
    q_acc = float(accuracy_score(yte, qpred))

    est_240 = macs * 3 / 240e6 * 1e6          # ESP32 @240 MHz, ~3 cyc/MAC in C
    est_80 = macs * 3 / 80e6 * 1e6            # STM32F411 @80 MHz

    print(f"  Trainable parameters      : {params:,}")
    print(f"  MAC operations / inference: {macs:,}")
    print(f"  Float32 .tflite size      : {len(float_model)/1024:.2f} KB")
    print(f"  INT8    .tflite size      : {len(int8_model)/1024:.2f} KB")
    print(f"  Float32 test accuracy     : {accuracy_score(yte, pred):.2%}")
    print(f"  INT8    test accuracy     : {q_acc:.2%}  "
          f"(delta {q_acc - accuracy_score(yte, pred):+.2%})")
    print(f"  Measured latency (x86 host, INT8 TFLite): {host_us:.1f} us")
    print(f"  ESTIMATED MCU latency @240 MHz          : {est_240:.0f} us")
    print(f"  ESTIMATED MCU latency @ 80 MHz          : {est_80:.0f} us")
    print("  NOTE: MCU figures are MAC-count estimates, NOT measurements.")

    report["E3_deployment"] = {
        "parameters": params, "macs_per_inference": macs,
        "tflite_float32_bytes": len(float_model),
        "tflite_int8_bytes": len(int8_model),
        "float32_accuracy": float(accuracy_score(yte, pred)),
        "int8_accuracy": q_acc,
        "measured_host_latency_us": float(host_us),
        "estimated_mcu_latency_us_240mhz": float(est_240),
        "estimated_mcu_latency_us_80mhz": float(est_80),
        "measurement_note": "MCU latency is an analytical estimate from MAC "
                            "count; it has NOT been measured on silicon.",
    }

    # ---------------------------------------------------------------- plots
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(history_c["accuracy"], label="train")
    ax[0].plot(history_c["val_accuracy"], label="validation")
    ax[0].set_title("MLP accuracy (Set C)"); ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("accuracy"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(history_c["loss"], label="train")
    ax[1].plot(history_c["val_loss"], label="validation")
    ax[1].set_title("MLP loss (Set C)"); ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("loss"); ax[1].legend(); ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(RES, "training_history.png"), dpi=140)

    plt.figure(figsize=(5.5, 4.6))
    cmn = cm / cm.sum(1, keepdims=True)
    plt.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            plt.text(j, i, f"{cm[i,j]}\n{cmn[i,j]:.1%}", ha="center", va="center",
                     fontsize=8, color="white" if cmn[i, j] > .5 else "black")
    plt.xticks(range(4), CLASSES, rotation=30, ha="right")
    plt.yticks(range(4), CLASSES)
    plt.xlabel("predicted"); plt.ylabel("actual")
    plt.title("Confusion matrix — Set C, INT8 MLP")
    plt.colorbar(fraction=.046); plt.tight_layout()
    plt.savefig(os.path.join(RES, "confusion_matrix.png"), dpi=140)

    plt.figure(figsize=(7.5, 4))
    names = list(SETS)
    x = np.arange(len(names)); w = .26
    for i, mn in enumerate(["LogReg", "DecisionTree", "MLP"]):
        plt.bar(x + (i - 1) * w, [e1[s][mn]["accuracy"] for s in names], w, label=mn)
    plt.xticks(x, ["A: naive\n(leaks label)", "B: static only", "C: static + BRU"])
    plt.ylabel("test accuracy"); plt.ylim(0, 1.05); plt.legend()
    plt.title("Feature-set ablation"); plt.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(RES, "ablation.png"), dpi=140)

    # C array for firmware
    with open(os.path.join(RES, "neurohazard_model.h"), "w") as f:
        f.write("// Auto-generated by train_model.py — NeuroHazard\n")
        f.write(f"// INT8 TFLite model, {len(int8_model)} bytes\n\n")
        f.write("alignas(8) const unsigned char neurohazard_model[] = {\n")
        for i in range(0, len(int8_model), 12):
            f.write("  " + ", ".join(f"0x{b:02x}" for b in int8_model[i:i + 12]) + ",\n")
        f.write("};\n")
        f.write(f"const unsigned int neurohazard_model_len = {len(int8_model)};\n")

    with open(os.path.join(RES, "metrics.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nArtefacts written to {os.path.abspath(RES)}")


if __name__ == "__main__":
    main()
