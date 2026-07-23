"""
export_web.py — NeuroHazard
===========================
Exports the trained model and a trace subset into plain JavaScript files so the
browser demo runs real inference with no build step, no server and no CDN.

Outputs
-------
web/model.js    dense layer weights (float32, 6 dp) + architecture
web/traces.js   raw fetch records per workload; the browser rebuilds the
                102-feature window itself, exactly as the firmware does
web/parity.json reference feature vectors + Keras predictions, so
                tools/check_web_parity.js can prove the JS path agrees with Python

Author: Helen Soffia | Subject: AI for Chip
"""

import os, sys, json
import numpy as np
import pandas as pd

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
WEB = os.path.join(HERE, "..", "web")
os.makedirs(WEB, exist_ok=True)
sys.path.insert(0, HERE)
from generate_dataset import build, OPCLASSES

PER_PROGRAM = 400


def main():
    model = tf.keras.models.load_model(os.path.join(RES, "mlp_setC.keras"))
    ws = model.get_weights()
    layers = []
    for i in range(0, len(ws), 2):
        W, b = ws[i], ws[i + 1]
        layers.append({
            "in": int(W.shape[0]), "out": int(W.shape[1]),
            "W": [round(float(v), 6) for v in W.T.reshape(-1)],   # row-major [out][in]
            "b": [round(float(v), 6) for v in b],
        })

    with open(os.path.join(WEB, "model.js"), "w") as f:
        f.write("// NeuroHazard - trained MLP 102-32-16-4, exported from mlp_setC.keras\n")
        f.write("// Activations: relu, relu, softmax. Weights row-major [out][in].\n")
        f.write("const NH_MODEL = ")
        json.dump({"arch": [102, 32, 16, 4], "layers": layers}, f, separators=(",", ":"))
        f.write(";\nif (typeof module !== 'undefined') module.exports = { NH_MODEL };\n")

    # same payload as plain JSON, so the Python app can run the forward pass
    # in numpy without pulling in TensorFlow
    with open(os.path.join(WEB, "model.json"), "w") as f:
        json.dump({"arch": [102, 32, 16, 4], "layers": layers}, f, separators=(",", ":"))

    df_all = pd.read_csv(os.path.join(RES, "traces.csv"))
    programs, parity_rows = {}, []
    for p in sorted(df_all["program"].unique()):
        d = df_all[df_all["program"] == p].head(PER_PROGRAM).reset_index(drop=True)
        programs[p] = {
            "op":  [OPCLASSES.index(o) for o in d["opclass"]],
            "rd":  [int(v) if v < 32 else -1 for v in d["rd"]],
            "rs1": [int(v) if v < 32 else -1 for v in d["rs1"]],
            "rs2": [int(v) if v < 32 else -1 for v in d["rs2"]],
            "tk":  [int(v) for v in d["branch_taken"]],
            "hz":  [int(v) for v in d["hazard"]],
            "txt": [str(t) for t in d["text"]],
        }
        _, _, XC, y, _ = build(d)
        pred = model.predict(XC, verbose=0).argmax(1)
        for i in range(min(25, len(d))):
            parity_rows.append({"program": p, "i": i,
                                "features": [round(float(v), 6) for v in XC[i]],
                                "pred": int(pred[i]), "truth": int(y[i])})

    with open(os.path.join(WEB, "traces.js"), "w") as f:
        f.write("// NeuroHazard - instruction fetch records, %d per workload.\n" % PER_PROGRAM)
        f.write("// The browser rebuilds the 102-feature window from these, as the firmware does.\n")
        f.write("const NH_OPCLASSES = ")
        json.dump(OPCLASSES, f)
        f.write(";\nconst NH_TRACES = ")
        json.dump(programs, f, separators=(",", ":"))
        f.write(";\nif (typeof module !== 'undefined') module.exports = { NH_OPCLASSES, NH_TRACES };\n")

    with open(os.path.join(WEB, "parity.json"), "w") as f:
        json.dump(parity_rows, f, separators=(",", ":"))

    for n in ("model.js", "model.json", "traces.js", "parity.json"):
        print(f"  web/{n:<12} {os.path.getsize(os.path.join(WEB, n))/1024:8.1f} KB")
    print(f"\n{len(programs)} workloads x {PER_PROGRAM} fetches, "
          f"{len(parity_rows)} parity reference vectors")


if __name__ == "__main__":
    main()
