"""
generate_dataset.py — NeuroHazard
=================================
Turns the labelled fetch trace into ML-ready feature matrices.

Three feature sets are built so that the report can present an ABLATION rather
than a single unverifiable number:

  SET A — "naive"     : includes an explicit reg_dependency flag and the
                        branch-taken bit. This is the feature set used by most
                        tutorial-grade implementations. It LEAKS the label: the
                        hazard rule is computable from the features by a single
                        comparison, so any classifier scores ~100%. Included
                        deliberately, as a negative control.

  SET B — "static"    : only what is visible in the raw instruction encodings of
                        a 4-instruction sliding window (opcode class + register
                        indices, binary-encoded). Nothing about runtime outcome.
                        This is the honest detection task.

  SET C — "static+BRU": Set B plus the branch-resolution signal for the two
                        preceding slots — a signal a real hazard unit genuinely
                        has from the branch unit. Not the label.

Window: current instruction + 3 predecessors (matches the IF/ID/EX/MEM depth
over which hazards propagate in the modelled pipeline).

Author: Helen Soffia | Subject: AI for Chip
"""

import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")

OPCLASSES = ["ALU_R", "ALU_I", "LOAD", "STORE", "BRANCH", "JUMP", "UPPER"]
W = 4          # window depth
NONE = 32      # sentinel register index
CLASSES = ["NORMAL", "DATA", "CONTROL", "STRUCTURAL"]


def reg_bits(v):
    """6 floats: 1 validity bit + 5-bit binary index.
    Binary encoding lets a small MLP express register equality as a bitwise
    match; a single scalar index would force it to learn a comb function."""
    if v == NONE:
        return [0.0] * 6
    return [1.0] + [float((v >> b) & 1) for b in range(5)]


def build(df):
    n = len(df)
    op = df["opclass"].to_numpy()
    rd = df["rd"].to_numpy()
    rs1 = df["rs1"].to_numpy()
    rs2 = df["rs2"].to_numpy()
    taken = df["branch_taken"].to_numpy()
    prog = df["program"].to_numpy()
    y = df["hazard"].to_numpy()

    op_idx = np.array([OPCLASSES.index(o) for o in op])

    XB, XC, XA = [], [], []
    for i in range(n):
        fb = []
        for k in range(W):
            j = i - k
            same = j >= 0 and prog[j] == prog[i]
            oh = [0.0] * len(OPCLASSES)
            if same:
                oh[op_idx[j]] = 1.0
            fb += oh
            fb += reg_bits(rd[j]) if same else [0.0] * 6
            fb += reg_bits(rs1[j]) if same else [0.0] * 6
            fb += reg_bits(rs2[j]) if same else [0.0] * 6
        XB.append(fb)

        # Set C: + branch resolution of the two preceding slots
        extra = []
        for k in (1, 2):
            j = i - k
            same = j >= 0 and prog[j] == prog[i]
            extra.append(float(taken[j]) if same else 0.0)
        XC.append(fb + extra)

        # Set A: the leaky tutorial feature set
        srcs = {int(rs1[i]), int(rs2[i])} - {NONE, 0}
        dep = 0
        for k in (1, 2, 3):
            j = i - k
            if j >= 0 and prog[j] == prog[i] and int(rd[j]) not in (NONE, 0) and int(rd[j]) in srcs:
                dep = 1
                break
        prev_mem = 0
        j = i - 3
        if j >= 0 and prog[j] == prog[i] and op[j] in ("LOAD", "STORE"):
            prev_mem = 1
        XA.append([float(op_idx[i]), float(rd[i]), float(rs1[i]), float(rs2[i]),
                   float(dep), float(taken[i - 1]) if i > 0 else 0.0,
                   float(taken[i - 2]) if i > 1 else 0.0, float(prev_mem)])

    return (np.asarray(XA, np.float32), np.asarray(XB, np.float32),
            np.asarray(XC, np.float32), y.astype(np.int64), prog)


def main():
    df = pd.read_csv(os.path.join(RES, "traces.csv"))
    XA, XB, XC, y, prog = build(df)
    np.savez_compressed(os.path.join(RES, "dataset.npz"),
                        XA=XA, XB=XB, XC=XC, y=y, prog=prog)

    print(f"Samples            : {len(y):,}")
    print(f"Set A (naive)      : {XA.shape[1]:>4} features")
    print(f"Set B (static)     : {XB.shape[1]:>4} features")
    print(f"Set C (static+BRU) : {XC.shape[1]:>4} features")
    print("\nClass balance:")
    for k, name in enumerate(CLASSES):
        c = int((y == k).sum())
        print(f"  {k} {name:<11} {c:>7,}  ({c/len(y):6.2%})")
    print("\nPer-program sample counts:")
    for p in sorted(set(prog)):
        print(f"  {p:<26} {int((prog == p).sum()):>7,}")
    print(f"\nSaved -> {os.path.join(RES, 'dataset.npz')}")


if __name__ == "__main__":
    main()
