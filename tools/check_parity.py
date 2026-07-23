"""check_parity.py - verify the firmware feature encoder matches the Python one.

buildFeatures() in neurohazard_esp32.ino is re-implemented here line for line.
If this script reports a mismatch, the device will silently mispredict even
though the model file is correct. Run it after any change to either encoder.
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from generate_dataset import build, OPCLASSES, W, NONE

K_OPCLASSES, K_REGBITS = 7, 6


def encode_reg_c(v):
    if v < 0 or v >= 32:
        return [0.0] * K_REGBITS
    return [1.0] + [float((v >> b) & 1) for b in range(5)]


def build_features_c(win_op, win_rd, win_rs1, win_rs2, win_taken):
    """Mirror of the C function, operating on a 4-deep window."""
    f = []
    for k in range(W):
        f += [1.0 if win_op[k] == c else 0.0 for c in range(K_OPCLASSES)]
        f += encode_reg_c(win_rd[k])
        f += encode_reg_c(win_rs1[k])
        f += encode_reg_c(win_rs2[k])
    f.append(1.0 if win_taken[1] > 0 else 0.0)
    f.append(1.0 if win_taken[2] > 0 else 0.0)
    return np.asarray(f, np.float32)


def main():
    res = os.path.join(HERE, "..", "results")
    df = pd.read_csv(os.path.join(res, "traces.csv"))
    df = df[df["program"] == "01_bubble_sort"].reset_index(drop=True)
    _, _, XC, _, _ = build(df)

    op = [OPCLASSES.index(o) for o in df["opclass"]]
    rd, rs1, rs2 = df["rd"].tolist(), df["rs1"].tolist(), df["rs2"].tolist()
    tk = df["branch_taken"].tolist()

    def slot(a, i, k, none_val=-1):
        j = i - k
        if j < 0:
            return none_val
        v = a[j]
        return none_val if v == NONE else v

    bad = 0
    for i in range(len(df)):
        wo = [op[i - k] if i - k >= 0 else -1 for k in range(W)]
        wd = [slot(rd, i, k) for k in range(W)]
        w1 = [slot(rs1, i, k) for k in range(W)]
        w2 = [slot(rs2, i, k) for k in range(W)]
        wt = [tk[i - k] if i - k >= 0 else 0 for k in range(W)]
        got = build_features_c(wo, wd, w1, w2, wt)
        if not np.allclose(got, XC[i]):
            bad += 1
            if bad <= 3:
                d = np.where(~np.isclose(got, XC[i]))[0]
                print(f"  mismatch at fetch {i}, feature indices {d[:8]}")
    n = len(df)
    print(f"checked {n} windows, {n - bad} identical, {bad} mismatched")
    print("PARITY OK" if bad == 0 else "PARITY FAILED - firmware will mispredict")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
