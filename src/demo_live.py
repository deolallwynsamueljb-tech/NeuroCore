"""
demo_live.py — NeuroHazard live demonstration (laptop / simulation mode)
========================================================================
Replays a RISC-V instruction trace through the DEPLOYED INT8 TFLite model
one instruction at a time and renders the alert peripherals that the
STM32/ESP32 build drives in hardware:

    Red LED    -> hazard detected
    Green LED  -> normal execution
    Buzzer     -> audible alert on hazard
    OLED 128x64-> status panel (drawn as ASCII here)

The model here is byte-for-byte the same .tflite file that gets flashed to the
microcontroller, so the classification path shown on screen is the deployment
path, not a re-implementation of it.

Usage
-----
    python3 demo_live.py                        # default: bubble sort
    python3 demo_live.py 04_matmul              # pick a workload
    python3 demo_live.py 03_dot_product 0.05    # slower playback

Press Ctrl-C to stop.

Author: Helen Soffia | Subject: AI for Chip
"""

import os, sys, time
import numpy as np
import pandas as pd
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
CLASSES = ["NORMAL", "DATA HAZARD", "CONTROL HAZARD", "STRUCT HAZARD"]
COLOR = {0: "\033[92m", 1: "\033[93m", 2: "\033[95m", 3: "\033[96m"}
RESET = "\033[0m"

sys.path.insert(0, HERE)
from generate_dataset import build  # reuse the exact deployment feature pipeline


def oled(seq, text, cls, conf, counts, cpi):
    """Render the 128x64 OLED panel as ASCII."""
    hazard = cls != 0
    led = (f"{COLOR[1]}[R]{RESET} ON " if hazard else "[R] off") + "   " + \
          ("[G] off" if hazard else f"{COLOR[0]}[G]{RESET} ON ")
    buz = f"{COLOR[1]}))) BUZZER{RESET}" if hazard else "    silent"
    bar = "#" * int(conf * 20) + "." * (20 - int(conf * 20))
    return f"""
+--------------------------------+
|  NEUROHAZARD   RV32I MONITOR   |
+--------------------------------+
| PC  {seq*4:#010x}   instr {seq:>6} |
| {text[:30]:<30} |
+--------------------------------+
| {COLOR[cls]}{CLASSES[cls]:^30}{RESET} |
| conf [{bar}] {conf:5.1%} |
+--------------------------------+
| N:{counts[0]:<5} D:{counts[1]:<5} C:{counts[2]:<5} S:{counts[3]:<5}|
| est. CPI {cpi:>5.3f}                |
+--------------------------------+
  {led}    {buz}
"""


def main():
    program = sys.argv[1] if len(sys.argv) > 1 else "01_bubble_sort"
    delay = float(sys.argv[2]) if len(sys.argv) > 2 else 0.02

    df = pd.read_csv(os.path.join(RES, "traces.csv"))
    df = df[df["program"] == program].reset_index(drop=True)
    if df.empty:
        print(f"no such program: {program}")
        print("available:", sorted(pd.read_csv(os.path.join(RES, 'traces.csv'))
                                   ["program"].unique()))
        return
    _, _, XC, y, _ = build(df)

    itp = tf.lite.Interpreter(model_path=os.path.join(RES, "neurohazard_int8.tflite"))
    itp.allocate_tensors()
    inp, out = itp.get_input_details()[0], itp.get_output_details()[0]
    isc, izp = inp["quantization"]
    osc, ozp = out["quantization"]

    counts = [0, 0, 0, 0]
    correct = 0
    stall_est = 0
    t_total = 0.0

    print("\033[2J", end="")
    try:
        for i in range(len(XC)):
            q = np.clip(np.round(XC[i:i + 1] / isc + izp), -128, 127).astype(np.int8)
            t0 = time.perf_counter()
            itp.set_tensor(inp["index"], q)
            itp.invoke()
            raw = itp.get_tensor(out["index"])[0]
            t_total += time.perf_counter() - t0

            probs = (raw.astype(np.float32) - ozp) * osc
            cls = int(probs.argmax())
            conf = float(np.clip(probs[cls], 0, 1))
            counts[cls] += 1
            correct += int(cls == y[i])
            stall_est += {0: 0, 1: 2, 2: 1, 3: 1}[cls]
            cpi = 1 + stall_est / (i + 1)

            print("\033[H", end="")
            print(oled(i, str(df.loc[i, "text"]), cls, conf, counts, cpi))
            print(f"  workload : {program}")
            print(f"  agreement with pipeline ground truth : {correct/(i+1):6.2%}")
            print(f"  mean inference time : {t_total/(i+1)*1e6:6.1f} us   "
                  f"(host; MCU estimate 48 us @240 MHz)")
            print("  Ctrl-C to stop")
            time.sleep(delay)
    except KeyboardInterrupt:
        pass

    n = max(counts[0] + counts[1] + counts[2] + counts[3], 1)
    print(f"\n\nStopped after {n} instructions.")
    print(f"Agreement with ground truth : {correct/n:.2%}")
    print(f"Mean inference latency      : {t_total/n*1e6:.1f} us (host)")


if __name__ == "__main__":
    main()
