"""stream_trace.py - feed a trace to the microcontroller over UART.
Host side of the hardware demo. Sends one CSV line per instruction fetch
(opclass,rd,rs1,rs2,taken) and prints the classification the device sends back.

    python3 stream_trace.py /dev/ttyUSB0 04_matmul
"""
import os, sys, time
import pandas as pd

OPCLASSES = ["ALU_R", "ALU_I", "LOAD", "STORE", "BRANCH", "JUMP", "UPPER"]
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def main():
    port = sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyUSB0"
    prog = sys.argv[2] if len(sys.argv) > 2 else "01_bubble_sort"
    import serial                                     # pip install pyserial
    df = pd.read_csv(os.path.join(RES, "traces.csv"))
    df = df[df["program"] == prog].reset_index(drop=True)

    ser = serial.Serial(port, 921600, timeout=1)
    time.sleep(2)                                     # let the board reset
    agree = 0
    for i, r in df.iterrows():
        ser.write(f"{OPCLASSES.index(r.opclass)},{r.rd if r.rd < 32 else -1},"
                  f"{r.rs1 if r.rs1 < 32 else -1},{r.rs2 if r.rs2 < 32 else -1},"
                  f"{r.branch_taken}\n".encode())
        reply = ser.readline().decode(errors="ignore").strip()
        if not reply:
            continue
        try:
            n, cls, conf, us = reply.split(",")
        except ValueError:
            continue
        agree += int(int(cls) == r.hazard)
        print(f"{i:>6} {r.text[:28]:<28} pred={int(cls)} truth={r.hazard} "
              f"conf={float(conf):.2f} {us}us   agree={agree/(i+1):6.2%}")
    ser.close()


if __name__ == "__main__":
    main()
