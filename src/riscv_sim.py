"""
riscv_sim.py — NeuroHazard
==========================
A minimal RV32I assembler + functional simulator with a classic 5-stage
pipeline model (IF / ID / EX / MEM / WB, no forwarding).

It executes real RISC-V assembly and emits an instruction-fetch trace in which
every fetched instruction carries a GROUND-TRUTH hazard label derived from the
pipeline model - not from random numbers.

Hazard classes
--------------
0 NORMAL      no stall, instruction retires back-to-back
1 DATA        RAW dependency on an instruction still in EX/MEM/WB (dist 1-3)
2 CONTROL     instruction was fetched in the shadow of a taken branch/jump
              and is squashed
3 STRUCTURAL  unified-memory port conflict: IF of this instruction collides
              with MEM of the instruction 3 slots earlier (a load/store)

Priority when several apply: CONTROL > DATA > STRUCTURAL.

Author: Helen Soffia | Subject: AI for Chip
"""

import re
import csv
import os

# --------------------------------------------------------------------------
# Register naming
# --------------------------------------------------------------------------
ABI = {
    "zero": 0, "ra": 1, "sp": 2, "gp": 3, "tp": 4,
    "t0": 5, "t1": 6, "t2": 7, "s0": 8, "fp": 8, "s1": 9,
    "a0": 10, "a1": 11, "a2": 12, "a3": 13, "a4": 14,
    "a5": 15, "a6": 16, "a7": 17,
    "s2": 18, "s3": 19, "s4": 20, "s5": 21, "s6": 22, "s7": 23,
    "s8": 24, "s9": 25, "s10": 26, "s11": 27,
    "t3": 28, "t4": 29, "t5": 30, "t6": 31,
}


def reg(tok):
    tok = tok.strip()
    if tok in ABI:
        return ABI[tok]
    m = re.fullmatch(r"x(\d+)", tok)
    if m:
        return int(m.group(1))
    raise ValueError(f"bad register: {tok!r}")


# --------------------------------------------------------------------------
# Instruction taxonomy
# --------------------------------------------------------------------------
R_TYPE = {"add", "sub", "and", "or", "xor", "sll", "srl", "sra", "slt", "sltu", "mul"}
I_TYPE = {"addi", "andi", "ori", "xori", "slli", "srli", "srai", "slti"}
LOADS = {"lw", "lh", "lb", "lhu", "lbu"}
STORES = {"sw", "sh", "sb"}
BRANCH = {"beq", "bne", "blt", "bge", "bltu", "bgeu"}
JUMP = {"jal", "jalr"}
UPPER = {"lui", "auipc"}

OPCLASS = {"ALU_R": 0, "ALU_I": 1, "LOAD": 2, "STORE": 3, "BRANCH": 4, "JUMP": 5, "UPPER": 6}


def opclass(op):
    if op in R_TYPE:
        return "ALU_R"
    if op in I_TYPE:
        return "ALU_I"
    if op in LOADS:
        return "LOAD"
    if op in STORES:
        return "STORE"
    if op in BRANCH:
        return "BRANCH"
    if op in JUMP:
        return "JUMP"
    if op in UPPER:
        return "UPPER"
    raise ValueError(f"unknown opcode {op}")


NONE = 32  # sentinel for "no register operand"


# --------------------------------------------------------------------------
# Assembler
# --------------------------------------------------------------------------
class Instr:
    __slots__ = ("op", "rd", "rs1", "rs2", "imm", "target", "pc", "text")

    def __init__(self, op, rd=NONE, rs1=NONE, rs2=NONE, imm=0, target=None, pc=0, text=""):
        self.op, self.rd, self.rs1, self.rs2 = op, rd, rs1, rs2
        self.imm, self.target, self.pc, self.text = imm, target, pc, text

    def sources(self):
        return [r for r in (self.rs1, self.rs2) if r != NONE and r != 0]


def assemble(path):
    """Two-pass assembler. Returns (list[Instr], labels dict)."""
    raw = []
    labels = {}
    with open(path) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if not line:
                continue
            while ":" in line:
                lab, _, rest = line.partition(":")
                lab = lab.strip()
                if " " in lab or "," in lab:
                    break
                labels[lab] = len(raw) * 4
                line = rest.strip()
            if not line or line.startswith("."):
                continue
            raw.append(line)

    prog = []
    for idx, line in enumerate(raw):
        pc = idx * 4
        op, _, rest = line.partition(" ")
        op = op.lower()
        args = [a.strip() for a in rest.split(",") if a.strip()]

        # pseudo-instructions
        if op == "nop":
            prog.append(Instr("addi", 0, 0, NONE, 0, None, pc, line)); continue
        if op == "li":
            prog.append(Instr("addi", reg(args[0]), 0, NONE, int(args[1], 0), None, pc, line)); continue
        if op == "mv":
            prog.append(Instr("addi", reg(args[0]), reg(args[1]), NONE, 0, None, pc, line)); continue
        if op == "j":
            prog.append(Instr("jal", 0, NONE, NONE, 0, args[0], pc, line)); continue
        if op == "ret":
            prog.append(Instr("jalr", 0, 1, NONE, 0, None, pc, line)); continue

        if op in R_TYPE:
            prog.append(Instr(op, reg(args[0]), reg(args[1]), reg(args[2]), 0, None, pc, line))
        elif op in I_TYPE:
            prog.append(Instr(op, reg(args[0]), reg(args[1]), NONE, int(args[2], 0), None, pc, line))
        elif op in UPPER:
            prog.append(Instr(op, reg(args[0]), NONE, NONE, int(args[1], 0), None, pc, line))
        elif op in LOADS or op in STORES:
            m = re.fullmatch(r"(-?\d+)\((\w+)\)", args[1])
            off, base = int(m.group(1)), reg(m.group(2))
            if op in LOADS:
                prog.append(Instr(op, reg(args[0]), base, NONE, off, None, pc, line))
            else:  # store reads rs2 (the value) and rs1 (the base)
                prog.append(Instr(op, NONE, base, reg(args[0]), off, None, pc, line))
        elif op in BRANCH:
            prog.append(Instr(op, NONE, reg(args[0]), reg(args[1]), 0, args[2], pc, line))
        elif op == "jal":
            if len(args) == 1:
                prog.append(Instr(op, 1, NONE, NONE, 0, args[0], pc, line))
            else:
                prog.append(Instr(op, reg(args[0]), NONE, NONE, 0, args[1], pc, line))
        elif op == "jalr":
            prog.append(Instr(op, reg(args[0]), reg(args[1]), NONE, int(args[2], 0) if len(args) > 2 else 0,
                              None, pc, line))
        else:
            raise ValueError(f"unsupported instruction: {line}")
    return prog, labels


# --------------------------------------------------------------------------
# Functional simulator + pipeline hazard model
# --------------------------------------------------------------------------
def s32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v


class Simulator:
    MEM_WORDS = 4096

    def __init__(self, prog, labels, max_steps=200_000):
        self.prog, self.labels = prog, labels
        self.max_steps = max_steps
        self.x = [0] * 32
        self.x[2] = self.MEM_WORDS * 4 - 16          # stack pointer
        self.mem = [0] * self.MEM_WORDS
        for i in range(self.MEM_WORDS):              # deterministic pseudo-random heap
            self.mem[i] = ((i * 1103515245 + 12345) >> 8) & 0xFF

    def _addr(self, v):
        return (v // 4) % self.MEM_WORDS

    def run(self):
        """Execute; return the fetch stream as a list of dicts (one per fetch,
        including instructions that get squashed by a taken branch)."""
        pc, steps = 0, 0
        stream = []
        while 0 <= pc < len(self.prog) * 4 and steps < self.max_steps:
            ins = self.prog[pc // 4]
            taken = False
            npc = pc + 4
            op = ins.op

            a = s32(self.x[ins.rs1]) if ins.rs1 != NONE else 0
            b = s32(self.x[ins.rs2]) if ins.rs2 != NONE else 0

            if op == "add":   res = a + b
            elif op == "sub": res = a - b
            elif op == "and": res = a & b
            elif op == "or":  res = a | b
            elif op == "xor": res = a ^ b
            elif op == "mul": res = a * b
            elif op == "sll": res = a << (b & 31)
            elif op == "srl": res = (a & 0xFFFFFFFF) >> (b & 31)
            elif op == "sra": res = a >> (b & 31)
            elif op == "slt": res = int(a < b)
            elif op == "sltu": res = int((a & 0xFFFFFFFF) < (b & 0xFFFFFFFF))
            elif op == "addi": res = a + ins.imm
            elif op == "andi": res = a & ins.imm
            elif op == "ori":  res = a | ins.imm
            elif op == "xori": res = a ^ ins.imm
            elif op == "slti": res = int(a < ins.imm)
            elif op == "slli": res = a << (ins.imm & 31)
            elif op == "srli": res = (a & 0xFFFFFFFF) >> (ins.imm & 31)
            elif op == "srai": res = a >> (ins.imm & 31)
            elif op == "lui":  res = ins.imm << 12
            elif op == "auipc": res = pc + (ins.imm << 12)
            elif op in LOADS:
                res = s32(self.mem[self._addr(a + ins.imm)])
            elif op in STORES:
                self.mem[self._addr(a + ins.imm)] = b & 0xFFFFFFFF
                res = None
            elif op in BRANCH:
                taken = {"beq": a == b, "bne": a != b, "blt": a < b, "bge": a >= b,
                         "bltu": (a & 0xFFFFFFFF) < (b & 0xFFFFFFFF),
                         "bgeu": (a & 0xFFFFFFFF) >= (b & 0xFFFFFFFF)}[op]
                if taken:
                    npc = self.labels[ins.target]
                res = None
            elif op == "jal":
                res, taken = pc + 4, True
                npc = self.labels[ins.target]
            elif op == "jalr":
                res, taken = pc + 4, True
                npc = (a + ins.imm) & ~1
            else:
                raise ValueError(op)

            if ins.rd not in (NONE, 0) and res is not None:
                self.x[ins.rd] = s32(res) & 0xFFFFFFFF

            stream.append({"ins": ins, "pc": pc, "taken": taken, "squashed": False})

            # model the two fetch slots in the shadow of a taken branch: they
            # enter the pipeline and are then flushed
            if taken:
                for k in (1, 2):
                    spc = pc + 4 * k
                    if 0 <= spc < len(self.prog) * 4:
                        stream.append({"ins": self.prog[spc // 4], "pc": spc,
                                       "taken": False, "squashed": True})

            pc = npc
            steps += 1
        return stream

    # ---------------------------------------------------------------- labels
    @staticmethod
    def label_stream(stream):
        """Attach ground-truth hazard class and stall cost to each fetch."""
        out = []
        for i, e in enumerate(stream):
            ins = e["ins"]
            hazard, stalls, detail = 0, 0, "none"

            # --- CONTROL -------------------------------------------------
            if e["squashed"]:
                hazard, stalls, detail = 2, 1, "branch_shadow"
            else:
                # --- DATA (RAW, no forwarding, distance 1..3) -------------
                srcs = set(ins.sources())
                for d in (1, 2, 3):
                    if i - d < 0:
                        break
                    prev = stream[i - d]["ins"]
                    if prev.rd not in (NONE, 0) and prev.rd in srcs:
                        hazard, stalls = 1, 4 - d
                        detail = "load_use" if (d == 1 and prev.op in LOADS) else f"raw_dist{d}"
                        break
                # --- STRUCTURAL (unified memory port) --------------------
                if hazard == 0 and i - 3 >= 0 and stream[i - 3]["ins"].op in (LOADS | STORES):
                    hazard, stalls, detail = 3, 1, "mem_port"

            out.append({**e, "hazard": hazard, "stalls": stalls, "detail": detail})
        return out


# --------------------------------------------------------------------------
# Trace writer
# --------------------------------------------------------------------------
FIELDS = ["program", "seq", "pc", "opcode", "opclass", "rd", "rs1", "rs2",
          "is_load", "is_store", "is_branch", "branch_taken", "squashed",
          "hazard", "stalls", "detail", "text"]


def trace_program(asm_path, program_name=None):
    prog, labels = assemble(asm_path)
    sim = Simulator(prog, labels)
    stream = Simulator.label_stream(sim.run())
    name = program_name or os.path.splitext(os.path.basename(asm_path))[0]
    rows = []
    for seq, e in enumerate(stream):
        ins = e["ins"]
        rows.append({
            "program": name, "seq": seq, "pc": e["pc"],
            "opcode": ins.op, "opclass": opclass(ins.op),
            "rd": ins.rd, "rs1": ins.rs1, "rs2": ins.rs2,
            "is_load": int(ins.op in LOADS), "is_store": int(ins.op in STORES),
            "is_branch": int(ins.op in BRANCH), "branch_taken": int(e["taken"]),
            "squashed": int(e["squashed"]),
            "hazard": e["hazard"], "stalls": e["stalls"], "detail": e["detail"],
            "text": ins.text,
        })
    return rows


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    asm_dir = os.path.join(here, "..", "asm")
    out = os.path.join(here, "..", "results", "traces.csv")
    all_rows = []
    for fn in sorted(os.listdir(asm_dir)):
        if not fn.endswith(".s"):
            continue
        rows = trace_program(os.path.join(asm_dir, fn))
        print(f"  {fn:<22} {len(rows):>7,} fetches")
        all_rows.extend(rows)

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(all_rows)

    n = len(all_rows)
    stalls = sum(r["stalls"] for r in all_rows)
    print(f"\nTotal fetches   : {n:,}")
    print(f"Total stall cyc : {stalls:,}")
    print(f"Ideal CPI       : 1.000")
    print(f"Modelled CPI    : {(n + stalls) / n:.3f}")
    for k, lab in enumerate(["NORMAL", "DATA", "CONTROL", "STRUCTURAL"]):
        c = sum(1 for r in all_rows if r["hazard"] == k)
        print(f"  {lab:<11} {c:>7,}  ({c / n:6.2%})")
    print(f"\nTrace written -> {out}")


if __name__ == "__main__":
    main()
