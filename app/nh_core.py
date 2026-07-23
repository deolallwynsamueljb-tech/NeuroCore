"""
nh_core.py — NeuroHazard app core
=================================
Everything the Streamlit UI and the REST API share. No TensorFlow: the forward
pass runs in numpy from web/model.json, so the app deploys on a free tier.

The important property of this module is that it does no mocking. `analyze()`
assembles the assembly you give it, runs it through the same five-stage pipeline
model that produced the training labels, builds the same 102-feature window the
firmware builds, and runs the same trained weights. If it says DATA HAZARD, that
is the network's output, not a hard-coded string.

Author: Helen Soffia | Subject: AI for Chip
"""

from __future__ import annotations

import json
import os
import sys
import time
import tempfile
from dataclasses import dataclass, asdict, field
from typing import List, Dict, Any

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import riscv_sim as rv                      # noqa: E402
from generate_dataset import build          # noqa: E402

CLASSES = ["NORMAL", "DATA", "CONTROL", "STRUCTURAL"]
CLASS_LONG = ["Normal", "Data hazard", "Control hazard", "Structural hazard"]
STALL_COST = [0, 2, 1, 1]


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
class Model:
    """The trained MLP, forward pass in numpy. Same weights as the browser demo
    and (after INT8 quantization) the firmware."""

    def __init__(self, path: str | None = None):
        path = path or os.path.join(ROOT, "web", "model.json")
        with open(path) as f:
            spec = json.load(f)
        self.arch = spec["arch"]
        self.layers = []
        for lyr in spec["layers"]:
            W = np.asarray(lyr["W"], np.float32).reshape(lyr["out"], lyr["in"]).T
            b = np.asarray(lyr["b"], np.float32)
            self.layers.append((W, b))
        self.n_params = int(sum(W.size + b.size for W, b in self.layers))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """X (n, 102) -> probabilities (n, 4)."""
        a = np.atleast_2d(np.asarray(X, np.float32))
        for i, (W, b) in enumerate(self.layers):
            a = a @ W + b
            if i < len(self.layers) - 1:
                a = np.maximum(a, 0.0)
        a = a - a.max(axis=1, keepdims=True)
        e = np.exp(a)
        return e / e.sum(axis=1, keepdims=True)


_MODEL: Model | None = None


def get_model() -> Model:
    global _MODEL
    if _MODEL is None:
        _MODEL = Model()
    return _MODEL


def metrics() -> Dict[str, Any]:
    """The measured evaluation results. Single source of truth for every number
    the UI displays — nothing is typed in by hand."""
    with open(os.path.join(ROOT, "results", "metrics.json")) as f:
        return json.load(f)


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------
@dataclass
class Fetch:
    seq: int
    pc: int
    text: str
    opcode: str
    opclass: str
    rd: int
    rs1: int
    rs2: int
    squashed: bool
    truth: int
    truth_name: str
    predicted: int
    predicted_name: str
    confidence: float
    probs: List[float]
    correct: bool
    detail: str


@dataclass
class Analysis:
    ok: bool
    mode: str                       # "executed" or "static"
    error: str = ""
    fetches: List[Fetch] = field(default_factory=list)
    counts: Dict[str, int] = field(default_factory=dict)
    n: int = 0
    agreement: float = 0.0
    predicted_cpi: float = 1.0
    truth_cpi: float = 1.0
    latency_us: float = 0.0
    hazard_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["fetches"] = [asdict(f) for f in self.fetches]
        return d


def _static_stream(prog):
    """Fall-back when the snippet cannot be executed (undefined label, no exit).
    Walks the instructions in program order with every branch not taken."""
    return [{"ins": ins, "pc": ins.pc, "taken": False, "squashed": False} for ins in prog]


def analyze(source: str, max_fetches: int = 4000) -> Analysis:
    """Assemble, label and classify a block of RISC-V assembly."""
    src = (source or "").strip()
    if not src:
        return Analysis(ok=False, mode="none", error="No instructions given.")

    tmp = tempfile.NamedTemporaryFile("w", suffix=".s", delete=False)
    try:
        tmp.write(src + "\n")
        tmp.close()
        try:
            prog, labels = rv.assemble(tmp.name)
        except Exception as e:
            return Analysis(ok=False, mode="none",
                            error=f"Could not assemble: {e}")
        if not prog:
            return Analysis(ok=False, mode="none",
                            error="No instructions found — only labels or directives.")

        mode = "executed"
        try:
            sim = rv.Simulator(prog, labels, max_steps=max_fetches)
            stream = sim.run()
            if not stream:
                raise RuntimeError("empty stream")
        except Exception:
            # undefined label, or the snippet never terminates: analyse it
            # statically in program order instead
            mode = "static"
            stream = _static_stream(prog)

        stream = rv.Simulator.label_stream(stream)[:max_fetches]
    finally:
        os.unlink(tmp.name)

    rows = []
    for seq, e in enumerate(stream):
        ins = e["ins"]
        rows.append({
            "program": "snippet", "seq": seq, "pc": e["pc"],
            "opcode": ins.op, "opclass": rv.opclass(ins.op),
            "rd": ins.rd, "rs1": ins.rs1, "rs2": ins.rs2,
            "is_load": int(ins.op in rv.LOADS), "is_store": int(ins.op in rv.STORES),
            "is_branch": int(ins.op in rv.BRANCH), "branch_taken": int(e["taken"]),
            "squashed": int(e["squashed"]), "hazard": e["hazard"],
            "stalls": e["stalls"], "detail": e["detail"], "text": ins.text,
        })
    df = pd.DataFrame(rows)
    _, _, XC, y, _ = build(df)

    model = get_model()
    t0 = time.perf_counter()
    probs = model.predict(XC)
    latency_us = (time.perf_counter() - t0) / max(len(XC), 1) * 1e6

    pred = probs.argmax(axis=1)
    fetches = []
    for i, r in df.iterrows():
        fetches.append(Fetch(
            seq=int(r.seq), pc=int(r.pc), text=str(r.text),
            opcode=str(r.opcode), opclass=str(r.opclass),
            rd=int(r.rd), rs1=int(r.rs1), rs2=int(r.rs2),
            squashed=bool(r.squashed),
            truth=int(y[i]), truth_name=CLASSES[int(y[i])],
            predicted=int(pred[i]), predicted_name=CLASSES[int(pred[i])],
            confidence=float(probs[i, pred[i]]),
            probs=[round(float(v), 4) for v in probs[i]],
            correct=bool(int(pred[i]) == int(y[i])),
            detail=str(r.detail),
        ))

    n = len(fetches)
    counts = {c: int((pred == k).sum()) for k, c in enumerate(CLASSES)}
    pred_stalls = sum(STALL_COST[f.predicted] for f in fetches)
    truth_stalls = int(df["stalls"].sum())
    return Analysis(
        ok=True, mode=mode, fetches=fetches, counts=counts, n=n,
        agreement=float(sum(f.correct for f in fetches) / n) if n else 0.0,
        predicted_cpi=1 + pred_stalls / n if n else 1.0,
        truth_cpi=1 + truth_stalls / n if n else 1.0,
        latency_us=float(latency_us),
        hazard_count=int((pred != 0).sum()),
    )


def suggest_fixes(a: Analysis) -> List[Dict[str, Any]]:
    """Concrete, checkable scheduling suggestions derived from the analysis.
    Deliberately conservative: it reports what the pipeline model found, and
    does not invent recommendations."""
    out = []
    load_use = [f for f in a.fetches if f.detail == "load_use"]
    if load_use:
        out.append({
            "issue": "Load-use interlock",
            "count": len(load_use),
            "where": [f.text for f in load_use[:4]],
            "fix": "Move an independent instruction between the load and its "
                   "consumer. This stall survives full forwarding, so it is the "
                   "one worth scheduling around.",
        })
    raw1 = [f for f in a.fetches if f.detail == "raw_dist1"]
    if raw1:
        out.append({
            "issue": "Back-to-back RAW dependency",
            "count": len(raw1),
            "where": [f.text for f in raw1[:4]],
            "fix": "Costs 3 cycles on this no-forwarding model; on a core with "
                   "EX/MEM forwarding it is free. Reorder only if your target "
                   "lacks forwarding.",
        })
    ctrl = [f for f in a.fetches if f.truth == 2]
    if ctrl:
        out.append({
            "issue": "Branch shadow",
            "count": len(ctrl),
            "where": [f.text for f in ctrl[:4]],
            "fix": "Two fetch slots are squashed per taken branch. Unrolling the "
                   "loop body reduces how often the branch is reached.",
        })
    mem = [f for f in a.fetches if f.truth == 3]
    if mem:
        out.append({
            "issue": "Unified memory port conflict",
            "count": len(mem),
            "where": [f.text for f in mem[:4]],
            "fix": "IF collides with MEM three slots later. A split I/D cache "
                   "removes this class entirely — it is a microarchitecture "
                   "choice, not a code problem.",
        })
    return out
