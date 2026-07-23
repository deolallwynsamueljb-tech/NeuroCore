"""
ai_bot.py — NeuroHazard AI assistant
====================================
A small LLM client for the chat assistant and the explain-this-hazard feature.

Two design rules, both deliberate:

1. **No key ever appears in this file, or any file in the repo.** The key is read
   from the environment (or Streamlit secrets). `.env` is gitignored and
   `.env.example` holds placeholders only. If you have ever pasted a key into a
   chat, a commit, or a screenshot, treat it as public and rotate it.

2. **The assistant is grounded in results/metrics.json.** The measured numbers
   are injected into the system prompt and the model is told not to invent
   others. An assistant that cheerfully reports "95.2% accuracy" because that is
   what such projects usually claim is worse than no assistant.

Providers: Groq (OpenAI-compatible) or Anthropic. Uses urllib from the standard
library, so there is no SDK to install.

    export GROQ_API_KEY=...            # or
    export ANTHROPIC_API_KEY=...

Author: Helen Soffia | Subject: AI for Chip
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import List, Dict, Optional

TIMEOUT = 45

PROVIDERS = {
    "groq": {
        "env": "GROQ_API_KEY",
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "default_model": "llama-3.3-70b-versatile",
    },
    "anthropic": {
        "env": "ANTHROPIC_API_KEY",
        "url": "https://api.anthropic.com/v1/messages",
        "default_model": "claude-sonnet-4-5",
    },
}


def _secret(name: str) -> Optional[str]:
    """Environment first, then Streamlit secrets if we happen to be inside it."""
    v = os.environ.get(name)
    if v:
        return v.strip()
    try:
        import streamlit as st
        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return None


def available() -> List[str]:
    return [p for p, c in PROVIDERS.items() if _secret(c["env"])]


def _facts() -> str:
    """The measured results, so the assistant quotes reality."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "..", "results", "metrics.json")
    try:
        with open(path) as f:
            m = json.load(f)
        d = m["E3_deployment"]
        e2 = m["E2_leave_one_program_out"]
        e1 = m["E1_ablation"]
        return f"""
MEASURED RESULTS FOR THIS PROJECT (the only numbers you may quote):
- Dataset: 8 RV32I workloads, 30,554 labelled instruction fetches, modelled CPI 2.324
- Class balance: NORMAL 37.34%, DATA 39.10%, CONTROL 21.56%, STRUCTURAL 1.99%
- Feature ablation, stratified 80/20 split:
    Set A "naive" (LEAKS THE LABEL, kept as a negative control): {e1['A_naive']['MLP']['accuracy']:.4f}
    Set B "static only": {e1['B_static']['MLP']['accuracy']:.4f}
    Set C "static + branch resolution" (deployed): {e1['C_static_bru']['MLP']['accuracy']:.4f}
- Leave-one-workload-out mean accuracy: {e2['mean_accuracy']:.4f}, macro-F1 {e2['mean_macro_f1']:.3f}
- Model: MLP 102-32-16-4, {d['parameters']:,} parameters, {d['macs_per_inference']:,} MACs/inference
- INT8 .tflite: {d['tflite_int8_bytes']/1024:.2f} KB; float32 {d['tflite_float32_bytes']/1024:.2f} KB
- Quantization cost: {(d['int8_accuracy']-d['float32_accuracy'])*100:+.2f}% accuracy
- Latency: {d['measured_host_latency_us']:.1f} us MEASURED on x86 host.
  {d['estimated_mcu_latency_us_240mhz']:.0f} us @240MHz and {d['estimated_mcu_latency_us_80mhz']:.0f} us @80MHz are
  ANALYTICAL ESTIMATES from MAC count and have NEVER been measured on silicon.
- Power consumption has NOT been measured. There is no power figure.
"""
    except Exception:
        return "\n(Measured results unavailable — say so rather than guessing.)\n"


SYSTEM = """You are the NeuroHazard assistant, embedded in a student engineering
project on RISC-V pipeline hazard classification with a TinyML model.

You help with: RISC-V ISA and pipeline behaviour, the three hazard classes,
TinyML quantization and deployment to STM32/ESP32, and questions about how this
particular project works.

Rules you must follow:
- Quote ONLY the measured numbers given below. If asked for a number that is not
  there (power draw, throughput, silicon latency), say it was not measured.
- Never round 79.62% up or describe the project as "99.98% accurate" without the
  qualifier that this is the held-in split and 79.62% is the cross-workload result.
- The estimated MCU latencies must always be called estimates.
- If you are unsure, say so. A student is going to repeat what you say in a review,
  and being caught repeating an invented figure is worse than saying "not measured".
- Be concise and concrete. Prefer a short direct answer over a structured essay.
"""


class Bot:
    def __init__(self, provider: Optional[str] = None, model: Optional[str] = None):
        avail = available()
        self.provider = provider or (avail[0] if avail else None)
        if self.provider and self.provider not in PROVIDERS:
            raise ValueError(f"unknown provider {self.provider!r}")
        self.model = model or (PROVIDERS[self.provider]["default_model"]
                               if self.provider else None)
        self.key = _secret(PROVIDERS[self.provider]["env"]) if self.provider else None

    @property
    def ready(self) -> bool:
        return bool(self.provider and self.key)

    def _post(self, url: str, payload: dict, headers: dict) -> dict:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", **headers})
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            return json.loads(r.read().decode())

    def ask(self, message: str, history: Optional[List[Dict]] = None,
            extra_context: str = "") -> str:
        if not self.ready:
            return ("No API key found. Set GROQ_API_KEY or ANTHROPIC_API_KEY in your "
                    "environment (or .streamlit/secrets.toml) and reload. "
                    "Every other feature works without a key.")

        system = SYSTEM + _facts()
        if extra_context:
            system += "\nCURRENT ANALYSIS IN THE UI:\n" + extra_context

        msgs = [{"role": m["role"], "content": m["content"]} for m in (history or [])]
        msgs.append({"role": "user", "content": message})

        try:
            if self.provider == "groq":
                out = self._post(
                    PROVIDERS["groq"]["url"],
                    {"model": self.model, "temperature": 0.2, "max_tokens": 900,
                     "messages": [{"role": "system", "content": system}] + msgs},
                    {"Authorization": f"Bearer {self.key}"})
                return out["choices"][0]["message"]["content"].strip()

            out = self._post(
                PROVIDERS["anthropic"]["url"],
                {"model": self.model, "max_tokens": 900, "temperature": 0.2,
                 "system": system, "messages": msgs},
                {"x-api-key": self.key, "anthropic-version": "2023-06-01"})
            return "".join(b.get("text", "") for b in out.get("content", [])).strip()

        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="ignore")[:300]
            if e.code in (401, 403):
                return ("The API key was rejected. If this key has ever been pasted "
                        "into a chat, a commit or a screenshot, rotate it — that is "
                        "the most likely reason it stopped working.")
            if e.code == 429:
                return "Rate limited by the provider. Wait a moment and try again."
            return f"Provider returned HTTP {e.code}: {body}"
        except urllib.error.URLError as e:
            return f"Could not reach the provider: {e.reason}"
        except (KeyError, IndexError, json.JSONDecodeError) as e:
            return f"Unexpected response shape from the provider: {e}"

    def explain_fetch(self, fetch: dict, window: List[str]) -> str:
        ctx = "\n".join(f"  slot -{i}: {t}" for i, t in enumerate(reversed(window)))
        return self.ask(
            f"In two or three sentences, explain why this instruction was classified "
            f"as {fetch['truth_name']} by the pipeline model, and why the network "
            f"predicted {fetch['predicted_name']} at {fetch['confidence']:.0%} "
            f"confidence.\n\nInstruction: {fetch['text']}\n"
            f"Preceding window:\n{ctx}")
