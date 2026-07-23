"""
api.py — NeuroHazard REST API
=============================
    pip install flask flask-cors
    python3 app/api.py            # http://127.0.0.1:5000

Real predictions from the trained network. No mocked constants: every response
is computed by assembling the input, running the pipeline model for ground truth
and running the network for the prediction.

Endpoints
---------
GET  /api/health     model + dataset summary
GET  /api/metrics    the full measured evaluation results
POST /api/analyze    {"instructions": "add x1, x2, x3\\n..."} -> per-fetch classification
POST /api/predict    {"features": [102 floats]} -> class probabilities
POST /api/chat       {"message": "..."} -> assistant reply (needs an API key)

Author: Helen Soffia | Subject: AI for Chip
"""

import os
import sys

from flask import Flask, request, jsonify
from flask_cors import CORS

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import nh_core as core
import ai_bot

app = Flask(__name__)
CORS(app)

MODEL = core.get_model()
METRICS = core.metrics()
MAX_CHARS = 20000


@app.get("/api/health")
def health():
    d = METRICS["E3_deployment"]
    return jsonify({
        "ok": True,
        "model": {"architecture": "102-32-16-4",
                  "parameters": d["parameters"],
                  "int8_bytes": d["tflite_int8_bytes"]},
        "accuracy": {"held_in": d["float32_accuracy"],
                     "leave_one_workload_out":
                         METRICS["E2_leave_one_program_out"]["mean_accuracy"]},
        "assistant": {"configured": ai_bot.Bot().ready,
                      "providers_available": ai_bot.available()},
        "note": "MCU latency figures in /api/metrics are estimates, not measurements.",
    })


@app.get("/api/metrics")
def get_metrics():
    return jsonify(METRICS)


@app.post("/api/analyze")
def analyze():
    body = request.get_json(silent=True) or {}
    src = body.get("instructions", "")
    if not isinstance(src, str) or not src.strip():
        return jsonify({"ok": False, "error": "Field 'instructions' is required."}), 400
    if len(src) > MAX_CHARS:
        return jsonify({"ok": False, "error": f"Input exceeds {MAX_CHARS} characters."}), 413

    a = core.analyze(src)
    if not a.ok:
        return jsonify({"ok": False, "error": a.error}), 400

    return jsonify({
        "ok": True,
        "mode": a.mode,
        "summary": {
            "fetches": a.n,
            "hazards_predicted": a.hazard_count,
            "class_counts": a.counts,
            "agreement_with_pipeline_model": round(a.agreement, 4),
            "predicted_cpi": round(a.predicted_cpi, 3),
            "pipeline_model_cpi": round(a.truth_cpi, 3),
            "inference_us_per_fetch": round(a.latency_us, 2),
        },
        "fetches": [{
            "seq": f.seq, "instruction": f.text,
            "pipeline_model": f.truth_name, "network": f.predicted_name,
            "confidence": round(f.confidence, 4), "probabilities": f.probs,
            "agree": f.correct, "reason": f.detail,
        } for f in a.fetches],
        "scheduling_notes": core.suggest_fixes(a),
    })


@app.post("/api/predict")
def predict():
    body = request.get_json(silent=True) or {}
    feats = body.get("features")
    if not isinstance(feats, list) or len(feats) != 102:
        return jsonify({"ok": False,
                        "error": "Field 'features' must be a list of 102 numbers. "
                                 "Use /api/analyze to build them from assembly."}), 400
    try:
        probs = MODEL.predict([[float(v) for v in feats]])[0]
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "Features must be numeric."}), 400

    k = int(probs.argmax())
    return jsonify({
        "ok": True,
        "class": core.CLASSES[k],
        "class_index": k,
        "is_hazard": k != 0,
        "confidence": round(float(probs[k]), 4),
        "probabilities": {c: round(float(p), 4) for c, p in zip(core.CLASSES, probs)},
    })


@app.post("/api/chat")
def chat():
    body = request.get_json(silent=True) or {}
    msg = body.get("message", "")
    if not isinstance(msg, str) or not msg.strip():
        return jsonify({"ok": False, "error": "Field 'message' is required."}), 400

    bot = ai_bot.Bot()
    if not bot.ready:
        return jsonify({"ok": False,
                        "error": "No API key configured. Set GROQ_API_KEY or "
                                 "ANTHROPIC_API_KEY in the server environment."}), 503

    history = body.get("history") or []
    if not isinstance(history, list):
        history = []
    return jsonify({"ok": True, "provider": bot.provider,
                    "response": bot.ask(msg, history[-12:])})


if __name__ == "__main__":
    debug = os.environ.get("NH_DEBUG") == "1"
    print("NeuroHazard API  ->  http://127.0.0.1:5000/api/health")
    if not ai_bot.Bot().ready:
        print("  assistant offline: no GROQ_API_KEY / ANTHROPIC_API_KEY set")
    app.run(host="127.0.0.1", port=5000, debug=debug)
