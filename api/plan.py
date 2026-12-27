"""Vercel serverless endpoint: POST /api/plan

Self-contained copy of the engine formulas (serverless functions cannot
import from backend/ reliably), kept identical to backend/engine.py and
covered by the same numbers in tests/test_engine.py.
"""
import json
import math
from http.server import BaseHTTPRequestHandler


def compute(d):
    fields = ["params_b", "layers", "kv_heads", "head_dim", "context_tokens",
              "batch_size", "weight_bytes", "kv_bytes", "gpu_vram_gb",
              "gpu_bandwidth_gbps", "gpu_cost_per_hour"]
    for f in fields:
        v = d.get(f)
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{f} must be a number")
    if any(d[f] <= 0 for f in fields if f != "gpu_cost_per_hour") or d["gpu_cost_per_hour"] < 0:
        raise ValueError("values must be positive")
    overhead_pct = d.get("overhead_pct", 10)
    if not isinstance(overhead_pct, (int, float)) or not (0 <= overhead_pct <= 100):
        raise ValueError("overhead_pct must be between 0 and 100")

    weights = d["params_b"] * d["weight_bytes"]
    kv_per_token = 2 * d["layers"] * d["kv_heads"] * d["head_dim"] * d["kv_bytes"]
    kv_total = kv_per_token * d["context_tokens"] * d["batch_size"] / 1e9
    subtotal = weights + kv_total
    overhead = subtotal * overhead_pct / 100.0
    total = subtotal + overhead
    budget = d["gpu_vram_gb"] / (1 + overhead_pct / 100.0)
    kv_budget = budget - weights
    max_context = int(kv_budget * 1e9 / (kv_per_token * d["batch_size"])) if kv_budget > 0 else 0
    max_batch = int(kv_budget * 1e9 / (kv_per_token * d["context_tokens"])) if kv_budget > 0 else 0
    single = d["gpu_bandwidth_gbps"] / weights if weights else 0
    aggregate = single * d["batch_size"]
    cost_1m = d["gpu_cost_per_hour"] / (aggregate * 3600) * 1e6 if aggregate else None
    return {
        "weights_gb": round(weights, 3),
        "kv_per_token_kb": round(kv_per_token / 1024, 2),
        "kv_total_gb": round(kv_total, 3),
        "overhead_gb": round(overhead, 3),
        "total_gb": round(total, 3),
        "gpu_vram_gb": d["gpu_vram_gb"],
        "headroom_gb": round(d["gpu_vram_gb"] - total, 3),
        "fits": total <= d["gpu_vram_gb"],
        "utilisation_pct": round(total / d["gpu_vram_gb"] * 100, 1),
        "max_context_tokens": max_context,
        "max_batch_size": max_batch,
        "single_stream_tokens_per_sec_ceiling": round(single, 1),
        "aggregate_tokens_per_sec_ceiling": round(aggregate, 1),
        "cost_per_1m_output_tokens_usd": round(cost_1m, 4) if cost_1m is not None else None,
    }


class handler(BaseHTTPRequestHandler):
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"ok": True, "service": "kvforge", "usage": "POST /api/plan"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > 65536:
                return self._send(400, {"error": "send a small JSON body"})
            data = json.loads(self.rfile.read(length))
            self._send(200, compute(data))
        except (ValueError, json.JSONDecodeError) as exc:
            self._send(422, {"error": str(exc)})

    def log_message(self, *args):
        pass
