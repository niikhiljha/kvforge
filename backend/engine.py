"""KVForge calculation engine.

Pure functions, no I/O. The same formulas run in the browser for instant
feedback, in the Vercel serverless function at /api/plan, and in the
FastAPI app in backend/main.py, so every surface gives the same answer.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class PlanInput:
    params_b: float          # model size in billions of parameters
    layers: int
    kv_heads: int
    head_dim: int
    context_tokens: int
    batch_size: int
    weight_bytes: float      # bytes per parameter (2=FP16, 1=FP8/INT8, 0.5=INT4)
    kv_bytes: float          # bytes per cached element
    gpu_vram_gb: float
    gpu_bandwidth_gbps: float
    gpu_cost_per_hour: float
    overhead_pct: float = 10.0

    def validate(self) -> None:
        positive = {
            "params_b": self.params_b, "layers": self.layers,
            "kv_heads": self.kv_heads, "head_dim": self.head_dim,
            "context_tokens": self.context_tokens, "batch_size": self.batch_size,
            "weight_bytes": self.weight_bytes, "kv_bytes": self.kv_bytes,
            "gpu_vram_gb": self.gpu_vram_gb,
            "gpu_bandwidth_gbps": self.gpu_bandwidth_gbps,
        }
        for name, value in positive.items():
            if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be a positive number")
        if self.gpu_cost_per_hour < 0 or not math.isfinite(self.gpu_cost_per_hour):
            raise ValueError("gpu_cost_per_hour must be zero or more")
        if not (0 <= self.overhead_pct <= 100):
            raise ValueError("overhead_pct must be between 0 and 100")


def plan(inp: PlanInput) -> dict:
    inp.validate()
    weights_gb = inp.params_b * inp.weight_bytes  # 1e9 params * bytes / 1e9
    kv_per_token_bytes = 2 * inp.layers * inp.kv_heads * inp.head_dim * inp.kv_bytes
    kv_total_gb = kv_per_token_bytes * inp.context_tokens * inp.batch_size / 1e9
    subtotal = weights_gb + kv_total_gb
    overhead_gb = subtotal * inp.overhead_pct / 100.0
    total_gb = subtotal + overhead_gb
    headroom_gb = inp.gpu_vram_gb - total_gb
    fits = total_gb <= inp.gpu_vram_gb

    # Solvers: how far can context / batch grow before VRAM runs out?
    budget_gb = inp.gpu_vram_gb / (1 + inp.overhead_pct / 100.0)
    kv_budget_gb = budget_gb - weights_gb
    if kv_budget_gb <= 0:
        max_context = 0
        max_batch = 0
    else:
        max_context = int(kv_budget_gb * 1e9 / (kv_per_token_bytes * inp.batch_size))
        max_batch = int(kv_budget_gb * 1e9 / (kv_per_token_bytes * inp.context_tokens))

    # Decode is memory-bandwidth bound: each token reads the weights once.
    # This is a ceiling, not a benchmark; real serving lands below it.
    single_stream_tps = inp.gpu_bandwidth_gbps / weights_gb if weights_gb else 0.0
    aggregate_tps = single_stream_tps * inp.batch_size
    cost_per_1m = (
        inp.gpu_cost_per_hour / (aggregate_tps * 3600) * 1e6
        if aggregate_tps > 0 else None
    )

    return {
        "weights_gb": round(weights_gb, 3),
        "kv_per_token_kb": round(kv_per_token_bytes / 1024, 2),
        "kv_total_gb": round(kv_total_gb, 3),
        "overhead_gb": round(overhead_gb, 3),
        "total_gb": round(total_gb, 3),
        "gpu_vram_gb": inp.gpu_vram_gb,
        "headroom_gb": round(headroom_gb, 3),
        "fits": fits,
        "utilisation_pct": round(total_gb / inp.gpu_vram_gb * 100, 1),
        "max_context_tokens": max_context,
        "max_batch_size": max_batch,
        "single_stream_tokens_per_sec_ceiling": round(single_stream_tps, 1),
        "aggregate_tokens_per_sec_ceiling": round(aggregate_tps, 1),
        "cost_per_1m_output_tokens_usd": round(cost_per_1m, 4) if cost_per_1m is not None else None,
    }
