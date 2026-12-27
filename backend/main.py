"""FastAPI version of the KVForge planner.

Run locally:
    pip install -r requirements.txt
    uvicorn backend.main:app --reload
Then POST /plan with the same JSON the web page sends to /api/plan.
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.engine import PlanInput, plan

app = FastAPI(title="KVForge", description="Will this model fit on this GPU?")


class PlanRequest(BaseModel):
    params_b: float = Field(gt=0)
    layers: int = Field(gt=0)
    kv_heads: int = Field(gt=0)
    head_dim: int = Field(gt=0)
    context_tokens: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    weight_bytes: float = Field(gt=0)
    kv_bytes: float = Field(gt=0)
    gpu_vram_gb: float = Field(gt=0)
    gpu_bandwidth_gbps: float = Field(gt=0)
    gpu_cost_per_hour: float = Field(ge=0)
    overhead_pct: float = Field(default=10.0, ge=0, le=100)


@app.get("/health")
def health() -> dict:
    return {"ok": True, "service": "kvforge"}


@app.post("/plan")
def make_plan(req: PlanRequest) -> dict:
    try:
        return plan(PlanInput(**req.model_dump()))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
