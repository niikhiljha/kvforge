# KVForge — will this model fit on this GPU?

**Live: https://kvforge.vercel.app**

You are about to rent a GPU to serve an LLM. KVForge tells you, before you
pay, whether the model actually fits: weights + KV cache for your context
length and batch size + runtime overhead, against the card's VRAM. It also
solves the two questions you ask next — how far can context grow, how far
can batch grow — and estimates decode speed and cost per million output
tokens from the GPU's memory bandwidth.

## What it does

- Model presets (Llama 3.1 8B/70B, Qwen2.5 32B, Mistral 7B, Phi-4 14B) with
  every architecture field editable, plus a fully custom model.
- GPU presets (L4, A10G, RTX 4090, A100 40/80, H100, H200) with editable
  VRAM, bandwidth and $/hour.
- Weight precision FP16 / FP8 / INT4 and KV-cache precision FP16 / FP8.
- Memory breakdown bar, fit verdict with plain-English advice, max-context
  and max-batch solvers, bandwidth-bound decode ceiling, $/1M tokens.
- Same workload compared across all GPUs in one table.
- One-click scenarios, copyable report, JSON download, CSV comparison,
  share links that reopen with your exact inputs.
- A "Check with server API" button that re-runs the maths on the server and
  confirms it matches the browser result.

## The maths

```
weights_gb      = params_billions × bytes_per_parameter
kv_bytes/token  = 2 × layers × kv_heads × head_dim × kv_bytes   (K and V)
kv_total_gb     = kv_bytes/token × context × batch / 1e9
total           = (weights + kv) × (1 + overhead%)
decode ceiling  = memory_bandwidth / weights_gb   tokens/sec, 1 stream
```

Speed and cost are ceilings, not benchmarks: decoding reads the weights
once per token, so bandwidth caps throughput. Real serving lands below the
ceiling; the page says so next to the numbers.

## Architecture

The same formulas run in three places, so every surface agrees:

| Surface | Where |
|---|---|
| Instant in-browser result | `index.html` (no build step, no dependencies) |
| Live serverless API | `api/plan.py` → `POST /api/plan` on Vercel |
| FastAPI service | `backend/main.py` + `backend/engine.py` |

```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload   # POST /plan, GET /health
python -m pytest tests/ -q          # 6 tests: formulas, solvers, cost, validation
```

Example API call:

```bash
curl -X POST https://kvforge.vercel.app/api/plan \
  -H 'Content-Type: application/json' \
  -d '{"params_b":8.03,"layers":32,"kv_heads":8,"head_dim":128,
       "context_tokens":8192,"batch_size":4,"weight_bytes":2,"kv_bytes":2,
       "gpu_vram_gb":24,"gpu_bandwidth_gbps":300,"gpu_cost_per_hour":0.8}'
```

## Honest limits

- Architecture presets are approximate public specs; edit the fields for an
  exact checkpoint. Activation memory and fragmentation are covered only
  by the overhead percentage.
- Multi-GPU tensor parallelism, paged-attention block waste and prefix
  caching are not modelled yet.
- Rental prices are editable starting points, not quotes.

Built by Nikhil Kumar Jha, Software Engineer.
