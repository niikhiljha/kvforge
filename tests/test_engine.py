import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.engine import PlanInput, plan  # noqa: E402


def base(**over):
    data = dict(params_b=8.03, layers=32, kv_heads=8, head_dim=128,
                context_tokens=8192, batch_size=1, weight_bytes=2,
                kv_bytes=2, gpu_vram_gb=24, gpu_bandwidth_gbps=300,
                gpu_cost_per_hour=0.8, overhead_pct=10)
    data.update(over)
    return PlanInput(**data)


def test_llama8b_fp16_weights_and_kv():
    r = plan(base())
    assert r["weights_gb"] == pytest.approx(16.06)
    # 2 * 32 layers * 8 kv heads * 128 dim * 2 bytes = 131072 B/token
    assert r["kv_per_token_kb"] == pytest.approx(128.0)
    assert r["kv_total_gb"] == pytest.approx(131072 * 8192 / 1e9, abs=0.001)
    assert r["fits"] is True


def test_70b_does_not_fit_24gb_at_fp16_but_fits_int4_on_h100():
    big = dict(params_b=70.6, layers=80, kv_heads=8, head_dim=128)
    assert plan(base(**big))["fits"] is False
    r = plan(base(**big, weight_bytes=0.5, kv_bytes=1, gpu_vram_gb=80,
                  gpu_bandwidth_gbps=3350, context_tokens=32768, batch_size=4))
    assert r["fits"] is True
    assert r["weights_gb"] == pytest.approx(35.3)


def test_max_context_solver_is_consistent():
    r = plan(base(batch_size=4))
    at_max = plan(base(batch_size=4, context_tokens=r["max_context_tokens"]))
    assert at_max["fits"] is True
    over = plan(base(batch_size=4, context_tokens=r["max_context_tokens"] + 4096))
    assert over["fits"] is False


def test_weights_alone_over_vram_gives_zero_solvers():
    r = plan(base(params_b=70.6, layers=80))
    assert r["max_context_tokens"] == 0
    assert r["max_batch_size"] == 0


def test_cost_math():
    r = plan(base())
    # bandwidth ceiling: 300 GB/s / 16.06 GB weights
    assert r["single_stream_tokens_per_sec_ceiling"] == pytest.approx(300 / 16.06, abs=0.1)
    expected = 0.8 / ((300 / 16.06) * 3600) * 1e6
    assert r["cost_per_1m_output_tokens_usd"] == pytest.approx(expected, abs=0.01)


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        plan(base(context_tokens=0))
    with pytest.raises(ValueError):
        plan(base(overhead_pct=101))
    with pytest.raises(ValueError):
        plan(base(params_b=-1))
