"""common 的自检：KV 预算、io 约定、环境指纹的降级路径。

这些测试守的不是「代码能跑」，而是**公式与口径**：
预算算错 → batch 定错 → 后面所有「瓶颈迁移」的结论都建在 OOM 的边界上。
"""
from __future__ import annotations

import pytest

from common import env as envmod
from common import io, kv_budget

KB = 1024


def test_kv_bytes_per_token_qwen3_06b():
    """Qwen3-0.6B：2 × 28 层 × 8 KV head × 128 × 2 B = 114,688 B = 112 KiB。"""
    s = kv_budget.MODELS["qwen3-0.6b"]
    assert s.kv_bytes_per_token() == 114688
    assert round(s.kv_bytes_per_token() / KB, 1) == 112.0


def test_kv_bytes_scales_with_dtype():
    s = kv_budget.MODELS["qwen3-0.6b"]
    assert s.kv_bytes_per_token(1) == s.kv_bytes_per_token(2) // 2


def test_weight_gib_close_to_12():
    """0.6 B 参数 × 2 B = 1.2 GB ≈ 1.12 GiB；数量级错了说明单位混了。"""
    w = kv_budget.MODELS["qwen3-0.6b"].weight_gib(2)
    assert 1.0 < w < 1.25


def test_budget_never_negative():
    """装不下时返回 0，不返回负数（负数会让 max_tokens 变成负数）。"""
    b = kv_budget.kv_budget_gib(gpu_mem_gib=8.0, util=0.85,
                                weight_gib=7.5, overhead_gib=1.0)
    assert b == 0.0
    assert kv_budget.max_tokens(b, kv_budget.MODELS["qwen3-0.6b"]) == 0


def test_budget_monotone_in_util():
    m = kv_budget.MODELS["qwen3-0.6b"]
    lo = kv_budget.kv_budget_gib(8.0, 0.70, m.weight_gib(), 0.6)
    hi = kv_budget.kv_budget_gib(8.0, 0.90, m.weight_gib(), 0.6)
    assert hi > lo


def test_summarize_8gib_laptop_range():
    """8 GiB + util 0.85 的可容纳 token 数应落在 4 万–4.5 万（硬上限）。"""
    s = kv_budget.summarize("qwen3-0.6b", gpu_mem_gib=8.0, util=0.85,
                            overhead_gib=0.6, safety=0.75)
    assert 40_000 <= s["max_tokens_hard"] <= 50_000
    assert s["max_tokens_planned"] < s["max_tokens_hard"]


def test_plan_matrix_respects_cap():
    # 3000 token 的预算：短 prompt 能到 batch 8，2048 的 prompt 只够 1 路
    rows = kv_budget.plan_matrix(prompts=[128, 2048], out_len=128, token_cap=3000)
    for r in rows:
        assert r["tokens_at_max"] <= 3000
        assert r["max_batch"] >= 1
    assert rows[0]["max_batch"] >= rows[1]["max_batch"]   # 短 prompt 允许更大 batch


def test_plan_matrix_flags_unfit():
    rows = kv_budget.plan_matrix(prompts=[8192], out_len=128, token_cap=1000,
                                 ladder=(1, 2))
    assert rows[0]["fits"] is False and rows[0]["max_batch"] == 0


def test_hw_spec_unknown_gpu_returns_none():
    """规格表里没有的卡不许猜——宁可不给预测，也不能用相近型号代替。"""
    spec = envmod.hw_spec("NVIDIA Some Future GPU")
    assert spec == {"peak_bw_gbps": None, "peak_tflops_fp32": None, "ridge": None}


def test_hw_spec_4060_ridge_427():
    spec = envmod.hw_spec("NVIDIA GeForce RTX 4060 Laptop GPU")
    assert spec["peak_bw_gbps"] == 272.0
    assert spec["ridge"] == pytest.approx(42.7, abs=0.2)


def test_collect_works_without_torch():
    """P0 要能在没装 torch 的机器上跑测试：collect 不许抛异常。"""
    info = envmod.collect()
    for k in ("gpu_count", "gpu", "torch", "engine", "model", "seed", "host"):
        assert k in info


def test_io_roundtrip_and_fill(tmp_path):
    p = io.write_csv(tmp_path / "r.csv",
                     [{"a": 1, "b": io.FILL}, {"a": 2, "c": 3}],
                     {"gpu": "x"}, {"note": "y"})
    meta, rows = io.read_csv(p)
    assert meta["gpu"] == "x" and meta["note"] == "y"
    assert rows[0]["c"] == io.FILL          # 缺的列补 FILL，不补 0
    assert rows[1]["b"] == io.FILL
    assert len(rows) == 2
