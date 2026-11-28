"""benchmarks/stats 的自检：分位数、goodput、聚合带宽、以及**输出 schema**。

schema 这组测试最重要：P2 会把多个 CSV 拼起来画图，
列名一旦各处不一致，后面全是手工对表——这正是另外两个仓库踩过的坑。
"""
from __future__ import annotations

import pytest

from common import io, stats
from common.workload import make_prompt, make_shared_prompt

FILL = io.FILL

# loadsum CSV 必须有的列（改动这里 = 改动全仓库的契约）
SUMMARY_KEYS = {
    "concurrency", "requests", "ok", "err", "wall_s", "n_tokens",
    "tok_s", "goodput_rps", "slo_ttft_ms", "slo_tpot_ms", "eff_bw_gbps",
    "cache_hit_rate",
    "ttft_p50_ms", "ttft_p90_ms", "ttft_p99_ms",
    "tpot_p50_ms", "tpot_p90_ms", "tpot_p99_ms",
    "e2e_p50_ms", "e2e_p90_ms", "e2e_p99_ms",
}


def row(ttft=100.0, tpot=10.0, n=128, ok=True, e2e=None):
    e = e2e
    if e is None and isinstance(ttft, (int, float)) and isinstance(tpot, (int, float)):
        e = ttft + tpot * (n - 1)
    return {"ok": ok, "ttft_ms": ttft, "tpot_ms": tpot, "n_tokens": n,
            "e2e_ms": FILL if e is None else e}


def _bytes_per_token(c, weight_gib=1.12, ctx=256, kv_kib=112.0):
    return (weight_gib * 1024 ** 3 + c * ctx * kv_kib * 1024) / c


def test_pct_linear_interpolation():
    xs = [1, 2, 3, 4]
    assert stats.pct(xs, 0) == 1
    assert stats.pct(xs, 50) == pytest.approx(2.5)
    assert stats.pct(xs, 100) == 4
    assert stats.pct(xs, 90) == pytest.approx(3.7)


def test_pct_single_value():
    assert stats.pct([7.0], 99) == 7.0


def test_pct_empty_raises():
    with pytest.raises(ValueError):
        stats.pct([], 50)


def test_is_good_requires_both():
    assert stats.is_good({"ttft_ms": 100, "tpot_ms": 10}, 1000, 50)
    assert not stats.is_good({"ttft_ms": 2000, "tpot_ms": 10}, 1000, 50)
    assert not stats.is_good({"ttft_ms": 100, "tpot_ms": 80}, 1000, 50)
    assert not stats.is_good({"ttft_ms": 100}, 1000, 50)      # 缺字段 → 不算好


def test_goodput_counts_only_slo_pass():
    rows = [row(), row(), row(ttft=5000.0), {"ok": False, "ttft_ms": FILL, "tpot_ms": FILL}]
    assert stats.goodput(rows, wall_s=2.0, slo_ttft_ms=1000, slo_tpot_ms=50) == 1.0


def test_effective_bw_constant_at_saturation():
    """带宽饱和时：吞吐按 per-token 字节的倒数缩放 ⇒ B_eff 应保持不变。"""
    kw = dict(weight_gib=1.12, ctx_tokens=256, kv_kib_per_token=112.0)
    tok1 = 100.0
    factor = _bytes_per_token(1) / _bytes_per_token(8)
    bw1 = stats.effective_bw_gbps(tok1, 1, **kw)
    bw8 = stats.effective_bw_gbps(tok1 * factor, 8, **kw)
    assert bw8 == pytest.approx(bw1, rel=0.01)


def test_effective_bw_rises_before_saturation():
    """吞吐只线性放大（还没榨干带宽）时，B_eff 会随 batch 上升 —— 不是 bug。"""
    kw = dict(weight_gib=1.12, ctx_tokens=256, kv_kib_per_token=112.0)
    assert stats.effective_bw_gbps(800, 8, **kw) > stats.effective_bw_gbps(100, 1, **kw)


def test_effective_bw_drops_when_bottleneck_moves():
    """吞吐没跟上 batch ⇒ 带宽利用率掉下来，这是「瓶颈换人」的信号。"""
    kw = dict(weight_gib=1.12, ctx_tokens=256, kv_kib_per_token=112.0)
    one = stats.effective_bw_gbps(100, 1, **kw)
    eight = stats.effective_bw_gbps(200, 8, **kw)
    assert eight < one * 0.35


def test_aggregate_schema_and_values():
    rows = [row(), row(ttft=120.0), row(ttft=900.0, ok=False, tpot=FILL)]
    agg = stats.aggregate(rows, wall_s=1.5, concurrency=4, weight_gib=1.12,
                          ctx_tokens=256, kv_kib_per_token=112.0,
                          slo_ttft_ms=1000, slo_tpot_ms=50)
    assert SUMMARY_KEYS <= set(agg)
    assert agg["requests"] == 3 and agg["ok"] == 2 and agg["err"] == 1
    assert agg["ttft_p50_ms"] == pytest.approx(110.0)
    assert agg["tok_s"] == pytest.approx(2 * 128 / 1.5, rel=1e-3)
    # 只用成功请求算分位：失败行的 __FILL__ 不能进统计
    assert isinstance(agg["tpot_p50_ms"], float)


def test_aggregate_all_failed_is_safe():
    rows = [{"ok": False, "ttft_ms": FILL, "tpot_ms": FILL, "n_tokens": 0, "e2e_ms": FILL}]
    agg = stats.aggregate(rows, wall_s=1.0, concurrency=1, weight_gib=1.12,
                          ctx_tokens=256, kv_kib_per_token=112.0,
                          slo_ttft_ms=1000, slo_tpot_ms=50)
    assert agg["ok"] == 0
    assert agg["tok_s"] == FILL and agg["ttft_p50_ms"] == FILL
    assert agg["goodput_rps"] == 0.0


def test_cache_hit_rate_defaults_to_fill_not_zero():
    """取不到命中率必须是 __FILL__。写 0 等于宣称「查过、这一轮没命中」。"""
    agg = stats.aggregate([row()], wall_s=1.0, concurrency=1, weight_gib=1.12,
                          ctx_tokens=256, kv_kib_per_token=112.0,
                          slo_ttft_ms=1000, slo_tpot_ms=50)
    assert agg["cache_hit_rate"] == FILL


def test_cache_hit_rate_is_kept_verbatim():
    agg = stats.aggregate([row()], wall_s=1.0, concurrency=4, weight_gib=1.12,
                          ctx_tokens=256, kv_kib_per_token=112.0,
                          slo_ttft_ms=1000, slo_tpot_ms=50, cache_hit_rate=0.0)
    assert agg["cache_hit_rate"] == 0.0, "真实的 0 要能保留，别和「不知道」混成一个值"


def test_make_prompt_nonce_at_front():
    """nonce 必须在开头：放尾部仍会命中前缀缓存。"""
    p = make_prompt(128, nonce="run3")
    assert p.startswith("[run3] ")


def test_make_prompt_length_roughly_tracks_request():
    short = len(make_prompt(128))
    long = len(make_prompt(1024))
    assert long > short * 4


def test_shared_prompt_keeps_prefix_and_varies_tail():
    """shared 负载：同一批的前缀必须逐字相同（否则缓存命中不了），尾巴必须不同。"""
    a = make_shared_prompt(512, shared_nonce="run1-sys", tail="c1-r0")
    b = make_shared_prompt(512, shared_nonce="run1-sys", tail="c1-r1")
    assert a != b
    assert a.rsplit(" <req id=", 1)[0] == b.rsplit(" <req id=", 1)[0]
    # 换一轮就换 shared_nonce，批次之间不能互相命中
    c = make_shared_prompt(512, shared_nonce="run2-sys", tail="c1-r0")
    assert c.rsplit(" <req id=", 1)[0] != a.rsplit(" <req id=", 1)[0]
