"""common/metrics 的自检：按语义取值、命中率差分、拿不到就是 None。

这一层最容易出的错不是崩溃，而是**悄悄给个 0**——0 表示「查过、没命中」，
写进 CSV 就成了结论。所以下面几个用例专门守「不知道」与「真的是 0」的区别。
"""
from __future__ import annotations

import pytest

from common import metrics
from common.io import FILL

SGLANG = """
# TYPE sglang:num_running_reqs gauge
sglang:num_running_reqs{model_name="q"} 3.0
# TYPE sglang:num_queue_reqs gauge
sglang:num_queue_reqs{model_name="q"} 1.0
# TYPE sglang:cache_hit_rate gauge
sglang:cache_hit_rate{model_name="q"} 0.25
sglang:generation_tokens_total{model_name="q"} 128.0
"""

VLLM = """
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="q"} 4.0
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{model_name="q"} 2.0
# TYPE vllm:gpu_prefix_cache_hit_rate gauge
vllm:gpu_prefix_cache_hit_rate{model_name="q"} 0.6
"""

COUNTERS_A = """
vllm:gpu_prefix_cache_hits_total{model_name="q"} 100.0
vllm:gpu_prefix_cache_queries_total{model_name="q"} 1000.0
"""

COUNTERS_B = """
vllm:gpu_prefix_cache_hits_total{model_name="q"} 140.0
vllm:gpu_prefix_cache_queries_total{model_name="q"} 1100.0
"""


def snap(text: str) -> dict:
    return metrics.totals(metrics.parse_prometheus(text))


def test_sglang_names_resolve():
    s = snap(SGLANG)
    assert s["running"] == 3.0
    assert s["queued"] == 1.0
    assert s["cache_hit_rate"] == 0.25
    assert s["gen_tokens_total"] == 128.0


def test_vllm_names_resolve():
    s = snap(VLLM)
    assert s["running"] == 4.0
    assert s["queued"] == 2.0
    assert s["cache_hit_rate"] == 0.6


def test_unknown_metric_is_none_not_zero():
    s = snap("process_resident_memory_bytes 1.5e+09\n")
    assert s["running"] is None and s["cache_hit_rate"] is None


def test_counter_delta_beats_gauge():
    """有 counter 差分就用它：gauge 是引擎维护的平均值，混了两轮的信息。"""
    before, after = snap(COUNTERS_A), snap(COUNTERS_B)
    assert metrics.hit_rate(before, after) == pytest.approx(0.4)


def test_gauge_fallback_when_no_counters():
    assert metrics.hit_rate(snap(SGLANG), snap(SGLANG)) == pytest.approx(0.25)


def test_no_metrics_means_none():
    assert metrics.hit_rate(None, None) is None
    assert metrics.hit_rate({"cache_hit_rate": None}, {"cache_hit_rate": None}) is None


def test_zero_delta_is_reported_as_none():
    """这一轮一个请求都没问缓存（queries 不增）→ 命中率未知，不是 0。"""
    a = snap(COUNTERS_A)
    assert metrics.hit_rate(a, a) is None


def test_rate_is_clamped():
    bad = {"cache_hit_rate": 1.7}
    assert metrics.hit_rate(None, bad) == 1.0


def test_rate_not_confused_with_longer_names():
    """`cache_hit_rate` 不能被 `cache_hit_ratio_hist` 之类的长名字蒙对。"""
    s = snap("sglang:cache_hit_rate_extra 0.9\n")
    assert s["cache_hit_rate"] is None


def test_describe_handles_missing():
    assert "N/A" in metrics.describe(None)


def test_snapshot_against_fake_server(fake_server):
    """端到端：真去 GET /metrics，把 sglang 风格的假指标读出来。"""
    s = metrics.snapshot(fake_server)
    assert s is not None
    assert s["running"] == 3.0
    assert s["cache_hit_rate"] == 0.0, "假服务报的就是 0，要能区分于 None"


def test_snapshot_returns_none_when_unreachable():
    assert metrics.snapshot("http://127.0.0.1:1", timeout=0.5) is None
