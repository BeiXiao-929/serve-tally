"""serving/launch 的自检：两个开关必须真的拼进命令，且拼反要能被发现。

开关拼反不会报错——服务照常起来，只是你在不知道的情况下测了基线。
所以这一组测试守的是「命令行里到底出现了什么」。
"""
from __future__ import annotations

import pytest

from serving.launch import build_command, config_label

BASE = dict(engine="sglang", model_path="/models/Qwen3-0.6B",
            model_name="Qwen3-0.6B", port=30000, ctx=2048,
            max_seqs=8, util=0.85)


def cmd(**kw):
    args = dict(BASE)
    args.update(kw)
    return build_command(**args)


@pytest.mark.parametrize("engine,off_cache,off_graph", [
    ("sglang", "--disable-radix-cache", "--disable-cuda-graph"),
    ("vllm", "--no-enable-prefix-caching", "--enforce-eager"),
])
def test_baseline_has_disable_flags(engine, off_cache, off_graph):
    c = cmd(engine=engine, cache=False, graph=False)
    assert off_cache in c and off_graph in c


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
def test_prod_has_no_disable_flags(engine):
    c = cmd(engine=engine, cache=True, graph=True)
    assert not [x for x in c if x.startswith("--disable-")]
    assert "--enforce-eager" not in c
    assert "--no-enable-prefix-caching" not in c


def test_mixed_config_only_one_switch():
    c = cmd(cache=True, graph=False)
    assert "--disable-radix-cache" not in c
    assert "--disable-cuda-graph" in c


def test_max_seqs_is_passed_through():
    """预算算出来的并发上限必须真的进了命令，否则预算白算。"""
    assert cmd(max_seqs=17).count("--max-running-requests") == 1
    c = cmd(max_seqs=17)
    assert c[c.index("--max-running-requests") + 1] == "17"


@pytest.mark.parametrize("cache,graph,label", [
    (True, True, "生产配置"),
    (False, False, "基线配置"),
    (True, False, "混合配置"),
])
def test_config_label(cache, graph, label):
    assert label in config_label(cache, graph)


def test_sglang_metrics_flag():
    """--enable-metrics 只在 metrics=True 时出现：sglang 不加就不暴露 /metrics。"""
    assert "--enable-metrics" in cmd(engine="sglang", metrics=True)
    assert "--enable-metrics" not in cmd(engine="sglang", metrics=False)


def test_vllm_never_gets_sglang_flag():
    """vLLM 的 /metrics 默认就开，不该硬塞一个不存在的参数（会直接启动失败）。"""
    c = cmd(engine="vllm", metrics=True)
    assert "--enable-metrics" not in c


def test_unknown_engine_raises():
    with pytest.raises(SystemExit):
        cmd(engine="trtllm")
