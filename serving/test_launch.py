"""守两件事：开关真的拼进命令；名字与当前版本对得上。
拼反和过时都不会报错，服务照常起来，只是你测错了东西"""
from __future__ import annotations

import pytest

from serving import flags
from serving.launch import _dtype_bytes, build_command, config_label

BASE = dict(engine="sglang", model_path="/models/Qwen3-0.6B",
            model_name="Qwen3-0.6B", port=30000, ctx=2048,
            max_seqs=8, util=0.85)

# 两种真实存在过的参数表：老版用 --disable-cuda-graph，新版把它拆成 decode 专用，
# 且 capture 上限带上了 -decode 后缀。
HELP_OLD = """
  --disable-radix-cache
  --disable-cgroup-init
  --disable-cuda-graph
  --disable-cuda-graph-padding
  --cuda-graph-max-bs CUDA_GRAPH_MAX_BS
  --enable-metrics
  --max-running-requests MAX_RUNNING_REQUESTS
  --context-length CONTEXT_LENGTH
  --mem-fraction-static MEM_FRACTION_STATIC
"""

HELP_NEW = """
  --disable-radix-cache
  --disable-decode-cuda-graph
  --disable-prefill-cuda-graph
  --cuda-graph-max-bs-decode CUDA_GRAPH_MAX_BS_DECODE
  --enable-metrics
  --max-running-requests MAX_RUNNING_REQUESTS
  --context-length CONTEXT_LENGTH
  --mem-fraction-static MEM_FRACTION_STATIC
"""

HELP_VLLM = """
  --no-enable-prefix-caching
  --enforce-eager
  --max-num-seqs MAX_NUM_SEQS
  --max-model-len MAX_MODEL_LEN
  --gpu-memory-utilization GPU_MEMORY_UTILIZATION
  --cuda-graph-sizes CUDA_GRAPH_SIZES
"""


def cmd(help_text="", **kw):
    args = dict(BASE)
    args.update(kw)
    return build_command(engine_help=help_text, **args)


# ---- 开关拼写：同一份代码，两个版本各自正确 --------------------------------

def test_baseline_old_version():
    c = cmd(HELP_OLD, cache=False, graph=False)
    assert "--disable-radix-cache" in c
    assert "--disable-cuda-graph" in c


def test_baseline_new_version_uses_renamed_flag():
    c = cmd(HELP_NEW, cache=False, graph=False)
    assert "--disable-radix-cache" in c
    assert "--disable-decode-cuda-graph" in c
    assert "--disable-cuda-graph" not in c, "旧名在新版里已不是 CLI 参数，写进去会被静默忽略"


def test_prefix_collision_is_not_a_match():
    """`--disable-cuda-graph` 不能被 `--disable-cuda-graph-padding` 蒙对。"""
    assert flags.token_in("--disable-cuda-graph", HELP_OLD)
    only_padding = "  --disable-cuda-graph-padding\n"
    assert not flags.token_in("--disable-cuda-graph", only_padding)


def test_baseline_vllm():
    c = cmd(HELP_VLLM, engine="vllm", cache=False, graph=False)
    assert "--no-enable-prefix-caching" in c and "--enforce-eager" in c


@pytest.mark.parametrize("engine,help_text", [
    ("sglang", HELP_OLD), ("sglang", HELP_NEW), ("vllm", HELP_VLLM),
])
def test_prod_has_no_disable_flags(engine, help_text):
    c = cmd(help_text, engine=engine, cache=True, graph=True)
    assert not [x for x in c if x.startswith("--disable-")]
    assert "--enforce-eager" not in c
    assert "--no-enable-prefix-caching" not in c


def test_mixed_config_only_one_switch():
    c = cmd(HELP_OLD, cache=True, graph=False)
    assert "--disable-radix-cache" not in c
    assert "--disable-cuda-graph" in c


# ---- capture 上限：不写就是第二个变量 ---------------------------------------

def test_graph_on_pins_capture_batch():
    """graph 开时必须写死 capture 上限，否则高档位并发回落到 eager。"""
    c = cmd(HELP_OLD, cache=True, graph=True, max_seqs=16)
    i = c.index("--cuda-graph-max-bs")
    assert c[i + 1] == "16"


def test_graph_on_pins_capture_batch_new_name():
    c = cmd(HELP_NEW, cache=True, graph=True, max_seqs=8)
    assert "--cuda-graph-max-bs-decode" in c
    assert "--cuda-graph-max-bs" not in c


def test_graph_off_has_no_capture_flag():
    assert "--cuda-graph-max-bs" not in cmd(HELP_OLD, cache=True, graph=False)


def test_unverified_engine_still_builds():
    """引擎没装（help 为空）时也要拼出命令，只是开关名未核对。"""
    c = cmd("", cache=False, graph=False)
    assert "--disable-radix-cache" in c and "--disable-cuda-graph" in c


# ---- 其它既有契约 -----------------------------------------------------------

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
    assert "--enable-metrics" not in cmd(engine="vllm", metrics=True)


def test_unknown_engine_raises():
    with pytest.raises(SystemExit):
        cmd(engine="trtllm")


@pytest.mark.parametrize(("dtype", "expect"), [
    ("float16", 2), ("bfloat16", 2), ("float32", 4), ("fp32", 4), ("int8", 2),
])
def test_dtype_bytes(dtype, expect):
    """fp32 按 2 算会让 KV 与权重预算各少一半，batch 上限虚高一倍。"""
    assert _dtype_bytes(dtype) == expect


def test_fp32_budget_is_smaller_than_bf16():
    """同一张卡上 fp32 的 batch 上限必须比 bf16 小，否则预算公式漏了 dtype。"""
    from common import kv_budget

    bf16 = kv_budget.summarize(dtype_bytes=_dtype_bytes("bfloat16"), prompts=(2048,), out_len=0)
    fp32 = kv_budget.summarize(dtype_bytes=_dtype_bytes("float32"), prompts=(2048,), out_len=0)
    assert fp32["max_tokens_planned"] < bf16["max_tokens_planned"]
