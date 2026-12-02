"""混合负载压测与 Chunked Prefill 参数构建的端到端测试（不依赖 GPU）。"""
from __future__ import annotations

from benchmarks import mixed_bench
from common import io
from serving.launch import build_command

HELP_VLLM_CHUNKED = """
  --no-enable-prefix-caching
  --enforce-eager
  --max-num-seqs MAX_NUM_SEQS
  --max-model-len MAX_MODEL_LEN
  --gpu-memory-utilization GPU_MEMORY_UTILIZATION
  --cuda-graph-sizes CUDA_GRAPH_SIZES
  --enable-chunked-prefill
  --max-num-batched-tokens MAX_NUM_BATCHED_TOKENS
"""


def test_launch_includes_chunked_prefill_when_set():
    cmd = build_command(
        engine="vllm", model_path="/models/Qwen3-0.6B", model_name="Qwen3-0.6B",
        port=30000, ctx=2048, max_seqs=8, util=0.85,
        cache=True, graph=True, max_batched_tokens=512,
        engine_help=HELP_VLLM_CHUNKED,
    )
    assert "--enable-chunked-prefill" in cmd
    i = cmd.index("--max-num-batched-tokens")
    assert cmd[i + 1] == "512"


def test_mixed_bench_end_to_end(fake_server, tmp_path):
    rc = mixed_bench.main([
        "--base-url", fake_server,
        "--concurrency", "2",
        "--requests", "8",
        "--short-len", "28",
        "--long-len", "140",
        "--long-ratio", "0.25",
        "--out-len", "8",
        "--warmup", "0",
        "--max-batched-tokens", "512",
        "--wait", "10",
        "--out", str(tmp_path),
    ])
    assert rc == 0

    per = list(tmp_path.glob("mixed_*.csv"))
    summ = list(tmp_path.glob("mixedsum_*.csv"))
    assert len(per) == 1 and len(summ) == 1

    _, reqs = io.read_csv(per[0])
    assert len(reqs) == 8
    kinds = [r["kind"] for r in reqs]
    assert kinds.count("long") == 2 and kinds.count("short") == 6

    meta, rows = io.read_csv(summ[0])
    assert len(rows) == 1
    row = rows[0]
    assert row["short_ok"] == "6" and row["long_ok"] == "2"
    assert row["max_batched_tokens"] == "512"
    assert meta["max_batched_tokens"] == "512"
    assert float(row["short_tpot_p99_ms"]) > 0
    assert float(row["long_ttft_p99_ms"]) > 0
