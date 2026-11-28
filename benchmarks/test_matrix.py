"""matrix 的自检：失败分类、空格子写法、端到端落盘。

「表里没有空缺，只有有数据和有理由」这条纪律，必须由测试守住——
否则一次 OOM 就会让矩阵少掉半张表，而你不知道那是没测还是没测成。
"""
from __future__ import annotations

from benchmarks import matrix, runner
from common import io

MATRIX_KEYS = {
    "prompt", "concurrency", "requests", "ok", "err", "wall_s", "tok_s",
    "goodput_rps", "eff_bw_gbps", "cache_hit_rate", "status", "oom", "note", "config",
    "ttft_p50_ms", "ttft_p90_ms", "ttft_p99_ms",
    "tpot_p50_ms", "tpot_p90_ms", "tpot_p99_ms",
    "e2e_p50_ms", "e2e_p90_ms", "e2e_p99_ms",
}


def test_classify_oom():
    assert runner.classify("RuntimeError: HTTP 500: CUDA out of memory. Tried to allocate") == "oom"
    assert runner.classify("torch.OutOfMemoryError: CUDA OOM") == "oom"


def test_classify_rejected():
    assert runner.classify("HTTP 400: batch size exceeds max_num_seqs") == "rejected"
    assert runner.classify("context length 4096 exceeds maximum") == "rejected"


def test_classify_conn():
    assert runner.classify("URLError: [Errno 111] Connection refused") == "conn"


def test_classify_other_keeps_as_is():
    assert runner.classify("KeyError: 'choices'") == "other"


def test_empty_summary_has_schema_and_reason():
    row = runner.empty_summary("skipped_budget", "need 40800 > cap 35684", 300, 0)
    assert MATRIX_KEYS - {"prompt", "config"} <= set(row)
    assert row["status"] == "skipped_budget"
    assert "cap" in row["note"]
    assert row["tok_s"] == io.FILL          # 没测就写 FILL，不写 0


def test_matrix_end_to_end(fake_server, tmp_path):
    """2 个 prompt × 3 个 batch：其中 300 必然超预算 ⇒ 必须出现 BUD 而不是缺行。"""
    rc = matrix.main([
        "--base-url", fake_server,
        "--prompts", "128,2048",
        "--batches", "1,4,300",
        "--requests", "2",
        "--warmup", "0",
        "--out-len", "8",
        "--wait", "10",
        "--out", str(tmp_path),
    ])
    assert rc == 0

    summ = list(tmp_path.glob("matrix_*.csv"))
    raw = list(tmp_path.glob("matrixcell_*.csv"))
    assert len(summ) == 1 and len(raw) == 1

    meta, rows = io.read_csv(summ[0])
    assert meta["token_cap"] not in ("", io.FILL)
    assert len(rows) == 6, "2 prompt × 3 batch = 6 格，一格都不能少"

    by = {(int(r["prompt"]), int(r["concurrency"])): r for r in rows}
    assert MATRIX_KEYS <= set(next(iter(rows)))
    for p in (128, 2048):
        assert by[(p, 1)]["status"] == "ok"
        assert by[(p, 4)]["status"] == "ok"
        assert by[(p, 300)]["status"] == "skipped_budget"
        assert by[(p, 300)]["tok_s"] == io.FILL
        assert by[(p, 4)]["oom"] == "False"
    # 预算允许的格子必须有真实数字
    assert float(by[(128, 4)]["tok_s"]) > 0
    assert by[(128, 4)]["eff_bw_gbps"] != io.FILL


def test_num_helper_tolerates_fill():
    assert matrix._num(io.FILL) == 0.0
    assert matrix._num("12.5") == 12.5
    assert matrix._num(None) == 0.0
