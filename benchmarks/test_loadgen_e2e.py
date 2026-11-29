"""验工具而不是引擎。没这层，压测器首跑时 bug 只表现为数字怪。"""
from __future__ import annotations

from benchmarks import loadgen
from common import io


def test_loadgen_end_to_end(fake_server, tmp_path):
    rc = loadgen.main([
        "--base-url", fake_server,
        "--concurrency", "1,2",
        "--requests", "2",
        "--warmup", "0",
        "--prompt-len", "24",
        "--out-len", "8",
        "--wait", "10",
        "--out", str(tmp_path),
    ])
    assert rc == 0

    per = list(tmp_path.glob("load_*.csv"))
    summ = list(tmp_path.glob("loadsum_*.csv"))
    assert len(per) == 1 and len(summ) == 1, "每个并发级都要落盘，且只有一份汇总"

    meta, rows = io.read_csv(summ[0])
    assert len(rows) == 2, "两个并发级 ⇒ 两行 summary"
    assert [r["concurrency"] for r in rows] == ["1", "2"]
    for r in rows:
        assert r["ok"] == "2" and r["err"] == "0"
        assert r["status"] == "ok"
        assert float(r["tok_s"]) > 0
        assert r["config"] == "cache=off,graph=off"
        assert r["goodput_rps"] != io.FILL
    assert meta["slo_ttft_ms"] == "1000.0"

    _, reqs = io.read_csv(per[0])
    assert len(reqs) == 4, "2 个并发级 × 2 请求 = 4 行逐请求数据"
    assert all(r["ok"] == "True" for r in reqs)
    assert all(r["n_tokens"] == "8" for r in reqs)
