"""端到端自检：起一个假的 OpenAI 兼容服务，把 loadgen 整条链路跑通。

为什么值得写这个测试
--------------------
真正的服务（sglang/vllm）在这台机器上装不了，但压测器的**逻辑**可以验：
线程池有没有真的并发、SSE 解析对不对、分位/吞吐/goodput 算得对不对、CSV 落没落盘。
没有这个测试，压测器就要等到卡和引擎都到位才第一次运行——那时候 bug 会以
「数字看起来怪」的形式出现，比报错难查得多。
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from benchmarks import loadgen


class _Handler(BaseHTTPRequestHandler):
    n_tokens = 8

    def log_message(self, *args):        # 静音：否则每个请求都往 stdout 打一行
        pass

    def do_GET(self):
        if self.path.startswith("/v1/models"):
            body = json.dumps({"data": [{"id": "fake", "object": "model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)                       # 必须读完，否则连接会被重置
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for i in range(self.n_tokens):
            chunk = {"choices": [{"delta": {"content": f"t{i} "}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.002)
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


@pytest.fixture()
def fake_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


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

    from common import io

    meta, rows = io.read_csv(summ[0])
    assert len(rows) == 2, "两个并发级 ⇒ 两行 summary"
    assert [r["concurrency"] for r in rows] == ["1", "2"]
    for r in rows:
        assert r["ok"] == "2" and r["err"] == "0"
        assert float(r["tok_s"]) > 0
        assert r["config"] == "cache=off,graph=off"
        assert r["goodput_rps"] != io.FILL
    assert meta["slo_ttft_ms"] == "1000.0"

    _, reqs = io.read_csv(per[0])
    assert len(reqs) == 4, "2 个并发级 × 2 请求 = 4 行逐请求数据"
    assert all(r["ok"] == "True" for r in reqs)
    assert all(r["n_tokens"] == "8" for r in reqs)
