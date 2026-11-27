"""conftest.py —— 假 OpenAI 兼容服务（供**所有**端到端用例复用）。

放在仓库根目录而不是 benchmarks/ 下：`tools/test_metrics_probe.py` 也要用它，
而 pytest 只会把测试文件所在目录及其父级的 conftest 加载进来。


只有这样才能在**没有 GPU、没有装引擎**的机器上验证：
线程池是否真的并发、SSE 解析是否正确、统计与落盘是否正常。
真服务到位后的联调只需要验「引擎的返回格式与假设一致」，不用再查工具本身。
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


class FakeHandler(BaseHTTPRequestHandler):
    n_tokens = 8

    # 假指标：名字照 sglang 的真实风格写（`:num_running_reqs`、histogram 带 _bucket/_sum/_count），
    # 这样 metrics_probe 的解析与归类能被真正验证，而不是只测一个空字符串。
    metrics_text = "\n".join([
        "# HELP sglang:num_running_reqs The number of running requests.",
        "# TYPE sglang:num_running_reqs gauge",
        'sglang:num_running_reqs{model_name="fake"} 3.0',
        "# HELP sglang:num_queue_reqs The number of queued requests.",
        "# TYPE sglang:num_queue_reqs gauge",
        'sglang:num_queue_reqs{model_name="fake"} 1.0',
        "# HELP sglang:token_usage The token usage ratio.",
        "# TYPE sglang:token_usage gauge",
        'sglang:token_usage{model_name="fake"} 0.42',
        "# HELP sglang:cache_hit_rate The cache hit rate.",
        "# TYPE sglang:cache_hit_rate gauge",
        'sglang:cache_hit_rate{model_name="fake"} 0.0',
        "# HELP sglang:time_to_first_token_seconds TTFT.",
        "# TYPE sglang:time_to_first_token_seconds histogram",
        'sglang:time_to_first_token_seconds_bucket{le="0.1"} 1.0',
        'sglang:time_to_first_token_seconds_bucket{le="+Inf"} 2.0',
        'sglang:time_to_first_token_seconds_sum 0.25',
        'sglang:time_to_first_token_seconds_count 2.0',
        'sglang:generation_tokens_total{model_name="fake"} 128.0',
        'process_resident_memory_bytes 1.5e+09',
        "",
    ])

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
        elif self.path.startswith("/metrics"):
            body = self.metrics_text.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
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
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()
