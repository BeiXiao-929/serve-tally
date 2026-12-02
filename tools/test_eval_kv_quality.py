"""FP8 KV 质量对比工具单测：覆盖 HTTP 采集与 logprob/PPL 漂移计算。"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tools import eval_kv_quality as eq


class _CompletionHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        if not self.path.startswith("/v1/completions"):
            self.send_error(404)
            return
        body = json.dumps({
            "choices": [{
                "text": "hello world",
                "logprobs": {
                    "tokens": ["hello", " world"],
                    "token_logprobs": [-0.2, -0.4],
                },
            }]
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def completion_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _CompletionHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def test_collect_and_compare_end_to_end(completion_server, tmp_path):
    rc = eq.main([
        "collect", "--base-url", completion_server,
        "--tag", "bf16", "--max-tokens", "16", "--out", str(tmp_path),
    ])
    assert rc == 0
    files = list(tmp_path.glob("kv_qual_bf16_*.json"))
    assert len(files) == 1
    data = json.loads(files[0].read_text(encoding="utf-8"))
    assert len(data["samples"]) == len(eq.DEFAULT_PROMPTS)
    assert data["samples"][0]["ppl_proxy"] is not None

    rep = eq.compare_runs(data, data)
    assert rep["exact_match_rate"] == 1.0
    assert rep["mean_abs_logprob_delta"] == 0.0
    assert rep["ppl_drift_pct"] == 0.0


def test_compare_detects_divergence_and_ppl_drift():
    base = {
        "samples": [
            {"id": "q1", "text": "ab", "tokens": ["a", "b"], "token_logprobs": [-0.2, -0.2], "ppl_proxy": 1.2214},
            {"id": "q2", "text": "xy", "tokens": ["x", "y"], "token_logprobs": [-0.1, -0.3], "ppl_proxy": 1.2214},
        ]
    }
    cand = {
        "samples": [
            {"id": "q1", "text": "ac", "tokens": ["a", "c"], "token_logprobs": [-0.2, -0.5], "ppl_proxy": 1.4191},
            {"id": "q2", "text": "xy", "tokens": ["x", "y"], "token_logprobs": [-0.1, -0.3], "ppl_proxy": 1.2214},
        ]
    }
    rep = eq.compare_runs(base, cand)
    assert rep["n_samples"] == 2
    assert rep["exact_match_rate"] == 0.5
    assert rep["items"][0]["first_diff_token"] == 1
    assert rep["items"][1]["first_diff_token"] is None
    assert rep["max_abs_logprob_delta"] == pytest.approx(0.3, abs=1e-6)
    assert rep["ppl_drift_pct"] > 0
