"""serving/client.py —— OpenAI 兼容接口的最小客户端（纯标准库）。

为什么不用 openai / requests
----------------------------
1. 这个仓库只测三件事：TTFT、TPOT、吞吐。多一个依赖就多一个版本变量。
2. P0 阶段要在**没有装 vllm/sglang 的机器**上跑通解析与统计的测试，
   所以把「网络」和「统计」拆开：`summarize()` 是纯函数，可单测。

口径
----
- TTFT = 首 token 到达时间 − 请求发出时间（含排队 + prefill），毫秒。
- TPOT = (末 token 时间 − 首 token 时间) / (token 数 − 1)，毫秒/token。
  只有一个 token 时 TPOT 记 `__FILL__`（除零不是 0）。
- tok/s = 1 / TPOT × 1000，只统计 decode 阶段；端到端吞吐另算。
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from common.io import FILL


def parse_sse_line(line: str) -> Optional[str]:
    """从一行 SSE 里取出增量文本；`[DONE]`、心跳、空增返回 None。"""
    line = line.strip()
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        return None
    choices = obj.get("choices") or []
    if not choices:
        return None
    delta = choices[0].get("delta") or {}
    text = delta.get("content")
    return text if text else None


def summarize(stamps_ms: List[float]) -> Dict[str, Any]:
    """由「每个 token 的到达时间戳」算 TTFT / TPOT / tok/s。

    `stamps_ms` 的第一个值即首个 token 时间；请求发出时刻由调用方记为 0。
    """
    if not stamps_ms:
        return {"n_tokens": 0, "ttft_ms": FILL, "tpot_ms": FILL, "tok_s": FILL}
    n = len(stamps_ms)
    ttft = stamps_ms[0]
    if n < 2:
        return {"n_tokens": n, "ttft_ms": round(ttft, 3), "tpot_ms": FILL, "tok_s": FILL}
    span = stamps_ms[-1] - stamps_ms[0]
    tpot = span / (n - 1)
    return {
        "n_tokens": n,
        "ttft_ms": round(ttft, 3),
        "tpot_ms": round(tpot, 3),
        "tok_s": round(1000.0 / tpot, 2) if tpot > 0 else FILL,
    }


def _payload(model: str, prompt: str, max_tokens: int) -> bytes:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    return json.dumps(body).encode("utf-8")


def stream_chat(base_url: str, model: str, prompt: str, max_tokens: int = 64,
                timeout: float = 120.0) -> Dict[str, Any]:
    """发一个流式请求，返回时间戳与统计。失败时抛 RuntimeError（不吞异常）。"""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    req = urllib.request.Request(
        url, data=_payload(model, prompt, max_tokens),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    stamps: List[float] = []
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                text = parse_sse_line(raw.decode("utf-8", errors="replace"))
                if text:
                    stamps.append((time.perf_counter() - t0) * 1000.0)
    except urllib.error.URLError as exc:
        raise RuntimeError(f"请求失败：{url} → {exc}") from exc

    out = summarize(stamps)
    out["wall_ms"] = round(stamps[-1], 3) if stamps else FILL
    return out


def wait_ready(base_url: str, timeout_s: float = 60.0,
               interval_s: float = 0.5) -> bool:
    """轮询 `/v1/models` 直到服务可用。

    为什么需要它：`make serve` 返回不代表能接请求（引擎要加载权重、profiling、
    捕获 CUDA Graph，几秒到几十秒）。少了这一步，紧跟着的压测会撞「连接被拒绝」，
    而这个报错看起来像压测工具坏了——排查方向会被带偏。
    """
    url = base_url.rstrip("/") + "/v1/models"
    deadline = time.time() + max(0.0, timeout_s)
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if 200 <= getattr(resp, "status", 0) < 300:
                    return True
        except Exception:
            pass
        time.sleep(interval_s)
    return False
