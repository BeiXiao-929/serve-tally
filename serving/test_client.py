"""serving 的自检：SSE 解析与 TTFT/TPOT 统计（纯函数，无网络无 GPU）。"""
from __future__ import annotations

from common.io import FILL
from serving.client import parse_sse_line, summarize


def _chunk(text: str) -> str:
    return ('data: {"choices":[{"delta":{"content":"%s"}}]}' % text)


def test_parse_plain_chunk():
    assert parse_sse_line(_chunk("hello")) == "hello"


def test_parse_done_and_noise():
    assert parse_sse_line("data: [DONE]") is None
    assert parse_sse_line(": keep-alive") is None
    assert parse_sse_line("") is None
    assert parse_sse_line("data: not-json") is None


def test_parse_role_only_chunk_is_none():
    """首个 chunk 只有 role、没有 content —— 不能算一个 token。"""
    assert parse_sse_line('data: {"choices":[{"delta":{"role":"assistant"}}]}') is None


def test_summarize_tpot():
    # 首 token 10 ms，之后每 5 ms 一个，共 4 个 → TPOT = (25-10)/3 = 5
    m = summarize([10.0, 15.0, 20.0, 25.0])
    assert m["n_tokens"] == 4
    assert m["ttft_ms"] == 10.0
    assert m["tpot_ms"] == 5.0
    assert m["tok_s"] == 200.0


def test_summarize_single_token_is_fill_not_zero():
    m = summarize([12.0])
    assert m["tpot_ms"] == FILL and m["tok_s"] == FILL


def test_summarize_empty_is_fill():
    m = summarize([])
    assert m["ttft_ms"] == FILL and m["tpot_ms"] == FILL


def test_floor_ms_monotone_in_context():
    """上下文越长，单步要读的 KV 越多 → TPOT 下界只增不减。"""
    from benchmarks.smoke import predicted_floor_ms

    a = predicted_floor_ms(1.12, 128, 112.0, 272.0)
    b = predicted_floor_ms(1.12, 2048, 112.0, 272.0)
    assert b > a > 0


def test_floor_ms_4060_magnitude():
    """1.12 GiB 权重 / 272 GB/s ≈ 4.4 ms —— 数量级错了说明单位混了。"""
    from benchmarks.smoke import predicted_floor_ms

    v = predicted_floor_ms(1.12, 0, 112.0, 272.0)
    assert 3.5 < v < 5.5
