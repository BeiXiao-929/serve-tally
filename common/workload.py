"""构造 prompt 的唯一入口。smoke 与 loadgen 必须用同一套，否则两边数字不可比。"""
from __future__ import annotations

UNIT = "The quick brown fox jumps over the lazy dog while counting tokens. "
TOKENS_PER_UNIT = 12   # 粗略：一个 unit 约 12 个 token，只用于近似，不追求精确


def make_prompt(approx_tokens: int, nonce: str = "") -> str:
    """cold 负载：nonce 在最前面，保证前缀不命中。"""
    body = UNIT * max(1, int(approx_tokens) // TOKENS_PER_UNIT)
    return f"[{nonce}] {body}" if nonce else body


def make_shared_prompt(approx_tokens: int, shared_nonce: str, tail: str,
                       tail_tokens: int = 16) -> str:
    """shared 负载：长前缀（可命中）+ 短尾巴（每请求不同）。

    `shared_nonce` 在开头，但它**在一批请求里是同一个值**——所以前缀复用成立，
    而不同批次之间仍然彼此隔离（换一轮就换一个 shared_nonce）。
    """
    shared = UNIT * max(1, (int(approx_tokens) - int(tail_tokens)) // TOKENS_PER_UNIT)
    return f"[{shared_nonce}] {shared} <req id={tail}>"
