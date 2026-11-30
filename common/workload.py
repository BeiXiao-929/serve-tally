"""构造 prompt 的唯一入口。smoke 与 loadgen 必须用同一套，否则两边数字不可比。"""
from __future__ import annotations

UNIT = "The quick brown fox jumps over the lazy dog while counting tokens. "
# Qwen 系 tokenizer 实测 14 token/unit（2026-11-29 用 Qwen3-0.6B 的 tokenizer 数过）。
# 原来写 12，短 prompt 时误差被 (n-16)//12 的取整掩盖，长 prompt 会线性放大：
# prompt-len=1792 时实际生成 2072 token，加 out_len 直接顶穿 2048 上限，全部请求 400。
TOKENS_PER_UNIT = 14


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
