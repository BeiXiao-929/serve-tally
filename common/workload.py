"""common/workload.py —— 构造 prompt（单一来源）。

为什么单独抽出来
----------------
smoke（单请求）和 loadgen（并发）必须用**同一套** prompt 构造，否则两边的
TTFT 不可比——而 P1 的全部意义就是「单请求 vs 并发」的对比。

nonce 必须放在**开头**：前缀缓存按前缀哈希，追加在尾部仍会命中，
TTFT 会变成「缓存命中后的时间」，与没开缓存的那一轮根本不可比。
"""
from __future__ import annotations

UNIT = "The quick brown fox jumps over the lazy dog while counting tokens. "
TOKENS_PER_UNIT = 12   # 粗略：一个 unit 约 12 个 token，只用于近似，不追求精确


def make_prompt(approx_tokens: int, nonce: str = "") -> str:
    body = UNIT * max(1, int(approx_tokens) // TOKENS_PER_UNIT)
    return f"[{nonce}] {body}" if nonce else body
