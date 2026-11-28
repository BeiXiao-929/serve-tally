"""common/workload.py —— 构造 prompt（单一来源）。

为什么单独抽出来
----------------
smoke（单请求）和 loadgen（并发）必须用**同一套** prompt 构造，否则两边的
TTFT 不可比——而 P1 的全部意义就是「单请求 vs 并发」的对比。

两种负载，对应两个不同的问题
----------------------------
- **cold（默认）**：每个请求带唯一 nonce，且 nonce 放在**开头**。
  前缀缓存按前缀哈希，追加在尾部仍会命中；nonce 放前面才是真冷启动。
  这一种测的是「没有前缀复用时的 TPOT」，于是基线与生产两轮的 TTFT 差异
  只能来自 graph，不能来自缓存——归因因此是干净的。
- **shared（`make_shared_prompt`）**：一批请求共用同一段长前缀（模拟固定
  system prompt / few-shot），只有尾部不同。这一种才有前缀命中，
  才能量出「缓存到底省了多少 TTFT」。

只用 cold 会得出「前缀缓存没有收益」的错误结论（unique nonce 让命中率恒为 0）；
只用 shared 又会让两套配置的差异混着 graph 与 cache 两笔账。
P1 的归因需要两者各跑一遍，且 `cache_hit_rate` 列必须能证实「这一轮确实命中了」。
"""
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
