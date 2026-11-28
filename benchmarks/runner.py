"""benchmarks/runner.py —— 跑一个「并发级」，并给失败分类。

为什么单独一个模块
------------------
`loadgen`（一维：并发阶梯）和 `matrix`（二维：prompt × batch）跑的是**同一件事**，
只是遍历方式不同。这段逻辑如果各写一份，两边的统计口径迟早会分叉——
上一轮 kernel 仓库就是栽在「同一张表混了两轮数据」上。

失败分类（决定 matrix 怎么继续跑）
----------------------------------
- `oom`      ：显存不够。同一 prompt 的更大 batch 必然也 OOM，可以直接跳过。
- `rejected` ：服务端拒绝（超过 max-num-seqs / 上下文超限）。换参数能救，但本格要记下来。
- `conn`     ：连不上。服务挂了，整轮没有继续的意义。
- `other`    ：其它，原样保留错误文本，不做猜测。
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

from common import io
from common.workload import make_prompt, make_shared_prompt
from serving.client import stream_chat

OOM_RE = re.compile(r"out of memory|OutOfMemory|OOM|CUDA error: out of memory", re.I)
REJECT_RE = re.compile(r"HTTP 4\d\d|too large|exceed|maximum|max_num_seqs|context length", re.I)
CONN_RE = re.compile(r"URLError|Connection|refused|timed out|Timeout", re.I)


def classify(err: str) -> str:
    if OOM_RE.search(err):
        return "oom"
    if CONN_RE.search(err):
        return "conn"
    if REJECT_RE.search(err):
        return "rejected"
    return "other"


def run_level(base_url: str, model: str, concurrency: int, total: int,
              prompt_tokens: int, out_len: int, tag: str,
              prompt_mode: str = "cold", shared_nonce: str = "") -> Tuple[List[Dict[str, object]], float]:
    """保持 concurrency 个请求在飞，共发 total 个。返回（逐请求行, 墙钟秒）。

    `prompt_mode`：
    - `cold`（默认）：每请求唯一 nonce 且在开头 → 前缀命中率恒为 0。
      这一种测「没有前缀复用」，两套配置的差异只能来自 graph。
    - `shared`：整批共用一段长前缀，只有尾部不同 → 能命中。
      这一种才量得出「缓存省了多少 TTFT」，命中率由调用方从 `/metrics` 取。
    """
    rows: List[Dict[str, object]] = []

    def prompt_for(idx: int) -> str:
        if prompt_mode == "shared":
            return make_shared_prompt(prompt_tokens, shared_nonce or f"{tag}-sys",
                                      tail=f"c{concurrency}-r{idx}")
        return make_prompt(prompt_tokens, nonce=f"{tag}-c{concurrency}-r{idx}")

    def one(idx: int) -> None:
        prompt = prompt_for(idx)
        row: Dict[str, object] = {"concurrency": concurrency, "idx": idx,
                                  "ok": True, "err": "", "status": "ok"}
        try:
            m = stream_chat(base_url, model, prompt, out_len)
            row.update({
                "n_tokens": m["n_tokens"],
                "ttft_ms": m["ttft_ms"],
                "tpot_ms": m["tpot_ms"],
                "e2e_ms": m.get("wall_ms", io.FILL),
            })
        except Exception as exc:                      # 单请求失败不许打断整轮
            err = f"{type(exc).__name__}: {exc}"[:200]
            row.update({"ok": False, "err": err, "status": classify(err),
                        "n_tokens": 0, "ttft_ms": io.FILL,
                        "tpot_ms": io.FILL, "e2e_ms": io.FILL})
        rows.append(row)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        for i in range(total):
            pool.submit(one, i)
    wall = time.perf_counter() - t0
    return rows, wall


def dominant_status(rows: List[Dict[str, object]]) -> str:
    """一组请求的总体状态：全成功 → ok；否则取第一个非 ok 的状态。"""
    if not rows:
        return "empty"
    for r in rows:
        if not r.get("ok"):
            return str(r.get("status") or "other")
    return "ok"


def first_error(rows: List[Dict[str, object]]) -> str:
    for r in rows:
        if not r.get("ok"):
            return str(r.get("err") or "")[:160]
    return ""


def empty_summary(status: str, note: str, concurrency: int, total: int) -> Dict[str, object]:
    """没跑/跳过的一格也要有行：留空 + 写原因，比缺行好查。"""
    out: Dict[str, object] = {
        "concurrency": concurrency, "requests": total, "ok": 0, "err": total,
        "wall_s": io.FILL, "n_tokens": 0, "tok_s": io.FILL,
        "goodput_rps": io.FILL, "eff_bw_gbps": io.FILL, "cache_hit_rate": io.FILL,
        "status": status, "note": note, "oom": False,
    }
    for name in ("ttft", "tpot", "e2e"):
        for q in (50, 90, 99):
            out[f"{name}_p{q}_ms"] = io.FILL
    return out

