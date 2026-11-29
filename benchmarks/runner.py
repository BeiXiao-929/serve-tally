"""跑一个并发级 + 失败分类。loadgen 与 matrix 共用这一层，别各写一份。"""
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
    """跑一个并发级：保持 concurrency 个在飞，共发 total 个。
    cold 每请求唯一 nonce → 命中率恒 0，差异只能来自 graph
    shared 共用长前缀 → 才量得出缓存省了多少 TTFT"""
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

