"""benchmarks/matrix.py —— prompt × batch 矩阵（P2 的主工具）。

要回答的问题
------------
「prefill 和 decode 的瓶颈分别是什么，batch 变大时瓶颈怎么迁移。」

做法是**先算再测**：`common/kv_budget` 已经给出这台机器能装多少 token，
所以矩阵不是「把 batch 从 1 试到 32」，而是「在预算允许的格子里逐格测，
装不下的格子显式写原因」。这样得到的表里没有「空缺」，只有「有数据」和「有理由」。

四种格子状态
------------
| status | 含义 | 后面怎么处理 |
|---|---|---|
| `ok` | 正常出数 | 进曲线 |
| `oom` | 显存不够 | 同一 prompt 更大的 batch 直接跳过（`skipped_after_oom`） |
| `rejected` | 服务端拒绝（超 max-num-seqs / 上下文超限） | 换参数能救，但本格保留证据 |
| `skipped_budget` | 预算表就算不下，压根没试 | 写清 `need > cap`，不是漏跑 |

`conn` 是例外：连不上说明服务死了，整轮立刻中止——继续跑只会产出一堆假数据。

输出
----
`results/matrix_*.csv`：一格一行，列与 `loadsum` 同源（统计口径只有一套）。
"""
from __future__ import annotations

import argparse
import time
from typing import Dict, List, Optional

from benchmarks.runner import (dominant_status, empty_summary, first_error,
                               run_level)
from common import env as envmod
from common import io, kv_budget, stats
from common import metrics as mmetrics
from common.workload import make_prompt
from serving.client import stream_chat, wait_ready

def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


SHORT = {"ok": "ok", "oom": "OOM", "rejected": "REJ",
         "skipped_budget": "BUD", "skipped_after_oom": "SKP", "conn": "CONN"}


def cell(base_url: str, model: str, prompt: int, out_len: int, batch: int,
         requests: int, warmup: int, tag: str) -> Dict[str, object]:
    """跑一格：返回逐请求行 + 墙钟。预热不记录。"""
    for w in range(warmup):
        try:
            stream_chat(base_url, model, make_prompt(prompt, nonce=f"w-{prompt}-{batch}-{w}"), 8)
        except Exception:
            pass
    return run_level(base_url, model, batch, max(requests, batch),
                     prompt, out_len, f"{tag}-p{prompt}-b{batch}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="prompt × batch 矩阵：瓶颈随负载往哪迁")
    ap.add_argument("--base-url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="Qwen3-0.6B")
    ap.add_argument("--model-key", default="qwen3-0.6b", choices=sorted(kv_budget.MODELS))
    ap.add_argument("--prompts", default="128,512,2048")
    ap.add_argument("--batches", default="1,2,4,8,16,32")
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument("--requests", type=int, default=8,
                    help="每格请求数；会被抬到至少等于 batch（否则测不到该并发）")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--cache", choices=["on", "off"], default="off")
    ap.add_argument("--graph", choices=["on", "off"], default="off")
    ap.add_argument("--slo-ttft", type=float, default=1000.0)
    ap.add_argument("--slo-tpot", type=float, default=50.0)
    ap.add_argument("--gpu-mem", type=float, default=8.0)
    ap.add_argument("--util", type=float, default=0.85)
    ap.add_argument("--overhead", type=float, default=0.6)
    ap.add_argument("--wait", type=float, default=60.0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    prompts = [int(x) for x in args.prompts.split(",") if x.strip()]
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    if not prompts or not batches:
        print("[ERROR] --prompts / --batches 不能为空")
        return 2

    cfg = f"cache={args.cache},graph={args.graph}"
    info = envmod.collect(extra={"model": args.model})
    budget = kv_budget.summarize(args.model_key, args.gpu_mem, args.util,
                                 args.overhead, prompts=tuple(prompts),
                                 out_len=args.out_len)
    cap = budget["max_tokens_planned"]
    w_gib, kv_kib = budget["weight_gib"], budget["kv_kib_per_token"]

    print(f"[env] gpu={info.get('gpu')} bw={info.get('peak_bw_gbps')} "
          f"ridge={info.get('ridge')} engine={info.get('engine')}/{info.get('engine_version')}")
    print(f"[cfg] {cfg}  out={args.out_len}  requests/cell={args.requests}")
    print(f"[budget] KV {budget['kv_budget_gib']} GiB ⇒ 规划上限 {cap} token "
          f"（每 token {kv_kib} KiB，权重 {w_gib:.2f} GiB）")

    if args.wait > 0:
        print(f"[wait] 最多等 {args.wait:.0f}s 服务就绪 …", end="", flush=True)
        if not wait_ready(args.base_url, timeout_s=args.wait):
            print(f"\n[ERROR] 服务没就绪：{args.base_url}/v1/models")
            return 1
        print(" ok")

    rows_all: List[Dict[str, object]] = []
    summary: List[Dict[str, object]] = []
    tag = time.strftime("%H%M%S")
    oom_at: Dict[int, int] = {}

    for p in prompts:
        for b in batches:
            need = b * (p + args.out_len)
            base_meta = {"config": cfg, "prompt": p, "out_len": args.out_len,
                         "model": args.model, "concurrency": b}

            if need > cap:
                row = empty_summary("skipped_budget", f"need {need} > cap {cap}", b, 0)
                row.update(base_meta)
                summary.append(row)
                continue
            if p in oom_at and b > oom_at[p]:
                row = empty_summary("skipped_after_oom",
                                    f"batch {oom_at[p]} 已 OOM", b, 0)
                row.update(base_meta)
                summary.append(row)
                continue

            snap0 = mmetrics.snapshot(args.base_url)
            reqs, wall = cell(args.base_url, args.model, p, args.out_len, b,
                              args.requests, args.warmup, tag)
            snap1 = mmetrics.snapshot(args.base_url)
            ctx = p + args.out_len
            agg = stats.aggregate(reqs, wall, b, w_gib, ctx, kv_kib,
                                  args.slo_ttft, args.slo_tpot,
                                  cache_hit_rate=mmetrics.hit_rate(snap0, snap1))
            agg.update(base_meta)
            agg["status"] = dominant_status(reqs)
            agg["note"] = first_error(reqs)
            agg["oom"] = agg["status"] == "oom"
            if agg["oom"]:
                oom_at[p] = b
            summary.append(agg)
            rows_all.extend(reqs)

            if agg["status"] == "conn":
                print(f"\n[ABORT] p={p} b={b} 连不上服务：{agg['note']}\n"
                      f"        服务已挂，继续跑只会得到假数据。已写出一部分结果。")
                _write(rows_all, summary, info, args, cfg, cap)
                return 1
            print(f"  p={p:<5} b={b:<3} {agg['status']:<6} "
                  f"TTFT p50={agg['ttft_p50_ms']:<8} TPOT p50={agg['tpot_p50_ms']:<8} "
                  f"{agg['tok_s']} tok/s  B_eff={agg['eff_bw_gbps']}  "
                  f"goodput={agg['goodput_rps']}/s")

    path = _write(rows_all, summary, info, args, cfg, cap)
    _grid(summary, prompts, batches)
    _bend(summary, prompts)
    print(f"\n写出 {path}")
    return 0


def _write(rows_all, summary, info, args, cfg, cap) -> str:
    per_path = io.write_csv(io.result_path("matrixcell", args.out), rows_all, info,
                            extra_meta={"out_len": args.out_len, "cache": args.cache,
                                        "graph": args.graph, "token_cap": cap})
    sum_path = io.write_csv(io.result_path("matrix", args.out), summary, info,
                            extra_meta={"out_len": args.out_len, "cache": args.cache,
                                        "graph": args.graph, "token_cap": cap,
                                        "slo_ttft_ms": args.slo_ttft,
                                        "slo_tpot_ms": args.slo_tpot})
    return f"{sum_path}（逐请求：{per_path}）"


def _grid(summary: List[Dict[str, object]], prompts: List[int], batches: List[int]) -> None:
    """把矩阵打成一张表：单元格是 tok/s，非 ok 的格子写状态码。"""
    idx = {(r["prompt"], r["concurrency"]): r for r in summary}
    head = "prompt\\batch" + "".join(f"{b:>9}" for b in batches)
    print("\n" + head)
    print("-" * len(head))
    for p in prompts:
        cells = []
        for b in batches:
            r = idx.get((p, b))
            if not r or r["status"] != "ok":
                cells.append(f"{SHORT.get(str(r['status']), '?'):>9}" if r else f"{'-':>9}")
            else:
                cells.append(f"{_num(r['tok_s']):>9.1f}")
        print(f"{p:>12}" + "".join(cells))
    print("\n单位：tok/s。BUD=超预算没测，OOM=显存不够，SKP=同一 prompt 更小 batch 已 OOM，"
          "REJ=服务端拒绝")


def _bend(summary: List[Dict[str, object]], prompts: List[int]) -> None:
    """指出每个 prompt 的「饱和点」：B_eff 停止上升的第一个 batch。"""
    print("\n饱和点（B_eff 相对上一个 ok 格子涨不到 5% 的第一个 batch）：")
    for p in prompts:
        seq = [r for r in summary if r["prompt"] == p and r["status"] == "ok"]
        seq.sort(key=lambda r: r["concurrency"])
        if len(seq) < 2:
            print(f"  p={p:<5} 数据不足（{len(seq)} 个 ok 格子）")
            continue
        prev = None
        bend = None
        for r in seq:
            cur = r["eff_bw_gbps"]
            if not isinstance(cur, (int, float)):
                continue
            if prev is not None and isinstance(prev[1], (int, float)):
                if cur < prev[1] * 1.05:
                    bend = r["concurrency"]
                    break
            prev = (r["concurrency"], cur)
        peak = max(seq, key=lambda r: _num(r["tok_s"]))
        print(f"  p={p:<5} 吞吐峰值在 b={peak['concurrency']}（{peak['tok_s']} tok/s）"
              f"，带宽饱和点 ≈ b={bend if bend else '未出现'}")


if __name__ == "__main__":
    raise SystemExit(main())
