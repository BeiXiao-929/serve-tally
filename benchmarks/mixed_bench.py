"""混合长短请求并发压测：量化 Prefill 抢占 Decode 尾延迟与 Chunked Prefill 帕累托权衡。"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

from benchmarks.runner import classify, dominant_status, first_error
from common import env as envmod
from common import io, kv_budget, stats
from common import metrics as mmetrics
from common.workload import make_mixed_workload, make_prompt
from serving.client import stream_chat, wait_ready


def run_mixed_once(base_url: str, model: str, concurrency: int,
                   items: List[dict]) -> tuple[List[Dict[str, object]], float]:
    """按固定并发度发送混合长短请求，保留每请求的 kind(short/long) 标签。"""
    rows: List[Dict[str, object]] = []

    def one(item: dict) -> None:
        row: Dict[str, object] = {
            "concurrency": concurrency,
            "idx": item["idx"],
            "kind": item["kind"],
            "prompt_tokens_approx": item["prompt_tokens_approx"],
            "ok": True,
            "err": "",
            "status": "ok",
        }
        try:
            m = stream_chat(base_url, model, item["prompt"], item["out_len"])
            row.update({
                "n_tokens": m["n_tokens"],
                "ttft_ms": m["ttft_ms"],
                "tpot_ms": m["tpot_ms"],
                "e2e_ms": m.get("wall_ms", io.FILL),
            })
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"[:200]
            row.update({
                "ok": False, "err": err, "status": classify(err),
                "n_tokens": 0, "ttft_ms": io.FILL,
                "tpot_ms": io.FILL, "e2e_ms": io.FILL,
            })
        rows.append(row)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        for it in items:
            pool.submit(one, it)
    wall = time.perf_counter() - t0
    rows.sort(key=lambda r: int(r["idx"]))
    return rows, wall


def summarize_mixed(rows: List[Dict[str, object]], wall_s: float,
                    concurrency: int, weight_gib: float,
                    avg_ctx: int, kv_kib: float,
                    slo_ttft: float, slo_tpot: float,
                    cache_hit_rate: object, config: str,
                    max_batched_tokens: str, model: str) -> Dict[str, object]:
    """汇总总体指标 + short/long 分组尾延迟，直接服务于 Chunked Prefill 权衡图。"""
    agg = stats.aggregate(rows, wall_s, concurrency, weight_gib, avg_ctx,
                          kv_kib, slo_ttft, slo_tpot,
                          cache_hit_rate=cache_hit_rate)
    agg.update({
        "config": config,
        "max_batched_tokens": max_batched_tokens,
        "model": model,
        "status": dominant_status(rows),
        "note": first_error(rows),
    })

    for kind in ("short", "long"):
        sub = [r for r in rows if r.get("kind") == kind and r.get("ok")]
        ttft = [r["ttft_ms"] for r in sub if isinstance(r.get("ttft_ms"), (int, float))]
        tpot = [r["tpot_ms"] for r in sub if isinstance(r.get("tpot_ms"), (int, float))]
        t_p = stats.pcts(ttft)
        d_p = stats.pcts(tpot)
        agg[f"{kind}_ok"] = len(sub)
        agg[f"{kind}_ttft_p50_ms"] = t_p["p50"]
        agg[f"{kind}_ttft_p99_ms"] = t_p["p99"]
        agg[f"{kind}_tpot_p50_ms"] = d_p["p50"]
        agg[f"{kind}_tpot_p99_ms"] = d_p["p99"]
    return agg


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="混合长短请求并发压测（Chunked Prefill 调优）")
    ap.add_argument("--base-url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="Qwen3-0.6B")
    ap.add_argument("--model-key", default="qwen3-0.6b", choices=sorted(kv_budget.MODELS))
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--requests", type=int, default=24)
    ap.add_argument("--short-len", type=int, default=128)
    ap.add_argument("--long-len", type=int, default=1536)
    ap.add_argument("--long-ratio", type=float, default=0.25)
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--cache", choices=["on", "off"], default="on")
    ap.add_argument("--graph", choices=["on", "off"], default="on")
    ap.add_argument("--max-batched-tokens", default="default",
                    help="记录本轮服务端的 max_num_batched_tokens 设置，用于帕累托对照")
    ap.add_argument("--slo-ttft", type=float, default=1000.0)
    ap.add_argument("--slo-tpot", type=float, default=50.0)
    ap.add_argument("--wait", type=float, default=60.0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    cfg = f"cache={args.cache},graph={args.graph}"
    info = envmod.collect(extra={"model": args.model})
    shape = kv_budget.MODELS[args.model_key]
    w_gib = shape.weight_gib(2)
    kv_kib = shape.kv_bytes_per_token(2) / 1024

    if args.wait > 0 and not wait_ready(args.base_url, timeout_s=args.wait):
        print(f"[ERROR] 服务未就绪：{args.base_url}/v1/models")
        return 1

    for w in range(args.warmup):
        try:
            stream_chat(args.base_url, args.model,
                        make_prompt(args.short_len, nonce=f"mix-warm-{w}"), 8)
        except Exception:
            pass

    tag = time.strftime("%H%M%S")
    items = make_mixed_workload(args.requests, args.short_len, args.long_len,
                                args.long_ratio, tag=tag)
    for it in items:
        it["out_len"] = args.out_len

    snap0 = mmetrics.snapshot(args.base_url)
    rows, wall = run_mixed_once(args.base_url, args.model, args.concurrency, items)
    snap1 = mmetrics.snapshot(args.base_url)
    hit = mmetrics.hit_rate(snap0, snap1)

    avg_ctx = round(sum(x["prompt_tokens_approx"] for x in items) / len(items)) + args.out_len
    summary = summarize_mixed(rows, wall, args.concurrency, w_gib, avg_ctx,
                              kv_kib, args.slo_ttft, args.slo_tpot, hit,
                              cfg, str(args.max_batched_tokens), args.model)

    meta = {
        "short_len": args.short_len,
        "long_len": args.long_len,
        "long_ratio": args.long_ratio,
        "out_len": args.out_len,
        "cache": args.cache,
        "graph": args.graph,
        "max_batched_tokens": args.max_batched_tokens,
        "slo_ttft_ms": args.slo_ttft,
        "slo_tpot_ms": args.slo_tpot,
    }
    per_path = io.write_csv(io.result_path("mixed", args.out), rows, info, extra_meta=meta)
    sum_path = io.write_csv(io.result_path("mixedsum", args.out), [summary], info, extra_meta=meta)

    print(f"[mixed] c={args.concurrency} mbt={args.max_batched_tokens} "
          f"short_tpot_p99={summary['short_tpot_p99_ms']}ms "
          f"long_ttft_p99={summary['long_ttft_p99_ms']}ms "
          f"tok_s={summary['tok_s']} goodput={summary['goodput_rps']}/s")
    print(f"[out] {sum_path}（明细：{per_path}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
