"""benchmarks/loadgen.py —— 并发压测（P1 的主工具）。

它和 smoke 的分工
------------------
- `smoke`：单请求，回答「服务在不在快路径上」（P0 检查 2）。
- `loadgen`：并发 N，回答「同一份负载下，batch 从 1 加到 N，延迟与吞吐怎么变」。

P1 要的证据就是 `--concurrency 1,2,4,8` 跑出一条曲线：**吞吐涨得比延迟慢多少**。
两者的差，就是连续批处理真正赚到的部分（权重读取被摊薄 + 发射被合并）。

口径（写死，避免各说各话）
--------------------------
- 闭环保压：始终保持 `concurrency` 个请求在飞，共发 `--requests` 个。
- **TTFT 含排队**。要看纯 prefill，用 `--concurrency 1` 的那一行当基线，
  再看更高并发下 TTFT 的放大倍数——这个倍数就是排队成本，不另造指标。
- **goodput** 需要 SLO：默认 `TTFT ≤ 1000 ms 且 TPOT ≤ 50 ms`，
  两个条件同时满足才算「可用」。阈值可以按岗位 JD 改，但要写进结果。
- **聚合有效带宽** 见 `common/stats.effective_bw_gbps`：看形状（上升 → 平台 → 掉头），不看单点。

输出两份 CSV
-------------
- `results/load_*.csv`：逐请求（含失败的 `err`），供事后查尾延迟
- `results/loadsum_*.csv`：每个并发级一行，**就是 P1 要画的那条曲线**
"""
from __future__ import annotations

import argparse
import time
from typing import Dict, List, Optional

from benchmarks.runner import dominant_status, first_error, run_level
from common import env as envmod
from common import io, kv_budget, stats
from common import metrics as mmetrics
from common.workload import make_prompt
from serving.client import stream_chat, wait_ready


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="并发压测：延迟分位、吞吐、goodput、聚合带宽")
    ap.add_argument("--base-url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="Qwen3-0.6B")
    ap.add_argument("--model-key", default="qwen3-0.6b", choices=sorted(kv_budget.MODELS))
    ap.add_argument("--concurrency", default="1,2,4,8",
                    help="并发阶梯，逗号分隔；必须 ≤ KV 预算允许的 batch")
    ap.add_argument("--requests", type=int, default=16, help="每个并发级的请求总数")
    ap.add_argument("--prompt-len", type=int, default=128, help="近似 prompt token 数")
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=1,
                    help="每个并发级的预热轮数（不记录）：graph 捕获 / kernel 编译")
    ap.add_argument("--cache", choices=["on", "off"], default="off")
    ap.add_argument("--graph", choices=["on", "off"], default="off")
    ap.add_argument("--prompt-mode", choices=["cold", "shared"], default="cold",
                    help="cold=每请求唯一前缀（命中率恒 0，测 graph 的净收益）；"
                         "shared=整批共用长前缀（有命中，测缓存的收益）")
    ap.add_argument("--slo-ttft", type=float, default=1000.0, help="goodput 的 TTFT 阈值 ms")
    ap.add_argument("--slo-tpot", type=float, default=50.0, help="goodput 的 TPOT 阈值 ms")
    ap.add_argument("--gpu-mem", type=float, default=8.0)
    ap.add_argument("--util", type=float, default=0.85)
    ap.add_argument("--overhead", type=float, default=0.6)
    ap.add_argument("--wait", type=float, default=60.0,
                    help="等服务的秒数（0=不等）；服务刚起来时别用 0")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    levels = [int(x) for x in args.concurrency.split(",") if x.strip()]
    if not levels or min(levels) < 1:
        print("[ERROR] --concurrency 需要至少一个 ≥1 的整数")
        return 2

    cfg = f"cache={args.cache},graph={args.graph}"
    info = envmod.collect(extra={"model": args.model})
    budget = kv_budget.summarize(args.model_key, args.gpu_mem, args.util,
                                 args.overhead, prompts=(), out_len=0)
    w_gib, kv_kib = budget["weight_gib"], budget["kv_kib_per_token"]
    ctx_tokens = args.prompt_len + args.out_len

    print(f"[env] gpu={info.get('gpu')} bw={info.get('peak_bw_gbps')} "
          f"engine={info.get('engine')}/{info.get('engine_version')}")
    print(f"[cfg] {cfg}  prompt≈{args.prompt_len} out={args.out_len} "
          f"requests/level={args.requests}")
    print(f"[slo] TTFT≤{args.slo_ttft} ms 且 TPOT≤{args.slo_tpot} ms 才算 goodput")

    fit = budget["max_tokens_planned"] // ctx_tokens if ctx_tokens else 0
    for c in levels:
        if c > fit:
            print(f"[WARN] concurrency={c} 超过 KV 预算允许的 {fit} 路 —— 大概率 OOM，"
                  f"结论会是「服务挂了」而不是「性能差」")

    if args.wait > 0:
        print(f"[wait] 最多等 {args.wait:.0f}s 服务就绪 …", end="", flush=True)
        if not wait_ready(args.base_url, timeout_s=args.wait):
            print(f"\n[ERROR] 服务没就绪：{args.base_url}/v1/models\n"
                  f"        先 make serve（另一个终端），或把 --wait 调大")
            return 1
        print(" ok")

    all_rows: List[Dict[str, object]] = []
    summary: List[Dict[str, object]] = []
    tag = time.strftime("%H%M%S")

    for c in levels:
        for w in range(args.warmup):
            try:
                stream_chat(args.base_url, args.model,
                            make_prompt(args.prompt_len, nonce=f"warm-{c}-{w}"), 8)
            except Exception:
                pass                                  # 预热失败不影响正式测量
        # 每级前后各抓一次 /metrics：命中率只能用**差分**算，
        # 累计值会把这一级的信号淹在开机以来的平均值里。
        snap0 = mmetrics.snapshot(args.base_url)
        rows, wall = run_level(args.base_url, args.model, c, args.requests,
                               args.prompt_len, args.out_len, tag,
                               prompt_mode=args.prompt_mode,
                               shared_nonce=f"{tag}-sys")
        snap1 = mmetrics.snapshot(args.base_url)
        hit = mmetrics.hit_rate(snap0, snap1)
        agg = stats.aggregate(rows, wall, c, w_gib, ctx_tokens, kv_kib,
                              args.slo_ttft, args.slo_tpot, cache_hit_rate=hit)
        agg.update({"config": cfg, "prompt_tokens_approx": args.prompt_len,
                    "out_len": args.out_len, "model": args.model,
                    "prompt_mode": args.prompt_mode,
                    "status": dominant_status(rows),
                    "note": first_error(rows)})
        summary.append(agg)
        all_rows.extend(rows)
        print(f"  c={c:<3} ok={agg['ok']}/{agg['requests']}  "
              f"TTFT p50/p90={agg['ttft_p50_ms']}/{agg['ttft_p90_ms']} ms  "
              f"TPOT p50={agg['tpot_p50_ms']} ms  "
              f"{agg['tok_s']} tok/s  goodput={agg['goodput_rps']}/s  "
              f"B_eff={agg['eff_bw_gbps']} GB/s  hit={hit if hit is not None else 'N/A'}")
        if hit is None and args.prompt_mode == "shared":
            print("       [WARN] 这一轮是 shared 负载但拿不到 cache_hit_rate："
                  "「缓存的收益」这一项无法证实——先 make metrics 看 /metrics 有没有命中率指标。")
        bw = info.get("peak_bw_gbps")
        if bw and isinstance(agg["eff_bw_gbps"], (int, float)) and agg["eff_bw_gbps"] > bw * 1.05:
            agg["note"] = (f"{agg['note']}; " if agg.get("note") else "") + "eff_bw>peak"
            print(f"       [WARN] B_eff 超过峰值 {bw} GB/s —— 这个数不可信，先自查："
                  f"out_len 是否真达到、权重 GiB 是否填错、服务是不是在跑假实现")

    per_path = io.write_csv(io.result_path("load", args.out), all_rows, info,
                            extra_meta={"prompt_len_approx": args.prompt_len,
                                        "out_len": args.out_len,
                                        "cache": args.cache, "graph": args.graph,
                                        "prompt_mode": args.prompt_mode,
                                        "requests_per_level": args.requests})
    sum_path = io.write_csv(io.result_path("loadsum", args.out), summary, info,
                            extra_meta={"prompt_len_approx": args.prompt_len,
                                        "out_len": args.out_len,
                                        "cache": args.cache, "graph": args.graph,
                                        "prompt_mode": args.prompt_mode,
                                        "slo_ttft_ms": args.slo_ttft,
                                        "slo_tpot_ms": args.slo_tpot})
    print(f"\n写出 {per_path}\n     {sum_path}")

    ok_levels = [s for s in summary if s["ok"]]
    if not ok_levels:
        print("结论：全部请求失败——先查服务是否可用（make serve / curl /v1/models）。")
        return 1

    base = next((s for s in summary if s["concurrency"] == min(levels) and s["ok"]), None)
    if base and len(ok_levels) > 1:
        top = ok_levels[-1]
        try:
            c_ratio = float(top["concurrency"]) / float(base["concurrency"])
            tput = float(top["tok_s"]) / float(base["tok_s"])
            lat = float(top["e2e_p50_ms"]) / float(base["e2e_p50_ms"])
            eff = tput / c_ratio
            print(f"\n倍数关系（c={base['concurrency']} → {top['concurrency']}）："
                  f"吞吐 ×{tput:.2f}，e2e p50 ×{lat:.2f}，批处理效率 {eff * 100:.0f}%")
            if eff > 1.05:
                print("读法：效率 >100% ⇒ 数据不可信（吞吐不可能超过并发倍数）："
                      "查 n_tokens 是否把 SSE chunk 当成了 token 数、并发是否真的生效、"
                      "是不是在跑假实现/缓存命中。")
            elif eff >= 0.8:
                print("读法：接近线性 ⇒ 固定开销（权重读取 + 发射）基本被摊掉了，这是真批处理。")
            elif eff >= 0.4:
                print("读法：有收益但有损失 ⇒ 每步变慢（attention 随 batch 增长、KV 读取占带宽），"
                      "损失多少就写在 e2e 的那个倍数里。")
            else:
                print("读法：收益很小 ⇒ 吞吐没跟上并发，多半只是在排队："
                      "查 GPU 是否被喂饱、是否 OOM 后降级、SLO 是否已经全线超限。")
        except (TypeError, ValueError, ZeroDivisionError):
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
