"""并发压测：batch 1→N，看吞吐涨得比延迟慢多少。
差额就是连续批处理真正赚到的（权重读取摊薄 + 发射合并）"""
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
    # V1 与 V0 的调度器、backend 都不同（fp8 KV 只能跑 V0）。同 prompt 长度下
    # 两种引擎的轮次不能进同一张对比表，所以采集时就把版本记下来
    ap.add_argument("--engine-variant", choices=["v1", "v0"], default="v1",
                    help="服务端使用的引擎（VLLM_USE_V1=0 跑的算 v0）")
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
                                        "engine_variant": args.engine_variant,
                                        "prompt_mode": args.prompt_mode,
                                        "requests_per_level": args.requests})
    sum_path = io.write_csv(io.result_path("loadsum", args.out), summary, info,
                            extra_meta={"prompt_len_approx": args.prompt_len,
                                        "out_len": args.out_len,
                                        "cache": args.cache, "graph": args.graph,
                                        "engine_variant": args.engine_variant,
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
            # eager 下每步 150+ 次发射的开销按 batch 摊薄，单请求吞吐会随并发上升，
            # 于是总吞吐可以超线性——2026-11-29 实测 c=8/c=1 达到 1.20× 并发倍数；
            # graph 下发射已消除、只剩访存，效率才该贴着 100%。两种模式不能用同一条线。
            over = 1.25 if args.graph == "off" else 1.05
            if eff > over:
                print(f"读法：效率 {eff * 100:.0f}% 超出该模式的合理上限（graph={args.graph}，"
                      f"上限 {over * 100:.0f}%）⇒ 数据可疑：查 n_tokens 是否把 SSE chunk "
                      f"当成了 token 数、并发是否真的生效、是不是在跑假实现/缓存命中。")
            elif eff > 1.05:
                print("读法：效率略超 100% ⇒ eager 下正常：每步发射开销按 batch 摊薄，"
                      "并发越高单请求越快。这一项不能当「数据不可信」，"
                      "但要和 graph=on 的同一刻度对比才说明问题。")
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
