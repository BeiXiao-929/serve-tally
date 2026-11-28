"""benchmarks/smoke.py —— P0 的关键验证 B：单请求 TPOT 是否落在物理量级。

判据（不是「看起来正常」）
--------------------------
decode 单步必须至少把权重读一遍，所以
    TPOT ≥ 权重字节 ÷ 带宽
把这条下界算出来，再和实测比：
- 实测 / 下界 ∈ [0.6, 2.0] → 量级对得上（比值 < 1 说明有缓存或权重更小，要查）
- 比值 > 2 → 服务不在快路径上（eager / 没插 kernel / 精度更高 / 有排队），先修再往下

这一步过不了，后面 batch 扫描全是白测——所以放在 P0，不放 P2。

配置纪律
--------
每行都带 `config=cache=?,graph=?` 列：基线与生产两套配置的 TPOT **不能混着比**。
生产配置（graph on）的 TPOT 会更低，因为它把每步的 launch 开销消掉了——
这正是 P1 要量化的那一项，所以两轮都要留档。

但 `config` 列是**客户端自称**的：客户端探不到服务端真实启了哪些开关。
所以这里额外做一道能查的：

- 从 `/metrics` 读一次命中率写进每一行（`cache_hit_rate`）。
  cold 负载（nonce 在开头）下这个数必须接近 0；如果 `--cache on` 却读到 >0.5，
  说明 nonce 没起作用、TTFT 已经是「命中后的时间」，这一轮的 TTFT 不可用。
- `--cache on` / `--graph on` 时**必须**拿得到 `/metrics`，拿不到直接非 0 退出：
  否则「服务端确实是生产配置」这句话没有任何证据，CSV 里那列就是自说自话。
"""
from __future__ import annotations

import argparse
from typing import Dict, List, Optional

from common import env as envmod
from common import io, kv_budget
from common import metrics as mmetrics
from common.workload import make_prompt          # 与 loadgen 共用同一套 prompt 构造
from serving.client import stream_chat, wait_ready

GIB = 1024 ** 3


def predicted_floor_ms(weight_gib: float, ctx: int, kv_kib_per_token: float,
                       bw_gbps: float) -> float:
    """单请求 decode 的 TPOT 下界：权重 + 该上下文下的 KV，一次全读。"""
    bytes_per_step = weight_gib * GIB + ctx * kv_kib_per_token * 1024
    return bytes_per_step / (bw_gbps * 1e9) * 1000.0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="单请求冒烟：TTFT / TPOT / 有效带宽")
    ap.add_argument("--base-url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="Qwen3-0.6B")
    ap.add_argument("--model-key", default="qwen3-0.6b", choices=sorted(kv_budget.MODELS))
    ap.add_argument("--prompt-len", type=int, default=128, help="近似 prompt token 数")
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1,
                    help="预热请求数（不计入结果）：CUDA Graph 首次 replay 要捕获、Triton 要编译")
    ap.add_argument("--cache", choices=["on", "off"], default="off",
                    help="服务端前缀缓存状态（只用于记录，客户端无法探测）")
    ap.add_argument("--graph", choices=["on", "off"], default="off",
                    help="服务端 CUDA Graph 状态（只用于记录）")
    ap.add_argument("--require-metrics", choices=["auto", "on", "off"], default="auto",
                    help="auto=声称 cache/graph 开启时必须拿得到 /metrics；"
                         "on=总是要求；off=不要求（此时 config 列纯属自称）")
    ap.add_argument("--wait", type=float, default=0.0,
                    help="等服务的秒数（0=不等）；刚 make serve 起来时建议给 60")
    ap.add_argument("--gpu-mem", type=float, default=8.0)
    ap.add_argument("--util", type=float, default=0.85)
    ap.add_argument("--overhead", type=float, default=0.6)
    args = ap.parse_args(argv)

    info = envmod.collect(extra={"model": args.model})
    bw = info.get("peak_bw_gbps")
    s = kv_budget.summarize(args.model_key, args.gpu_mem, args.util, args.overhead,
                            prompts=(), out_len=0)
    w_gib, kv_kib = s["weight_gib"], s["kv_kib_per_token"]

    cfg = f"cache={args.cache},graph={args.graph}"
    rows: List[Dict[str, object]] = []
    print(f"[env] gpu={info.get('gpu')} bw={bw} engine={info.get('engine')}"
          f"/{info.get('engine_version')} pin={info.get('engine_pin') or '(未锁版本)'}")
    print(f"[cfg] {cfg}"
          f"{'（生产配置）' if args.cache == 'on' and args.graph == 'on' else '（基线/混合）'}"
          f"  warmup={args.warmup}")
    print("      以上是**本地记录值**，客户端探不到服务端真实配置——"
          "必须与启动服务时的 CACHE/GRAPH 一致，否则这份 CSV 会骗人。")

    if args.wait > 0:
        print(f"[wait] 最多等 {args.wait:.0f}s 服务就绪 …", end="", flush=True)
        if not wait_ready(args.base_url, timeout_s=args.wait):
            print(f"\n[ERROR] 服务没就绪：{args.base_url}/v1/models\n"
                  f"        先 make serve（另一个终端），或把 --wait 调大", flush=True)
            return 1
        print(" ok")

    # 声称开了 cache / graph 时，必须有服务端证据。没有就停——
    # 继续跑只会得到一份「config 列自说自话」的 CSV，而 TSV 里那列是要被引用的。
    strict = (args.require_metrics == "on"
              or (args.require_metrics == "auto"
                  and (args.cache == "on" or args.graph == "on")))
    snap0 = mmetrics.snapshot(args.base_url)
    if snap0 is None:
        if strict:
            print(f"\n[ERROR] 拿不到 {args.base_url}/metrics，但这一轮声称 "
                  f"cache={args.cache} graph={args.graph}：\n"
                  f"        「服务端真是这套配置」没有任何证据，跑出来的 TPOT 归不到具体配置上。\n"
                  f"        先 make metrics 看 /metrics 是否 200（sglang 要 --enable-metrics），\n"
                  f"        或用 --require-metrics off 显式接受「config 列纯属自称」。", flush=True)
            return 2
        print("[WARN] 拿不到 /metrics：config 列只是自称，这一轮的 cache_hit_rate 记为缺。", flush=True)
    else:
        print(f"[metrics] {mmetrics.describe(snap0)}")

    # 预热：不记录。CUDA Graph 的第一张图是捕获出来的，Triton kernel 要编译，
    # 把这一段的耗时算进去会把 TTFT 抬高一倍以上，且每轮都不一样。
    for _ in range(args.warmup):
        try:
            stream_chat(args.base_url, args.model,
                        make_prompt(args.prompt_len, nonce=f"warmup-{_}"), 8)
        except RuntimeError as exc:
            print(f"[ERROR] {exc}\n先确认服务在跑：make serve（另一个终端）", flush=True)
            return 1

    for i in range(args.repeats):
        # 每次换 nonce，且放在开头：开前缀缓存时也不能命中上一次的 prefix
        prompt = make_prompt(args.prompt_len, nonce=f"run{i}")
        try:
            m = stream_chat(args.base_url, args.model, prompt, args.out_len)
        except RuntimeError as exc:
            print(f"[ERROR] {exc}\n先确认服务在跑：make serve（另一个终端）", flush=True)
            return 1
        eff = io.FILL
        if bw and isinstance(m["tpot_ms"], float) and m["tpot_ms"] > 0:
            per_step = w_gib * GIB + (args.prompt_len + args.out_len) * kv_kib * 1024
            eff = round(per_step / (m["tpot_ms"] / 1000.0) / 1e9, 1)
        row = {
            "run": i,
            "config": cfg,
            "prompt_tokens_approx": args.prompt_len,
            "out_len": args.out_len,
            "n_tokens": m["n_tokens"],
            "ttft_ms": m["ttft_ms"],
            "tpot_ms": m["tpot_ms"],
            "tok_s": m["tok_s"],
            "eff_bw_gbps": eff,
        }
        if bw:
            floor = predicted_floor_ms(w_gib, args.prompt_len + args.out_len, kv_kib, bw)
            row["predicted_tpot_ms"] = round(floor, 3)
            row["ratio"] = (round(m["tpot_ms"] / floor, 2)
                            if isinstance(m["tpot_ms"], float) and floor > 0 else io.FILL)
            row["verdict"] = ("PASS" if isinstance(row["ratio"], float)
                              and 0.6 <= row["ratio"] <= 2.0 else "CHECK")
        else:
            row.update({"predicted_tpot_ms": io.FILL, "ratio": io.FILL, "verdict": io.FILL})
        rows.append(row)
        print(f"  run {i}: ttft={row['ttft_ms']} ms  tpot={row['tpot_ms']} ms  "
              f"tok/s={row['tok_s']}  eff_bw={row['eff_bw_gbps']}  "
              f"ratio={row['ratio']}  {row['verdict']}")

    # 整轮结束后再抓一次 /metrics：命中率只能用差分算，不能用累计值。
    hit = mmetrics.hit_rate(snap0, mmetrics.snapshot(args.base_url))
    for row in rows:
        row["cache_hit_rate"] = io.FILL if hit is None else hit
    print(f"[hit] cache_hit_rate={'N/A（拿不到 /metrics）' if hit is None else hit}")
    if hit is not None and args.cache == "on" and hit > 0.5:
        print("       ⚠️ 声称开了缓存，但 cold 负载的命中率 >0.5："
              "说明 nonce 没起作用，TTFT 已经是「命中后的时间」——这一轮 TTFT 不可用。"
              "去查 common/workload.make_prompt 的 nonce 是否还在开头。")

    path = io.write_csv(io.result_path("smoke"), rows, info,
                        extra_meta={"prompt_len_approx": args.prompt_len,
                                    "out_len": args.out_len,
                                    "repeats": args.repeats,
                                    "warmup": args.warmup,
                                    "cache": args.cache, "graph": args.graph,
                                    "metrics_ok": snap0 is not None})
    print(f"\n写出 {path}")

    verdicts = [r["verdict"] for r in rows]
    if verdicts and all(v == "PASS" for v in verdicts):
        print("结论：TPOT 与权重÷带宽同量级，服务在快路径上，可以进 P1/P2。")
        return 0
    print("结论：量级对不上（ratio 超出 [0.6, 2.0]）。先查："
          "eager 是否关掉、dtype 是否 bf16、是否开了前缀缓存、是否有别的进程占卡。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
