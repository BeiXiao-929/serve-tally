"""serving/launch.py —— 按 KV 预算拼启动命令（P0 阶段只负责「算清楚 + 拼对」）。

设计取舍
--------
不在这个文件里做进程管理（supervisor / 日志轮转 / 端口探测）——
P0 的目标只有一个：**让「起服务」这件事的每个参数都有出处**。
所以：
1. 参数从 `common.kv_budget` 算出来，不写死；
2. 默认 `--dry-run`：打印命令 + 预算 + 预测 TPOT 下界，不启动；
3. `--run` 才真正 exec；引擎没装就报清楚缺什么，而不是丢一个 ImportError。

验收标准
--------
- 任何环境下 `python -m serving.launch` 都能 exit 0 并打印完整命令（dry-run）
- `--run` 且引擎缺失时 exit 2，提示里带安装命令
- 打印的 max-num-seqs 必须 ≤ kv 预算允许的 batch（两者不一致就是 bug）
- `--cache on --graph on` 时命令里**不出现**任何 `--disable-*`（反过来的也一样）：
  开关拼反了不会报错，只会让你在不知道的情况下测了基线
"""
from __future__ import annotations

import argparse
import os
import shlex
import shutil
import sys
from typing import List, Optional

from common import env as envmod
from common import kv_budget

GIB = 1024 ** 3


def build_command(engine: str, model_path: str, model_name: str, port: int,
                  ctx: int, max_seqs: int, util: float,
                  dtype: str = "bfloat16",
                  cache: bool = False, graph: bool = False,
                  metrics: bool = True) -> List[str]:
    """拼启动命令。

    `cache` / `graph` 是两个**必须显式记录**的开关——它们直接改变 TTFT 与 TPOT：

    | 配置 | cache | graph | 用途 |
    |---|---|---|---|
    | 基线 | off | off | P0 拿干净基线；比生产配置慢，但每一项开销都还在 |
    | 生产 | on | on | P1 起对照；CUDA Graph 消掉发射、前缀缓存消掉重复 prefill |

    注意两个引擎的**开关名是反的**（一个用 `--disable-*`，一个用 `--no-*` / eager）：
    - sglang：`--disable-radix-cache` / `--disable-cuda-graph`
    - vllm：`--no-enable-prefix-caching` / `--enforce-eager`

    `metrics=True` 时给 sglang 加 `--enable-metrics`（暴露 `/metrics`）；
    vLLM 的 `/metrics` 默认就开，不需要额外参数——所以那一支没有对应开关，
    不是漏写。`tools/metrics_probe.py` 会真的去 `curl` 一遍确认，而不是相信这里。
    """
    if model_path.startswith("~"):
        # `--run` 走 os.execv，不经过 shell，`~` 不会被展开 → 引擎只会报「路径不存在」，
        # 报错离真正原因很远，所以在这里直接拦掉。
        raise SystemExit(f"model_path 不能带 ~：{model_path}（exec 不经过 shell，请用绝对路径）")
    if engine == "sglang":
        cmd = [
            sys.executable, "-m", "sglang.launch_server",
            "--model-path", model_path,
            "--served-model-name", model_name,
            "--host", "127.0.0.1", "--port", str(port),
            "--context-length", str(ctx),
            "--max-running-requests", str(max_seqs),
            "--mem-fraction-static", f"{util}",
            "--dtype", dtype,
        ]
        if not cache:
            cmd.append("--disable-radix-cache")
        if not graph:
            cmd.append("--disable-cuda-graph")
        if metrics:
            cmd.append("--enable-metrics")     # 暴露 /metrics，供 tools/metrics_probe.py 采样
        return cmd
    if engine == "vllm":
        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", model_path,
            "--served-model-name", model_name,
            "--host", "127.0.0.1", "--port", str(port),
            "--max-model-len", str(ctx),
            "--max-num-seqs", str(max_seqs),
            "--gpu-memory-utilization", f"{util}",
            "--dtype", dtype,
        ]
        if not cache:
            cmd.append("--no-enable-prefix-caching")
        if not graph:
            cmd.append("--enforce-eager")
        return cmd
    raise SystemExit(f"未知引擎 {engine}（可选 sglang / vllm）")


def config_label(cache: bool, graph: bool) -> str:
    if cache and graph:
        return "生产配置（radix cache ON + CUDA Graph ON）"
    if not cache and not graph:
        return "基线配置（cache OFF + graph OFF）"
    return f"混合配置（cache {'ON' if cache else 'OFF'} + graph {'ON' if graph else 'OFF'}）"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="按 KV 预算启动推理服务")
    ap.add_argument("--model-key", default="qwen3-0.6b", choices=sorted(kv_budget.MODELS))
    ap.add_argument("--model-path", default=os.environ.get("MODEL_PATH", ""),
                    help="权重目录；默认取环境变量 MODEL_PATH")
    ap.add_argument("--model-name", default="Qwen3-0.6B", help="服务对外暴露的模型名")
    ap.add_argument("--engine", default="auto", choices=["auto", "sglang", "vllm"])
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--ctx", type=int, default=2048, help="max context / model len")
    ap.add_argument("--max-seqs", type=int, default=8, help="并发上限（≤ 预算允许的 batch）")
    ap.add_argument("--gpu-mem", type=float, default=8.0, help="显存 GiB")
    ap.add_argument("--util", type=float, default=0.85)
    ap.add_argument("--overhead", type=float, default=0.6, help="权重之外的固定开销 GiB")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--cache", choices=["on", "off"], default="off",
                    help="前缀缓存：off=基线（干净但不生产），on=生产配置")
    ap.add_argument("--graph", choices=["on", "off"], default="off",
                    help="CUDA Graph：off=基线，on=生产配置")
    ap.add_argument("--metrics", choices=["on", "off"], default="on",
                    help="暴露 /metrics（sglang 加 --enable-metrics；vllm 默认就开）")
    ap.add_argument("--run", action="store_true", help="真正启动（默认只打印）")
    args = ap.parse_args(argv)

    cache = args.cache == "on"
    graph = args.graph == "on"
    metrics = args.metrics == "on"

    info = envmod.collect(extra={"model": args.model_key})
    gpu = info.get("gpu") or "unknown"
    bw = info.get("peak_bw_gbps")

    s = kv_budget.summarize(
        model_key=args.model_key, gpu_mem_gib=args.gpu_mem, util=args.util,
        overhead_gib=args.overhead, dtype_bytes=2 if args.dtype != "float16" else 2,
        prompts=(args.ctx,), out_len=0,
    )
    cap = s["max_tokens_planned"]
    per_seq = args.ctx
    fit_batch = cap // per_seq if per_seq else 0
    w_gib = s["weight_gib"]

    print(f"[env] gpu={gpu} bw={bw} GB/s ridge={info.get('ridge')} "
          f"torch={info.get('torch')} engine={info.get('engine')}")
    print(f"[kv ] {s['model']} 每 token {s['kv_kib_per_token']} KiB，"
          f"预算 {s['kv_budget_gib']} GiB ⇒ 可容 {s['max_tokens_hard']} token，"
          f"规划 {cap}（含安全系数）")
    print(f"[cap] ctx={args.ctx} ⇒ 预算内最多 {fit_batch} 路并发；"
          f"--max-seqs {args.max_seqs} "
          f"{'OK' if args.max_seqs <= fit_batch else '⚠️ 超过预算，先调小'}")
    if bw:
        floor = w_gib * GIB / (bw * 1e9) * 1000
        print(f"[预] decode 的 TPOT 下界 = 权重 {w_gib:.2f} GiB ÷ {bw} GB/s ≈ {floor:.2f} ms/token"
              f"（单请求、短上下文；实测应略高于它）")
    else:
        print("[预] 规格表里没有这张卡 → 不预测 TPOT（不用相近型号代替）")

    engine = args.engine
    if engine == "auto":
        found, _ = envmod.engine_info()
        engine = found or "sglang"

    model_path = os.path.expanduser(args.model_path or f"~/models/{args.model_name}")
    cmd = build_command(engine, model_path, args.model_name, args.port,
                        args.ctx, args.max_seqs, args.util, args.dtype,
                        cache=cache, graph=graph, metrics=metrics)

    print(f"\n[cfg] cache={'on' if cache else 'off'} graph={'on' if graph else 'off'}"
          f" metrics={'on' if metrics else 'off'} → {config_label(cache, graph)}")
    if cache:
        print("      注意：前缀缓存打开后，**重复 prompt 的第 2 次请求 TTFT 会失真**——"
              "冒烟与压测必须换 nonce（benchmarks/smoke.py 已默认加）。")
    if not graph:
        print("      注意：graph 关掉时 TPOT 里含每步的 launch 开销；"
              "这正好是 P1 要对比的那一项。")
    print("\n[cmd] " + " ".join(shlex.quote(c) for c in cmd))
    print(f"\n提示：当前是{config_label(cache, graph)}。"
          f"基线（PROD=0）与生产（PROD=1）两套都要测，否则说不清「哪些开销被引擎吃掉了」。")

    if not args.run:
        print("\n（dry-run；加 --run 才真正启动）")
        return 0

    installed, version = (None, None)
    if engine == "sglang":
        installed, version = "sglang", envmod._pkg_version("sglang")
    elif engine == "vllm":
        installed, version = "vllm", envmod._pkg_version("vllm")
    if not version:
        print(f"\n[ERROR] 当前 venv 里没有 {engine}。安装（示例，版本按官方要求锁）：\n"
              f"  pip install \"sglang[all]\"      # 或 pip install vllm\n"
              f"注意：必须装在独立 venv，不要动 kernels 仓库的 torch 2.4.1 环境。",
              file=sys.stderr)
        return 2
    if not os.path.exists(os.path.expanduser(model_path)):
        print(f"\n[ERROR] 权重目录不存在：{model_path}\n"
              f"  export MODEL_PATH=/path/to/Qwen3-0.6B  或 --model-path 指定",
              file=sys.stderr)
        return 2

    print(f"\n[run] {engine} {version}，Ctrl-C 结束")
    os.execv(sys.executable, cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
