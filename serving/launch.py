"""按 KV 预算拼启动命令。默认 dry-run，--run 才 exec。"""
from __future__ import annotations

import argparse
import os
import shlex
import sys
from typing import List, Optional

from common import env as envmod
from common import kv_budget
from serving import flags

GIB = 1024 ** 3

_DTYPE_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4, "fp32": 4}


def _dtype_bytes(dtype: str) -> int:
    # fp32 必须 4：按 2 算会让 KV 与权重预算同时少一半，batch 上限虚高一倍
    # 未列出的 dtype 取 2，预算偏保守（宁可早报 OOM，不要跑起来再崩）
    return _DTYPE_BYTES.get(dtype, 2)


def _ladder(n: int) -> List[int]:
    # vLLM 要显式给档位，SGLang 只吃单个上限
    out, x = [], 1
    while x < max(1, n):
        out.append(x)
        x *= 2
    out.append(max(1, n))
    return sorted(set(out))


def _put(cmd: List[str], flag: str, value: Optional[str] = None) -> None:
    cmd.extend(flag.split())
    if value is not None:
        cmd.append(value)


def _put_capture_limit(cmd: List[str], engine: str, engine_help: str,
                       value: str) -> None:
    # 不写上限时引擎按默认档位捕获，超档 batch 回落 eager
    # 同列 TPOT 里混两套执行路径，P1 会把回落记成"graph 收益到此为止"
    try:
        _put(cmd, flags.resolve(engine, "graph_max_bs", engine_help)[0], value)
    except flags.FlagMissing:
        print(f"[WARN] {engine} 当前版本找不到 capture 上限开关（graph_max_bs 的候选都没命中）："
              f"graph 会按引擎默认档位捕获。\n"
              f"       后果：并发阶梯的高档位可能回落到 eager，TPOT 降幅里「省发射」与"
              f"「graph 覆盖了更大 batch」分不开。\n"
              f"       P1 报这一项时必须写明；修法见 serving/flags.py 的 SPEC。",
              file=sys.stderr)


def build_command(engine: str, model_path: str, model_name: str, port: int,
                  ctx: int, max_seqs: int, util: float,
                  dtype: str = "bfloat16",
                  cache: bool = False, graph: bool = False,
                  metrics: bool = True,
                  max_batched_tokens: Optional[int] = None,
                  engine_help: str = "") -> List[str]:
    # 开关名拼错有两种下场，坏的是第二种：引擎静默忽略
    # 你以为在测基线，其实测的是生产配置，整轮数据作废且看不出来
    # 所以一律走 flags.py 候选表，核对凭证落 results/engine_flags_*.csv
    if engine not in flags.SPEC:
        raise SystemExit(f"未知引擎 {engine}（可选 {'/'.join(sorted(flags.SPEC))}）")
    if model_path.startswith("~"):
        # --run 走 os.execv 不过 shell，~ 不展开，引擎只会报路径不存在
        raise SystemExit(f"model_path 不能带 ~：{model_path}（exec 不经过 shell，请用绝对路径）")

    def f(key: str) -> str:
        return flags.resolve(engine, key, engine_help)[0]

    if engine == "sglang":
        cmd = [
            sys.executable, "-m", "sglang.launch_server",
            "--model-path", model_path,
            "--served-model-name", model_name,
            "--host", "127.0.0.1", "--port", str(port),
            f("ctx"), str(ctx),
            f("max_seqs"), str(max_seqs),
            f("mem_frac"), f"{util}",
            "--dtype", dtype,
        ]
        if not cache:
            _put(cmd, f("cache_off"))
        if not graph:
            _put(cmd, f("graph_off"))
        else:
            _put_capture_limit(cmd, engine, engine_help, str(max_seqs))
        if max_batched_tokens is not None:
            _put(cmd, flags.resolve_optional(engine, "chunked_prefill", engine_help),
                 str(max_batched_tokens))
        if metrics:
            _put(cmd, f("metrics"))
        return cmd
    if engine == "vllm":
        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", model_path,
            "--served-model-name", model_name,
            "--host", "127.0.0.1", "--port", str(port),
            f("ctx"), str(ctx),
            f("max_seqs"), str(max_seqs),
            f("mem_frac"), f"{util}",
            "--dtype", dtype,
        ]
        if not cache:
            _put(cmd, f("cache_off"))
        if not graph:
            _put(cmd, f("graph_off"))
        else:
            _put_capture_limit(cmd, engine, engine_help,
                               " ".join(str(x) for x in _ladder(max_seqs)))
        if max_batched_tokens is not None:
            _put(cmd, flags.resolve_optional(engine, "chunked_prefill", engine_help))
            _put(cmd, flags.resolve_optional(engine, "max_batched_tokens", engine_help),
                 str(max_batched_tokens))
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
    ap.add_argument("--max-batched-tokens", type=int, default=None,
                    help="可选：分块 prefill 单步 token 上限（vllm --max-num-batched-tokens / sglang --chunked-prefill-size）")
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
        overhead_gib=args.overhead, dtype_bytes=_dtype_bytes(args.dtype),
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

    # 装了引擎按真 --help 挑名，没装则空串 → 候选首位 + 未核对
    engine_help = flags.help_text(engine)
    version = flags.engine_version(engine)
    pin = flags.read_pin().get(engine)
    print(f"[flag] {engine} {version or '(未安装)'}  --help{' 已读到' if engine_help else ' 读不到（开关名未核对）'}")
    if pin and version and pin != version:
        print(f"       ⚠️ engines.txt 锁的是 {pin}，当前装的是 {version}——"
              f"换版本要重跑 make check-flags，否则参数与数据口径都变了。")
    elif not pin and version:
        print(f"       ⚠️ engines.txt 还没锁 {engine} 的版本：这轮数据之后复现不出。"
              f"核对通过后跑 make pin-engine。")

    model_path = os.path.expanduser(args.model_path or f"~/models/{args.model_name}")
    try:
        cmd = build_command(engine, model_path, args.model_name, args.port,
                            args.ctx, args.max_seqs, args.util, args.dtype,
                            cache=cache, graph=graph, metrics=metrics,
                            max_batched_tokens=args.max_batched_tokens,
                            engine_help=engine_help)
    except flags.FlagMissing as exc:
        print(str(exc), file=sys.stderr)
        return 3

    bad = [r for r in flags.check(engine, engine_help)[1] if r["status"] != "OK"]
    if bad and not engine_help:
        print(f"[flag] {len(bad)} 个开关未核对（引擎未安装）："
              f"{', '.join(str(r['key']) for r in bad)}\n"
              f"       命令里的名字取的是候选首位，装好引擎后先跑 make check-flags 再采数。")
    else:
        for r in bad:
            print(f"[flag] {r['key']}: {r['status']} —— {r['note']}")

    print(f"\n[cfg] cache={'on' if cache else 'off'} graph={'on' if graph else 'off'}"
          f" metrics={'on' if metrics else 'off'} → {config_label(cache, graph)}"
          f"  capture_max_bs={args.max_seqs if graph else 'n/a'}")
    if cache:
        print("      注意：前缀缓存打开后，**重复 prompt 的第 2 次请求 TTFT 会失真**——"
              "冒烟与压测必须换 nonce（benchmarks/smoke.py 已默认加）。")
    if not graph:
        print("      注意：graph 关掉时 TPOT 里含每步的 launch 开销；"
              "这正好是 P1 要对比的那一项。")
    print("\n[cmd] " + " ".join(shlex.quote(c) for c in cmd))
    print(f"\n提示：当前是{config_label(cache, graph)}。"
          f"P1 要归因就得跑满 2×2（基线 / 只开缓存 / 只开 graph / 生产），"
          f"只跑对角线说不出 TPOT 的改善里哪一半来自 graph。")

    if not args.run:
        print("\n（dry-run；加 --run 才真正启动）")
        return 0

    if not version:
        print(f"\n[ERROR] 当前 venv 里没有 {engine}。安装（示例，版本按官方要求锁）：\n"
              f"  pip install \"sglang[all]\"      # 或 pip install vllm\n"
              f"注意：必须装在独立 venv，不要动 kernels 仓库的 torch 2.4.1 环境。\n"
              f"装好后先跑 make check-flags：开关名核对不过，这轮数据不可用。",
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
