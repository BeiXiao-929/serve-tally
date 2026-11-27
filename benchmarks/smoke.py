"""benchmarks/smoke.py —— P0 的关键验证 B：单请求 TPOT 是否落在物理量级。

判据（不是「看起来正常」）
--------------------------
decode 单步必须至少把权重读一遍，所以
    TPOT ≥ 权重字节 ÷ 带宽
把这条下界算出来，再和实测比：
- 实测 / 下界 ∈ [0.6, 2.0] → 量级对得上（比值 < 1 说明有缓存或权重更小，要查）
- 比值 > 2 → 服务不在快路径上（eager / 没插 kernel / 精度更高 / 有排队），先修再往下

这一步过不了，后面 batch 扫描全是白测——所以放在 P0，不放 P2。
"""
from __future__ import annotations

import argparse
from typing import Dict, List, Optional

from common import env as envmod
from common import io, kv_budget
from serving.client import stream_chat

GIB = 1024 ** 3


def make_prompt(approx_tokens: int) -> str:
    """用英文重复短语近似 prompt 长度。

    P0 只验证量级，不需要精确 token 数；每次跑都把「近似」写在结果里，
    真正的长度以服务端 usage 为准（P2 再换成按 tokenizer 精确构造）。
    """
    unit = "The quick brown fox jumps over the lazy dog while counting tokens. "
    return unit * max(1, approx_tokens // 12)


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
    ap.add_argument("--gpu-mem", type=float, default=8.0)
    ap.add_argument("--util", type=float, default=0.85)
    ap.add_argument("--overhead", type=float, default=0.6)
    args = ap.parse_args(argv)

    info = envmod.collect(extra={"model": args.model})
    bw = info.get("peak_bw_gbps")
    s = kv_budget.summarize(args.model_key, args.gpu_mem, args.util, args.overhead,
                            prompts=(), out_len=0)
    w_gib, kv_kib = s["weight_gib"], s["kv_kib_per_token"]

    prompt = make_prompt(args.prompt_len)
    rows: List[Dict[str, object]] = []
    print(f"[env] gpu={info.get('gpu')} bw={bw} engine={info.get('engine')}"
          f"/{info.get('engine_version')}")
    for i in range(args.repeats):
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

    path = io.write_csv(io.result_path("smoke"), rows, info,
                        extra_meta={"prompt_len_approx": args.prompt_len,
                                    "out_len": args.out_len,
                                    "repeats": args.repeats})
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
