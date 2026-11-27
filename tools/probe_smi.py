"""tools/probe_smi.py —— P0 的关键验证 A：这台机器到底能读到哪些 GPU 指标。

为什么先做这个
--------------
「用 nsys 对比单请求和批处理的 GPU 利用率」这个计划，在 WSL2 上有个硬前提：
**CUPTI 不向虚拟机暴露 kernel 活动**（kernel 仓库已实测：`cuda_gpu_kern_sum` 直接 SKIPPED）。
于是「利用率」只能退到 `nvidia-smi` 的采样值，而 `nvidia-smi --query-gpu` 的字段
在 WSL2 里是**逐字段**支持或不支持的（有的给数、有的给 `[Not Supported]`）。

所以先用 10 秒钟把「哪几个字段有数」问清楚，再决定测法：
- `utilization.gpu` + `utilization.memory` 都有数 → 可以用 L2（采样）佐证 L3（带宽反推）
- 只有 `memory.used` / `clocks` → 只用 L3，README 里明写「本机无法测利用率」

逐字段探测而不是一次性 `--query-gpu=a,b,c`：只要有一个字段不支持，
整条命令可能直接失败或返回错位的列，那样得到的是「假阴性」。

验收标准
--------
- 无 nvidia-smi 时 exit 0，写一行 `nvidia-smi_missing`，提示只能用 L3
- 每个字段一行 CSV：field / supported / min / max / mean / note
- 最后打印一句明确的建议（L1 不可用 / L2 可用 / 只能 L3）
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

from common import io

FIELDS: List[Tuple[str, str]] = [
    ("utilization.gpu", "SM 忙碌时间占比（不是 MFU，见 README）"),
    ("utilization.memory", "显存带宽占用时间占比"),
    ("clocks.sm", "SM 当前时钟 MHz"),
    ("power.draw", "整卡功耗 W"),
    ("temperature.gpu", "温度 °C"),
    ("memory.used", "已用显存 MiB"),
]

BAD = {"[not supported]", "n/a", "[n/a]", "not supported", ""}


def _run_smi(args: List[str], timeout: int = 20) -> Optional[List[str]]:
    """跑一条 nvidia-smi 命令，返回非空行。

    两个坑（都实测过）：
    1. `-c N` 只能配 `-lms/-l` 用；单独给 `-c 1` 会让 nvidia-smi 直接报
       "Option --query-gpu=... is not recognized"，而且 **退出码仍是 0**，
       ERROR 文本混在 stdout 里——只看 returncode 会把「全部字段不可用」当成结论。
    2. 因此这里同时检查 rc 与 stdout 是否以 ERROR 开头。
    """
    try:
        proc = subprocess.run(["nvidia-smi", *args], capture_output=True,
                              text=True, timeout=timeout, check=False)
    except FileNotFoundError:
        return None
    except Exception:
        return None
    out = (proc.stdout or "").strip()
    if proc.returncode != 0 or "ERROR" in out.upper()[:64]:
        return []
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def _query(field: str) -> Optional[List[str]]:
    return _run_smi([f"--query-gpu={field}", "--format=csv,noheader,nounits"])


def _nums(values: List[str]) -> List[float]:
    out: List[float] = []
    for v in values:
        try:
            out.append(float(v))
        except ValueError:
            continue
    return out


def probe_field(field: str, samples: int, interval_ms: int) -> Dict[str, object]:
    raw = _query(field)
    if raw is None:
        return {"field": field, "supported": False, "note": "nvidia-smi 不存在"}
    if not raw or raw[0].lower() in BAD:
        note = "命令失败" if not raw else f"返回 {raw[0]!r}"
        return {"field": field, "supported": False, "note": note}

    seq = raw
    if interval_ms > 0 and samples > 1:
        series = _run_smi([f"--query-gpu={field}", "--format=csv,noheader,nounits",
                           "-lms", str(interval_ms), "-c", str(samples)], timeout=30)
        if series:
            seq = series

    nums = _nums(seq)
    return {
        "field": field,
        "supported": True,
        "samples": len(seq),
        "min": round(min(nums), 2) if nums else io.FILL,
        "max": round(max(nums), 2) if nums else io.FILL,
        "mean": round(sum(nums) / len(nums), 2) if nums else io.FILL,
        "note": "" if nums else "有数但非数值",
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="探测 nvidia-smi 可用字段")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--interval-ms", type=int, default=200)
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    rows = [probe_field(f, args.samples, args.interval_ms) for f, _ in FIELDS]
    notes = {f: n for f, n in FIELDS}
    for r in rows:
        if r["note"]:
            r["note"] = f"{r['note']}｜{notes[r['field']]}"

    print(f"{'field':<20}{'supported':<11}{'min':>8}{'max':>8}{'mean':>8}")
    print("-" * 58)
    for r in rows:
        print(f"{r['field']:<20}{str(r['supported']):<11}"
              f"{str(r.get('min', io.FILL)):>8}{str(r.get('max', io.FILL)):>8}"
              f"{str(r.get('mean', io.FILL)):>8}")

    ok = {r["field"] for r in rows if r["supported"]}
    path = io.write_csv(io.result_path("smi_probe", args.out), rows,
                        extra_meta={"samples": args.samples,
                                    "interval_ms": args.interval_ms})
    print(f"\n写出 {path}")

    if "nvidia-smi 不存在" in str(rows[0].get("note", "")):
        print("\n建议：本机没有 nvidia-smi → 只能用 L3（有效带宽反推）。")
        return 0
    if {"utilization.gpu", "utilization.memory"} <= ok:
        print("\n建议：L2 可用——可以用 utilization.memory 佐证 L3 算出的有效带宽。"
              "\n注意 utilization.gpu 是「有 kernel 在跑的时间占比」，不是 MFU。")
    elif ok:
        print(f"\n建议：只有 {sorted(ok)} 可用，利用率拿不到 → 主力用 L3（有效带宽反推），"
              f"\nREADME 里明写「本机无法测利用率」，不要拿 clocks 的变化当利用率。")
    else:
        print("\n建议：所有字段都不可用 → 只用 L3。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
