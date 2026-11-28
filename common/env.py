"""common/env.py —— 环境指纹（服务侧版）。

与账本仓库的差异只有一处，但很关键：**推理服务的分子是「每 token 读多少字节」，
分母是「带宽」**，所以这里除了卡型/驱动/版本，还要把
`peak_bw_gbps` 与 `ridge`（算力 ÷ 带宽）一起写进结果头——
没有它们，「有效带宽占峰值 45%」这句话就无法被复核。

字段
----
gpu_count / gpu / driver / cuda / torch / engine / engine_version / engine_pin /
model / clock_sm_mhz / peak_bw_gbps / peak_tflops_fp32 / ridge / seed

`engine_pin` 是 `engines.txt` 里锁的版本。空着说明这个仓库还没锁版本——
那这份 CSV 里的「引擎版本」只是当时碰巧装的那一个，换台机器就复现不出来。
所以它要跟着数据一起落盘，而不是写在 README 里等人去查。

验收标准
--------
- 无 GPU / 无 torch 时 exit 0，字段写 `None`，不抛异常（P0 在没有卡的环境也要能跑测试）
- 有 GPU 时 gpu 与 `nvidia-smi --query-gpu=name` 一致
- `--print` 打印 JSON；`--csv` 打印单行 `key=value; ...`，可直接拼进结果头
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_SEED = 1234

# 本机规格表：只有出现在这里的卡才给出带宽/算力，其余一律 None（不猜）。
# ridge = FP32 峰值算力(TFLOPS) / 带宽(TB/s)，单位 FLOP/byte，与 synth 实验的 42.7 同源。
HW_SPEC: Dict[str, Dict[str, float]] = {
    "NVIDIA GeForce RTX 4060 Laptop GPU": {"bw_gbps": 272.0, "tflops_fp32": 11.61},
    "NVIDIA GeForce RTX 4050 Laptop GPU": {"bw_gbps": 192.0, "tflops_fp32": 8.94},
    "NVIDIA A100-SXM4-80GB": {"bw_gbps": 2039.0, "tflops_fp32": 19.5},
    "NVIDIA H100 PCIe": {"bw_gbps": 2039.0, "tflops_fp32": 51.0},
}

HEADER_KEYS = [
    "gpu_count", "gpu", "driver", "cuda", "torch", "engine", "engine_version",
    "engine_pin", "model", "clock_sm_mhz", "peak_bw_gbps", "peak_tflops_fp32",
    "ridge", "seed",
]

ENGINE_PKGS = ("sglang", "vllm", "minisgl")

PIN_FILE = Path(__file__).resolve().parent.parent / "engines.txt"
_PIN_RE = re.compile(r"^(?P<name>[A-Za-z0-9_.-]+)\s*(?:==|@)\s*(?P<ver>\S+)$")


def read_engine_pin(path: Optional[Path] = None) -> Dict[str, str]:
    """读 `engines.txt` 里 `sglang==x.y.z` 这样的锁定行。

    放在 common 而不是 serving：环境指纹和 CSV 头都要用它，
    而 `serving` 依赖 `common`，方向不能反过来。
    """
    p = path or PIN_FILE
    pins: Dict[str, str] = {}
    if not p.exists():
        return pins
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        m = _PIN_RE.match(line)
        if m:
            pins[m.group("name")] = m.group("ver")
    return pins


def _run(cmd: List[str], timeout: int = 20) -> Optional[str]:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout, check=False)
    except Exception:
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def _pkg_version(name: str) -> Optional[str]:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def gpu_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {"gpu_count": 0, "gpu": None, "driver": None,
                            "clock_sm_mhz": None}
    try:
        import torch

        info["gpu_count"] = torch.cuda.device_count()
        if info["gpu_count"]:
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass

    raw = _run(["nvidia-smi", "--query-gpu=name,driver_version,clocks.sm",
                "--format=csv,noheader,nounits"])
    if raw:
        first = [p.strip() for p in raw.splitlines()[0].split(",")]
        info["gpu_count"] = len(raw.splitlines())
        if len(first) >= 3:
            info["gpu"] = first[0]
            info["driver"] = first[1]
            try:
                info["clock_sm_mhz"] = int(float(first[2]))
            except ValueError:
                pass
    return info


def hw_spec(gpu: Optional[str]) -> Dict[str, Optional[float]]:
    """查规格表；查不到就返回 None，绝不用「差不多」的卡代替。"""
    spec = HW_SPEC.get(gpu or "", {})
    bw = spec.get("bw_gbps")
    tf = spec.get("tflops_fp32")
    ridge = round(tf * 1e12 / (bw * 1e9), 1) if (bw and tf) else None
    return {"peak_bw_gbps": bw, "peak_tflops_fp32": tf, "ridge": ridge}


def engine_info() -> Tuple[Optional[str], Optional[str]]:
    for name in ENGINE_PKGS:
        v = _pkg_version(name)
        if v:
            return name, v
    return None, None


def collect(extra: Optional[Dict[str, Any]] = None,
            seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    info.update(gpu_info())
    info.update(hw_spec(info.get("gpu")))
    info["cuda"] = None
    info["torch"] = _pkg_version("torch")
    try:
        import torch

        info["cuda"] = torch.version.cuda
        if info["torch"] is None:
            info["torch"] = torch.__version__
    except Exception:
        pass
    engine, engine_version = engine_info()
    info["engine"] = engine
    info["engine_version"] = engine_version
    # 锁的版本跟着数据走：空 = 未锁版本，这份 CSV 不可复现
    info["engine_pin"] = read_engine_pin().get(engine or "", None)
    info["model"] = None
    info["seed"] = seed

    ordered = {k: info.get(k) for k in HEADER_KEYS}
    # 主机名会随 results/*.csv 一起入库，默认脱敏（与另外两个仓库一致）
    ordered["host"] = os.environ.get("BENCH_HOST_LABEL", "local")
    ordered["collected_at"] = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    if extra:
        ordered.update(extra)
    return ordered


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="环境指纹（服务侧）")
    ap.add_argument("--print", action="store_true", help="打印 JSON")
    ap.add_argument("--csv", action="store_true", help="打印单行 key=value; ...")
    ap.add_argument("--save", action="store_true",
                    help="同时写 results/env_<ts>.csv（P0 验收要的那份环境凭证）")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)

    info = collect(seed=args.seed)
    if args.save:
        from common import io

        path = io.write_csv(io.result_path("env"), [dict(info)])
        print(f"[saved] {path}")
    if args.csv:
        print("; ".join(f"{k}={info.get(k)}" for k in info))
        return 0
    print(json.dumps(info, indent=2, ensure_ascii=False))
    if info["gpu_count"] == 0:
        print("[WARN] 未检测到 GPU：只能跑纯 CPU 部分（kv 预算 / 客户端解析 / 测试）",
              file=sys.stderr)
    if info["peak_bw_gbps"] is None and info["gpu"]:
        print(f"[WARN] 规格表里没有 {info['gpu']}：带宽与 ridge 写 None，"
              f"需要手工补 common/env.py 的 HW_SPEC（不要用相近型号代替）",
              file=sys.stderr)
    if info["engine"] and not info["engine_pin"]:
        print(f"[WARN] engines.txt 里没有 {info['engine']} 的锁定版本"
              f"（当前装的是 {info['engine_version']}）：换台机器就复现不出这批数据。\n"
              f"       核对开关名通过后跑 make pin-engine，把版本写进去。",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
