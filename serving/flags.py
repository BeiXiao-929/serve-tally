"""serving/flags.py —— 引擎命令行参数：一张表 + 一道能跑的核对。

为什么不能凭记忆写
------------------
P0 的基线 CSV 里有一列 `config`，它记的是「启动时加了哪些开关」。
如果那个开关在当前版本里已经改名或不存在，引擎会**启动失败**（好情况），
或者更糟——参数被静默忽略，于是你以为测的是基线，其实测的是生产配置。
这一轮的基线数据就整批作废，而且看不出来。

所以这里做三件事：

1. **一张表**（`SPEC`）：每个开关写「候选名 + 为什么需要它」，不写死某一个名字。
   引擎改名时只改这张表，`launch.py` 不用动。
2. **一道核对**（`python -m serving.flags`）：跑 `--help`，把候选名逐个对照
   真实输出，报告「用的是哪个 / 有没有 / 像不像」。核对结果落
   `results/engine_flags_*.csv`——**这份 CSV 就是「参数有出处」的凭证**，
   不是 README 里的一句话。
3. **一个锁定**（`--pin`）：把核对通过的引擎版本写进 `engines.txt`。
   没锁版本的仓库，一个月后自己都复现不出来。

候选顺序 = 优先级。第一个能在 `--help` 里找到的就是本次要用的；
一个都找不到时**直接报错并给出相近的参数名**，绝不静默跳过——
静默跳过等于把「基线」悄悄变成了「生产」。
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
PIN_FILE = ROOT / "engines.txt"

# 每个引擎：模块入口 + 开关表。required=False 表示「有就加上、没有也不算失败」
# （比如 vllm 没有 metrics 开关，它的 /metrics 默认就开）。
SPEC: Dict[str, Dict[str, object]] = {
    "sglang": {
        "module": "sglang.launch_server",
        "flags": {
            "cache_off": {
                "candidates": ["--disable-radix-cache"],
                "required": True,
                "why": "基线：关掉 RadixAttention 前缀缓存，否则重复 prompt 的 TTFT 是命中后的值",
            },
            "graph_off": {
                "candidates": ["--disable-cuda-graph", "--disable-decode-cuda-graph",
                               "--cuda-graph-backend-decode disabled"],
                "required": True,
                "why": "基线：关掉 CUDA Graph，让每步 launch 开销留在 TPOT 里（这正是 P1 要对比的那一项）",
            },
            "graph_max_bs": {
                "candidates": ["--cuda-graph-max-bs", "--cuda-graph-max-bs-decode"],
                "required": False,
                "why": "生产：显式指定 capture 的最大 batch。不写就跟随引擎默认，"
                       "并发阶梯的后几档会落到「没被 graph 覆盖」的 eager 路径上——"
                       "于是 TPOT 的改善里混进了「graph 覆盖了更大 batch」这个第二变量",
            },
            "metrics": {
                "candidates": ["--enable-metrics"],
                "required": False,
                "why": "暴露 /metrics：P1 要取 running/queue 与 cache 命中率",
            },
            "max_seqs": {"candidates": ["--max-running-requests"], "required": True,
                         "why": "并发上限，由 KV 预算算出来"},
            "ctx": {"candidates": ["--context-length"], "required": True,
                    "why": "上下文长度，决定每序列 KV 占用"},
            "mem_frac": {"candidates": ["--mem-fraction-static"], "required": True,
                         "why": "显存切分比例，KV 预算公式里的 util"},
        },
    },
    "vllm": {
        "module": "vllm.entrypoints.openai.api_server",
        "flags": {
            "cache_off": {"candidates": ["--no-enable-prefix-caching"], "required": True,
                          "why": "基线：关前缀缓存（与 sglang 的开关是反的）"},
            "graph_off": {"candidates": ["--enforce-eager"], "required": True,
                          "why": "基线：关 CUDA Graph（vLLM 用 eager 表达同一个意思）"},
            "graph_max_bs": {"candidates": ["--cuda-graph-sizes"], "required": False,
                             "why": "生产：显式指定 capture 的 batch 档位；"
                                    "不写就按 --max-num-seqs 推导，换版本时推导规则会变"},
            "max_seqs": {"candidates": ["--max-num-seqs"], "required": True,
                         "why": "并发上限"},
            "ctx": {"candidates": ["--max-model-len"], "required": True,
                    "why": "最大长度"},
            "mem_frac": {"candidates": ["--gpu-memory-utilization"], "required": True,
                         "why": "显存比例"},
        },
    },
}

_FLAG_TOKEN = re.compile(r"--[a-zA-Z][a-zA-Z0-9-]*")


class FlagMissing(RuntimeError):
    """候选名在 `--help` 里一个都没有。带上「相近的名字」一起抛，省得靠猜。"""


def flag_token(flag: str) -> str:
    """`--cuda-graph-backend-decode disabled` → `--cuda-graph-backend-decode`。"""
    return flag.split()[0]


def _stem(flag: str) -> str:
    """参数名的主词：`--disable-cuda-graph` → `cuda`。

    去掉 disable/enable/no 这类通用前缀后再取第一个词——否则所有开关都以
    「disable」开头，报错时会把半个参数表都列成「相近的名字」，等于没说。
    """
    parts = flag_token(flag).strip("-").split("-")
    while parts and parts[0] in ("disable", "enable", "no", "use"):
        parts = parts[1:]
    return parts[0] if parts else ""


def help_text(engine: str, timeout: float = 120.0) -> str:
    """跑 `<module> --help` 拿真实参数表。引擎没装 / 跑不起来 → 空串。"""
    module = SPEC.get(engine, {}).get("module")
    if not module:
        return ""
    try:
        proc = subprocess.run([sys.executable, "-m", str(module), "--help"],
                              capture_output=True, text=True, timeout=timeout, check=False)
    except Exception:
        return ""
    text = (proc.stdout or "") + (proc.stderr or "")
    # argparse 的参数表在 stdout；但引擎导入失败时也会有 --help 之前的报错，一并留着
    return text if _FLAG_TOKEN.search(text) else ""


def token_in(flag: str, help_out: str) -> bool:
    """整个 token 命中，避免 `--disable-cuda-graph` 被 `--disable-cuda-graph-padding` 蒙对。"""
    tok = re.escape(flag_token(flag))
    return re.search(rf"(?<![\w-]){tok}(?![\w-])", help_out) is not None


def resolve(engine: str, key: str, help_out: str = "") -> Tuple[str, bool]:
    """挑一个候选名。返回 (flag, 是否核对过)。

    `help_out` 为空 = 引擎没装（或没跑起来）：退回候选首位，并**明确标记未核对**，
    由调用方打印警告。这不是「猜对了」，是「先给你一条能跑的命令，装好后必须核对」。
    """
    spec = SPEC.get(engine, {}).get("flags", {})
    if key not in spec:
        raise KeyError(f"{engine} 没有 {key}（可选：{sorted(spec)}）")
    cands: List[str] = list(spec[key]["candidates"])  # type: ignore[index]
    if not help_out:
        return cands[0], False
    for c in cands:
        if token_in(c, help_out):
            return c, True
    raise FlagMissing(_missing_message(engine, key, cands, help_out))


def _missing_message(engine: str, key: str, cands: List[str], help_out: str) -> str:
    have = _FLAG_TOKEN.findall(help_out)
    stems = {_stem(c) for c in cands}
    near = sorted({h for h in have if _stem(h) in stems})
    msg = (f"[ERROR] {engine} 的 {key}：候选 {cands} 一个都不在当前版本的 --help 里。\n"
           f"        这一步不能跳过——跳过等于把基线悄悄变成生产配置，那一轮数据不可用。\n")
    if near:
        msg += f"        当前版本里名字相近的参数：{', '.join(near[:8])}\n" \
               f"        改 serving/flags.py 的 SPEC['{engine}']['flags']['{key}'] 后重跑。\n"
    else:
        msg += ("        连带同名根的参数都没有：可能这个版本根本不支持这个开关，"
                "或者引擎没装好（先 pip show 确认版本）。\n")
    return msg


def check(engine: str, help_out: Optional[str] = None) -> Tuple[bool, List[Dict[str, object]]]:
    """逐个开关核对，返回 (是否全过, 行)。"""
    if help_out is None:
        help_out = help_text(engine)
    rows: List[Dict[str, object]] = []
    ok = True
    for key, spec in SPEC[engine]["flags"].items():  # type: ignore[union-attr]
        cands = list(spec["candidates"])   # type: ignore[index]
        required = bool(spec["required"])  # type: ignore[index]
        chosen, verified = "", False
        try:
            chosen, verified = resolve(engine, key, help_out)
        except FlagMissing as exc:
            rows.append({"engine": engine, "key": key, "chosen": "",
                         "required": required, "status": "MISSING",
                         "candidates": " | ".join(cands),
                         "why": spec["why"], "note": str(exc).splitlines()[0]})
            if required:
                ok = False
            continue
        status = "OK" if verified else "UNVERIFIED"
        if not verified and required:
            ok = False
        rows.append({"engine": engine, "key": key, "chosen": chosen,
                     "required": required, "status": status,
                     "candidates": " | ".join(cands), "why": spec["why"],
                     "note": "" if verified else "引擎未安装或 --help 不可用"})
    return ok, rows


def report(engine: str, rows: List[Dict[str, object]]) -> None:
    bad = [r for r in rows if r["status"] in ("MISSING",) or
           (r["status"] == "UNVERIFIED" and r["required"])]
    print(f"[{engine}] 核对 {len(rows)} 个开关，"
          f"{'全部通过' if not bad else f'{len(bad)} 个有问题'}")
    for r in rows:
        mark = {"OK": "✓", "UNVERIFIED": "?", "MISSING": "✗"}[str(r["status"])]
        req = "必需" if r["required"] else "可选"
        print(f"  {mark} {str(r['key']):<13} {req}  {str(r['chosen']) or '(无)'}")
        if r["status"] != "OK":
            print(f"      {r['note']}")


def read_pin(path: Path = PIN_FILE) -> Dict[str, str]:
    """读 engines.txt 里的 `sglang==x.y.z` 行（实现住在 common.env，环境指纹也要用）。"""
    from common import env as envmod

    return envmod.read_engine_pin(path)


def write_pin(engine: str, version: str, path: Path = PIN_FILE) -> Path:
    """把核对通过的版本写进 engines.txt（同一引擎只留一行）。"""
    lines: List[str] = []
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
    pat = re.compile(rf"^\s*{re.escape(engine)}\s*(==|@)\s*\S+")
    replaced = False
    for i, line in enumerate(lines):
        if pat.match(line):
            lines[i] = f"{engine}=={version}"
            replaced = True
    if not replaced:
        lines.append(f"{engine}=={version}")
    path.write_text("\n".join(lines).rstrip("\n") + "\n", encoding="utf-8")
    return path


def engine_version(engine: str) -> Optional[str]:
    try:
        from importlib.metadata import version

        return version(engine)
    except Exception:
        return None


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="核对引擎命令行参数是否真的存在于当前版本（并把版本锁进 engines.txt）")
    ap.add_argument("--engine", default="auto", choices=["auto", "sglang", "vllm"])
    ap.add_argument("--save", action="store_true", help="把核对结果写进 results/engine_flags_*.csv")
    ap.add_argument("--require", action="store_true",
                    help="引擎没装 / 有必需开关未核对 → 退出码非 0（CI 与 P1 前置用这个）")
    ap.add_argument("--pin", action="store_true", help="核对通过后把版本写进 engines.txt")
    args = ap.parse_args(argv)

    from common import env as envmod
    from common import io

    engine = args.engine
    if engine == "auto":
        found, _ = envmod.engine_info()
        engine = found or "sglang"

    version = engine_version(engine)
    if not version:
        msg = (f"[SKIP] 当前 venv 没装 {engine}：参数无从核对。\n"
              f"       P0 的 CPU 部分照常；要用引擎时先装，再跑 make check-flags。\n"
              f"       安装示例：uv pip install \"{engine}\"（版本务必锁定，见 engines.txt）")
        print(msg, file=sys.stderr)
        if args.require:
            return 2
        return 0

    help_out = help_text(engine)
    if not help_out:
        print(f"[ERROR] {engine} {version} 装了，但 `--help` 跑不出来。\n"
              f"        常见原因：torch/CUDA 版本不匹配、缺依赖。先修环境再核对参数——\n"
              f"        参数没核对就开跑，等于不知道自己在测哪套配置。", file=sys.stderr)
        return 1 if args.require else 0

    ok, rows = check(engine, help_out)
    print(f"[env] {engine} {version}")
    report(engine, rows)

    if args.save:
        env = envmod.collect()
        env.update({"engine": engine, "engine_version": version})
        p = io.write_csv(io.result_path("engine_flags"), rows, env,
                         {"engine": engine, "engine_version": version,
                          "all_ok": ok})
        print(f"\n写出 {p}")

    if args.pin:
        if not ok:
            print("[WARN] 还有必需开关没核对上，不写 engines.txt（锁一个核对不过的版本没有意义）")
        else:
            p = write_pin(engine, version)
            print(f"[pin] {engine}=={version} → {p}")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
