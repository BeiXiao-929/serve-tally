"""common/kv_budget.py —— KV 显存预算（先算再跑，OOM 之前就把 batch 定下来）。

为什么单独一个模块
------------------
8 GB 卡上跑推理，最容易犯的错不是「kernel 慢」，而是**把 OOM 当成「性能差」**：
batch 调大 → 显存爆 → 回退 → 以为找到了拐点。拐点其实在更前面。
所以把预算做成公式，先算出「这台机器最多能装多少 token」，再定实验矩阵。

口径（全部显式，不留歧义）
--------------------------
- 显存单位一律 **GiB**（1 GiB = 1024³ B）；字节单位一律 B。
- 每 token 的 KV 字节 = 2（K 和 V）× 层数 × KV head 数 × head_dim × dtype 字节。
  这是**不含** block 内碎片与 page 对齐的下界；真实引擎按 block 对齐会略高，
  所以矩阵里再乘一个安全系数（默认 0.75）。

验收标准
--------
- Qwen3-0.6B / bf16 → 每 token 112 KiB（114,688 B），与 README 表格一致
- 8 GiB 卡、util 0.85、权重 1.2 GiB、overhead 0.6 GiB 时给出可容纳 token 数
- 任何输入都不返回负数：装不下就返回 0 并说明原因
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

GIB = 1024 ** 3


@dataclass(frozen=True)
class ModelShape:
    """只保留算 KV / 算权重要用的字段，不引入 transformers 依赖。"""

    name: str
    layers: int
    kv_heads: int
    head_dim: int
    hidden: int
    params_b: float
    vocab: int

    def kv_bytes_per_token(self, dtype_bytes: int = 2) -> int:
        return 2 * self.layers * self.kv_heads * self.head_dim * dtype_bytes

    def weight_gib(self, dtype_bytes: int = 2) -> float:
        return self.params_b * 1e9 * dtype_bytes / GIB


MODELS: Dict[str, ModelShape] = {
    "qwen3-0.6b": ModelShape("Qwen3-0.6B", layers=28, kv_heads=8, head_dim=128,
                             hidden=1024, params_b=0.6, vocab=151936),
    "qwen3-4b": ModelShape("Qwen3-4B", layers=36, kv_heads=8, head_dim=128,
                           hidden=2560, params_b=4.0, vocab=151936),
    "qwen2.5-7b": ModelShape("Qwen2.5-7B", layers=28, kv_heads=4, head_dim=128,
                             hidden=3584, params_b=7.6, vocab=152064),
}


def kv_budget_gib(gpu_mem_gib: float, util: float,
                  weight_gib: float, overhead_gib: float) -> float:
    """留给 KV 的显存（GiB）。overhead 含 cuda context、激活、graph 池。"""
    usable = gpu_mem_gib * util
    left = usable - weight_gib - overhead_gib
    return max(0.0, round(left, 3))


def max_tokens(kv_gib: float, shape: ModelShape,
               dtype_bytes: int = 2) -> int:
    per = shape.kv_bytes_per_token(dtype_bytes)
    return 0 if kv_gib <= 0 else int(kv_gib * GIB // per)


def plan_matrix(prompts: Iterable[int], out_len: int, token_cap: int,
                ladder: Iterable[int] = (1, 2, 4, 8, 16, 32)) -> List[Dict[str, object]]:
    """给定 token 上限，算出每种 prompt 长度允许到多大 batch。

    `token_cap` 已经是「可容纳 token × 安全系数」后的值，这里不再重复打折。
    """
    rows: List[Dict[str, object]] = []
    for p in prompts:
        per_seq = p + out_len
        allowed = [b for b in ladder if b * per_seq <= token_cap]
        rows.append({
            "prompt": p,
            "out": out_len,
            "per_seq_tokens": per_seq,
            "max_batch": max(allowed) if allowed else 0,
            "batch_ladder": "/".join(str(b) for b in allowed) or "—",
            "tokens_at_max": (max(allowed) * per_seq) if allowed else 0,
            "fits": bool(allowed),
        })
    return rows


def summarize(model_key: str = "qwen3-0.6b", gpu_mem_gib: float = 8.0,
              util: float = 0.85, overhead_gib: float = 0.6,
              dtype_bytes: int = 2, safety: float = 0.75,
              prompts: Iterable[int] = (128, 512, 2048),
              out_len: int = 128) -> Dict[str, object]:
    shape = MODELS[model_key]
    per = shape.kv_bytes_per_token(dtype_bytes)
    w = shape.weight_gib(dtype_bytes)
    kv = kv_budget_gib(gpu_mem_gib, util, w, overhead_gib)
    cap_hard = max_tokens(kv, shape, dtype_bytes)
    cap = int(cap_hard * safety)
    return {
        "model": shape.name,
        "dtype_bytes": dtype_bytes,
        "kv_bytes_per_token": per,
        "kv_kib_per_token": round(per / 1024, 1),
        "weight_gib": round(w, 3),
        "gpu_mem_gib": gpu_mem_gib,
        "util": util,
        "overhead_gib": overhead_gib,
        "kv_budget_gib": kv,
        "max_tokens_hard": cap_hard,
        "safety": safety,
        "max_tokens_planned": cap,
        "matrix": plan_matrix(prompts, out_len, cap),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="KV 显存预算与实验矩阵")
    ap.add_argument("--model", default="qwen3-0.6b", choices=sorted(MODELS))
    ap.add_argument("--gpu-mem", type=float, default=8.0, help="显存 GiB")
    ap.add_argument("--util", type=float, default=0.85, help="gpu_memory_utilization")
    ap.add_argument("--overhead", type=float, default=0.6,
                    help="权重之外的开销 GiB（cuda context/激活/graph 池）")
    ap.add_argument("--dtype-bytes", type=int, default=2, help="2=bf16/fp16, 1=int8")
    ap.add_argument("--safety", type=float, default=0.75,
                    help="矩阵里再打的安全系数（block 对齐与碎片）")
    ap.add_argument("--prompts", default="128,512,2048")
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    prompts = [int(x) for x in args.prompts.split(",") if x.strip()]
    s = summarize(args.model, args.gpu_mem, args.util, args.overhead,
                  args.dtype_bytes, args.safety, prompts, args.out_len)
    if args.json:
        print(json.dumps(s, indent=2, ensure_ascii=False))
        return 0

    print(f"{s['model']}  dtype={s['dtype_bytes']}B/token  "
          f"每 token KV = {s['kv_bytes_per_token']} B = {s['kv_kib_per_token']} KiB")
    print(f"权重 {s['weight_gib']} GiB | 显存 {s['gpu_mem_gib']} GiB × util {s['util']} "
          f"− overhead {s['overhead_gib']} ⇒ KV 预算 {s['kv_budget_gib']} GiB")
    print(f"可容纳 token：{s['max_tokens_hard']}（硬上限）  "
          f"→ 乘安全系数 {s['safety']} 后规划 {s['max_tokens_planned']}")
    print(f"\n{'prompt':>7}{'out':>6}{'per_seq':>9}{'max_batch':>11}  batch 阶梯")
    print("-" * 62)
    for r in s['matrix']:
        print(f"{r['prompt']:>7}{r['out']:>6}{r['per_seq_tokens']:>9}"
              f"{r['max_batch']:>11}  {r['batch_ladder']}")
    print("\n注意：这是下界估计。真实引擎按 block 对齐后 KV 占用会略高，"
          "第一次跑请先 batch=1 确认能起来，再按上表加。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
