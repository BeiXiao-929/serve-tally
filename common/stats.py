"""common/stats.py —— 分位数、goodput、聚合有效带宽（纯函数，可单测）。

为什么单独一个模块
------------------
这三个量是全仓库的「结论函数」：
- **分位数**：只报均值会让尾延迟消失，而推理服务的问题几乎都在尾部；
- **goodput**：没有 SLO 就没有 goodput。先把阈值写进参数，再谈「每秒多少可用请求」；
- **聚合有效带宽**：不同 batch 下 tok/s 会变，但「每 token 平均读了多少字节」换算出的带宽
  能看出瓶颈在哪一段——上升说明还没榨干带宽，平台说明饱和，掉头说明瓶颈换人了。

约定
----
- 分位数用线性插值（与 numpy 默认一致），不返回 None：空输入返回 `__FILL__`。
- goodput 的判据是**两个条件同时满足**：TTFT ≤ slo_ttft 且 TPOT ≤ slo_tpot。
"""
from __future__ import annotations

from typing import Iterable, List, Optional

from common.io import FILL

GIB = 1024 ** 3


def pct(values: Iterable[float], q: float) -> float:
    """第 q 分位（q ∈ [0,100]，线性插值）。空输入返回 NaN 语义由调用方处理。"""
    xs: List[float] = sorted(float(v) for v in values)
    if not xs:
        raise ValueError("pct() 需要至少一个值")
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * max(0.0, min(100.0, q)) / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return xs[lo] + (xs[hi] - xs[lo]) * frac


def pcts(values: Iterable[float], qs=(50, 90, 99), nd: int = 3) -> dict:
    xs = [float(v) for v in values]
    if not xs:
        return {f"p{q}": FILL for q in qs}
    return {f"p{q}": round(pct(xs, q), nd) for q in qs}


def is_good(row: dict, slo_ttft_ms: float, slo_tpot_ms: float) -> bool:
    """单请求是否满足 SLO。缺字段视为不满足——宁可低估 goodput，不要高估。"""
    try:
        return (float(row["ttft_ms"]) <= slo_ttft_ms
                and float(row["tpot_ms"]) <= slo_tpot_ms)
    except (KeyError, TypeError, ValueError):
        return False


def goodput(rows: Iterable[dict], wall_s: float,
            slo_ttft_ms: float, slo_tpot_ms: float) -> float:
    """每秒通过 SLO 的请求数。"""
    if wall_s <= 0:
        return FILL
    ok = sum(1 for r in rows if r.get("ok") and is_good(r, slo_ttft_ms, slo_tpot_ms))
    return round(ok / wall_s, 3)


def effective_bw_gbps(tok_s: float, concurrency: int, weight_gib: float,
                      ctx_tokens: int, kv_kib_per_token: float) -> float:
    """聚合有效带宽：batch=B 时每步读 (权重 + B·ctx·kv)，产出 B 个 token。

        bytes/token = W/B + ctx·kv
        B_eff       = tok_s × bytes/token

    读法（这个量在 P2 里当「瓶颈换人」的探针，不是越稳定越好）：

    - **还没榨干带宽**（延迟受限）：B 变大时 W/B 摊薄，bytes/token 下降，
      但 tok_s 涨得更快 → B_eff 随 B 上升；
    - **带宽饱和**：B_eff 逼近「峰值 × 效率」并停住，再加大 batch 也不涨；
    - **B_eff 掉下来**：瓶颈换人了（算力、调度空转、KV 碎片），或者 KV 读被重复计算。

    所以判据是看**形状**（上升 → 平台 → 拐点），不是看单点绝对值。
    """
    b = max(1, int(concurrency))
    per_token = (weight_gib * GIB + b * ctx_tokens * kv_kib_per_token * 1024) / b
    return round(tok_s * per_token / 1e9, 1) if tok_s and tok_s != FILL else FILL


def aggregate(rows: List[dict], wall_s: float, concurrency: int,
              weight_gib: float, ctx_tokens: int, kv_kib_per_token: float,
              slo_ttft_ms: float, slo_tpot_ms: float,
              cache_hit_rate: object = FILL) -> dict:
    """把逐请求结果聚合成一行 summary（就是 P1 那条曲线上的一个点）。

    `cache_hit_rate` 必须由调用方从 `/metrics` 取（见 `common/metrics.hit_rate`），
    取不到就传 `FILL`。**不要传 0**——0 表示「查过、这一轮一次都没命中」，
    而 `FILL` 表示「不知道」。P1 要拿它把「graph 消掉发射」和「前缀缓存命中去掉
    prefill」两笔收益分开，把「不知道」写成 0 会让分解凭空多出一份解释。
    """
    ok_rows = [r for r in rows if r.get("ok")]
    ttft = [r["ttft_ms"] for r in ok_rows if isinstance(r.get("ttft_ms"), (int, float))]
    tpot = [r["tpot_ms"] for r in ok_rows if isinstance(r.get("tpot_ms"), (int, float))]
    e2e = [r["e2e_ms"] for r in ok_rows if isinstance(r.get("e2e_ms"), (int, float))]
    tokens = sum(int(r.get("n_tokens") or 0) for r in ok_rows)
    tok_s = round(tokens / wall_s, 1) if wall_s > 0 and tokens else FILL

    out = {
        "concurrency": concurrency,
        "requests": len(rows),
        "ok": len(ok_rows),
        "err": len(rows) - len(ok_rows),
        "wall_s": round(wall_s, 3),
        "n_tokens": tokens,
        "tok_s": tok_s,
        "goodput_rps": goodput(rows, wall_s, slo_ttft_ms, slo_tpot_ms),
        "slo_ttft_ms": slo_ttft_ms,
        "slo_tpot_ms": slo_tpot_ms,
        "eff_bw_gbps": effective_bw_gbps(tok_s, concurrency, weight_gib,
                                         ctx_tokens, kv_kib_per_token),
        "cache_hit_rate": cache_hit_rate,
    }
    for name, xs in (("ttft", ttft), ("tpot", tpot), ("e2e", e2e)):
        for k, v in pcts(xs).items():
            out[f"{name}_{k}_ms"] = v
    return out
