"""分位数、goodput、聚合有效带宽。三个都是结论函数，动了要重算全表。"""
from __future__ import annotations

from typing import Iterable, List, Optional

from common.io import FILL

GIB = 1024 ** 3


def pct(values: Iterable[float], q: float) -> float:
    """第 q 分位（q ∈ [0,100]，线性插值）。空输入抛 ValueError，不是返回 NaN。"""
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
    """聚合有效带宽 = tok/s × (W/B + ctx·kv)。
    看形状不看单点：上升是没榨干、平台是饱和、掉头是瓶颈换人"""
    b = max(1, int(concurrency))
    per_token = (weight_gib * GIB + b * ctx_tokens * kv_kib_per_token * 1024) / b
    return round(tok_s * per_token / 1e9, 1) if tok_s and tok_s != FILL else FILL


def aggregate(rows: List[dict], wall_s: float, concurrency: int,
              weight_gib: float, ctx_tokens: int, kv_kib_per_token: float,
              slo_ttft_ms: float, slo_tpot_ms: float,
              cache_hit_rate: object = FILL) -> dict:
    """逐请求 → 一行 summary。
    cache_hit_rate 取不到传 FILL 不传 0：0 是查过没命中，FILL 是不知道"""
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
