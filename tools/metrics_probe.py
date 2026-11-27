"""tools/metrics_probe.py —— 问引擎「你到底暴露了哪些指标」，再把要用的记下来。

为什么先探测、不先写死
----------------------
P1 要的三类数据（并发/调度、KV 缓存、时序）在不同引擎、不同版本里的指标名**都不一样**：
sglang 用 `sglang:num_running_reqs`，vLLM 用 `vllm:num_requests_running`；
前缀缓存命中率一个叫 `cache_hit_rate`，另一个叫 `gpu_prefix_cache_hit_rate`。
照着某个版本的文档写死，换一个版本就是「一个数都没有」，而且不报错——最坏的一种失败。

所以这里做两件事：

1. **一次性探测**（默认）：`GET /metrics` → 按「调度 / KV / 时序 / token」四类归类，
   打印每个 family 的类型、序列数、示例标签与数值，并判断哪几类**缺失**。
2. **连续采样**（`--watch`）：把匹配到的 gauge 每 `--interval` 秒记一行时间序列，
   落到 `results/metrics_series_*.csv`。这就是 P1 的 `running_seqs` 曲线。

口径
----
- 只读 `/metrics`，不改引擎代码；拿不到就是拿不到，写清楚，不猜。
- 时间戳记 wall clock（ISO + epoch），这样能和 `loadgen` 的请求记录按时间对齐。
- Prometheus 文本里的 `_bucket/_sum/_count` 归到同一个 family，不然一张表全是碎片。
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Tuple

from common import env as envmod
from common import io

# 四类：P1/P2 各需要其中两类
CATEGORIES: List[Tuple[str, str]] = [
    ("scheduling", r"(running|pending|queue|queued|waiting|num_reqs|batch_size|max_num)"),
    ("kv_cache", r"(cache|kv|prefix|hit)"),
    ("latency", r"(ttft|time_to_first|e2e|latency|itl|tpot|inter_token|duration)"),
    ("tokens", r"(tokens|throughput|prompt_tokens|generation_tokens)"),
]

CAT_DESC = {
    "scheduling": "并发/调度（P1：batch 随时间怎么变）",
    "kv_cache": "KV 缓存（P1：显存压力、前缀命中）",
    "latency": "时序（P2：与客户端测的 TTFT/TPOT 对账）",
    "tokens": "吞吐计数（P2：服务端看到的 token 总数）",
}

LINE_RE = re.compile(r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?P<labels>[^}]*)\})?\s+(?P<value>\S+)")
TYPE_RE = re.compile(r"^#\s*TYPE\s+(?P<name>\S+)\s+(?P<type>\S+)")
SUFFIX = ("_bucket", "_sum", "_count", "_total")


def family(name: str) -> str:
    for s in SUFFIX:
        if name.endswith(s) and name != s:
            return name[: -len(s)]
    return name


def parse_prometheus(text: str) -> List[Dict[str, object]]:
    """解析 Prometheus 文本格式，返回 [{name, family, labels, value, type}]。"""
    types: Dict[str, str] = {}
    out: List[Dict[str, object]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            m = TYPE_RE.match(line)
            if m:
                types[m.group("name")] = m.group("type")
                types.setdefault(family(m.group("name")), m.group("type"))
            continue
        m = LINE_RE.match(line)
        if not m:
            continue
        name = m.group("name")
        labels = m.group("labels") or ""
        try:
            value = float(m.group("value"))
        except ValueError:
            continue          # NaN / +Inf 之类，不参与统计
        fam = family(name)
        # `# TYPE x_total counter` 是常见写法，而 family 把 _total 去掉了：
        # 只按 family 查会得到 untyped，下游按类型过滤 counter 时就会漏掉
        out.append({"name": name, "family": fam, "labels": labels, "value": value,
                    "type": types.get(name) or types.get(fam, "untyped")})
    return out


def categorize(series: List[Dict[str, object]]) -> Dict[str, List[Dict[str, object]]]:
    buckets: Dict[str, List[Dict[str, object]]] = {c: [] for c, _ in CATEGORIES}
    buckets["other"] = []
    for s in series:
        for cat, pat in CATEGORIES:
            if re.search(pat, str(s["family"]), re.I):
                buckets[cat].append(s)
                break
        else:
            buckets["other"].append(s)
    return buckets


def fetch(base_url: str, timeout: float = 10.0) -> Optional[str]:
    url = base_url.rstrip("/") + "/metrics"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        print(f"[ERROR] {url} → HTTP {exc.code}。"
              f"sglang 需要启动时加 `--enable-metrics`（本仓库 make serve METRICS=on）。",
              file=sys.stderr)
    except urllib.error.URLError as exc:
        print(f"[ERROR] {url} → {exc}。服务没起？先 make serve。", file=sys.stderr)
    return None


def family_rows(series: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """按 family 聚合：类型、序列数、示例标签、示例值、最小/最大值。"""
    agg: Dict[str, Dict[str, object]] = {}
    for s in series:
        f = str(s["family"])
        a = agg.setdefault(f, {"family": f, "type": s["type"], "series": 0,
                               "example_labels": str(s["labels"])[:60],
                               "example_value": s["value"], "min": s["value"],
                               "max": s["value"]})
        a["series"] = int(a["series"]) + 1
        a["min"] = min(float(a["min"]), float(s["value"]))
        a["max"] = max(float(a["max"]), float(s["value"]))
    return sorted(agg.values(), key=lambda r: str(r["family"]))


def report(series: List[Dict[str, object]], verbose: bool = False) -> List[str]:
    buckets = categorize(series)
    lines: List[str] = []
    for cat, _ in CATEGORIES:
        rows = buckets[cat]
        status = "OK" if rows else "MISSING"
        lines.append(f"\n[{status}] {cat} —— {CAT_DESC[cat]}")
        if not rows:
            lines.append("        （这一类没有任何指标。见文末的「缺了怎么办」）")
            continue
        seen = set()
        for s in rows:
            fam = str(s["family"])
            if fam in seen:
                continue
            seen.add(fam)
            lines.append(f"        {fam:<44} {str(s['type']):<10} = {s['value']}")
    if verbose and buckets["other"]:
        lines.append(f"\n[other] 其它 {len(buckets['other'])} 个序列（--save 可看全量）")
    return lines


def verdict(series: List[Dict[str, object]]) -> int:
    buckets = categorize(series)
    have = [c for c, _ in CATEGORIES if buckets[c]]
    miss = [c for c, _ in CATEGORIES if not buckets[c]]
    print(f"\n结论：覆盖 {len(have)}/4 类 —— {'、'.join(have) if have else '无'}")
    if "scheduling" in miss:
        print("  ⚠ 缺调度指标：P1 的「batch 随时间怎么变」拿不到。"
              "\n    退路：① 引擎换成带 num_running_reqs 的版本；"
              "\n          ② 给 mini-sglang 的 scheduler.step 打 patch 直接吐 CSV（纯 Python，改 3 行）。")
    if "kv_cache" in miss:
        print("  ⚠ 缺 KV/缓存指标：P1 的「显存压力」只能从客户端 TTFT 间接推断，"
              "或者用 kv_budget 的公式算，不能声称「实测」。")
    if "latency" in miss:
        print("  ⚠ 缺时序指标：P2 只能用客户端侧的 TTFT/TPOT（那本来就是主口径，影响不大）。")
    if not series:
        print("  ⚠ 一个指标都没读到：先确认 /metrics 是否 200，以及引擎是否开了 metrics。")
        return 2
    return 0


def watch(base_url: str, pattern: str, interval: float, duration: float,
          out_dir: str, env: Dict[str, object]) -> int:
    """连续采样匹配到的 gauge，写时间序列 CSV（P1 的 running_seqs 曲线）。"""
    rx = re.compile(pattern, re.I)
    path = io.result_path("metrics_series", out_dir)
    rows: List[Dict[str, object]] = []
    t_end = time.time() + duration
    n_samples = 0
    print(f"[watch] 每 {interval}s 采一次，共 {duration:.0f}s，匹配 /{pattern}/ → {path}")
    while time.time() < t_end:
        text = fetch(base_url, timeout=min(5.0, interval + 2))
        if text is None:
            break
        ts = time.time()
        for s in parse_prometheus(text):
            if s["type"] not in ("gauge", "counter", "untyped"):
                continue
            if not rx.search(str(s["name"])):
                continue
            rows.append({"ts_epoch": round(ts, 3),
                         "ts_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts)),
                         "metric": s["name"], "labels": s["labels"],
                         "value": s["value"]})
        n_samples += 1
        time.sleep(max(0.0, interval))
    if not rows:
        print("[WARN] 一个样本都没采到：确认 --match 能匹配到指标名（先跑一次不带的 watch 看清单）")
        return 1
    with path.open("w", newline="", encoding="utf-8") as f:
        f.write("# " + "; ".join(f"{k}={v}" for k, v in env.items()) + "\n")
        f.write(f"# meta interval_s={interval}; duration_s={duration}; match={pattern}\n")
        w = csv.DictWriter(f, fieldnames=["ts_epoch", "ts_iso", "metric", "labels", "value"])
        w.writeheader()
        w.writerows(rows)
    print(f"       {n_samples} 个采样点、{len(rows)} 行 → {path}")
    print("       读法：先看 num_running_reqs 的**平台段**（稳态并发），"
          "再看它和客户端 tok/s 是否同步上升；不同步说明请求在排队。")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="探测 / 采样推理引擎的 Prometheus 指标")
    ap.add_argument("--base-url", default="http://127.0.0.1:30000")
    ap.add_argument("--wait", type=float, default=30.0, help="等服务的秒数（0=不等）")
    ap.add_argument("--save", action="store_true", help="把 family 清单写成 CSV")
    ap.add_argument("--raw", action="store_true", help="同时保存 /metrics 原文")
    ap.add_argument("--verbose", action="store_true", help="连 other 类也列出来")
    ap.add_argument("--watch", action="store_true", help="连续采样而不是一次性探测")
    ap.add_argument("--match", default=r"(running|pending|queued|cache|hit|tokens|batch)")
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    env = envmod.collect()
    print(f"[env] gpu={env.get('gpu')} engine={env.get('engine')}/{env.get('engine_version')}")

    if args.wait > 0:
        from serving.client import wait_ready
        print(f"[wait] 最多等 {args.wait:.0f}s …", end="", flush=True)
        if not wait_ready(args.base_url, timeout_s=args.wait):
            print(f"\n[ERROR] 服务没就绪：{args.base_url}/v1/models")
            return 1
        print(" ok")

    if args.watch:
        return watch(args.base_url, args.match, args.interval, args.duration,
                     args.out, env)

    text = fetch(args.base_url)
    if text is None:
        return 1
    series = parse_prometheus(text)
    print(f"[metrics] 读到 {len(series)} 个序列、{len({s['family'] for s in series})} 个 family")
    print("\n".join(report(series, args.verbose)))

    if args.save:
        rows = family_rows(series)
        p = io.write_csv(io.result_path("metrics", args.out), rows, env,
                         {"families": len(rows), "series": len(series)})
        print(f"\n写出 {p}")
        if args.raw:
            rp = io.result_path("metrics_raw", args.out, ext="txt")
            rp.write_bytes(text.encode("utf-8"))
            print(f"     {rp}")
    return verdict(series)


if __name__ == "__main__":
    sys.exit(main())
