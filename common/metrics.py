"""common/metrics.py —— 从 `/metrics` 里取「有语义的几个数」，不是全量清单。

为什么要这一层
--------------
`tools/metrics_probe.py` 回答的是「引擎到底暴露了哪些指标」（人看的一次性探测）；
这里回答的是「P1 的每一行数据要不要带上 cache 命中率」（机器每轮都要取）。

两件事不能混在一起：前者要打印全量 family，后者只要 3–4 个数，且**必须在拿不到时返回
None 而不是猜 0**——缓存命中率写成 0，等于宣称「这轮没有前缀复用」，那是编数据。

为什么按正则家族名匹配
----------------------
同一个量在不同引擎、不同版本里的名字都不一样：

    running      sglang:num_running_reqs / vllm:num_requests_running
    cache 命中率  sglang:cache_hit_rate（gauge）
                 vllm:gpu_prefix_cache_hit_rate（gauge）
                 或 hits_total / queries_total 两个 counter 相除

所以这里只按**后缀模式**认，认不出就 None。加新引擎 = 加一条 pattern，不改调用方。

口径
----
- gauge 型的率取 **max**（多标签时只有一个真实值，求和会翻倍）；
- counter 与 gauge 型的计数取 **sum**（多标签是同一份资源的分片）。
- counter 型命中率用「两次快照的差分」，不能拿累计值——那是开机以来的平均，
  会把这一轮的信号淹掉。
"""
from __future__ import annotations

import re
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Tuple

# ---- 分类：供 tools/metrics_probe 打印「缺了哪一类」 --------------------------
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

# ---- 语义量：键 → (正则, 聚合方式) ------------------------------------------
# 正则作用在**完整指标名**上，且必须锚定结尾——`cache_hit_rate` 不能被
# `cache_hit_rate_foo` 误命中。
SEMANTIC: Dict[str, Tuple[str, str]] = {
    "running": (r"(?::|_)num_running_reqs$|(?::|_)num_requests_running$", "sum"),
    "queued": (r"(?::|_)num_queue_reqs$|(?::|_)num_requests_waiting$", "sum"),
    # gauge 型的率：sglang / vllm 都是「当前窗口的命中率」
    "cache_hit_rate": (r"(?::|_)cache_hit_rate$|(?::|_)gpu_prefix_cache_hit_rate$", "max"),
    # counter 型：优先用这两个的差分算本轮命中率
    "cache_hits_total": (r"(?::|_)cache_hits_total$|(?::|_)gpu_prefix_cache_hits_total$", "sum"),
    "cache_queries_total": (r"(?::|_)cache_queries_total$|(?::|_)gpu_prefix_cache_queries_total$", "sum"),
    "gen_tokens_total": (r"(?::|_)generation_tokens_total$", "sum"),
}

RATE_KEYS = ("cache_hit_rate", "cache_hits_total", "cache_queries_total")
_COUNTER_KEYS = ("cache_hits_total", "cache_queries_total", "gen_tokens_total")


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
              f"sglang 需要启动时加 `--enable-metrics`（本仓库 make serve METRICS=on）。")
    except urllib.error.URLError as exc:
        print(f"[ERROR] {url} → {exc}。服务没起？先 make serve。")
    return None


def totals(series: List[Dict[str, object]]) -> Dict[str, Optional[float]]:
    """把系列折成「语义键 → 一个数」。认不出的键一律 None，不给默认值。"""
    out: Dict[str, Optional[float]] = {k: None for k in SEMANTIC}
    for key, (pat, how) in SEMANTIC.items():
        vals = [float(s["value"]) for s in series if re.search(pat, str(s["name"]))]
        if not vals:
            continue
        out[key] = round(max(vals) if how == "max" else sum(vals), 6)
    return out


def snapshot(base_url: str, timeout: float = 3.0) -> Optional[Dict[str, object]]:
    """抓一次快照。拿不到 `/metrics` 返回 None——调用方必须把 None 写成「缺」而不是 0。"""
    text = fetch(base_url, timeout=timeout)
    if text is None:
        return None
    series = parse_prometheus(text)
    snap: Dict[str, object] = totals(series)
    snap["n_series"] = len(series)
    return snap


def hit_rate(before: Optional[Dict[str, object]],
             after: Optional[Dict[str, object]]) -> Optional[float]:
    """这一轮的前缀缓存命中率 ∈ [0,1]。

    优先级：counter 差分（精确到本轮）> gauge（引擎维护的当前值）。
    两个都拿不到 → None。**不返回 0**：0 是「查过且没命中」，不是「不知道」。
    """
    if not after:
        return None
    if before:
        hits, q = before.get("cache_hits_total"), before.get("cache_queries_total")
        hits2, q2 = after.get("cache_hits_total"), after.get("cache_queries_total")
        if None not in (hits, q, hits2, q2):
            dq = float(q2) - float(q)          # type: ignore[arg-type]
            dh = float(hits2) - float(hits)    # type: ignore[arg-type]
            if dq > 0:
                return round(max(0.0, min(1.0, dh / dq)), 4)
    gauge = after.get("cache_hit_rate")
    if gauge is None:
        return None
    return round(max(0.0, min(1.0, float(gauge))), 4)


def describe(snap: Optional[Dict[str, object]]) -> str:
    """一行摘要，给压测时的终端日志用。"""
    if not snap:
        return "metrics=N/A（拿不到 /metrics，命中率记为缺）"
    parts = []
    for key in ("running", "queued", "cache_hit_rate", "cache_hits_total"):
        v = snap.get(key)
        parts.append(f"{key}={'N/A' if v is None else v}")
    return "metrics: " + "  ".join(parts)
