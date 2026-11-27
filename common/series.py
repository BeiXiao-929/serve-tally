"""common/series.py —— 把 results/*.csv 读成「能直接画图」的数字序列。

单独拆出来的原因：**数据准备不该依赖 matplotlib**。
这样在没有绘图库的机器上也能测「读表、转数、排序」这段逻辑，
而渲染那一步用 `importorskip` 挡住即可——否则没装 matplotlib 时整组测试被跳过，
真正容易错的解析部分反而没人守。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from common import io

TEXT_COLS = {"config", "status", "note", "model", "cache", "graph"}


def latest(results: Path, prefix: str) -> Optional[Path]:
    files = sorted(Path(results).glob(f"{prefix}_*.csv"))
    return files[-1] if files else None


def to_num(x) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_summary(results: Path, prefix: str) -> Tuple[Dict[str, str], List[dict]]:
    """读最新一份汇总表：数值列转 float，prompt/concurrency 转 int。

    读不到就返回 ({}, [])——出图时画「no data」，而不是让 make plots 失败。
    """
    p = latest(results, prefix)
    if not p:
        return {}, []
    meta, rows = io.read_csv(p)
    out: List[dict] = []
    for r in rows:
        d: Dict[str, object] = dict(r)
        for k, v in r.items():
            if k in TEXT_COLS:
                continue
            num = to_num(v)
            if num is not None:
                d[k] = num
        d["prompt"] = int(to_num(r.get("prompt")) or 0)
        d["concurrency"] = int(to_num(r.get("concurrency")) or 0)
        out.append(d)
    meta = dict(meta)
    meta["source"] = p.name
    return meta, out


def by_prompt(rows: List[dict]) -> Dict[int, List[dict]]:
    """按 prompt 分组并按 batch 升序 —— 画多段线时的标准顺序。"""
    groups: Dict[int, List[dict]] = {}
    for r in rows:
        groups.setdefault(int(r.get("prompt") or 0), []).append(r)
    for k in groups:
        groups[k].sort(key=lambda r: int(r.get("concurrency") or 0))
    return dict(sorted(groups.items()))


def ok_only(rows: List[dict]) -> List[dict]:
    return [r for r in rows if r.get("status") == "ok"]
