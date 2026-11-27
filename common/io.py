"""common/io.py —— 结果落盘（带环境头）。

约定与 kernel / 账本两个仓库完全一致，三个仓库共用同一套判据：
- CSV 前若干行 `# key=value`，正文可被 pandas 直接读（`comment="#"`）；
- 无法测量的指标写 `__FILL__`，不写 0、不写估算——`grep __FILL__ results/` 能直接列出待回填项；
- 所有行共享同一 fieldnames（取首行键并集，缺失键补 `__FILL__`）。
"""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

FILL = "__FILL__"


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def result_path(kind: str, outdir: str | Path = "results", ext: str = "csv") -> Path:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    return out / f"{kind}_{stamp()}.{ext}"


def write_csv(path: str | Path, rows: Iterable[Dict[str, Any]],
              env_info: Optional[Dict[str, Any]] = None,
              extra_meta: Optional[Dict[str, Any]] = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fieldnames: List[str] = []
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        if env_info:
            f.write("# " + "; ".join(f"{k}={v}" for k, v in env_info.items()) + "\n")
        if extra_meta:
            f.write("# meta " + "; ".join(f"{k}={v}" for k, v in extra_meta.items()) + "\n")
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval=FILL)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, FILL) for k in fieldnames})
    return path


def read_csv(path: str | Path) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    meta: Dict[str, Any] = {}
    body_start = 0
    for i, line in enumerate(lines):
        if line.startswith("#"):
            payload = line.lstrip("# ").strip()
            if payload.lower().startswith("meta "):
                payload = payload[5:]
            for chunk in payload.split(";"):
                if "=" in chunk:
                    k, v = chunk.split("=", 1)
                    meta[k.strip()] = v.strip()
            body_start = i + 1
        else:
            break
    data = list(csv.DictReader(lines[body_start:])) if body_start < len(lines) else []
    return meta, data
