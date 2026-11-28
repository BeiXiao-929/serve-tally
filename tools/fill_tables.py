"""tools/fill_tables.py —— 用 results/*.csv 回填 README 里的表。

为什么必须有这个工具
--------------------
上一轮在 kernel 仓库里查出的最严重问题，不是代码 bug，而是**文档里的数字和 CSV 对不上**：
表是手写的，跑完实验没人回去改，于是同一张表混了两轮数据，正文还引用了更早的第三轮。

根治办法只有一个：**表只在一处生成**。README 里留 `<!-- AUTO:xxx -->` 标记，
`make fill` 从 CSV 重新算、整块替换。人手不碰表，就没机会写错。

三个块
------
| 块名 | 数据来源 | 说明 |
|---|---|---|
| `budget` | `common.kv_budget`（公式） | 不需要跑服务，随时可算 |
| `load` | 最新 `loadsum_*.csv` | 并发阶梯 |
| `matrix` | 最新 `matrix_*.csv` | prompt × batch 网格 |

没有数据时**不改动原块**，并在 `results/FILL_REPORT.md` 里写清缺什么——
「宁可空着也不要编」这条纪律，和 `__FILL__` 是同一件事。

验收标准
--------
- 无数据 → 退出码 0，README 不变，报告里逐条说明缺什么
- 有数据 → 只替换标记之间的内容，标记外的文字一个字符都不动
- 区块内嵌套了别的 AUTO 标记 → 跳过并报警（替换会吞掉内层）
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from common import io, kv_budget

REPO = Path(__file__).resolve().parent.parent
AUTO_RE = r"<!-- AUTO:{name} -->\n(.*?)\n<!-- /AUTO:{name} -->"
FILL = io.FILL


def latest(results: Path, prefix: str) -> Optional[Path]:
    files = sorted(results.glob(f"{prefix}_*.csv"))
    return files[-1] if files else None


def fnum(x, nd: int = 1) -> str:
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return FILL


def build_budget(model: str, gpu_mem: float, util: float, overhead: float,
                 prompts: Tuple[int, ...], out_len: int) -> str:
    s = kv_budget.summarize(model, gpu_mem, util, overhead,
                            prompts=prompts, out_len=out_len)
    lines = ["| prompt | out | 每序列 tokens | batch 上限 | batch 阶梯 |",
             "|---|---|---|---|---|"]
    for r in s["matrix"]:
        lines.append(f"| {r['prompt']} | {r['out']} | {r['per_seq_tokens']} "
                     f"| **{r['max_batch']}** | {r['batch_ladder']} |")
    lines.append("")
    lines.append(f"> 由 `make budget` 算出：每 token {s['kv_kib_per_token']} KiB，"
                 f"预算 {s['kv_budget_gib']} GiB ⇒ 硬上限 {s['max_tokens_hard']} token，"
                 f"规划 {s['max_tokens_planned']}（安全系数 {s['safety']}）。")
    return "\n".join(lines)


def build_load(results: Path) -> Tuple[Optional[str], str]:
    p = latest(results, "loadsum")
    if not p:
        return None, "缺 `loadsum_*.csv`（先跑 `make load`）"
    meta, rows = io.read_csv(p)
    if not rows:
        return None, f"{p.name} 是空的"
    # hit 列是 P1 归因的前提：同样是「生产配置」，命中率 0 与 0.9 的 TTFT 差着量级。
    # 命中率拿不到时写 __FILL__，不写 0——0 表示「查过、没命中」。
    lines = ["| concurrency | TTFT p50 ms | TPOT p50 ms | tok/s | goodput /s "
             "| B_eff GB/s | hit | status |",
             "|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: float(x.get("concurrency") or 0)):
        lines.append(f"| {r.get('concurrency')} | {fnum(r.get('ttft_p50_ms'), 2)} "
                     f"| {fnum(r.get('tpot_p50_ms'), 2)} | {fnum(r.get('tok_s'))} "
                     f"| {fnum(r.get('goodput_rps'), 3)} | {fnum(r.get('eff_bw_gbps'))} "
                     f"| {fnum(r.get('cache_hit_rate'), 3)} "
                     f"| {r.get('status')} |")
    lines.append("")
    lines.append(f"> 来源 `{p.name}`；配置 `{rows[0].get('config')}`；"
                 f"负载 `{rows[0].get('prompt_mode') or 'cold'}`；"
                 f"SLO TTFT≤{meta.get('slo_ttft_ms')} ms、TPOT≤{meta.get('slo_tpot_ms')} ms。")
    return "\n".join(lines), f"已用 {p.name}"


def build_matrix(results: Path) -> Tuple[Optional[str], str]:
    p = latest(results, "matrix")
    if not p:
        return None, "缺 `matrix_*.csv`（先跑 `make matrix`）"
    meta, rows = io.read_csv(p)
    if not rows:
        return None, f"{p.name} 是空的"

    short = {"ok": "", "oom": "OOM", "skipped_budget": "BUD",
             "skipped_after_oom": "SKP", "rejected": "REJ", "conn": "CONN"}
    prompts = sorted({int(r["prompt"]) for r in rows})
    batches = sorted({int(r["concurrency"]) for r in rows})
    head = "| prompt \\ batch | " + " | ".join(str(b) for b in batches) + " |"
    lines = [head, "|" + "---|" * (len(batches) + 1)]
    idx = {(int(r["prompt"]), int(r["concurrency"])): r for r in rows}
    for pr in prompts:
        cells = []
        for b in batches:
            r = idx.get((pr, b))
            if not r:
                cells.append("-")
            elif r["status"] == "ok":
                cells.append(fnum(r.get("tok_s")))
            else:
                cells.append(short.get(r["status"], r["status"]))
        lines.append(f"| {pr} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(f"> 单元格是 tok/s。BUD=超预算未测、OOM=显存不够、SKP=更小 batch 已 OOM、REJ=服务端拒绝。"
                 f"来源 `{p.name}`，配置 `{rows[0].get('config')}`，"
                 f"token 上限 {meta.get('token_cap')}。")
    return "\n".join(lines), f"已用 {p.name}"


def apply_block(text: str, name: str, table: Optional[str], note: str,
                report: List[str]) -> str:
    pat = re.compile(AUTO_RE.format(name=re.escape(name)), re.S)
    m = pat.search(text)
    if not m:
        report.append(f"- `{name}`：README 里没有对应标记，跳过")
        return text
    if "<!-- AUTO:" in m.group(1):
        report.append(f"- `{name}`：区块内嵌套了其它 AUTO 标记，跳过（替换会吞掉内层）")
        return text
    if table is None:
        report.append(f"- `{name}`：{note}，保持原样")
        return text
    report.append(f"- `{name}`：{note}")
    return pat.sub(lambda mm: f"<!-- AUTO:{name} -->\n{table}\n<!-- /AUTO:{name} -->", text)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="从 results/*.csv 回填 README 的表")
    ap.add_argument("--results", default=str(REPO / "results"))
    ap.add_argument("--readme", default=str(REPO / "README.md"))
    ap.add_argument("--model", default="qwen3-0.6b", choices=sorted(kv_budget.MODELS))
    ap.add_argument("--gpu-mem", type=float, default=8.0)
    ap.add_argument("--util", type=float, default=0.85)
    ap.add_argument("--overhead", type=float, default=0.6)
    ap.add_argument("--prompts", default="128,512,2048")
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    results = Path(args.results)
    readme = Path(args.readme)
    text = readme.read_text(encoding="utf-8")
    report: List[str] = []
    prompts = tuple(int(x) for x in args.prompts.split(",") if x.strip())

    budget = build_budget(args.model, args.gpu_mem, args.util, args.overhead,
                          prompts, args.out_len)
    text = apply_block(text, "budget", budget, "由公式算出，不依赖实测", report)

    load_tbl, load_note = build_load(results)
    text = apply_block(text, "load", load_tbl, load_note, report)

    matrix_tbl, matrix_note = build_matrix(results)
    text = apply_block(text, "matrix", matrix_tbl, matrix_note, report)

    if args.dry_run:
        print("（dry-run，未写文件）")
    else:
        readme.write_bytes(text.encode("utf-8"))
    print(f"报告：{results / 'FILL_REPORT.md'}")
    for line in report:
        print(line)

    missing = [line for line in report if "保持原样" in line]
    body = ["# 回填报告", "",
            "由 `python -m tools.fill_tables` 生成。只替换 `AUTO` 标记之间的内容。", ""]
    body += report
    if missing:
        body += ["", "## 仍然空着的块（不编数字）", ""]
        body += [f"- {m.lstrip('- ')}" for m in missing]
        body += ["", "> 没有数据就保持「尚未实测」。README 里的空，比错的数字诚实。"]
    results.mkdir(parents=True, exist_ok=True)
    (results / "FILL_REPORT.md").write_bytes(("\n".join(body) + "\n").encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
