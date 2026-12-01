"""用 results/*.csv 回填 README 的表。文档数字与 CSV 对不上是最容易出的丑。"""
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


def _ok(r: Dict[str, str]) -> bool:
    """ok 列缺失或非数字时按有效处理：老 CSV 没有这一列，不能因此整份丢掉。"""
    v = r.get("ok")
    if v in (None, ""):
        return True
    try:
        return float(v) > 0
    except (TypeError, ValueError):
        return True


def _one_table(p: Path, meta: Dict[str, str], rows: List[Dict[str, str]]) -> str:
    lines = ["| concurrency | TTFT p50 ms | TPOT p50 ms | tok/s | goodput /s "
             "| B_eff GB/s | hit | status |",
             "|---|---|---|---|---|---|---|---|"]
    # hit 列是 P1 归因的前提：同样是「生产配置」，命中率 0 与 0.9 的 TTFT 差着量级。
    # 命中率拿不到时写 __FILL__，不写 0——0 表示「查过、没命中」。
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
    return "\n".join(lines)


def build_load(results: Path) -> Tuple[Optional[str], str]:
    files = sorted(results.glob("loadsum_*.csv"))
    if not files:
        return None, "缺 `loadsum_*.csv`（先跑 `make load`）"

    # 同一 prompt 长度下可能有多组 cache×graph。凑到两组以上才出「四格对比」，
    # 一组或字段缺失时退回原来的单表——常见情况别因为支持对比而变复杂。
    groups: Dict[tuple, tuple] = {}
    skipped = 0
    for f in files:
        meta, rows = io.read_csv(f)
        if not rows:
            continue
        # 全失败的轮次（ok 全 0）不进表：它证明的是请求被拒（比如 prompt 超长），
        # 不是性能数据。曾经因为 prompt_len 取最大，把一组全 400 的轮次选进了 README。
        if not any(_ok(r) for r in rows):
            skipped += 1
            continue
        # 第四位是引擎版本：fp8 KV 只能跑 V0，同 prompt 长度下 V0/V1 会撞同一个
        # (cache, graph) 组合。不区分的话，新跑的 V0 会把旧的 V1 格挤掉
        key = (str(meta.get("prompt_len_approx")),
               str(meta.get("engine_variant") or "v1"),
               str(meta.get("cache")), str(meta.get("graph")))
        groups[key] = (f, meta, rows)
    if not groups:
        return None, "loadsum 都是空的（或全部轮次 ok=0）"

    pls = [int(k[0]) for k in groups if k[0].isdigit()]
    if not pls:
        # 老 CSV 没有 prompt_len_approx：退回「取最新一份」
        p, meta, rows = next(reversed(list(groups.values())))
        return _one_table(p, meta, rows), f"已用 {p.name}"

    pl = str(max(pls))
    fam_all = {k: v for k, v in groups.items() if k[0] == pl}
    # 同一 prompt 长度下可能混着 V0 与 V1：优先渲染 v1（P1 四格都在 V1 上跑），
    # 没有 v1 才退回出现最多的那一版。混着渲染会得到「三格 V1 + 一格 V0」的废表
    counts: Dict[str, int] = {}
    for k in fam_all:
        counts[k[1]] = counts.get(k[1], 0) + 1
    pick = "v1" if "v1" in counts else max(counts, key=lambda x: counts[x])
    fam = {k: v for k, v in fam_all.items() if k[1] == pick}
    if len(fam) == 1:
        p, meta, rows = next(iter(fam.values()))
        return _one_table(p, meta, rows), f"已用 {p.name}"

    # 四格对比：按 (cache, graph) 固定 A/B/C/D 顺序，缺哪格就少一列
    order = [("off", "off", "A"), ("on", "off", "B"), ("off", "on", "C"), ("on", "on", "D")]
    cols = [(t, c, g, fam[(pl, pick, c, g)]) for c, g, t in order
            if (pl, pick, c, g) in fam]
    head = ("| concurrency | "
            + " | ".join(f"{t} cache {c} / graph {g}" for t, c, g, _ in cols) + " |")
    sep = "|---" * (len(cols) + 1) + "|"
    conc = sorted({int(r["concurrency"]) for *_, (_, _, rows) in cols for r in rows
                   if str(r.get("concurrency", "")).isdigit()})

    def wide(field: str, nd: int) -> List[str]:
        out = [head, sep]
        for n in conc:
            cells = []
            for *_, (_, _, rows) in cols:
                r = next((x for x in rows if str(x.get("concurrency")) == str(n)), None)
                cells.append(fnum(r.get(field), nd) if r else FILL)
            out.append(f"| {n} | " + " | ".join(cells) + " |")
        return out

    meta0 = cols[0][3][1]
    src = "、".join(f"`{v[0].name}`" for *_, v in cols)
    lines = [f"`prompt≈{pl} token`，四格同帧对比，行是并发、列是配置：", ""]
    lines += ["**TTFT p50（ms）**", ""] + wide("ttft_p50_ms", 2) + [""]
    lines += ["**TPOT p50（ms）**", ""] + wide("tpot_p50_ms", 2) + [""]
    lines.append(f"> 来源 {src}；SLO TTFT≤{meta0.get('slo_ttft_ms')} ms、"
                 f"TPOT≤{meta0.get('slo_tpot_ms')} ms。")
    return "\n".join(lines), f"四格对比：{src}"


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
