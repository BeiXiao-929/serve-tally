"""benchmarks/plot.py —— 出图（缺数据就画「no data」，绝不因为没跑实验而崩）。

四张图对应三个问题
------------------
1. `fig_load.png`     并发 1→N：TPOT 与吞吐谁涨得快（P1 的主图）
2. `fig_matrix.png`   prompt × batch 的吞吐 + OOM/超预算格子的位置（P2 的主图）
3. `fig_bw.png`       聚合有效带宽 vs batch：上升 / 平台 / 掉头，瓶颈在哪一段
4. `fig_ttft.png`     TTFT p50/p90 随并发的放大（排队成本）
5. `fig_overview.png` 上面四张的 2×2 拼版（README 顶部用）

两条约定（与另外两个仓库一致）
------------------------------
- **图内文字用英文**：matplotlib 默认字体没有中文字形，写中文会渲染成方框。
- **不手改 PNG**：每张图都能被 `make plots` 从 `results/*.csv` 重画出来。

数据准备在 `common/series.py`（不依赖 matplotlib），所以那部分能在任何环境测。
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional

from common.series import by_prompt, load_summary, ok_only, to_num

os.environ.setdefault("MPLBACKEND", "Agg")   # 无显示环境也要能出图

import matplotlib.pyplot as plt               # noqa: E402

C = {"ok": "#2c7fb8", "warn": "#d95f0e", "bad": "#c51b8a",
     "grid": "#d9d9d9", "text": "#333333"}
STATUS_MARK = {"oom": ("x", C["bad"]), "skipped_budget": ("s", C["warn"]),
               "skipped_after_oom": ("^", C["warn"]), "rejected": ("v", C["warn"])}


def _style(ax, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_xlabel(xlabel, color=C["text"], fontsize=9)
    ax.set_ylabel(ylabel, color=C["text"], fontsize=9)
    ax.set_title(title, color=C["text"], fontsize=10)
    ax.grid(True, color=C["grid"], linewidth=0.6, alpha=0.8)
    ax.tick_params(labelsize=8, colors=C["text"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _empty(ax, title: str, why: str) -> None:
    ax.set_title(title, color=C["text"], fontsize=10)
    ax.text(0.5, 0.5, why, ha="center", va="center", fontsize=9,
            color=C["warn"], transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])


def _color(i: int, n: int):
    return list(plt.cm.viridis(i / max(1, n - 1)))[:3]


def plot_load(ax, rows: List[dict], meta: Dict[str, str]) -> None:
    rows = sorted(ok_only(rows), key=lambda r: r["concurrency"])
    if not rows:
        _empty(ax, "Throughput / TPOT vs concurrency", "no data: run `make load`")
        return
    xs = [r["concurrency"] for r in rows]
    ax.plot(xs, [r.get("tok_s") for r in rows], "o-", color=C["ok"],
            label="throughput (tok/s)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    _style(ax, "concurrency", "tok/s", "Throughput vs concurrency")

    ax2 = ax.twinx()
    ax2.plot(xs, [r.get("tpot_p50_ms") for r in rows], "s--", color=C["warn"],
             label="TPOT p50 (ms)")
    ax2.margins(y=0.25)      # 副轴自动缩放会把 2.38–2.53 拉满，看着像 TPOT 也在翻倍
    ax2.set_ylabel("TPOT p50 (ms)", color=C["warn"], fontsize=9)
    ax2.tick_params(labelsize=8, colors=C["warn"])
    for s in ("top", "left"):
        ax2.spines[s].set_visible(False)
    ax2.spines["right"].set_color(C["warn"])
    ax.text(0.02, 0.96, f"cfg {meta.get('cache', '?')}/{meta.get('graph', '?')}",
            transform=ax.transAxes, fontsize=7, color=C["text"], va="top")


def plot_matrix(ax, rows: List[dict]) -> None:
    if not ok_only(rows):
        _empty(ax, "Throughput vs batch (per prompt)", "no data: run `make matrix`")
        return
    groups = by_prompt(rows)
    for i, (p, seq) in enumerate(groups.items()):
        ax.plot([r["concurrency"] for r in seq], [r.get("tok_s") for r in seq],
                "o-", color=_color(i, len(groups)), label=f"prompt={p}")
        for r in seq:
            st = r.get("status")
            if st in STATUS_MARK and r["concurrency"]:
                marker, mc = STATUS_MARK[st]
                ax.plot([r["concurrency"]], [0], marker=marker, color=mc, ms=6,
                        clip_on=False)
    ax.set_xscale("log", base=2)
    _style(ax, "batch (log2)", "tok/s", "Throughput vs batch")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.text(0.02, 0.96, "markers at bottom: x=OOM  s=over budget", transform=ax.transAxes,
            fontsize=7, color=C["text"], va="top")


def plot_bw(ax, rows: List[dict], meta: Dict[str, str]) -> None:
    rows = [r for r in ok_only(rows) if isinstance(r.get("eff_bw_gbps"), float)]
    if not rows:
        _empty(ax, "Effective bandwidth vs batch", "no data: run `make matrix`")
        return
    groups = by_prompt(rows)
    for i, (p, seq) in enumerate(groups.items()):
        ax.plot([r["concurrency"] for r in seq], [r["eff_bw_gbps"] for r in seq],
                "o-", color=_color(i, len(groups)), label=f"prompt={p}")
    peak = to_num(meta.get("peak_bw_gbps"))
    if peak:
        ax.axhline(peak, color=C["bad"], ls=":", lw=1, label=f"peak {peak:.0f} GB/s")
    ax.set_xscale("log", base=2)
    _style(ax, "batch (log2)", "effective GB/s", "Effective bandwidth vs batch")
    ax.legend(fontsize=7, frameon=False, loc="upper right")


def plot_ttft(ax, rows: List[dict]) -> None:
    rows = sorted(ok_only(rows), key=lambda r: r["concurrency"])
    if not rows:
        _empty(ax, "TTFT vs concurrency", "no data: run `make load`")
        return
    xs = [r["concurrency"] for r in rows]
    for key, color, lab in (("ttft_p50_ms", C["ok"], "p50"),
                            ("ttft_p90_ms", C["warn"], "p90")):
        ys = [r.get(key) for r in rows]
        if all(isinstance(y, float) for y in ys):
            ax.plot(xs, ys, "o-", color=color, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    _style(ax, "concurrency", "TTFT (ms)", "TTFT p50 / p90 vs concurrency")
    ax.legend(fontsize=7, frameon=False)


def footer(fig, texts: List[str]) -> None:
    fig.text(0.01, 0.005, " | ".join(t for t in texts if t),
             fontsize=6.5, color="#666666")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="从 results/*.csv 出图")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    results, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lmeta, load_rows = load_summary(results, "loadsum")
    mmeta, matrix_rows = load_summary(results, "matrix")
    env_txt = mmeta.get("gpu") or lmeta.get("gpu") or "unknown"
    src = f"load:{lmeta.get('source', '-')} matrix:{mmeta.get('source', '-')}"

    singles = [
        ("fig_load.png", plot_load, (load_rows, lmeta)),
        ("fig_matrix.png", plot_matrix, (matrix_rows,)),
        ("fig_bw.png", plot_bw, (matrix_rows, mmeta)),
        ("fig_ttft.png", plot_ttft, (load_rows,)),
    ]
    for name, fn, data in singles:
        fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=160)
        fn(ax, *data)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        footer(fig, [env_txt, src])
        fig.savefig(out / name)
        plt.close(fig)
        print(f"  {out / name}")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), dpi=160)
    plot_load(axes[0, 0], load_rows, lmeta)
    plot_matrix(axes[0, 1], matrix_rows)
    plot_bw(axes[1, 0], matrix_rows, mmeta)
    plot_ttft(axes[1, 1], load_rows)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    footer(fig, [env_txt, src])
    fig.savefig(out / "fig_overview.png")
    plt.close(fig)
    print(f"  {out / 'fig_overview.png'}")

    if not load_rows and not matrix_rows:
        print("\n[提示] results/ 里没有 loadsum_*.csv / matrix_*.csv —— 图都画成了「no data」。"
              "\n       先 make load / make matrix，再 make plots。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
