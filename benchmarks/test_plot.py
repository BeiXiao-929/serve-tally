"""出图自检。

分两层：
1. **数据准备**（`common/series.py`）不依赖 matplotlib → 任何环境都要跑；
2. **渲染**（`benchmarks/plot.py`）需要 matplotlib → 用 importorskip，没装就跳过。

这么分是因为真正容易错的是「读表、转数、排序」，渲染反倒不容易错；
把整组测试都挂在 importorskip 下面，等于让最该守的部分没人守。
"""
from __future__ import annotations

import pathlib

import pytest

from common import io, series


def _loadsum(d: pathlib.Path) -> None:
    io.write_csv(d / "loadsum_20260101_000000.csv",
                 [{"concurrency": 4, "status": "ok", "ttft_p50_ms": 18.0,
                   "ttft_p90_ms": 30.0, "tpot_p50_ms": 9.0, "tok_s": 700.0,
                   "goodput_rps": 30.0, "eff_bw_gbps": 180.0,
                   "config": "cache=on,graph=on"},
                  {"concurrency": 1, "status": "ok", "ttft_p50_ms": 10.0,
                   "ttft_p90_ms": 12.0, "tpot_p50_ms": 5.0, "tok_s": 200.0,
                   "goodput_rps": 9.0, "eff_bw_gbps": 100.0,
                   "config": "cache=on,graph=on"}],
                 {"gpu": "fake", "peak_bw_gbps": 272.0},
                 {"slo_ttft_ms": 1000, "slo_tpot_ms": 50})


def _matrix(d: pathlib.Path) -> None:
    io.write_csv(d / "matrix_20260101_000000.csv",
                 [{"prompt": 128, "concurrency": 1, "status": "ok", "tok_s": 200.0,
                   "eff_bw_gbps": 210.0, "config": "cache=on,graph=on"},
                  {"prompt": 128, "concurrency": 16, "status": "oom", "tok_s": io.FILL,
                   "eff_bw_gbps": io.FILL, "config": "cache=on,graph=on"},
                  {"prompt": 2048, "concurrency": 4, "status": "ok", "tok_s": 800.0,
                   "eff_bw_gbps": 240.0, "config": "cache=on,graph=on"}],
                 {"gpu": "fake", "peak_bw_gbps": 272.0}, {"token_cap": 35684})


# ---------------- 数据准备（不需要 matplotlib） ----------------

def test_load_summary_converts_numbers(tmp_path):
    _loadsum(tmp_path)
    meta, rows = series.load_summary(tmp_path, "loadsum")
    assert meta["gpu"] == "fake"
    assert meta["source"].startswith("loadsum_")
    # 读表保持 CSV 原序（排序是画图那一步的事），这里只验类型
    assert {r["concurrency"] for r in rows} == {1, 4}
    assert all(isinstance(r["concurrency"], int) for r in rows)
    assert all(isinstance(r["tok_s"], float) for r in rows)


def test_load_summary_missing_returns_empty(tmp_path):
    meta, rows = series.load_summary(tmp_path, "loadsum")
    assert meta == {} and rows == []


def test_by_prompt_sorts_and_groups(tmp_path):
    _matrix(tmp_path)
    _, rows = series.load_summary(tmp_path, "matrix")
    groups = series.by_prompt(rows)
    assert list(groups) == [128, 2048]          # 按 prompt 升序
    assert [r["concurrency"] for r in groups[128]] == [1, 16]


def test_ok_only_filters_status(tmp_path):
    _matrix(tmp_path)
    _, rows = series.load_summary(tmp_path, "matrix")
    assert len(series.ok_only(rows)) == 2
    assert all(r["status"] == "ok" for r in series.ok_only(rows))


def test_to_num_tolerates_fill():
    assert series.to_num(io.FILL) is None
    assert series.to_num("12.5") == 12.5
    assert series.to_num(None) is None


# ---------------- 渲染（需要 matplotlib） ----------------
# 注意：importorskip 不能写在模块级——那会让上面 5 个数据用例一起被跳过，
# 而它们恰恰是最该跑的部分。放进 fixture，只让「渲染」这两个用例跳过。


@pytest.fixture()
def plot_mod():
    pytest.importorskip("matplotlib", reason="出图需要 matplotlib（pip install matplotlib）")
    from benchmarks import plot as P
    return P


def test_empty_results_still_renders(plot_mod, tmp_path):
    """没有 CSV 时不许抛异常：这决定了 `make plots` 能不能在 P0 阶段就跑。"""
    out = tmp_path / "figs"
    assert plot_mod.main(["--results", str(tmp_path), "--out", str(out)]) == 0
    names = {"fig_load.png", "fig_matrix.png", "fig_bw.png", "fig_ttft.png",
             "fig_overview.png"}
    assert names <= {p.name for p in out.iterdir()}
    assert all((out / n).stat().st_size > 1000 for n in names)


def test_with_data_renders_all(plot_mod, tmp_path):
    _loadsum(tmp_path)
    _matrix(tmp_path)
    out = tmp_path / "figs"
    assert plot_mod.main(["--results", str(tmp_path), "--out", str(out)]) == 0
    for n in ("fig_load.png", "fig_matrix.png", "fig_bw.png", "fig_overview.png"):
        assert (out / n).stat().st_size > 5000, f"{n} 太小，可能没画上数据"
