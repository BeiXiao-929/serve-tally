"""tools/fill_tables 的自检：只改标记内的内容，没数据绝不编数字。"""
from __future__ import annotations

import pathlib

from common import io
from tools import fill_tables as ft

MARKED = """# demo

前言不动。

<!-- AUTO:budget -->
旧表待替换
<!-- /AUTO:budget -->

<!-- AUTO:load -->
尚未实测
<!-- /AUTO:load -->

中间也不动。

<!-- AUTO:matrix -->
尚未实测
<!-- /AUTO:matrix -->

结尾不动。
"""


def test_budget_table_has_expected_edges():
    tbl = ft.build_budget("qwen3-0.6b", 8.0, 0.85, 0.6, (128, 2048), 128)
    assert "| 128 | 128 | 256 | **32** |" in tbl
    assert "| 2048 | 128 | 2176 | **16** |" in tbl
    assert "112.0 KiB" in tbl


def test_apply_block_replaces_only_inside(tmp_path):
    text = ft.apply_block(MARKED, "load", "| a |\n|---|\n| 1 |", "已用 x", [])
    assert "| a |" in text
    assert "尚未实测" in text                        # matrix 块没被碰
    assert text.startswith("# demo\n\n前言不动。")
    assert text.endswith("结尾不动。\n")


def test_apply_block_keeps_text_when_no_data():
    report: list = []
    text = ft.apply_block(MARKED, "load", None, "缺 loadsum_*.csv", report)
    assert text == MARKED
    assert any("保持原样" in r for r in report)


def test_apply_block_skips_nested_marker():
    nested = "<!-- AUTO:load -->\n<!-- AUTO:matrix -->\nx\n<!-- /AUTO:matrix -->\n<!-- /AUTO:load -->\n"
    report: list = []
    out = ft.apply_block(nested, "load", "| t |", "已用", report)
    assert out == nested
    assert any("嵌套" in r for r in report)


def test_apply_block_missing_marker():
    report: list = []
    out = ft.apply_block("# 没有标记\n", "load", "| t |", "已用", report)
    assert out == "# 没有标记\n"
    assert any("没有对应标记" in r for r in report)


def _write_loadsum(d: pathlib.Path) -> None:
    io.write_csv(d / "loadsum_20260101_000000.csv",
                 [{"concurrency": 1, "status": "ok", "ttft_p50_ms": 10.0,
                   "tpot_p50_ms": 5.0, "tok_s": 200.0, "goodput_rps": 9.0,
                   "eff_bw_gbps": 100.0, "config": "cache=off,graph=off"},
                  {"concurrency": 4, "status": "ok", "ttft_p50_ms": 12.0,
                   "tpot_p50_ms": 8.0, "tok_s": 700.0, "goodput_rps": 30.0,
                   "eff_bw_gbps": 180.0, "config": "cache=off,graph=off"}],
                 {"gpu": "fake"}, {"slo_ttft_ms": 1000, "slo_tpot_ms": 50})


def _write_matrix(d: pathlib.Path) -> None:
    io.write_csv(d / "matrix_20260101_000000.csv",
                 [{"prompt": 128, "concurrency": 1, "status": "ok", "tok_s": 200.0,
                   "config": "cache=off,graph=off"},
                  {"prompt": 128, "concurrency": 16, "status": "oom", "tok_s": ft.FILL,
                   "config": "cache=off,graph=off"},
                  {"prompt": 2048, "concurrency": 1, "status": "skipped_budget",
                   "tok_s": ft.FILL, "config": "cache=off,graph=off"}],
                 {"gpu": "fake"}, {"token_cap": 35684})


def test_build_load_sorts_and_keeps_meta(tmp_path):
    _write_loadsum(tmp_path)
    tbl, note = ft.build_load(tmp_path)
    assert tbl is not None and "loadsum_20260101_000000.csv" in tbl
    assert tbl.index("| 1 |") < tbl.index("| 4 |"), "按并发升序"
    assert "SLO TTFT≤1000" in tbl
    assert "已用" in note


def test_build_load_missing_returns_none(tmp_path):
    tbl, note = ft.build_load(tmp_path)
    assert tbl is None and "make load" in note


def test_build_matrix_renders_status_codes(tmp_path):
    _write_matrix(tmp_path)
    tbl, _ = ft.build_matrix(tmp_path)
    assert tbl is not None
    assert "200.0" in tbl and "OOM" in tbl and "BUD" in tbl
    assert "token 上限 35684" in tbl


def test_main_end_to_end_keeps_unmeasured(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_bytes(MARKED.encode("utf-8"))
    results = tmp_path / "results"
    results.mkdir()

    rc = ft.main(["--readme", str(readme), "--results", str(results)])
    assert rc == 0

    text = readme.read_text(encoding="utf-8")
    assert "尚未实测" in text, "没有数据时必须保持原样，不能编数字"
    assert "| 2048 | 128 | 2176 | **16** |" in text, "预算表由公式生成，永远可填"
    report = (results / "FILL_REPORT.md").read_text(encoding="utf-8")
    assert "keep" or "保持原样" in report
