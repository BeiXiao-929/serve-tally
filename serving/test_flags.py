"""serving/flags 的自检：候选解析、缺参数报错、版本锁定。

这一组守的是「参数有出处」：名字必须来自引擎自己的 `--help`，
找不到要**报错并给出相近的名字**，不能退回一个记忆里的字符串。
"""
from __future__ import annotations

import pytest

from serving import flags

HELP_OLD = """
  --disable-radix-cache
  --disable-cuda-graph
  --cuda-graph-max-bs N
  --enable-metrics
  --max-running-requests N
  --context-length N
  --mem-fraction-static F
"""

HELP_NEW = """
  --disable-radix-cache
  --disable-decode-cuda-graph
  --disable-prefill-cuda-graph
  --cuda-graph-max-bs-decode N
  --enable-metrics
  --max-running-requests N
  --context-length N
  --mem-fraction-static F
"""


def test_resolve_prefers_first_matching_candidate():
    assert flags.resolve("sglang", "graph_off", HELP_OLD)[0] == "--disable-cuda-graph"
    assert flags.resolve("sglang", "graph_off", HELP_NEW)[0] == "--disable-decode-cuda-graph"


def test_resolve_flags_verified_state():
    _, ok_old = flags.resolve("sglang", "graph_off", HELP_OLD)
    _, ok_none = flags.resolve("sglang", "graph_off", "")
    assert ok_old is True and ok_none is False, "引擎没装时要标记为未核对，不能假装核对过"


def test_resolve_missing_raises_with_suggestion():
    with pytest.raises(flags.FlagMissing) as exc:
        flags.resolve("sglang", "graph_max_bs", "  --cuda-graph-bs N\n  --max-running-requests N\n")
    msg = str(exc.value)
    assert "graph_max_bs" in msg
    # 只有同一词根的参数才算「相近」，别把 --max-running-requests 也算进去
    assert "--cuda-graph-bs" in msg
    assert "--max-running-requests" not in msg


def test_resolve_unknown_key_raises():
    with pytest.raises(KeyError):
        flags.resolve("sglang", "no_such_key", HELP_OLD)


def test_check_all_ok_with_old_help():
    ok, rows = flags.check("sglang", HELP_OLD)
    assert ok
    assert {r["status"] for r in rows} == {"OK"}


def test_check_fails_when_required_missing():
    ok, rows = flags.check("sglang", "  --something-else\n")
    assert not ok
    missing = {r["key"] for r in rows if r["status"] == "MISSING"}
    assert {"cache_off", "graph_off", "max_seqs", "ctx", "mem_frac"} <= missing


def test_check_engine_not_installed_is_unverified_not_ok():
    ok, rows = flags.check("sglang", "")
    assert not ok
    assert all(r["status"] == "UNVERIFIED" for r in rows)


def test_pin_roundtrip(tmp_path):
    p = tmp_path / "engines.txt"
    p.write_text("# 锁版本\nsglang==0.4.9\n", encoding="utf-8")
    assert flags.read_pin(p) == {"sglang": "0.4.9"}
    flags.write_pin("sglang", "0.5.2", p)
    assert flags.read_pin(p) == {"sglang": "0.5.2"}
    text = p.read_text(encoding="utf-8")
    assert text.count("sglang==") == 1, "同一引擎只该留一行，否则读到的版本不确定"


def test_pin_appends_new_engine(tmp_path):
    p = tmp_path / "engines.txt"
    p.write_text("", encoding="utf-8")
    flags.write_pin("vllm", "0.34.0", p)
    assert flags.read_pin(p)["vllm"] == "0.34.0"


def test_every_spec_entry_has_reason():
    """每个开关都要写「为什么需要它」，否则下一个人不知道该不该删。"""
    for engine, spec in flags.SPEC.items():
        for key, item in spec["flags"].items():
            assert item["candidates"], f"{engine}.{key} 没有候选名"
            assert item["why"].strip(), f"{engine}.{key} 没写理由"
