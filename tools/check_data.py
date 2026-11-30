"""核对 README 的 AUTO 块与 results/*.csv 是否同步（fill 的验收端）。

`fill` 负责写，这个负责验。分开的理由：让 fill 自己验自己，「文档被手工改过」
和「CSV 更新了但没跑 fill」这两种偏差别都发现不了。

做法是直接拿 `fill_tables` 的生成结果与 README 现有内容比对——
不另写一套解析，否则 fill 改了格式、check 还在按旧格式验，反而制造假阳性。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from tools import fill_tables as ft

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"


def block_of(text: str, name: str) -> Optional[str]:
    m = re.search(ft.AUTO_RE.format(name=name), text, re.S)
    return m.group(1).strip() if m else None


def check_blocks(readme: str) -> Tuple[int, List[str]]:
    checks = [
        ("load", lambda: ft.build_load(RESULTS)),
        ("matrix", lambda: ft.build_matrix(RESULTS)),
    ]
    bad, notes = 0, []
    for name, build in checks:
        expected, note = build()
        actual = block_of(readme, name)
        if actual is None:
            notes.append(f"[FAIL] README 缺 AUTO:{name} 块")
            bad += 1
            continue
        if expected is None:
            # 没有数据源是合法状态：只要文档没写死数字就行
            if "尚未实测" in actual or "__FILL__" in actual:
                notes.append(f"[OK]   AUTO:{name} 无数据源，文档保持占位")
            else:
                notes.append(f"[FAIL] AUTO:{name} 无数据源，但文档里有内容")
                bad += 1
            continue
        if actual != expected.strip():
            notes.append(f"[FAIL] AUTO:{name} 与数据不一致（{note}）")
            bad += 1
        else:
            notes.append(f"[OK]   AUTO:{name} 与数据一致（{note}）")
    return bad, notes


def main() -> int:
    readme_path = REPO / "README.md"
    if not readme_path.exists():
        print("[FAIL] 找不到 README.md", file=sys.stderr)
        return 1
    bad, notes = check_blocks(readme_path.read_text(encoding="utf-8"))
    print("\n".join(notes))
    if bad:
        print(f"\n{bad} 处不一致。跑 `make fill` 重新生成，确认差异后再提交。",
              file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
