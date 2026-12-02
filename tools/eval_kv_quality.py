"""FP8 vs BF16 KV Cache 精度代价评估：对比贪心 token 一致率、logprob 漂移与生成 PPL 代理。

用法：
  1) 分别采集基线(bf16)与量化(fp8)输出：
     python -m tools.eval_kv_quality collect --base-url http://127.0.0.1:30000 --tag bf16
     python -m tools.eval_kv_quality collect --base-url http://127.0.0.1:30000 --tag fp8
  2) 对照两次结果：
     python -m tools.eval_kv_quality compare results/kv_qual_bf16_*.json results/kv_qual_fp8_*.json
"""
from __future__ import annotations

import argparse
import json
import math
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from common import env as envmod
from common import io

DEFAULT_PROMPTS = [
    {"id": "math_1", "prompt": "Solve step by step: If a GPU has 272 GB/s memory bandwidth and reads 2.3 GB of weights per token, what is the theoretical minimum TPOT in milliseconds?"},
    {"id": "code_1", "prompt": "Write a Python function `binary_search(arr, target)` returning the index or -1, followed by a brief complexity note."},
    {"id": "sys_1", "prompt": "Explain why LLM autoregressive decoding is memory-bandwidth bound at batch size 1, and how continuous batching shifts the bottleneck."},
    {"id": "fact_1", "prompt": "Summarize the difference between CUDA Runtime API cudaLaunchKernel and Driver API cuLaunchKernel in 3 concise sentences."},
]


def query_completion(base_url: str, model: str, prompt: str,
                     max_tokens: int = 64, logprobs: int = 5,
                     timeout: float = 120.0) -> Dict[str, Any]:
    """调用 `/v1/completions` 取贪心文本与逐 token logprobs。"""
    url = base_url.rstrip("/") + "/v1/completions"
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "logprobs": logprobs,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        url, data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = (data.get("choices") or [{}])[0]
    lp = choice.get("logprobs") or {}
    tokens = list(lp.get("tokens") or [])
    token_lps = [float(x) for x in (lp.get("token_logprobs") or []) if x is not None]
    mean_nll = (-sum(token_lps) / len(token_lps)) if token_lps else None
    ppl = math.exp(min(20.0, mean_nll)) if mean_nll is not None else None
    return {
        "text": choice.get("text") or "",
        "tokens": tokens,
        "token_logprobs": token_lps,
        "mean_nll": round(mean_nll, 6) if mean_nll is not None else None,
        "ppl_proxy": round(ppl, 4) if ppl is not None else None,
    }


def compare_runs(base_data: Dict[str, Any], cand_data: Dict[str, Any]) -> Dict[str, Any]:
    """逐样本对比两次运行的贪心一致率、首分歧位置、logprob 绝对偏差与 PPL 漂移。"""
    b_map = {r["id"]: r for r in base_data.get("samples", [])}
    c_map = {r["id"]: r for r in cand_data.get("samples", [])}
    common_ids = [k for k in b_map if k in c_map]

    per_item: List[Dict[str, Any]] = []
    exact_text_hits = 0
    all_lp_deltas: List[float] = []
    b_ppls: List[float] = []
    c_ppls: List[float] = []

    for pid in common_ids:
        b, c = b_map[pid], c_map[pid]
        exact = (b.get("text") == c.get("text"))
        if exact:
            exact_text_hits += 1

        bt, ct = b.get("tokens") or [], c.get("tokens") or []
        bl, cl = b.get("token_logprobs") or [], c.get("token_logprobs") or []
        n_cmp = min(len(bl), len(cl))
        lp_deltas = [abs(float(bl[i]) - float(cl[i])) for i in range(n_cmp)]
        all_lp_deltas.extend(lp_deltas)

        first_diff = None
        for i in range(min(len(bt), len(ct))):
            if bt[i] != ct[i]:
                first_diff = i
                break
        if first_diff is None and len(bt) != len(ct):
            first_diff = min(len(bt), len(ct))

        if isinstance(b.get("ppl_proxy"), (int, float)) and isinstance(c.get("ppl_proxy"), (int, float)):
            b_ppls.append(float(b["ppl_proxy"]))
            c_ppls.append(float(c["ppl_proxy"]))

        per_item.append({
            "id": pid,
            "exact_match": exact,
            "first_diff_token": first_diff,
            "mean_abs_lp_delta": round(sum(lp_deltas) / len(lp_deltas), 6) if lp_deltas else None,
            "max_abs_lp_delta": round(max(lp_deltas), 6) if lp_deltas else None,
            "base_ppl": b.get("ppl_proxy"),
            "cand_ppl": c.get("ppl_proxy"),
        })

    n = len(common_ids)
    mean_base_ppl = sum(b_ppls) / len(b_ppls) if b_ppls else None
    mean_cand_ppl = sum(c_ppls) / len(c_ppls) if c_ppls else None
    ppl_drift_pct = (
        round((mean_cand_ppl - mean_base_ppl) / mean_base_ppl * 100.0, 3)
        if mean_base_ppl and mean_cand_ppl is not None else None
    )

    return {
        "n_samples": n,
        "exact_match_rate": round(exact_text_hits / n, 4) if n else 0.0,
        "mean_abs_logprob_delta": round(sum(all_lp_deltas) / len(all_lp_deltas), 6) if all_lp_deltas else None,
        "max_abs_logprob_delta": round(max(all_lp_deltas), 6) if all_lp_deltas else None,
        "mean_base_ppl": round(mean_base_ppl, 4) if mean_base_ppl is not None else None,
        "mean_cand_ppl": round(mean_cand_ppl, 4) if mean_cand_ppl is not None else None,
        "ppl_drift_pct": ppl_drift_pct,
        "items": per_item,
    }


def _write_json(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return path


def _load_prompts(path: Optional[str]) -> List[Dict[str, str]]:
    if not path:
        return list(DEFAULT_PROMPTS)
    p = Path(path)
    out = []
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        out.append({"id": str(obj.get("id") or f"p{i}"), "prompt": str(obj["prompt"])})
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="FP8 vs BF16 KV Cache 质量/PPL 评测")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c_p = sub.add_parser("collect", help="采集一次确定性输出与 logprobs")
    c_p.add_argument("--base-url", default="http://127.0.0.1:30000")
    c_p.add_argument("--model", default="Qwen3-0.6B")
    c_p.add_argument("--tag", default="bf16")
    c_p.add_argument("--prompts-jsonl", default=None)
    c_p.add_argument("--max-tokens", type=int, default=64)
    c_p.add_argument("--out", default="results")

    cmp_p = sub.add_parser("compare", help="对照两次采集文件")
    cmp_p.add_argument("baseline_json")
    cmp_p.add_argument("candidate_json")
    cmp_p.add_argument("--out", default=None, help="可选：把对比结果另存 JSON")

    args = ap.parse_args(argv)
    if args.cmd == "collect":
        prompts = _load_prompts(args.prompts_jsonl)
        samples = []
        for item in prompts:
            res = query_completion(args.base_url, args.model, item["prompt"],
                                   max_tokens=args.max_tokens)
            samples.append({"id": item["id"], "prompt": item["prompt"], **res})
        payload = {
            "tag": args.tag,
            "model": args.model,
            "env": envmod.collect(extra={"module": "eval_kv_quality", "tag": args.tag}),
            "samples": samples,
        }
        out_path = _write_json(io.result_path(f"kv_qual_{args.tag}", args.out, ext="json"), payload)
        print(f"[kv-qual] 已采集 {len(samples)} 条（tag={args.tag}）→ {out_path}")
        return 0

    base = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))
    cand = json.loads(Path(args.candidate_json).read_text(encoding="utf-8"))
    report = compare_runs(base, cand)
    print(f"[kv-qual] n={report['n_samples']} exact_match={report['exact_match_rate']:.2%} "
          f"mean|Δlp|={report['mean_abs_logprob_delta']} ppl_drift={report['ppl_drift_pct']}%")
    if args.out:
        out_path = _write_json(Path(args.out), report)
        print(f"[out] {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
