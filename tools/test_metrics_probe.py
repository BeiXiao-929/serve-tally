"""tools/metrics_probe 的自检：解析、归类、缺失判定、采样。

这组测试守的是「探测结论」本身：
如果解析把 histogram 拆成 4 个 family，或者把 `num_running_reqs` 归错了类，
后面的 P1 就会拿着错的清单去写死指标名——那是最难查的一类错。
"""
from __future__ import annotations

from common import io
from tools import metrics_probe as mp

SAMPLE = """# HELP sglang:num_running_reqs running
# TYPE sglang:num_running_reqs gauge
sglang:num_running_reqs{model_name="m"} 5.0
# TYPE sglang:time_to_first_token_seconds histogram
sglang:time_to_first_token_seconds_bucket{le="0.1"} 1.0
sglang:time_to_first_token_seconds_bucket{le="+Inf"} 3.0
sglang:time_to_first_token_seconds_sum 0.5
sglang:time_to_first_token_seconds_count 3.0
# TYPE vllm:gpu_cache_usage_perc gauge
vllm:gpu_cache_usage_perc 0.7
process_start_time_seconds 1.7e+09
"""


def test_family_strips_histogram_suffixes():
    assert mp.family("sglang:time_to_first_token_seconds_bucket") == \
        "sglang:time_to_first_token_seconds"
    assert mp.family("x_total") == "x"
    assert mp.family("plain_gauge") == "plain_gauge"


def test_parse_prometheus_basics():
    series = mp.parse_prometheus(SAMPLE)
    names = {s["name"] for s in series}
    assert "sglang:num_running_reqs" in names
    # _bucket/_sum/_count 归到同一个 family
    fams = {s["family"] for s in series if s["family"].startswith("sglang:time")}
    assert fams == {"sglang:time_to_first_token_seconds"}
    # 类型从 # TYPE 继承到 family
    assert any(s["type"] == "histogram" for s in series)
    # 科学计数法要能解析
    assert any(abs(float(s["value"]) - 1.7e9) < 1 for s in series)


def test_parse_skips_junk_lines():
    series = mp.parse_prometheus("garbage line\n\n# 注释\nname_only\n")
    assert series == []


def test_queue_counts_as_scheduling():
    """`num_queue_reqs` 是排队长度，属于调度类；漏掉它就看不出「在排队但没跑」。"""
    series = mp.parse_prometheus(
        '# TYPE a:num_queue_reqs gauge\na:num_queue_reqs 2.0\n')
    assert mp.categorize(series)["scheduling"]


def test_type_resolves_for_total_suffix():
    """`# TYPE x_total counter` + family 去掉 _total：类型不能丢成 untyped。"""
    series = mp.parse_prometheus(
        '# TYPE x:gen_tokens_total counter\nx:gen_tokens_total 5.0\n')
    assert series[0]["family"] == "x:gen_tokens"
    assert series[0]["type"] == "counter"


def test_categorize_puts_metrics_in_right_buckets():
    buckets = mp.categorize(mp.parse_prometheus(SAMPLE))
    assert [s["family"] for s in buckets["scheduling"]] == ["sglang:num_running_reqs"]
    assert [s["family"] for s in buckets["kv_cache"]] == ["vllm:gpu_cache_usage_perc"]
    assert buckets["latency"], "TTFT histogram 必须归到 latency"
    assert [s["family"] for s in buckets["other"]] == ["process_start_time_seconds"]


def test_report_marks_missing_category():
    only_sched = mp.parse_prometheus(
        '# TYPE a:num_running_reqs gauge\na:num_running_reqs 1.0\n')
    text = "\n".join(mp.report(only_sched))
    assert "[OK] scheduling" in text
    assert "[MISSING] kv_cache" in text
    assert "[MISSING] latency" in text


def test_verdict_flags_missing_scheduling(capsys):
    only_cache = mp.parse_prometheus('# TYPE x:cache_hit_rate gauge\nx:cache_hit_rate 0.5\n')
    rc = mp.verdict(only_cache)
    out = capsys.readouterr().out
    assert rc == 0
    assert "缺调度指标" in out


def test_verdict_empty_is_error():
    assert mp.verdict([]) == 2


def test_probe_against_fake_server(fake_server, tmp_path, capsys):
    rc = mp.main(["--base-url", fake_server, "--wait", "5",
                  "--save", "--raw", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "[OK] scheduling" in out and "[OK] kv_cache" in out
    assert "sglang:num_running_reqs" in out

    csvs = list(tmp_path.glob("metrics_*.csv"))
    assert len(csvs) == 1
    _, rows = io.read_csv(csvs[0])
    fams = {r["family"] for r in rows}
    assert "sglang:num_running_reqs" in fams
    assert (tmp_path / "metrics_raw" or True)  # 原文另存，不参与断言内容
    assert list(tmp_path.glob("metrics_raw_*.txt"))


def test_watch_writes_time_series(fake_server, tmp_path):
    rc = mp.main(["--base-url", fake_server, "--wait", "5", "--watch",
                  "--match", "running|queue", "--interval", "0.05",
                  "--duration", "0.5", "--out", str(tmp_path)])
    assert rc == 0
    f = list(tmp_path.glob("metrics_series_*.csv"))[0]
    meta, rows = io.read_csv(f)
    assert meta["match"] == "running|queue"
    assert len(rows) >= 2, "至少两个采样点，否则画不出时间序列"
    assert {r["metric"] for r in rows} == {"sglang:num_running_reqs", "sglang:num_queue_reqs"}
    assert all(float(r["ts_epoch"]) > 0 for r in rows)


def test_watch_without_match_returns_error(fake_server, tmp_path):
    rc = mp.main(["--base-url", fake_server, "--wait", "5", "--watch",
                  "--match", "no_such_metric", "--interval", "0.05",
                  "--duration", "0.2", "--out", str(tmp_path)])
    assert rc == 1
