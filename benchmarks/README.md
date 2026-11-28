# benchmarks —— 压测器、矩阵扫描与出图

主 README 只放结果契约（哪些列、什么口径）；这一份放**工具怎么用、输出长什么样、缺数据怎么办**。

| 脚本 | 回答什么 | 需要什么 |
|---|---|---|
| `smoke.py` | P0 检查 2：单请求 TPOT vs 物理下界（`实测/下界` 的比值） | 已起服务 |
| `loadgen.py` | P1：同一份负载，并发从 1 加到 N，吞吐涨得比延迟快多少 | 已起服务 |
| `matrix.py` | P2：prompt × batch 二维网格，出饱和点 | 已起服务 |
| `runner.py` | 跑一个并发级 + 失败分类（`loadgen` 与 `matrix` 共用） | — |
| `plot.py` | CSV → 图；没有数据画 `no data: run make load` | 任意 CSV |
| `test_*.py` | 统计口径 / schema / 端到端 / 数据准备 | 无 GPU、不装引擎 |

## 一、`matrix`：五种格子状态与输出格式

```bash
make matrix                              # 默认 128,512,2048 × 1,2,4,8,16,32
make matrix PROMPTS=128,2048 BATCHES=1,4,8 PROD=1
```

一格一行的状态只有五种——**装不下的格子不跳过，要写清原因；表里有缺口，后面的拐点就没法判**：

| status | 含义 | 后续处理 |
|---|---|---|
| `ok` | 正常出数 | 进曲线 |
| `oom` | 显存不够（服务端 OOM） | **同一 prompt 更大的 batch 直接跳过**（记 `skipped_after_oom`），不重复踩 |
| `rejected` | 服务端拒绝（超 `max-num-seqs` / 上下文超限） | 换参数能救，但本格保留证据 |
| `skipped_budget` | 预算表就算不下，压根没试 | 记 `need > cap`，不是漏跑 |
| `conn` | 连不上 | **整轮立刻中止**：服务已挂，继续跑只会产出假数据 |

输出格式（**示意**，数字来自假服务的自检，不代表真机性能）：

```
prompt\batch        1        4       16
----------------------------------------
         128    241.5    683.5   1402.1
        2048    265.9   1359.4      OOM

单位：tok/s。BUD=超预算没测，OOM=显存不够，SKP=同一 prompt 更小 batch 已 OOM，REJ=服务端拒绝
饱和点（B_eff 相对上一个 ok 格子涨不到 5% 的第一个 batch）：
  p=128   吞吐峰值在 b=16（1402.1 tok/s），带宽饱和点 ≈ b=16
```

**「饱和点」这一行就是 P2 的结论雏形**：它把「瓶颈什么时候换人」从一段形容词变成了一个 batch 数字。
真跑之后，这个数字与 `kv_budget` 预测的拐点（≈43）差多少、为什么差，就是 README 要写的主体。

结果落 `results/matrix_*.csv`（一格一行）与 `results/matrixcell_*.csv`（逐请求），
列与 `loadsum` 同源——统计口径全仓库只有一套。

## 二、`loadgen` 的两种负载：`cold` 与 `shared`

```bash
make load CONC=1,2,4,8                    # cold（默认）：每请求唯一 nonce
make load CONC=1,2,4,8 PROMPT_MODE=shared # shared：整批共用长前缀
```

| 模式 | prompt 长什么样 | 命中率 | 回答什么 |
|---|---|---|---|
| `cold` | `[<tag>-c8-r3] The quick brown fox…` | 恒 0 | graph 的净收益。命中率被 nonce 主动按死，两套配置的 TTFT 差异只能来自 graph |
| `shared` | `[<tag>-sys] The quick brown fox… <req id=c8-r3>` | 接近 1 | 前缀缓存省了多少 TTFT |

两种模式都要跑，原因写在主 README 的「归因需要两种负载」：只跑 `cold` 会得出
「前缀缓存没收益」的假结论（命中率被 nonce 按死了），只跑 `shared` 又会让
「省发射」和「省 prefill」两笔账混在一起。

`loadsum` 里的 `cache_hit_rate` 由 `common/metrics.hit_rate` 计算：**每级压测前后各抓一次
`/metrics`，用 counter 差分**，拿不到 gauge 的率时才退回 gauge。取不到就写 `__FILL__`。
顺手能查一个错：声称 `CACHE=on` 但 `cold` 负载命中率 >0.5，说明 nonce 没生效，
那一轮 TTFT 已经是「命中后」的时间，不可用。

## 三、`/metrics` 探测：先把指标名问清楚，再写死

```bash
make metrics         # 一次性探测：/metrics 有哪些 family、四类各缺不缺（默认存 CSV）
make metrics-watch   # 连续采样 running/queue/cache → results/metrics_series_*.csv
```

指标名按文档写死会出问题：不同引擎、不同版本叫法不一样。
sglang 用 `sglang:num_running_reqs`，vLLM 用 `vllm:num_requests_running`；
前缀命中率一个叫 `cache_hit_rate`，另一个叫 `gpu_prefix_cache_hit_rate`。
照一个版本写死，换版本就一个数都读不到，还不报错——表照样生成，只是全空。所以先问 `/metrics` 再写死。

四类指标，各自对应后面要用它的地方：

| 类别 | 典型指标 | 谁用 |
|---|---|---|
| `scheduling` | `num_running_reqs`、`num_queue_reqs` | P1：batch 随时间怎么变、有没有在排队 |
| `kv_cache` | `token_usage`、`cache_hit_rate` | P1：显存压力；开缓存后命中率多少 |
| `latency` | `time_to_first_token_seconds`（histogram） | P2：与服务端视角的 TTFT 对账 |
| `tokens` | `generation_tokens_total` | P2：核对客户端数到的 token 数与服务端是否一致 |

探测输出长这样（假服务，**格式示意**）：

```
[OK] scheduling —— 并发/调度（P1：batch 随时间怎么变）
        sglang:num_running_reqs                      gauge      = 3.0
        sglang:num_queue_reqs                        gauge      = 1.0
[OK] kv_cache —— KV 缓存（P1：显存压力、前缀命中）
        sglang:token_usage                           gauge      = 0.42
[OK] latency —— 时序（P2：与客户端测的 TTFT/TPOT 对账）
        sglang:time_to_first_token_seconds           histogram  = 1.0
结论：覆盖 3/4 类 —— scheduling、kv_cache、latency
```

**缺了怎么办**（探测会把退路直接打出来）：

- 缺 `scheduling`：P1 的核心数据没了。两条退路——换成暴露 `num_running_reqs` 的版本，
  或者给 minisgl 的 `scheduler.step` 打 patch 吐 CSV（纯 Python，改三行）。
- 缺 `kv_cache`：显存压力只能用 `kv_budget` 的**公式**算，不能写成「实测」。
- 缺 `latency`：影响不大，客户端侧的 TTFT/TPOT 本来就是主口径。

`--enable-metrics` 由 `make serve` 自动加（`METRICS=off` 可关）；vLLM 的 `/metrics` 默认就开，
所以那一支不加参数——不是漏写，测试里有用例守着。

## 四、压测器自带端到端自检

`test_loadgen_e2e.py` 起一个假 SSE 服务，把线程池、SSE 解析、分位统计、CSV 落盘整条链路跑通——
不需要 GPU，也不需要装引擎。所以 P0 阶段就能验证「起服务 → 压测 → 出图 → 回填」这条链路没坏，
不用等真机才发现 schema 写错了。

`conftest.py` 提供这个假服务；`test_matrix.py` 覆盖五种格子状态的分类逻辑，
`test_stats.py` 覆盖分位与 goodput，`test_plot.py` 覆盖「没数据时画 no data」。

## 五、出图纪律

1. **图内文字用英文**——matplotlib 默认字体没有中文字形，写中文会渲染成方框。
2. **图注中文写三件事**：回答什么问题、数据来自哪个 CSV、读图注意什么。
3. **不手改 PNG**：每张图都能从 `results/*.csv` 重画；缺数据时画 `no data` 而不是报错退出。
