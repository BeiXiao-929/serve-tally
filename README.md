# ServeTally 服务统计：在线服务并发与瓶颈迁移

在单张 8 GB 显卡上，测清楚 prefill 和 decode 分别被什么卡住，以及 batch 加大后瓶颈几点换人。

姊妹仓库：
[kernel 级](https://github.com/BeiXiao-929/decode-tally) 讲单算子为什么快，
[训练侧账本](https://github.com/BeiXiao-929/train-tally) 讲显存、通信和 MFU 怎么算准。
这里补系统级：服务真跑起来后，并发加上去，瓶颈怎么移动。

现在停在 P0，只有骨架和测量工具。服务还没起过，所以下面没有吞吐数字。
先把算法、口径和测不到时的退路定下来，再花卡时——数字晚一点无所谓，口径错了整轮都得重来。

| 阶段 | 内容 | 状态 |
|---|---|---|
| P0 | 仓库骨架、环境指纹、KV 预算、smi 能力探测、单请求冒烟工具 | 跑通（本机已验证算得对） |
| P1 | 单请求 vs 连续批处理；同一硬件上跑基线 / 生产两套配置 | 等真机 |
| P2 | prompt × batch 矩阵，验证瓶颈迁移的预测 | 等真机 |
| P3 | 分析写作，与两个姊妹仓库对账 | 等 P1/P2 数据 |

三阶段各要什么、怎么判定完成：

- **P1**：起服务后跑 `make load CONC=1,2,4,8`，再跑一遍 `PROD=1`；`make metrics-watch` 同步采 running/queue。
  完成标准是两条并发曲线都进了 `results/loadsum_*.csv`，且基线 CSV 与生产 CSV 分开留档。
- **P2**：`make matrix` 按 KV 预算表扫 prompt × batch，出饱和点。
  完成标准是网格里每个格子都有 `ok / oom / rejected / skipped_budget / conn` 之一，没有空缺。
- **P3**：把 P1/P2 的数字回填进 README，与 kernel 仓库的 135 GB/s、train 仓库的 MFU 账本对账。
  完成标准是三份仓库对同一台机器的带宽口径能对上，对不上的部分写明原因。

---

## 这个仓库要回答的三个问题

1. 这台机器上 decode 被什么卡住。用算术强度和 ridge 的判据，加反推的有效带宽；算力利用率拿不到就写拿不到。
2. batch 变大时瓶颈在哪一点换人。先算拐点再测，对不上就说明还有第三个因素——KV 碎片、调度空转或 attention 的 O(b²)。
3. kernel 仓库测到的「省 84.5% 发射」，到真实引擎里还剩多少。这是三个仓库能对上数的唯一一条线。

---

## 先算再跑：8 GiB 卡上的 KV 预算

`make budget` 的真实输出（Qwen3-0.6B / bf16 / `util 0.85` / overhead 0.6 GiB）：

```
每 token KV = 114,688 B = 112.0 KiB
权重 1.118 GiB | 8.0 GiB × 0.85 − 0.6 ⇒ KV 预算 5.082 GiB
可容纳 token：47,579（硬上限） → 乘安全系数 0.75 后规划 35,684
```

<!-- AUTO:budget -->
| prompt | out | 每序列 tokens | batch 上限 | batch 阶梯 |
|---|---|---|---|---|
| 128 | 128 | 256 | **32** | 1/2/4/8/16/32 |
| 512 | 128 | 640 | **32** | 1/2/4/8/16/32 |
| 2048 | 128 | 2176 | **16** | 1/2/4/8/16 |

> 由 `make budget` 算出：每 token 112.0 KiB，预算 5.082 GiB ⇒ 硬上限 47579 token，规划 35684（安全系数 0.75）。
<!-- /AUTO:budget -->

这张表由 `make fill` 从 `common/kv_budget.py` 重算后整块替换，不手改。
kernel 仓库出现过文档数字与 CSV 对不上，原因就是表靠手敲，跑完没人回去改。

2048 那行只到 16 是显存算出来的，不是实验设计选的。提前写在这里，P2 就不用靠 OOM 反推 batch 上限。

先算这一步省的是时间：8 GB 卡上把 OOM 当成瓶颈拐点很常见——batch 加到某一档爆显存、
回退，然后宣布「之后再也不涨了」。真正的拐点可能不在那里。

---

## 快速开始

**必须用独立 venv**：`sglang` / `vllm` 都要求 torch ≥ 2.6（vLLM 0.34 要 2.8），
而 kernel 仓库锁的是 torch 2.4.1 + triton 3.0.0。混装会毁掉那边已经实测过的环境。

```bash
uv venv ~/.venvs/serving --python 3.12
source ~/.venvs/serving/bin/activate
uv pip install "sglang[all]"     # 或 pip install vllm
pip install -r requirements.txt

make p0                       # lint + 30 个纯 CPU 测试 + env + probe + budget（不需要 GPU 服务）
make serve RUN=1              # 基线：cache/graph 都关（不带 RUN 只打印命令）
make smoke                    # 另一个终端：单请求 TTFT/TPOT vs 预测下界

make load CONC=1             # 并发压测的第一个点（确认链路通）
make serve RUN=1 PROD=1       # 生产配置：cache + CUDA Graph 都开
make load CONC=1,2,4,8 PROD=1 # 生产配置下的并发曲线（P1 的主数据）
make matrix PROD=1            # prompt × batch 矩阵，出「饱和点」（P2 的主数据）
make metrics                  # /metrics 暴露了哪些指标（P1 插桩的前置）
make metrics-watch            # 连续采样 running/queue → 时间序列
```

`make serve` 打印的命令是**算出来的**，不是抄的：

```
[kv ] Qwen3-0.6B 每 token 112.0 KiB，预算 5.082 GiB ⇒ 可容 47579 token，规划 35684
[cap] ctx=2048 ⇒ 预算内最多 17 路并发；--max-seqs 8 OK
[预] decode 的 TPOT 下界 = 权重 1.12 GiB ÷ 272.0 GB/s ≈ 4.41 ms/token
[cmd] python -m sglang.launch_server --model-path ... --context-length 2048 \
      --max-running-requests 8 --mem-fraction-static 0.85 --disable-radix-cache
```

### 两套配置：基线 vs 生产

`CACHE` / `GRAPH` 两个开关决定这一轮测的是哪套环境，**两套都要留档**：

| 配置 | 开关 | 引擎参数（两个引擎的写法是反的） | 指标会怎么变 | 用途 |
|---|---|---|---|---|
| 基线 | `PROD=0`（默认） | sglang `--disable-radix-cache --disable-cuda-graph`<br>vllm `--no-enable-prefix-caching --enforce-eager` | TPOT 含每步 launch 开销；重复 prompt 的 TTFT 不被缓存污染 | P0 门 B：量级对不对 |
| 生产 | `PROD=1` | 不加上述参数 | TPOT 降低（发射被 graph 吃掉）；重复 prompt 的 TTFT 大降 | P1 对照：真实系统的剩余空间 |

三条纪律：

1. **一行数据只能属于一套配置。** `make smoke` 把 `config=cache=?,graph=?` 写进每一行——
   基线 CSV 与生产 CSV 不许合并统计，也不许拿生产的 TPOT 去和基线的下界比。
2. **开缓存后必须换 nonce，且放在开头。** 前缀缓存按前缀哈希，nonce 追加在尾部仍会命中；
   `make_prompt()` 已把 nonce 放在最前面。手工压测踩同一个坑，TTFT 会变成「缓存命中后的时间」。
3. **预热不算结果。** CUDA Graph 的第一张图是捕获出来的、Triton kernel 要编译，
   `--warmup 1`（默认）就是为这两件事留的，否则 TTFT 被抬高，而且每轮抬高的幅度还不一样。

### 并发压测：`loadgen` 与结果 schema

`smoke` 只回答「服务在不在快路径上」；`loadgen` 回答 P1 的问题——
**同一份负载，并发从 1 加到 N，吞吐涨得比延迟快多少**。

```bash
make load                     # 默认 CONC=1,2,4,8，每级 16 个请求
make load CONC=1,4,8 PROD=1   # 生产配置下的同一条曲线
```

两份 CSV：

| 文件 | 粒度 | 干什么用 |
|---|---|---|
| `results/load_*.csv` | 逐请求 | 查尾延迟、查失败原因（`err` 列） |
| `results/loadsum_*.csv` | 每个并发级一行 | **就是 P1 要画的那条曲线** |

`loadsum` 的列就是本仓库的结果契约（改它 = 改全仓库）：

| 列 | 含义 |
|---|---|
| `concurrency` / `requests` / `ok` / `err` | 并发级、总量、成功、失败 |
| `ttft_p50/p90/p99_ms` | 首 token 延迟分位（**含排队**） |
| `tpot_p50/p90/p99_ms` | 每 token 间隔分位（decode 阶段） |
| `e2e_p50/p90/p99_ms` | 端到端：排队 + prefill + decode |
| `tok_s` / `goodput_rps` | 吞吐；以及**通过 SLO 的请求数/秒** |
| `eff_bw_gbps` | 聚合有效带宽 = tok/s × (权重/B + ctx·KV) |
| `config` | `cache=?,graph=?`——基线与生产两套不许混统计 |

三条口径写死在代码里：

1. **TTFT 含排队**。不另造「纯 prefill 时间」：用 `c=1` 那行当基线，看高并发下的放大倍数，这个倍数就是排队成本。
2. **goodput 必须先有 SLO**。默认 `TTFT ≤ 1000 ms 且 TPOT ≤ 50 ms`，阈值写进 CSV——没有阈值的 goodput 没有意义。
3. **`eff_bw` 看形状，不看单点**：还没榨干带宽时随 batch 上升，饱和后走平，掉头说明瓶颈换人了（算力 / 调度空转 / KV 碎片）。

> 压测器自带端到端自检：`benchmarks/test_loadgen_e2e.py` 起一个假 SSE 服务，
> 把线程池、SSE 解析、分位统计、CSV 落盘整条链路跑通——不需要 GPU，也不需要装引擎。

### 矩阵：`matrix` 与「没有空缺」的表格

`load` 扫一维并发阶梯，`matrix` 扫二维 prompt × batch，按 KV 预算表遍历。
装不下的格子不跳过，要写清原因；表里有缺口，后面的拐点就没法判。

```bash
make matrix                              # 默认 128,512,2048 × 1,2,4,8,16,32
make matrix PROMPTS=128,2048 BATCHES=1,4,8 PROD=1
```

一格一行的状态只有五种：

| status | 含义 | 后续处理 |
|---|---|---|
| `ok` | 正常出数 | 进曲线 |
| `oom` | 显存不够（服务端 OOM） | **同一 prompt 更大的 batch 直接跳过**（记 `skipped_after_oom`），不重复踩 |
| `rejected` | 服务端拒绝（超 `max-num-seqs` / 上下文超限） | 换参数能救，但本格保留证据 |
| `skipped_budget` | 预算表就算不下，压根没试 | 记 `need > cap`，不是漏跑 |
| `conn` | 连不上 | **整轮立刻中止**：服务已挂，继续跑只会产出假数据 |

输出（**格式示意**，数字来自假服务的自检，不代表真机性能）：

```
prompt\batch        1        4       16
----------------------------------------
         128    241.5    683.5   1402.1
        2048    265.9   1359.4      OOM

单位：tok/s。BUD=超预算没测，OOM=显存不够，SKP=同一 prompt 更小 batch 已 OOM，REJ=服务端拒绝
饱和点（B_eff 相对上一个 ok 格子涨不到 5% 的第一个 batch）：
  p=128   吞吐峰值在 b=16（1402.1 tok/s），带宽饱和点 ≈ b=16
```

**「饱和点」这一行就是 P2 的结论雏形**：它把「瓶颈什么时候换人」从一段形容词
变成了一个 batch 数字。真跑之后，这个数字与 `kv_budget` 预测的拐点（≈43）差多少、
为什么差，就是 README 要写的主体。

结果落在 `results/matrix_*.csv`（一格一行）与 `results/matrixcell_*.csv`（逐请求），
列与 `loadsum` 同源——统计口径全仓库只有一套。

### 插桩：先把指标名问清楚，再写死

```bash
make metrics         # 一次性探测：/metrics 有哪些 family、四类各缺不缺（默认存 CSV）
make metrics-watch   # 连续采样 running/queue/cache → results/metrics_series_*.csv
```

指标名按文档写死会出问题：不同引擎、不同版本叫法不一样。
sglang 用 `sglang:num_running_reqs`，vLLM 用 `vllm:num_requests_running`；
前缀命中率一个叫 `cache_hit_rate`，另一个叫 `gpu_prefix_cache_hit_rate`。
照一个版本写死，换版本就一个数都读不到，还不报错——表照样生成，只是全空。所以先问 `/metrics` 再写死。

探测结果按四类归，每类对应后面要用它的地方：

| 类别 | 典型指标 | 谁用 |
|---|---|---|
| `scheduling` | `num_running_reqs`、`num_queue_reqs` | P1：batch 随时间怎么变、有没有在排队 |
| `kv_cache` | `token_usage`、`cache_hit_rate` | P1：显存压力；开缓存后命中率多少 |
| `latency` | `time_to_first_token_seconds`（histogram） | P2：与服务端视角的 TTFT 对账 |
| `tokens` | `generation_tokens_total` | P2：核对客户端数到的 token 数与服务端是否一致 |

探测输出长这样（假服务，格式示意）：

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

- 缺 `scheduling`：P1 的核心数据没了。两条退路——换成暴露 `num_running_reqs` 的版本，或者给 minisgl 的 `scheduler.step` 打 patch 吐 CSV（纯 Python，改三行）。
- 缺 `kv_cache`：显存压力只能用 `kv_budget` 的**公式**算，不能写成「实测」。
- 缺 `latency`：影响不大，客户端侧的 TTFT/TPOT 本来就是主口径。

`--enable-metrics` 由 `make serve` 自动加（`METRICS=off` 可关）；vLLM 的 `/metrics` 默认就开，
所以那一支不加参数——不是漏写，测试里有用例守着。

### 实测数据（`make fill` 自动回填，别手改）

P1：并发阶梯（一张表看「吞吐涨得比延迟快多少」）

<!-- AUTO:load -->
尚未实测（先 `make load`，再 `make fill`）
<!-- /AUTO:load -->

P2：prompt × batch 网格

<!-- AUTO:matrix -->
尚未实测（先 `make matrix`，再 `make fill`）
<!-- /AUTO:matrix -->

> 这两块由 `tools/fill_tables.py` 从 `results/*.csv` **整块替换**：没有数据就保持「尚未实测」，
> 并把缺什么写进 `results/FILL_REPORT.md`。空着比编一个数字诚实，而手写表迟早会与 CSV 分叉。

### 图与表都是生成的

```bash
make plots    # results/fig_{load,matrix,bw,ttft,overview}.png
make fill     # 把上面两个 AUTO 块从 CSV 重新生成
make report   # 两个一起跑，并打印 FILL_REPORT
```

三点说明：

1. **图内文字用英文**——matplotlib 默认字体没有中文字形，写中文会渲染成方框。
2. **没有数据也能跑**：图会画成 `no data: run make load`，而不是报错退出。所以 P0 阶段就能验证这条链路。
3. **不手改 PNG**：每张图都能从 `results/*.csv` 重画，图脚注会写明数据来源文件名。

---

## P0 的两道门（过不了就别进 P2）

### 门 A：这台机器能读到哪些 GPU 指标

`make probe` 逐字段问 `nvidia-smi`，而不是一次问一串——
因为**只要有一个字段不支持，整条命令可能报错但退出码仍是 0**（实测：`-c 1` 单独用会让
`nvidia-smi` 打印 `ERROR: Option --query-gpu=... is not recognized` 并返回 0），
那样得到的「全部字段不可用」是假阴性。

| 结果 | 结论 |
|---|---|
| `utilization.gpu` + `utilization.memory` 有数 | **L2 可用**：采样佐证 L3 算出的有效带宽 |
| 只有 `memory.used` / `clocks.sm` | 只走 L3，README 明写「本机无法测利用率」 |
| 全不可用 | 只走 L3 |

### 门 B：TPOT 的物理量级

decode 单步必须至少把权重读一遍，所以 `TPOT ≥ 权重 ÷ 带宽`（本机 ≈ 4.41 ms）。
`make smoke` 会打印 `实测 / 下界` 的比值：

- `ratio ∈ [0.6, 2.0]` → 量级对得上，服务在快路径上
- `ratio > 2` → eager 没关 / 精度不对 / 有别的进程占卡 / 在排队，**先修再往下**
- `ratio < 1` → 权重比假设的小，或者 KV/权重被缓存了，要查

这一步放在 P0 而不是 P2：如果量级就不对，后面 batch 扫描全是白测。

---

## 测量方法：三级降级，必须标注用的哪一级

| 级别 | 手段 | 能拿到 | 本机可行性 |
|---|---|---|---|
| L1 | `nsys profile` kernel timeline | 每 kernel 起止、空隙 | ❌ WSL2 的 CUPTI 不暴露 kernel 活动（kernel 仓库已实测 `SKIPPED`） |
| L2 | `nvidia-smi` 200 ms 采样 | `utilization.gpu/memory`、时钟、功耗 | ⚠️ 逐字段验证，见门 A |
| L3 | 指标反推 | 有效带宽 = 每步字节 ÷ TPOT；算术强度 = FLOPs ÷ 字节 | ✅ 只要有 TTFT/TPOT 就能算，跨机器可比 |

**L3 是主力**：与 GPU 计数器无关，和 kernel 仓库的
`2.3 GB ÷ 17.0 ms ≈ 135 GB/s = 峰值 50%` 是同一套算法。
L2 只用来佐证——若 L3 算出「带宽 45%」而 `utilization.memory` 显示 90%，
说明还有别的东西在占带宽，值得追。

> 忌讳：拿 `utilization.gpu` 当 MFU。它是「有 kernel 在跑的时间占比」，
> 不是算力利用率。这个区别在面试里会被追问，写进 README 反而是加分。

---

## 目录

```
serve-tally/
├── common/
│   ├── env.py          # 环境指纹（卡型/带宽/ridge/引擎版本），未知卡返回 None 不猜
│   ├── io.py           # CSV 落盘，__FILL__ 不猜（与两个姊妹仓库同一套约定）
│   ├── kv_budget.py    # KV 显存预算 + 实验矩阵（本仓库的「先算」）
│   ├── stats.py        # 分位数 / goodput / 聚合有效带宽（纯函数，可单测）
│   ├── series.py       # 读 CSV → 画图用的数字序列（不依赖 matplotlib）
│   └── workload.py     # prompt 构造（smoke 与 loadgen 共用，nonce 放开头）
├── serving/
│   ├── launch.py       # 按预算拼启动命令（dry-run 优先）
│   └── client.py       # OpenAI 兼容流式客户端 + wait_ready（纯标准库）
├── benchmarks/
│   ├── smoke.py        # 门 B：单请求 TPOT vs 物理下界
│   ├── loadgen.py      # 并发阶梯压测（P1 主工具）
│   ├── matrix.py       # prompt × batch 矩阵（P2 主工具），空格子写原因
│   ├── runner.py       # 跑一个并发级 + 失败分类（loadgen 与 matrix 共用）
│   ├── plot.py         # 出图，缺数据画「no data」
│   └── test_*.py       # 统计口径 / schema / 端到端 / 数据准备
├── tools/
│   ├── probe_smi.py    # 门 A：逐字段探测 nvidia-smi 能力
│   ├── metrics_probe.py # 插桩：探测 /metrics 指标名 + 连续采样
│   ├── fill_tables.py  # 回填 README 的 AUTO 块（表只在一处生成）
│   └── lint_eol.py     # 行尾门禁（CRLF 会让 make 直接报错）
├── conftest.py         # 假 SSE 服务：端到端自检不用 GPU、不用装引擎
├── docs/p0-checklist.md
└── results/            # 只提交 CSV 与 PNG；没测的写 __FILL__ 并写明原因
```
```

依赖方向单向：`serving / benchmarks → common`；`common` 不 import 任何引擎。

---

## 边界（P0 阶段就写死，避免越做越大）

- **不做什么**：多卡/TP 实测、PD 分离、EP、量化算法本身、训练侧。8 GB 单卡上做不出可解释的结论。
- **引擎不是被测对象**：结论一律带「8 GB 4060 Laptop / batch N / out 128 / 引擎版本」，
  不写成「vLLM 的吞吐是多少」。
- **单请求的 TTFT 不代表线上**：P0 只测 batch=1 的量级；排队与尾延迟在 P2 用并发扫描做。
- **prompt 长度是近似**：P0 用重复短语凑长度，真正的 token 数以服务端 usage 为准（P2 换精确构造）。

---

## 参考

- 课程主线：[datawhalechina/zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang)（Part 0 部署 Qwen3-0.6B、Part II 手搓调度器、Part IV profiling）
- 参考实现：[sgl-project/mini-sglang](https://github.com/sgl-project/mini-sglang)
- 对照引擎（可选 P4）：[BoundlessWindMoon/minivllm](https://github.com/BoundlessWindMoon/minivllm)
