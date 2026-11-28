# ServeTally 服务统计：在线服务并发与瓶颈迁移

| | |
|---|---|
| **这是什么** | 在单张 8 GB 卡上测清 prefill 和 decode 各被什么卡住，以及 batch 加大后瓶颈几点换人 |
| **现在到哪一步** | P0 跑通（账算得对、工具能跑）；**没有吞吐数字，服务还没起过** |
| **最值得看的数字** | KV 预算：8 GiB 卡上 Qwen3-0.6B 可容 **47,579 token**（规划 35,684） |
| **怎么复现** | `make p0`（不需要 GPU 服务）→ `make budget`（纯 CPU） |

姊妹仓库：[decode-tally](https://github.com/BeiXiao-929/decode-tally) 讲单算子为什么快、快多少；
[train-tally](https://github.com/BeiXiao-929/train-tally) 讲显存、通信和 MFU 怎么算准。
这里补系统级：服务真跑起来后，并发加上去，瓶颈怎么移动。

先把算法、口径和测不到时的退路定下来，再花卡时——数字晚一点无所谓，口径错了整轮都得重来。

## 这个仓库要回答的三个问题

1. 这台机器上 decode 被什么卡住。用算术强度和 ridge 的判据，加反推的有效带宽；算力利用率拿不到就写拿不到。
2. batch 变大时瓶颈在哪一点换人。先算拐点再测，对不上就说明还有第三个因素——KV 碎片、调度空转或 attention 的 O(b²)。
3. decode-tally 测到的「省 84.5% 发射」，到真实引擎里还剩多少。这是三个仓库能对上数的唯一一条线。

---

## 当前交付 / 待真机

**已经有的（本机可验证，不需要 GPU 服务）**：仓库骨架、环境指纹、KV 预算、smi 能力探测、
单请求冒烟、并发压测器与矩阵扫描器、指标探测；30 个纯 CPU 测试 + 一个假 SSE 服务的端到端自检。
`make p0` 一条命令跑完，产物落在 `results/`。

**还等的（8 GB 卡 + 一个能起服务的环境）**：

| 阶段 | 一条命令 | 完成标准 |
|---|---|---|
| P1 | `make load CONC=1,2,4,8`，再跑一遍 `PROD=1` | 两条并发曲线都进 `results/loadsum_*.csv`，基线 CSV 与生产 CSV 分开留档 |
| P2 | `make matrix PROD=1` | 网格里每格都有 `ok / oom / rejected / skipped_budget / conn`，没有空缺 |
| P3 | 回填 README | 与 decode-tally 的 135 GB/s、train-tally 的 MFU 账本对得上，对不上的部分写明原因 |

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

> 2048 那行只到 16 是**显存算出来的**，不是实验设计选的——提前写在这里，P2 就不用靠 OOM 反推 batch 上限。
>
> 这张表由 `make fill` 从 `common/kv_budget.py` 重算后整块替换，不手改——decode-tally 出现过文档数字
> 与 CSV 对不上，原因就是表靠手敲、跑完没人回去改。

先算这一步省的是时间：8 GB 卡上把 OOM 当成瓶颈拐点很常见——batch 加到某一档爆显存、
回退，然后宣布「之后再也不涨了」。真正的拐点可能不在那里。

---

## 快速开始

**必须用独立 venv**：`sglang` / `vllm` 都要求 torch ≥ 2.6（vLLM 0.34 要 2.8），
而 decode-tally 锁的是 torch 2.4.1 + triton 3.0.0。混装会毁掉那边已经实测过的环境。

三段按硬件需求分开：**自检**（不需要 GPU 服务）→ **无卡可跑**（只读 CSV）→ **需卡**（要起服务）。

```bash
uv venv ~/.venvs/serving --python 3.12
source ~/.venvs/serving/bin/activate
uv pip install "sglang[all]"     # 或 pip install vllm
pip install -r requirements.txt

# ① 自检：纯 CPU，不需要 GPU 服务
make p0                       # lint + 30 个纯 CPU 测试 + env + probe + budget
make test                     # 只跑 pytest

# ② 无卡可跑：只读 results/*.csv，没有数据就画「no data」
make plots                    # results/fig_{load,matrix,bw,ttft,overview}.png
make fill                     # 从 CSV 重新生成 README 的 AUTO 块
make report                   # plots + fill，并打印 FILL_REPORT

# ③ 需卡：一个终端起服务，另一个压测
make serve RUN=1              # 基线：cache/graph 都关（不带 RUN 只打印命令）
make smoke                    # 单请求 TTFT/TPOT vs 预测下界
make load CONC=1              # 并发阶梯的第一个点（确认链路通）
make serve RUN=1 PROD=1       # 生产配置：cache + CUDA Graph 都开
make load CONC=1,2,4,8 PROD=1 # 生产配置下的并发曲线（P1 的主数据）
make matrix PROD=1            # prompt × batch 矩阵，出饱和点（P2 的主数据）
make metrics                  # /metrics 暴露了哪些指标（插桩前置）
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
| 基线 | `PROD=0`（默认） | sglang `--disable-radix-cache --disable-cuda-graph`<br>vllm `--no-enable-prefix-caching --enforce-eager` | TPOT 含每步 launch 开销；重复 prompt 的 TTFT 不被缓存污染 | P0 检查 2：量级对不对 |
| 生产 | `PROD=1` | 不加上述参数 | TPOT 降低（发射被 graph 吃掉）；重复 prompt 的 TTFT 大降 | P1 对照：真实系统的剩余空间 |

三条纪律：

1. **一行数据只能属于一套配置。** `make smoke` 把 `config=cache=?,graph=?` 写进每一行——
   基线 CSV 与生产 CSV 不许合并统计，也不许拿生产的 TPOT 去和基线的下界比。
2. **开缓存后必须换 nonce，且放在开头。** 前缀缓存按前缀哈希，nonce 追加在尾部仍会命中；
   `make_prompt()` 已把 nonce 放在最前面。手工压测踩同一个坑，TTFT 会变成「缓存命中后的时间」。
3. **预热不算结果。** CUDA Graph 的第一张图是捕获出来的、Triton kernel 要编译，
   `--warmup 1`（默认）就是为这两件事留的，否则 TTFT 被抬高，而且每轮抬高的幅度还不一样。

### 结果契约：`loadsum` 的列

`smoke` 只回答「服务在不在快路径上」；`loadgen` 回答 P1 的问题——
**同一份负载，并发从 1 加到 N，吞吐涨得比延迟快多少**。逐请求明细落 `results/load_*.csv`，
每个并发级一行的汇总落 `results/loadsum_*.csv`（就是 P1 要画的那条曲线）。

| 列 | 含义 |
|---|---|
| `concurrency` / `requests` / `ok` / `err` | 并发级、总量、成功、失败 |
| `ttft_p50/p90/p99_ms` | 首 token 延迟分位（**含排队**） |
| `tpot_p50/p90/p99_ms` | 每 token 间隔分位（decode 阶段） |
| `e2e_p50/p90/p99_ms` | 端到端：排队 + prefill + decode |
| `tok_s` / `goodput_rps` | 吞吐；以及**通过 SLO 的请求数/秒** |
| `eff_bw_gbps` | 聚合有效带宽 = tok/s × (权重/B + ctx·KV) |
| `config` | `cache=?,graph=?`——基线与生产两套不许混统计 |

改它 = 改全仓库：矩阵与图都从这套列生成。三条口径写死在代码里：

1. **TTFT 含排队**。不另造「纯 prefill 时间」：用 `c=1` 那行当基线，看高并发下的放大倍数，这个倍数就是排队成本。
2. **goodput 必须先有 SLO**。默认 `TTFT ≤ 1000 ms 且 TPOT ≤ 50 ms`，阈值写进 CSV——没有阈值的 goodput 没有意义。
3. **`eff_bw` 看形状，不看单点**：还没榨干带宽时随 batch 上升，饱和后走平，掉头说明瓶颈换人了（算力 / 调度空转 / KV 碎片）。

> 矩阵扫描、假服务输出长什么样、`matrix` 的五种格子状态、`/metrics` 探测结果的格式，
> 都在 [benchmarks/README.md](benchmarks/README.md)。主 README 只放契约。

---

## P0 的两道检查（过不了就别往下走）

### P0 检查 1：GPU 指标可读性（`make probe`）

`make probe` 逐字段问 `nvidia-smi`，而不是一次问一串——
因为**只要有一个字段不支持，整条命令可能报错但退出码仍是 0**（实测：`-c 1` 单独用会让
`nvidia-smi` 打印 `ERROR: Option --query-gpu=... is not recognized` 并返回 0），
那样得到的「全部字段不可用」是假阴性。

| 结果 | 结论 |
|---|---|
| `utilization.gpu` + `utilization.memory` 有数 | **L2 可用**：采样佐证 L3 算出的有效带宽 |
| 只有 `memory.used` / `clocks.sm` | 只走 L3，README 明写「本机无法测利用率」 |
| 全不可用 | 只走 L3 |

### P0 检查 2：TPOT 量级自检（`make smoke`）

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
| L1 | `nsys profile` kernel timeline | 每 kernel 起止、空隙 | ❌ WSL2 的 CUPTI 不暴露 kernel 活动（decode-tally 已实测 `SKIPPED`） |
| L2 | `nvidia-smi` 200 ms 采样 | `utilization.gpu/memory`、时钟、功耗 | ⚠️ 逐字段验证，见检查 1 |
| L3 | 指标反推 | 有效带宽 = 每步字节 ÷ TPOT；算术强度 = FLOPs ÷ 字节 | ✅ 只要有 TTFT/TPOT 就能算，跨机器可比 |

**L3 是主力**：与 GPU 计数器无关，和 decode-tally 的
`2.3 GB ÷ 17.0 ms ≈ 135 GB/s = 峰值 50%` 是同一套算法。
L2 只用来佐证——若 L3 算出「带宽 45%」而 `utilization.memory` 显示 90%，
说明还有别的东西在占带宽，值得追。

> 忌讳：拿 `utilization.gpu` 当 MFU。它是「有 kernel 在跑的时间占比」，
> 不是算力利用率。这个区别在面试里会被追问，写进 README 反而是加分。

### 跨仓库口径：同一个「字节 ÷ 时间」，三个分母

| 仓库 | 算式 | 分母 | 本机值 |
|---|---|---|---|
| [decode-tally](https://github.com/BeiXiao-929/decode-tally) | 权重字节 ÷ TPOT | 单请求单 token 时间 | 135 GB/s |
| serve-tally（本仓库） | tok/s × (权重/B + ctx·KV) | 聚合吞吐折算到秒 | 待 P1 的 `eff_bw_gbps` |
| [train-tally](https://github.com/BeiXiao-929/train-tally) | 通信字节 ÷ 通信时间 | 单次集合通信链路时间 | ≈ 11 GB/s（PCIe） |

引用其中任何一个都必须带分母，否则三个数会被当成同一个指标。
完整对照表在 decode-tally 的「跨仓库口径对照」一节。

---

## 实测数据（`make fill` 自动回填，别手改）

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

图同理：`make plots` 出的每张图都能从 `results/*.csv` 重画，图脚注写明数据来源文件名；
没有数据时画成 `no data: run make load` 而不是报错退出。图内文字用英文（matplotlib 默认字体没有中文形），
图注用中文——回答什么问题、数据来自哪个 CSV、读图注意什么。

---

## 目录

```
serve-tally/
├── common/              # 环境指纹、CSV 落盘、KV 预算、统计、序列、prompt 构造（不 import 引擎）
├── serving/             # 按预算拼启动命令 + OpenAI 兼容流式客户端
├── benchmarks/          # smoke / loadgen / matrix / runner / plot / 测试（详见其 README）
├── tools/               # probe_smi（检查 1）、metrics_probe、fill_tables、lint_eol
├── conftest.py          # 假 SSE 服务：端到端自检不用 GPU、不用装引擎
├── docs/                # p0-checklist
└── results/             # 只提交 CSV 与 PNG；没测的写 __FILL__ 并写明原因
```

依赖方向单向：`serving / benchmarks → common`；`common` 不 import 任何引擎。
每个模块的具体职责见 [benchmarks/README.md](benchmarks/README.md) 与
[docs/p0-checklist.md](docs/p0-checklist.md)。

---

## 边界（P0 阶段就写死，避免越做越大）

- **不做什么**：多卡/TP 实测、PD 分离、EP、量化算法本身、训练侧。8 GB 单卡上做不出可解释的结论。
- **引擎不是被测对象**：结论一律带「8 GB 4060 Laptop / batch N / out 128 / 引擎版本」，
  不写成「vLLM 的吞吐是多少」。
- **单请求的 TTFT 不代表线上**：P0 只测 batch=1 的量级；排队与尾延迟在 P2 用并发扫描做。
- **prompt 长度是近似**：P0 用重复短语凑长度，真正的 token 数以服务端 usage 为准（P2 换精确构造）。

## 文档索引

**读者路径**：想复现 → 上面的「快速开始」三段 + [docs/p0-checklist.md](docs/p0-checklist.md)；
想质疑口径 → 「结果契约」表 + 「测量方法」三级降级；
想知道工具怎么跑 → [benchmarks/README.md](benchmarks/README.md)。

| 文档 | 讲什么 |
|---|---|
| [docs/p0-checklist.md](docs/p0-checklist.md) | P0 的逐项凭证：环境、预算、探测、冒烟，哪一条不过怎么排查 |
| [benchmarks/README.md](benchmarks/README.md) | 压测器与矩阵扫描的输入输出、五种格子状态、假服务自检、`/metrics` 探测格式 |

## 参考

- 课程主线：[datawhalechina/zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang)（Part 0 部署 Qwen3-0.6B、Part II 手搓调度器、Part IV profiling）
- 参考实现：[sgl-project/mini-sglang](https://github.com/sgl-project/mini-sglang)
- 对照引擎（可选 P4）：[BoundlessWindMoon/minivllm](https://github.com/BoundlessWindMoon/minivllm)
