# ServeTally 服务统计：LLM 在线推理并发剖析与瓶颈定位

| | |
|---|---|
| **这是什么** | 面向 vLLM / SGLang 的在线推理性能剖析与压测套件：通过 KV 容量建模、2×2 正交消融、FP8 KV 量化对照与流式并发压测，定位 prefill/decode 瓶颈与调度饱和点 |
| **当前状态** | **P0–P2 已在 vLLM 0.8.5（Qwen3-0.6B，锁定 SM 1890 MHz）实测完成**：跑通 2×2 正交对照（Prefix Caching × CUDA Graph）、FP8 vs BF16 KV 对比及 `prompt×batch` 矩阵扫描 |
| **核心实测结果** | ① Cache 降 TTFT **68%**、Graph 降 TPOT **65%**、叠加 **−81% / −66%**（有效带宽 `59.1→185.5 GB/s`）；② FP8 KV 并发翻倍、峰值吞吐 **+81%**；③ 吞吐在 `batch=8` 饱和，TTFT 暴涨根因是 `max_num_seqs` 排队而非 KV 耗尽 |
| **怎么复现** | `make p0`（纯 CPU 自检）→ `make plots && make fill`（读 CSV 绘图回填）→ `make load PROD=1`（需服务） |

姊妹仓库：[decode-tally](https://github.com/BeiXiao-929/decode-tally) 专注算子级访存/发射归因与 CUDA Graph 兼容；
[train-tally](https://github.com/BeiXiao-929/train-tally) 负责训练侧显存、通信与 MFU 理论建模。
本仓库补齐**推理服务系统级剖析**：并发上去后，瓶颈如何从带宽受限迁移到调度排队。

先确定容量口径、开关契约与测量退路再压测——确保每条并发曲线都在同频、同配置下可比。

## 这个仓库回答的三个问题

1. **Prefill 与 Decode 各自被什么卡住**：用 2×2 正交对照剥离 Prefix Caching 与 CUDA Graph 的独立收益，结合 L3 有效带宽反推验证 decode 带宽利用率变化。
2. **并发增大后瓶颈在哪一点迁移**：结合 KV 容量预算与 `prompt × batch` 矩阵，区分「显存打满」与「`max_num_seqs` 调度排队」两类饱和拐点。
3. **FP8 KV Cache 在小卡上的真实盈亏边界**：量化对比 bf16 与 fp8 KV 在低/中/高并发下的吞吐、TPOT 及引擎执行路径（V1 自动降级 V0 切换 XFormers）的变化。

---

## 实验进展与核心发现

**已完成（116 个纯 CPU 单元测试 + vLLM 0.8.5 实机 P0/P1/P2 数据，产物在 `results/`）**：
* **P0（环境指纹、参数核对与容量预算）**：已完成 `env` / `probe` / `flags` 核对；8 GiB 卡上 Qwen3-0.6B KV 每 token 112 KiB（bf16），`util=0.85` 时可容 47,579 token（规划 35,684）。
* **P1（2×2 正交消融，1890 MHz 同频）**：见 [docs/P1_PROGRESS.md](docs/P1_PROGRESS.md) 与下方 `AUTO:load` 表——Prefix Caching 独立降 TTFT 67.9%（111.5→35.8 ms），CUDA Graph 独立降 TPOT 65.2%（31.6→11.0 ms），叠加达 −80.9% / −66.1%，聚合有效带宽从 59.1 提至 185.5 GB/s（峰值 68%）。
* **P1 扩展（FP8 vs BF16 KV 量化，同跑 V0/XFormers）**：单 token KV 112→56 KiB（KV 池精确 2.000×），低并发（c=1/4）TPOT 降 14%，中并发（c=8）因反量化开销吞吐略降 3%（242.6 vs 250.5 tok/s），突破 bf16 并发上限后在 c=16 达到 **464.8 tok/s（+81%）**；另定位到 vLLM 0.8.5 V1 暂不支持 fp8 KV 并会自动降级到 V0 的行为。
* **P2（`prompt × batch` 饱和点矩阵）**：见下方 `AUTO:matrix` 表——吞吐在 `batch=8`（225.4–238.7 tok/s）基本饱和；继续加压后 TTFT 从 145 ms 飙升至 2290+ ms，根因是服务端 `max_num_seqs` 排队而非 KV 显存耗尽（128 token 档仅占预算 11%）。

**后续待补实验（需多卡/大显存或精度评测环境）**：
* **P3 精度与混合负载**：用 `lm-eval` 补测 FP8 KV Cache 的生成质量/PPL 代价；补充长短请求混部下的 Chunked Prefill（`max_num_batched_tokens`）对 TTFT/TPOT P99 权衡曲线。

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
make p0                       # lint + 110 个纯 CPU 测试 + env + probe + budget
make test                     # 只跑 pytest
make check-flags              # 引擎没装 → SKIP 且 exit 0；装了 → 逐个核对参数名

# ② 无卡可跑：只读 results/*.csv，没有数据就画「no data」
make plots                    # results/fig_{load,matrix,bw,ttft,overview}.png
make fill                     # 从 CSV 重新生成 README 的 AUTO 块
make report                   # plots + fill，并打印 FILL_REPORT

# ③ 需卡：先锁版本并核参数，再一个终端起服务、另一个压测
make check-flags REQUIRE=1    # 引擎装了就必须全部核对通过，否则 exit≠0
make pin-engine               # 核对通过后把版本写进 engines.txt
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
[flag] sglang 0.4.9  --help 已读到
[cmd] python -m sglang.launch_server --model-path ... --context-length 2048 \
      --max-running-requests 8 --mem-fraction-static 0.85 --disable-radix-cache
```

### 两套配置：基线 vs 生产（要归因就得跑满 2×2）

`CACHE` / `GRAPH` 两个开关决定这一轮测的是哪套环境，**四个格子都要留档**：

| 配置 | 开关 | 引擎参数（两个引擎的写法是反的） | 指标会怎么变 | 用途 |
|---|---|---|---|---|
| 基线 | `PROD=0`（默认） | sglang `--disable-radix-cache --disable-cuda-graph`<br>vllm `--no-enable-prefix-caching --enforce-eager` | TPOT 含每步 launch 开销；重复 prompt 的 TTFT 不被缓存污染 | P0 检查 2：量级对不对 |
| 只开 graph | `CACHE=off GRAPH=on` | 去掉 graph 的关闭项，加 `--cuda-graph-max-bs <max-seqs>`<br>（vllm：`--cuda-graph-sizes`） | TPOT 降，TTFT 基本不动 | P1 归因：**发射**值多少 |
| 只开缓存 | `CACHE=on GRAPH=off` | 去掉 cache 的关闭项 | 重复 prompt 的 TTFT 降，TPOT 不动 | P1 归因：**前缀复用**值多少 |
| 生产 | `PROD=1` | 两者都开 | 上面两项叠加 | P1：真实系统的剩余空间 |

三条纪律：

1. **一行数据只能属于一套配置。** `make smoke` 把 `config=cache=?,graph=?` 写进每一行——
   基线 CSV 与生产 CSV 不许合并统计，也不许拿生产的 TPOT 去和基线的下界比。
2. **开缓存后必须换 nonce，且放在开头。** 前缀缓存按前缀哈希，nonce 追加在尾部仍会命中；
   `make_prompt()` 已把 nonce 放在最前面。手工压测踩同一个坑，TTFT 会变成「缓存命中后的时间」。
3. **预热不算结果。** CUDA Graph 的第一张图是捕获出来的、Triton kernel 要编译，
   `--warmup 1`（默认）就是为这两件事留的，否则 TTFT 被抬高，而且每轮抬高的幅度还不一样。

> **graph 开时必须写死 capture 上限。** 只写「关/开 CUDA Graph」不够：SGLang 还有
> `--cuda-graph-max-bs`（新版叫 `--cuda-graph-max-bs-decode`）控制图捕获的最大 batch。
> 不显式指定，它就跟引擎默认走；并发阶梯加到高档位后，超出捕获范围的 batch 会**回落到 eager**，
> 于是同一列 TPOT 里混了两种执行路径——这不再是「发射被 graph 吃掉」这一个变量。
> `make serve GRAPH=on` 现在会把上限写成 `--max-seqs`，即这一轮能跑到的最大 batch。

### 归因需要两种负载，别只跑一种

| 负载 | 怎么造 | 命中率 | 能回答什么 |
|---|---|---|---|
| `cold`（默认） | 每请求唯一 nonce，放在最前 | 恒 0 | graph 的净收益；两套配置的 TTFT 差异只能来自 graph |
| `shared` | 整批共用一段长前缀，只有尾巴不同（`make load PROMPT_MODE=shared`） | 接近 1 | 前缀缓存到底省了多少 TTFT |

只跑 `cold` 会得出「前缀缓存没有收益」——unique nonce 让它注定命中不了；
只跑 `shared` 又会让两笔收益混在一起。`loadsum` 的 `cache_hit_rate` 列就是用来证明
「这一轮确实命中了」，它取不到时写 `__FILL__`，**不写 0**。

### 参数名的出处：`engines.txt` + `make check-flags`

README 里写的 `--disable-radix-cache`、`--disable-cuda-graph` 都会过时。SGLang 已经把
`--disable-cuda-graph` 拆成按 phase 的开关（`--disable-decode-cuda-graph` 等），capture 上限也带了
`-decode` 后缀。名字对不上有两种后果：

- 引擎启动失败 → 立刻知道，改一下就好；
- 参数被静默忽略 → **你以为测的是基线，其实测的是生产配置**，整轮数据作废且看不出来。

所以参数名不写在文档里当真理，写进 `serving/flags.py` 的**候选表**，由机器对着真实的
`--help` 挑：`make check-flags` 逐个核对、把结果落 `results/engine_flags_*.csv`，
`make pin-engine` 把核对通过的版本写进 `engines.txt`。之后每份 CSV 的 `engine_pin` 字段
就是锁定的版本；这一列为空 = 没锁版本，那份数据换台机器复现不出来。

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
| `cache_hit_rate` | 本轮前缀命中率，从 `/metrics` 前后两次快照**差分**得到 |
| `config` | `cache=?,graph=?`——基线与生产两套不许混统计 |
| `prompt_mode` | `cold`（唯一 nonce）/ `shared`（共用前缀）——两列不同负载不可比 |

改它 = 改全仓库：矩阵与图都从这套列生成。四条口径写死在代码里：

1. **TTFT 含排队**。不另造「纯 prefill 时间」：用 `c=1` 那行当基线，看高并发下的放大倍数，这个倍数就是排队成本。
2. **goodput 必须先有 SLO**。默认 `TTFT ≤ 1000 ms 且 TPOT ≤ 50 ms`，阈值写进 CSV——没有阈值的 goodput 没有意义。
3. **`eff_bw` 看形状，不看单点**：还没榨干带宽时随 batch 上升，饱和后走平，掉头说明瓶颈换人了（算力 / 调度空转 / KV 碎片）。
4. **`cache_hit_rate` 缺了就是 `__FILL__`，不是 0。** 0 表示「查过、这一轮一次都没命中」；
   拿不到 `/metrics` 时写 0，会让「缓存的收益」凭空多出一份解释。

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
分母是 `common/env.py` 的规格表 `peak_bw_gbps`（RTX 4060 Laptop = 272 GB/s），
**不是实测值**——`make probe` 决定这台机器能不能测利用率，测不到就只走 L3 反推。
规格表里没有这张卡时不预测、直接报错，不拿相近型号顶上。

`make smoke` 会打印 `实测 / 下界` 的比值：

- `ratio ∈ [0.6, 2.0]` → 量级对得上，服务在快路径上
- `ratio > 2` → eager 没关 / 精度不对 / 有别的进程占卡 / 在排队，**先修再往下**
- `ratio < 1` → 权重比假设的小，或者 KV/权重被缓存了，要查

**这一步还要证一件事：服务端真是你声称的那套配置。** `config` 列是客户端自称的，
客户端探不到服务端启了哪些开关。所以 `--cache on` / `--graph on` 时必须拿得到 `/metrics`
（`--require-metrics auto` 默认就这么做），拿不到直接非 0 退出——否则这一轮的 TPOT
归不到任何配置上，写进表里只是自说自话。另外，`cold` 负载的命中率必须接近 0：
声称开了缓存却读到 >0.5，说明 nonce 没起作用，那一轮 TTFT 不可用。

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
| serve-tally（本仓库） | tok/s × (权重/B + ctx·KV) | 聚合吞吐折算到秒 | **59.1 → 185.5 GB/s**（c=8 生产配置） |
| [train-tally](https://github.com/BeiXiao-929/train-tally) | 通信字节 ÷ 通信时间 | 单次集合通信链路时间 | ≈ 11 GB/s（PCIe） |

引用其中任何一个都必须带分母，否则三个数会被当成同一个指标。
完整对照表在 decode-tally 的「跨仓库口径对照」一节。

---

## 实测数据（`make fill` 自动回填，别手改）

P1：并发阶梯（一张表看「吞吐涨得比延迟快多少」）

<!-- AUTO:load -->
`prompt≈1400 token`，四格同帧对比，行是并发、列是配置：

**TTFT p50（ms）**

| concurrency | A cache off / graph off | B cache on / graph off | C cache off / graph on | D cache on / graph on |
|---|---|---|---|---|
| 1 | 111.49 | 35.81 | 83.00 | 21.28 |
| 2 | 154.13 | 66.73 | 115.18 | 31.22 |
| 4 | 257.64 | 75.53 | 210.36 | 45.25 |
| 8 | 307.76 | 153.59 | 319.75 | 98.59 |

**TPOT p50（ms）**

| concurrency | A cache off / graph off | B cache on / graph off | C cache off / graph on | D cache on / graph on |
|---|---|---|---|---|
| 1 | 31.59 | 22.85 | 10.98 | 10.70 |
| 2 | 32.35 | 31.86 | 12.85 | 12.29 |
| 4 | 32.05 | 35.05 | 14.10 | 12.46 |
| 8 | 41.77 | 35.68 | 15.66 | 13.37 |

> 来源 `loadsum_20261129_165921.csv`、`loadsum_20261129_165616.csv`、`loadsum_20261130_104225.csv`、`loadsum_20261130_104627.csv`；SLO TTFT≤1000.0 ms、TPOT≤50.0 ms。
<!-- /AUTO:load -->

P2：prompt × batch 网格

<!-- AUTO:matrix -->
| prompt \ batch | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| 128 | 30.9 | 58.2 | 111.0 | 225.4 | 232.5 |
| 512 | 29.4 | 56.7 | 113.9 | 238.7 | 233.5 |
| 1024 | 33.9 | 63.9 | 124.8 | 225.6 | 229.1 |

> 单元格是 tok/s。BUD=超预算未测、OOM=显存不够、SKP=更小 batch 已 OOM、REJ=服务端拒绝。来源 `matrix_20261130_110337.csv`，配置 `cache=off,graph=off`，token 上限 18831。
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
├── common/              # 环境指纹、CSV 落盘、KV 预算、统计、/metrics 取值、prompt 构造（不 import 引擎）
├── serving/             # 启动命令编排、引擎参数表与核对（flags.py）、流式客户端
├── benchmarks/          # smoke / loadgen / matrix / runner / plot / 测试（详见其 README）
├── tools/               # probe_smi（检查 1）、metrics_probe、fill_tables、lint_eol
├── engines.txt          # 锁定的引擎版本（make pin-engine 写入；CSV 头里的 engine_pin 来自它）
├── conftest.py          # 假 SSE 服务：端到端自检不用 GPU、不用装引擎
├── docs/                # p0-checklist
└── results/             # 只提交 CSV 与 PNG；没测的写 __FILL__ 并写明原因
```

依赖方向单向：`serving / benchmarks → common`；`common` 不 import 任何引擎。
换 `--help` 里读参数这件事单独收在 `serving/flags.py`，`launch.py` 只做编排——
这样引擎改名时改一处，而不是散在命令拼装里。
每个模块的具体职责见 [benchmarks/README.md](benchmarks/README.md) 与
[docs/p0-checklist.md](docs/p0-checklist.md)。

---

## 引擎选择：为什么这里用 SGLang，kernel 仓库用 vLLM

两个仓库引擎不同不是随手选的，它们要验的问题不一样：

| | [decode-tally](https://github.com/BeiXiao-929/decode-tally) | serve-tally（本仓库） |
|---|---|---|
| 引擎 | vLLM（CUDA Graph 内挂 custom op） | SGLang |
| 要验的问题 | 一个融合 kernel 在**真实执行路径里**还剩多少收益 | **服务层**的瓶颈随并发怎么迁移 |
| 为什么是这个 | 需要成熟的 custom op 注册与 CUDA Graph 重放路径，能干净地 A/B 同一个算子的两版 | 需要 RadixAttention 前缀缓存、按 phase 的 CUDA Graph 开关、`/metrics` 的 running/queue——这些正是要测的自变量 |

所以这里不把「vLLM vs SGLang 谁快」当结论：引擎不是被测对象，是**测量装置**。
两个仓库的数字不可直接横比，能对上的是口径——见下面「跨仓库口径」那节。

---

## 边界（P0 阶段就写死，避免越做越大）

- **不做什么**：多卡/TP 实测、PD 分离、EP、量化算法本身、训练侧。8 GB 单卡上做不出可解释的结论。
- **引擎不是被测对象**：结论一律带「8 GB 4060 Laptop / batch N / out 128 / 引擎版本」，
  不写成「vLLM 的吞吐是多少」。
- **SGLang 的缓存命中率随上下文漂**：RadixAttention 的命中率取决于 nonce 位置、system prompt
  是否固定、以及上一轮留在 radix tree 里的前缀。所以「开了缓存」不是一个工况而是**一族工况**：
  报 TTFT 时必须同时给出 `cache_hit_rate` 与 `prompt_mode`，否则同一个 `config=on` 下的两个数
  可以差好几倍，而看的人会以为是噪声。这也是为什么 `cold` 与 `shared` 两种负载要分开跑。
- **单请求的 TTFT 不代表线上**：P0 只测 batch=1 的量级；排队与尾延迟在 P2 用并发扫描做。
- **prompt 长度是近似**：P0 用重复短语凑长度，真正的 token 数以服务端 usage 为准（P2 换精确构造）。

## 文档索引

**读者路径**：想复现 → 上面的「快速开始」三段 + [docs/p0-checklist.md](docs/p0-checklist.md)；
想质疑口径 → 「结果契约」表 + 「测量方法」三级降级；
想知道工具怎么跑 → [benchmarks/README.md](benchmarks/README.md)。

| 文档 | 讲什么 |
|---|---|
| [docs/p0-checklist.md](docs/p0-checklist.md) | P0 的逐项凭证：环境、预算、探测、冒烟，哪一条不过怎么排查 |
| [benchmarks/README.md](benchmarks/README.md) | 压测器与矩阵扫描的输入输出、五种格子状态、`cold`/`shared` 两种负载、假服务自检、`/metrics` 探测格式 |
| [serving/flags.py](serving/flags.py) | 引擎参数的候选表与核对逻辑：每个开关写「为什么需要它」，改名时只改这一处 |
| [engines.txt](engines.txt) | 锁定的引擎版本；改版本 = 改这里 + 重跑 `make check-flags` |

## 参考引擎与文档

- [vLLM](https://github.com/vllm-project/vllm)（本仓库实测服务端 `v0.8.5`）
- [SGLang](https://github.com/sgl-project/sglang)（`serving/flags.py` 兼容参数核对目标之一）
