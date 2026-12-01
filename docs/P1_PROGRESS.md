# P1 进度（2026-11-30 四格齐）

## 四格数据（prompt≈1610 token，全部 clock_sm_mhz=1890，同帧可比）

| 格 | 配置 | TTFT p50 c1 / c8 | TPOT p50 c1 / c8 | tok/s c8 | B_eff c8 | hit |
|---|---|---|---|---|---|---|
| A | cache off + graph off | 111.5 / 307.8 | 31.59 / 41.77 | 181.7 | 59.1 | — |
| B | cache **on** + graph off | 35.8 / 153.6 | 22.85 / 35.68 | 218.1 | 70.9 | 0.93 |
| C | cache off + graph **on** | 83.0 / 319.8 | 10.98 / 15.66 | 437.8 | 142.4 | — |
| D | cache **on** + graph **on** | 21.3 / 98.6 | 10.70 / 13.37 | 570.1 | 185.5 | 0.93 |

数据文件：
- A `loadsum_20261129_165921` / B `loadsum_20261129_165616`
- C `loadsum_20261130_104225` / D `loadsum_20261130_104627`

## 核心结论：两个优化正交

```
A→B（只开缓存）      TTFT −67.9%   TPOT −27.7%
A→C（只开 graph）    TTFT −25.6%   TPOT −65.2%
C→D（在 C 上开缓存）  TTFT −74.4%   TPOT  −2.5%
A→D（全开）          TTFT −80.9%   TPOT −66.1%
```

1. **缓存管 prefill（TTFT）**：相对 A 降 67.9%、相对 C 降 74.4%，两条路径一致
2. **graph 管 decode（TPOT）**：降 65.2%
3. **叠加无互损**：A→D 的 TTFT −80.9%、TPOT −66.1%，各自等于单独效果

## 三处需要写清楚的判读

**1. B 的 TPOT −27.7% 不是 decode 变快**

C→D 同样只差缓存，TPOT 只降 2.5%。B 那 27.7% 来自 eager 下的排队效应——prefill 提前结束、队列变短，单 token 的**等待**时间下降，不是单步计算变快。报告里写「cache 对 TPOT 的直接作用 ≈ 0（C→D 的 −2.5%）」。

**2. graph 对 TTFT 也有 −25.6%**

首个 token 也要走一遍 decode，eager 下同样吃 launch 开销。短 prompt 那组看不到，因为 TTFT 被 prefill 主导。

**3. 前缀缓存的收益依赖 prompt 长度**

| prompt | cache off TTFT c1 | cache on TTFT c1 | 降幅 |
|---|---|---|---|
| ~126 token | 29.3 | 31.1 | 无 |
| ~1610 token | 111.5 | 35.8 | −68% |

128 token 时 prefill 只占 TTFT 的零头，省掉它看不出来。

## 带宽利用

`B_eff` 从 A 的 59.1 GB/s 提到 D 的 185.5 GB/s（2.1×），占峰值 272 的 68%。利用率提升说明优化后显存不再空转等 launch。

## KV 量化（2026-12-01）

### 实验设计

`--kv-cache-dtype fp8` 在 vLLM 0.8.5 上**只支持 V0 引擎**，V1 会报
`--kv-cache-dtype is not supported by the V1 Engine. Falling back to V0.` 并自动降级。

降级带来两个副作用，必须写清楚：

- **backend 从 FlashAttention 换成 XFormers**：`Cannot use FlashAttention backend for FP8 KV cache`
- **chunked prefill 关闭**（V1 默认开，V0 不开）

所以两组都用 `VLLM_USE_V1=0` 显式跑 V0，唯一变量只剩 `kv-cache-dtype`：

| 项 | 两组 |
|---|---|
| 引擎 | V0（`VLLM_USE_V1=0`） |
| attention backend | XFormers |
| chunked prefill | 关 |
| util / KV 预算 | 0.55 / 3.12 GiB |
| 唯一变量 | `--kv-cache-dtype auto` vs `fp8` |

### KV 池：精确 2×

| | bf16 | fp8 | 比值 |
|---|---|---|---|
| cuda blocks | 1,827 | 3,654 | **2.000** |
| KV 池（token） | 29,232 | 58,464 | **2.000** |
| 每 token | 112 KiB | 56 KiB | 0.5 |
| 2048 长度并发 | 14.27x | **28.55x** | 2.00 |

### 压测（prompt≈1610 token，out 128，16 请求/档）

数据文件：bf16 `loadsum_20261201_194616`，fp8 `loadsum_20261201_194220`

| c | bf16 TTFT | bf16 TPOT | bf16 tok/s | fp8 TTFT | fp8 TPOT | fp8 tok/s |
|---|---|---|---|---|---|---|
| 1 | 90.9 | 26.61 | 36.2 | 82.8 | 23.01 | **41.5** |
| 4 | 204.3 | 29.56 | 130.1 | 208.3 | 25.41 | **149.7** |
| 8 | 377.8 | 29.17 | **250.5** | 398.6 | 30.09 | 242.6 |
| 14 | 550.5 | 30.23 | **256.4**（上限） | — | — | — |
| 16 | — | — | — | 757.6 | 28.67 | **464.8** |
| 24 | — | — | — | 795.2 | 35.65 | 384.3 ↓ |

### 三条结论

**1. 峰值吞吐 +81%**

bf16 在 c=8 已达 250.5，c=14 只到 256.4（+2%，饱和）；fp8 在 c=16 达 464.8，
是 bf16 天花板的 **1.81 倍**。

**2. 低并发 TPOT −14%**

c=1：26.61 → 23.01 ms；c=4：29.56 → 25.41 ms。KV 读带宽减半，每步 decode 访存减少。

**3. c=8 时优势消失（−3%）**

fp8 吞吐 242.6 vs bf16 250.5，TPOT 反而高 3.2%。说明 **fp8 的收益主要来自「能开更大
batch」，而不是「每步更快」**：每次 attention 要反量化 fp8→bf16，batch 越大这笔记账
越重；低并发时访存收益占上风，中等并发时两笔抵消，只有到 bf16 开不到的档位才净赚。

**4. c=24 吞吐回落 17%**

`max_num_seqs=24` 时 V0 给每个序列预留的块变多，实际可用并发反而下降（工具也警告
「超过预算允许的 23 路」）。选并发上限时不能只看 KV 池能装多少。

### 未做

- **精度评估**：fp8 KV 对生成质量的影响没测。这是量化的必要代价，报告里不能只写收益。
- fp8 在 V1 上是否可用（0.8.5 不支持，后续版本可能支持）

## 待办

- [ ] README 的 `AUTO:load` / `AUTO:matrix` 块仍是 `__FILL__`，需要用四格数据回填（`make fill` 当前只吃单文件，可能要扩展成「一格一行」）
- [ ] C 的 c=8 TTFT（319.8）比 A（307.8）高 4%，与 c=1~4 的趋势不符，下次留意是否偶发
- [x] D 格（`loadsum_20261130_104627`）
- [x] A/C 同频：四格全部 1890，用 1400 prompt 的四格替代了 128 那组（后者 C 轮是 2580）
- [x] `loadgen` 判据分档（`9db186a`）
- [x] `TOKENS_PER_UNIT` 改 14（`120c550`）
- [x] `graph_max_bs` 缺失标 `[N/A]`（`75d2d70`）

## 环境快照

- vLLM 0.8.5（`~/.venvs/vllm`，Python 3.10），torch 2.6.0+cu124，triton 3.2.0
- **`transformers` 必须锁 4.51.3**：5.x 移除了 `all_special_tokens_extended`，vLLM 0.8.5 的 tokenizer 初始化会崩
- 模型 `~/models/Qwen3-0.6B`（1.12 GiB），KV 112 KiB/token
- 启动：`PYTHONPATH=. python -m serving.launch --model-path $MODEL_PATH --ctx 2048 --max-seqs 8 --util 0.55 --cache <on|off> --graph <on|off> --run`
- 8 GB 卡上 graph on 的启动耗时约 110 秒（torch.compile 34s + capture 40s），capture 占 0.41 GiB，KV 池从 18,976 降到 16,688 token
