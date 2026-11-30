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
