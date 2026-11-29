# P1 进度（2026-11-29 首轮）

## 已完成

| 格 | 配置 | prompt | 数据文件 |
|---|---|---|---|
| A | cache off + graph off | 128 / 1400 | `load_20261129_164658` / `load_20261129_165921` |
| B | cache on + graph off | 128 / 1400 | `load_20261129_165103` / `load_20261129_165616` |
| C | cache off + graph on | 128 | `load_20261129_164215`（首跑 `164022` 含工具误报，以重跑为准）|
| D | cache on + graph on | — | 未跑 |

## 关键结论

**1. 前缀缓存的 TTFT 收益与 prompt 长度强相关**

| prompt | cache off TTFT p50 | cache on TTFT p50 | 降幅 | hit |
|---|---|---|---|---|
| ~126 token | 29.3 ms | 31.1 ms | 无 | 0.90 |
| ~1610 token | 111.5 ms | 35.8 ms | **−68%** | 0.93 |

128 token 时 prefill 只占 TTFT 的零头，省掉它看不出来；1610 token 时 prefill 成为 TTFT 主体，缓存的收益才显现。并发升高后降幅从 68% 收窄到 50%（batch 摊薄）。

**2. CUDA Graph 的 TPOT 收益含频率差异，不能直接引用**

A 轮 `clock_sm_mhz=1890`、C 轮 `2580`，TPOT 29.2 → 14.1 ms 里混了 GPU 升频。同频重测前，这组对比只写「graph 使 TPOT 降约一半量级」，不写精确百分比。

**3. eager 的 TPOT 随并发下降，graph 恒定**

- eager：29.2 → 24.3 → 24.0 → 23.4 ms（并发 1→8）
- graph：14.1 → 13.3 → 14.7 → 13.4 ms

eager 每步 150+ 次 kernel launch，开销按 batch 摊薄；graph 一次 replay，只剩访存。这条印证了 decode-tally 的「发射占 84.5%」。

## 待办

- [ ] D 格（cache on + graph on），预期与 C 接近（因缓存对 decode 无影响）
- [ ] A/C 同频重测：`clock_sm_mhz` 不一致时数据不可比，需锁频或挑同时钟两轮
- [ ] `loadgen` 的批处理效率判据要分模式：eager 下 >100% 是 launch 摊薄的正常现象，graph 下 >105% 才可疑
- [ ] `TOKENS_PER_UNIT` 从 12 改为实测的 14；或在 `make_*_prompt` 里生成后 tokenize 校验，超 `max_model_len - out_len` 就截断
- [ ] `graph_max_bs` 在 vLLM 0.8.5 不存在（档位由 `max_num_seqs` 自动生成 `[1..512]`），`flags.py` 的候选应标「本版本不可用」，不是硬找

## 环境快照

- vLLM 0.8.5（`~/.venvs/vllm`，Python 3.10），torch 2.6.0+cu124，triton 3.2.0
- **`transformers` 必须锁 4.51.3**：5.x 移除了 `all_special_tokens_extended`，vLLM 0.8.5 的 tokenizer 初始化会崩
- 模型 `~/models/Qwen3-0.6B`（1.12 GiB），KV 112 KiB/token
- 启动：`PYTHONPATH=. python -m serving.launch --model-path $MODEL_PATH --ctx 2048 --max-seqs 8 --util 0.55 --cache <on|off> --graph <on|off> --run`
- 8 GB 卡上 graph on 的启动耗时约 110 秒（torch.compile 34s + capture 40s），capture 占 0.41 GiB，KV 池从 18,976 降到 16,688 token
