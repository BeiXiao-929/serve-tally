# P0 执行清单（在 WSL 里跑，约 40 分钟，不含下载权重）

> 原则：**每一步都有「看到什么才算过」**。看不到就停下来修，不要往下走——
> 后面所有实验都建立在这四份凭证上。

## 0. 前置

```bash
# 独立 venv（不要装进 kernel 仓库的环境）
uv venv ~/.venvs/serving --python 3.12
source ~/.venvs/serving/bin/activate
uv pip install "sglang[all]"          # 若编译 flash-attn 超 40 min，见文末「失败分支」
pip install -r requirements.txt

# 权重（0.6B 约 1.2 GB）
export MODEL_PATH=~/models/Qwen3-0.6B
huggingface-cli download Qwen/Qwen3-0.6B --local-dir "$MODEL_PATH"
```

**过**：`python -c "import sglang, torch; print(sglang.__version__, torch.__version__)"` 有输出。
**不过**：装不上就是环境问题，先解决，别改代码。

## 0.5 核对引擎参数名并锁版本（这是凭证 0，最容易漏）

```bash
make check-flags REQUIRE=1      # 逐个对照 --help，缺一个就 exit≠0
make pin-engine                 # 核对通过后把版本写进 engines.txt
```

**过**：每个开关都打 `✓`，`engines.txt` 里出现 `sglang==x.y.z`，`results/engine_flags_*.csv` 落盘。
**不过**：报 `MISSING` 时会列出「当前版本里名字相近的参数」，照它改 `serving/flags.py` 的候选表。
**为什么放在最前面**：开关名被静默忽略时，服务照样起来、压测照样出数，只是你以为的基线
其实是生产配置——这种错到 P3 对账时才发现，前面几轮全得重跑。

## 1. 静态自检（不需要 GPU）

```bash
make p0
```

**过**：`110 passed` + `EOL: OK (all LF)` + 预算表 + probe 表都打印出来。
**不过**：测试挂 = 公式错，先修公式（这一步拦住的是「预算算错 → batch 定错」）。

## 2. 环境指纹（这是凭证 1）

```bash
make env SAVE=1        # 或 python -m common.env --save
```

**过**：`results/env_*.csv` 里 `gpu=NVIDIA GeForce RTX 4060 Laptop GPU`、
`peak_bw_gbps=272.0`、`ridge=42.7`、`torch=2.x`、`engine=sglang`。
**不过**：`peak_bw_gbps=None` 说明规格表没这张卡 → 手动补 `common/env.py` 的 `HW_SPEC`
（**不要**拿 4050/4090 的数字代替）。

## 3. smi 能力探测（这是凭证 2，决定后面用哪级测法）

```bash
make probe
```

**过**：每个字段一行，`supported` 是 True/False，且末尾有一句明确建议。
记下 `utilization.gpu` / `utilization.memory` 是否可用——README 的「测量方法」表要按结果更新。

> 已踩过的坑：`nvidia-smi --query-gpu=X -c 1` 会打印
> `ERROR: Option --query-gpu=... is not recognized` 但**退出码是 0**。
> 脚本已按「检查 stdout 是否以 ERROR 开头」修掉了；如果你手工验证，别只看 `$?`。

## 4. 起服务（这是凭证 3 的前置）

```bash
make serve RUN=1        # 基线配置（cache/graph 都关），另一个终端
# 看到 "Uvicorn running on http://127.0.0.1:30000" / "The server is fired up and ready"
```

P0 只跑**基线**：P0 检查 2 要判的是「TPOT 与权重÷带宽是否同量级」，把 graph 和缓存关掉才看得清。
生产配置（`make serve RUN=1 PROD=1`）留到 P1——那时比的正是「引擎替你做掉了多少」。

```bash
curl -s http://127.0.0.1:30000/v1/models | head -c 300
```

**过**：返回 JSON，`id` 是 `Qwen3-0.6B`。
**不过 OOM**：把 `--max-seqs` 降到 1、`--context-length` 降到 1024 再试；
仍 OOM 说明 overhead 估小了，把 `--overhead` 调到 1.0 重算预算（这一步的结论要回写 README）。

## 5. 单请求冒烟（这是凭证 3，P0 检查 2：`make smoke`）

```bash
make smoke
```

**过**：三次 `verdict=PASS`（`ratio` 在 0.6–2.0），`eff_bw_gbps` 在 100–270 之间，
且 CSV 的 `config` 列写着 `cache=off,graph=off`（与 `make serve` 的参数一致——客户端探不到服务端配置，
记错了这份数据就作废）。`cache_hit_rate` 应为 0（cold 负载，nonce 在开头）；
若这一轮声称 `CACHE=on`，`make smoke` 会先要求 `/metrics` 可读，读不到直接退出。
**不过**：按 README「P0 检查 2」的三条分支排查（eager、dtype、占卡、排队），修完重跑。

**这一份 `results/smoke_*.csv` 就是「服务在快路径上」的唯一证据**，务必提交。

## 5.5 确认压测链路（可选，2 分钟）

```bash
make load CONC=1
```

**过**：出现一行 summary，`ok=16/16`，`err=0`，`config=cache=off,graph=off`，
`results/load_*.csv` 与 `results/loadsum_*.csv` 都在。

这一步不产出结论，只确认线程池、SSE 解析、统计、落盘整条链路在**真服务**上没问题
（逻辑部分已经有 `benchmarks/test_loadgen_e2e.py` 用假服务测过）。
真正的并发曲线在 P1 跑，那时用 `make load CONC=1,2,4,8 PROD=1`。

## 6. 收尾：把 P0 的结论写回 README

- 状态表里 `P0` 打勾；
- 「测量方法」表把 L2 那一行从 ⚠️ 改成实测结论（可用 / 不可用）；
- 若 `SMOKE` 的 `ratio` 明显 > 1（比如 1.6），在 README 里写清原因假设，留给 P1 验证。
- 顺手跑一次 `make plots`：**没有矩阵数据时四张图应该显示 "no data" 而不是报错**——
  这条能确认出图链路可用，免得等到 P2 才发现 matplotlib 没装。

提交：

```bash
git add results/env_*.csv results/smi_probe_*.csv results/smoke_*.csv README.md
git commit -m "feat(P0): 环境指纹 + smi 能力 + 单请求冒烟，服务进入快路径"
```

---

## 失败分支

| 现象 | 处理 |
|---|---|
| `flash-attn` 编译 > 40 min / 失败 | 用官方预编 wheel（按 torch/cuda/abi 选），或先退回不用 flash-attn 的路径把 P0 检查 1/2 跑通，README 里注明「本阶段未启用 FA」 |
| `sglang` 装不上（依赖冲突） | 换 `vllm`：`python -m serving.launch --engine vllm`；两个引擎的参数名在 `serving/launch.py` 里已分开 |
| 服务起来了但 TTFT 特别长 | 先确认 `--disable-radix-cache` 生效（前缀缓存会让重复 prompt 的第 2 次 TTFT 失真） |
| `nvidia-smi` 在 WSL 里字段全不可用 | 正常。README 改成「只走 L3」，并用 `utilization.memory` 的缺失写清为什么 |
| 权重下载失败 | 用 `HF_ENDPOINT=https://hf-mirror.com` |
