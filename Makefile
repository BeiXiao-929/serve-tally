# 注意：本文件的命令行用 Tab 缩进（Makefile 要求），Windows 编辑器别自动转成空格。
# serve-tally —— P0 阶段只有「算清楚、测得到、能复现」三件事
PY      ?= python
MODEL   ?= Qwen3-0.6B
PORT    ?= 30000
KEY     ?= qwen3-0.6b
CONC    ?= 1,2,4,8
METRICS ?= on
PROMPTS ?= 128,512,2048
BATCHES ?= 1,2,4,8,16,32
CACHE   ?= off
GRAPH   ?= off
PROMPT_MODE ?= cold

# PROD=1 强制 CACHE=on GRAPH=on（生产配置）；不写 PROD 时按 CACHE/GRAPH 各自的值
PROD    ?= 0
ifeq ($(PROD),1)
CACHE   := on
GRAPH   := on
endif

.PHONY: help env probe budget serve smoke load matrix metrics metrics-watch plots fill report test lint-eol check-data p0 check-flags pin-engine clean

help:
	@echo "make env       环境指纹（卡型/带宽/ridge/引擎版本 + engines.txt 里锁的版本）"
	@echo "make check-flags  核对引擎命令行参数是否真存在于当前版本（装好后第一件事）"
	@echo "make pin-engine   核对通过后把引擎版本写进 engines.txt"
	@echo "make probe     探测 nvidia-smi 哪些字段可用（决定 L2 还是只走 L3）"
	@echo "make budget    KV 显存预算 + 实验矩阵（先算再跑）"
	@echo "make serve     按预算启动服务（dry-run 打印命令；RUN=1 才真启动）"
	@echo "               基线 PROD=0（cache/graph 关）；生产 PROD=1（都开）"
	@echo "               归因要跑满 2×2：再加 CACHE=on GRAPH=off 与 CACHE=off GRAPH=on"
	@echo "make smoke     单请求冒烟：TTFT/TPOT/有效带宽 vs 预测下界"
	@echo "make metrics   问 /metrics 暴露了哪些指标，判断 P1 能不能插桩"
	@echo "make metrics-watch  连续采样 running/queue/cache（P1 的时间序列）"
	@echo "make matrix    prompt × batch 矩阵（PROMPTS/BATCHES 可覆盖），超预算的格子写原因"
	@echo "make plots     从 results/*.csv 出 4 张图（无数据也不崩）"
	@echo "make fill      把 README 的 AUTO 表从 CSV 重新生成（没数据就保持「尚未实测」）"
	@echo "make test      纯 CPU 自检（不需要 GPU / 不需要装引擎）"
	@echo "make p0        lint + env + probe + budget + test（P0 一把过）"

env:
	$(PY) -m common.env $(if $(SAVE),--save,)

# 装好引擎后的第一件事：参数名核对不过，这一轮数据不可用（开关会被静默忽略）。
# 引擎没装时 SKIP 且 exit 0，这样纯 CPU 的 P0 不受影响；要严格用 REQUIRE=1。
check-flags:
	$(PY) -m serving.flags --save $(if $(REQUIRE),--require,)

pin-engine:
	$(PY) -m serving.flags --pin $(if $(REQUIRE),--require,)

probe:
	$(PY) -m tools.probe_smi

budget:
	$(PY) -m common.kv_budget --model $(KEY)

serve:
	$(PY) -m serving.launch --model-name $(MODEL) --model-key $(KEY) --port $(PORT) \
		--cache $(CACHE) --graph $(GRAPH) --metrics $(METRICS) \
		$(if $(RUN),--run,)

smoke:
	$(PY) -m benchmarks.smoke --model $(MODEL) --model-key $(KEY) \
		--base-url http://127.0.0.1:$(PORT) \
		--cache $(CACHE) --graph $(GRAPH)

load:
	$(PY) -m benchmarks.loadgen --model $(MODEL) --model-key $(KEY) \
		--base-url http://127.0.0.1:$(PORT) \
		--cache $(CACHE) --graph $(GRAPH) --concurrency $(CONC) \
		--prompt-mode $(PROMPT_MODE)

matrix:
	$(PY) -m benchmarks.matrix --model $(MODEL) --model-key $(KEY) \
		--base-url http://127.0.0.1:$(PORT) \
		--cache $(CACHE) --graph $(GRAPH) \
		--prompts $(PROMPTS) --batches $(BATCHES)

metrics:
	$(PY) -m tools.metrics_probe --base-url http://127.0.0.1:$(PORT) --save

metrics-watch:
	$(PY) -m tools.metrics_probe --base-url http://127.0.0.1:$(PORT) --watch \
		--interval 0.5 --duration 60

plots:
	$(PY) -m benchmarks.plot

fill:
	$(PY) -m tools.fill_tables

report: fill plots
	@echo ""
	@echo "README 表格与图已刷新（报告：results/FILL_REPORT.md）"

test:
	$(PY) -m pytest -q

# 校验 README 的 AUTO 块与 results/*.csv 是否同步；fill 之后跑一遍再提交
check-data:
	$(PY) -m tools.check_data

lint-eol:
	$(PY) -m tools.lint_eol

p0: lint-eol check-data test
	$(PY) -m common.env --save
	$(PY) -m tools.probe_smi
	$(PY) -m common.kv_budget
	@echo "\nP0 自检完成。接下来：make serve（另一个终端）→ make smoke"

clean:
	rm -rf .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
