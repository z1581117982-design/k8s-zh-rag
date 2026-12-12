# 复现入口。Windows 上没有 make 就直接跑这里列出的 python 命令（见 PLAN.md 第五节）。
PY      ?= python
CORPUS  ?= ../_tmp/k8s-website/content/zh-cn/docs
OUT_RAW ?= data/01_raw
OUT_CHK ?= data/02_chunks
COMMIT  ?= 81c1bdff7c7b8331d03409611e70fb252e3aceff

# 两个依赖目录必须隔离：chromadb 的依赖会顶掉 transformers 需要的版本
PYLIBS_BM25   ?= pylibs
PYLIBS_CHROMA ?= pylibs_chroma

.PHONY: help corpus ingest chunk emb index smoke eval app desktop clean

help:
	@echo "make corpus  - clone 语料并固定到 commit $(COMMIT)"
	@echo "make ingest  - P0 语料固化  -> $(OUT_RAW)/manifest.json + clean.jsonl"
	@echo "make chunk   - P1 切块      -> $(OUT_CHK)/chunks_v1.jsonl + stats.json"
	@echo "make emb     - P1.5a 编码   -> $(OUT_CHK)/emb_parts/*.parquet（约 2 分钟）"
	@echo "make index   - P1.5b 入库   -> data/03_index/chroma_v1"
	@echo "make smoke   - 检索冒烟     -> 打印 top-5"
	@echo "make eval    - P3 跑评测（四组消融 + 拒答校准）"
	@echo "make app     - P4 起网页版   -> http://127.0.0.1:8765"
	@echo "make desktop - P4 起桌面窗口（pywebview）"
	@echo "make clean   - 删除所有派生数据"

corpus:
	git init -q ../_tmp/website
	git -C ../_tmp/website remote add origin https://github.com/kubernetes/website
	git -C ../_tmp/website fetch --depth=1 origin $(COMMIT)
	git -C ../_tmp/website checkout FETCH_HEAD
	git -C ../_tmp/website sparse-checkout init --cone
	git -C ../_tmp/website sparse-checkout set content/zh-cn
	git -C ../_tmp/website rev-parse HEAD

ingest:
	$(PY) src/ingest.py --root "$(CORPUS)" --out $(OUT_RAW)

chunk:
	$(PY) src/chunk.py --clean $(OUT_RAW)/clean.jsonl --out $(OUT_CHK)

# 阶段 A 不能挂 pylibs_chroma，否则 transformers 的 tokenizers 版本对不上
emb:
	HF_HOME=$(CURDIR)/.cache/hf $(PY) src/index.py --phase a

# 阶段 B 才挂 chromadb；这个进程不要 import transformers
index:
	PYTHONPATH=$(CURDIR)/$(PYLIBS_CHROMA) $(PY) src/index.py --phase b

smoke:
	PYTHONPATH=$(CURDIR)/$(PYLIBS_CHROMA) \
	HF_HOME=$(CURDIR)/.cache/hf \
	$(PY) bench/smoke_query.py "Pod 驱逐的触发条件有哪些"

eval:
	PYTHONPATH=$(CURDIR)/$(PYLIBS_BM25):$(CURDIR)/$(PYLIBS_CHROMA) $(PY) bench/run_eval.py

# 网页版：起服务后用浏览器打开 http://127.0.0.1:8765
app:
	PYTHONPATH=$(CURDIR)/$(PYLIBS_BM25):$(CURDIR)/$(PYLIBS_CHROMA) \
	HF_HOME=$(CURDIR)/.cache/hf PORT=8765 $(PY) src/app.py

# 桌面版：pywebview 原生窗口
desktop:
	PYTHONPATH=$(CURDIR)/$(PYLIBS_BM25):$(CURDIR)/$(PYLIBS_CHROMA) \
	HF_HOME=$(CURDIR)/.cache/hf $(PY) src/desktop.py

clean:
	rm -rf $(OUT_RAW)/clean.jsonl $(OUT_CHK) data/03_index
