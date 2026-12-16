# K8s 中文文档 RAG

用 Kubernetes 中文文档做的检索问答。1697 篇文档切成 8901 个 chunk，
提问时先混合检索再重排，答案里带原文引用；文档里没有的东西会直接说没有。

检索侧 R@5 从 0.80 做到 0.92。

![演示](artifacts/demo.gif)

录屏里依次是：提问、流式出答案、点引用跳到原文、问一个域外问题被拒答、右边看指标。
完整版在 [artifacts/demo.mp4](artifacts/demo.mp4)。

想弄懂每个环节在干什么，看 [docs/TECH_GUIDE.md](docs/TECH_GUIDE.md)（或 [PDF 版](docs/TECH_GUIDE.pdf)）——从「什么是 RAG」一路讲到数据清洗、切块、向量库、混合检索、重排、生成、评测、前端和桌面壳。

## 跑起来

```powershell
cd rag-k8s-zh
$env:PYTHONPATH="$PWD\pylibs;$PWD\pylibs_chroma"
$env:HF_HOME="$PWD\.cache\hf"

python src/desktop.py     # 桌面窗口
python src/app.py         # 网页版：http://127.0.0.1:8765
python src/ask.py         # 终端里问
```

第一次启动要加载两个模型（检索和重排），大概 30 秒，冷启动可能到 60 秒。之后一次提问的检索加重排耗时约 1 秒。

## 检索效果

| 检索方式 | R@5 | R@20 | nDCG@10 | MRR@10 |
|---|---|---|---|---|
| 纯向量（bge-m3） | 0.8000 | 0.9077 | 0.6311 | 0.6800 |
| 纯稀疏（BM25） | 0.8615 | 0.9077 | 0.6727 | 0.7447 |
| 混合（RRF k=60） | 0.8769 | 0.9385 | 0.6729 | 0.7333 |
| 混合 + 重排 | **0.9231** | **0.9538** | **0.7173** | **0.8287** |

评测集是自建的 80 题（70 道能答、10 道故意不设答案），其中 20 道人工过了一遍，
删掉 5 道。另外在 T2Retrieval 上用正例原文做了次自检索，Recall@1 = 1.0，
主要用来自查评测代码有没有写错。

完整报告在 [artifacts/eval_report.md](artifacts/eval_report.md)，里面也写了做得不好的地方。

## 几个实现上的说明

**语料清洗比想象中重要。**
这批文档每段都拿 `<!-- -->` 夹着一份英文原文，占了全文 57% 的字符。不剥掉的话
每个 chunk 都带一份重复的英文，BM25 会被英文命中带偏，答案里还会冒出英文。
剥完从 1660 万字符降到 520 万。

**BM25 单跑比纯向量好，但在别的语料上会反过来。**
技术文档里大量是 `terminationGracePeriodSeconds`、`--pod-eviction-timeout`
这种标识符，语义上没什么区分度，词法匹配反而一找一个准，所以 BM25 的 R@5 是 0.8615，
比纯向量的 0.8000 高。换到 T2Retrieval 那种口语问答语料，dense 就到 0.8647 了，
BM25 只有 0.7290。两条路都留着，融合之后交给重排收口。

**拒答本来想用固定阈值，但测下来不行。**
用稠密相似度当阈值，在 5% 误拒的预算下 TPR 只有 0.32，会把七成的正常问题也拒掉。
原因是负样本里混了「域内很像但不是答案」的段落，分位数被抬高了。
现在阈值只做粗过滤，真正判断要不要拒还是交给模型。补齐负样本是后面要补的。

## 结构

```
K8s 中文文档 (CC BY 4.0)
   ingest.py    剥英文对照 / HTML 转 markdown / 固定 commit
   chunk.py     按 H2/H3 切，800 字 / 段落级重叠 100
   index.py     bge-m3 (CLS, fp16) → Chroma，8901 × 1024
   retrieve.py  BM25 + 稠密 + 手写 RRF(k=60)
   rerank       bge-reranker-v2-m3，候选 40 → 5
   generate.py  DeepSeek，要求带引用，分 answered / partial / refused
      app.py     FastAPI + SSE
      desktop.py pywebview 窗口（本机 pywebview 起不来，走 Edge --app）
      ask.py     终端
```

依赖装了两个目录，得同时挂到 PYTHONPATH 上：

```
pylibs/          rank_bm25、fastapi、pywebview
pylibs_chroma/   chromadb（它会把 transformers 要的 tokenizers 版本顶掉）
```

## 复现

```powershell
python bench/run_eval.py            # 四组消融 + 阈值校准
python bench/eval_external.py       # T2Retrieval 外部旁证
python bench/selfcheck_external.py  # 自检索
python bench/review.py              # 人工抽检
```

## 数据来源

语料取自 [kubernetes/website](https://github.com/kubernetes/website)，固定在
commit `81c1bdff7c7b8331d03409611e70fb252e3aceff`，按
[CC BY 4.0](https://github.com/kubernetes/website/blob/main/LICENSE) 使用并署名。
仓库里只放脚本和派生索引，不放原文。

外部对照集 `mteb/T2Retrieval` 是 Apache-2.0；
`C-MTEB/T2Retrieval-qrels` 没写许可证，只用不传。
